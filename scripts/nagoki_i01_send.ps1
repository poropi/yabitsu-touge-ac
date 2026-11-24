param($request, [string]$content, [string]$incoming)
$ErrorActionPreference = 'Stop'

function Assert-ACStopped {
    if (Get-Process -Name acs,acs_x86 -ErrorAction SilentlyContinue) {
        throw 'Assetto Corsa is running'
    }
    if (Get-Process -Name 'Content Manager' -ErrorAction SilentlyContinue) {
        throw 'Content Manager is running'
    }
}

function Test-ReparsePoint($item) {
    return (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $item.LinkType)
}

function Get-CheckedItem($root, $relative) {
    $path = $root
    $segments = $relative.Split('/')
    for ($i = 0; $i -lt $segments.Count; $i++) {
        $path = Join-Path $path $segments[$i]
        try {
            $item = Get-Item -LiteralPath $path -Force -ErrorAction Stop
        } catch [System.Management.Automation.ItemNotFoundException] {
            return $null
        }
        if (Test-ReparsePoint $item) {
            throw "Reparse point in target path: $path"
        }
        if ($i -lt $segments.Count - 1 -and -not $item.PSIsContainer) {
            throw "Expected a directory: $path"
        }
    }
    return $item
}

function Get-Hash($root, $relative) {
    $item = Get-CheckedItem $root $relative
    if ($null -eq $item) { return '-' }
    if ($item.PSIsContainer) { return '<directory>' }
    return (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Assert-Hashes($root, $state) {
    $differences = @(
        foreach ($row in $request.files) {
            if ($state -eq 'backup' -and $row.before -eq '-') { continue }
            try {
                $actual = Get-Hash $root $row.path
            } catch {
                $actual = "<blocked: $($_.Exception.Message)>"
            }
            if ($state -eq 'after') {
                $expected = @($row.after)
            } elseif ($state -eq 'before-or-after') {
                $expected = @($row.before, $row.after)
            } else {
                $expected = @($row.before)
            }
            if ($actual -notin $expected) {
                "$($row.path)  expected=$($expected -join '/')  actual=$actual"
            }
        }
    )
    if ($differences.Count) {
        $differences | ForEach-Object { [Console]::Out.WriteLine($_) }
        [Console]::Out.Flush()
        throw "SHA-256 mismatch ($state)"
    }
}

function Copy-Into($from, $destination) {
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($destination))
    [IO.File]::Copy($from, $destination, $false)
}

function Update-Target($source, $path) {
    Assert-ACStopped
    $item = Get-CheckedItem $target $path
    $destination = Join-Path $target $path
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($destination))
    $nonce = [guid]::NewGuid().ToString('N')
    $temporary = Join-Path $scratch "$nonce.new"
    $previous = Join-Path $scratch "$nonce.old"
    [IO.File]::Copy($source, $temporary, $false)
    Assert-ACStopped
    if ($null -ne $item) {
        [IO.File]::Replace($temporary, $destination, $previous)
        [IO.File]::Delete($previous)
    } else {
        [IO.File]::Move($temporary, $destination)
    }
}

function Get-StagedFiles($directory, $prefix) {
    foreach ($item in Get-ChildItem -LiteralPath $directory -Force) {
        if (Test-ReparsePoint $item) { throw "Reparse point in staged files: $($item.FullName)" }
        $relative = "$prefix$($item.Name)"
        if ($item.PSIsContainer) {
            Get-StagedFiles $item.FullName "$relative/"
        } else {
            $relative
        }
    }
}

function Get-IncomingRoot {
    $volume = [IO.Path]::GetPathRoot($incoming)
    if ($volume -ne [IO.Path]::GetPathRoot($content)) { throw 'Incoming directory must be on the track volume' }
    $item = Get-CheckedItem $volume ($incoming.Substring($volume.Length).Replace('\', '/'))
    if ($null -ne $item -and -not $item.PSIsContainer) { throw "Expected a directory: $incoming" }
    return $item
}

function Get-TransferOwner($name) {
    $item = Get-CheckedItem $incoming $name
    if ($null -eq $item -or -not $item.PSIsContainer) { return $null }
    $owner = Get-CheckedItem $item.FullName '.nagoki-i01-owner'
    if ($null -ne $owner -and -not $owner.PSIsContainer -and
        [IO.File]::ReadAllText($owner.FullName) -ceq $name) {
        return $owner
    }
}

function Remove-StagedItem($item) {
    if ($item.PSIsContainer) {
        # A junction is removed as a directory entry. Never enumerate its destination.
        if (-not (Test-ReparsePoint $item)) {
            foreach ($child in Get-ChildItem -LiteralPath $item.FullName -Force) {
                Remove-StagedItem $child
            }
        }
        [IO.Directory]::Delete($item.FullName)
    } else {
        [IO.File]::Delete($item.FullName)
    }
}

function Remove-OwnedTransfer($owner) {
    foreach ($item in Get-ChildItem -LiteralPath $owner.DirectoryName -Force) {
        if ($item.Name -cne $owner.Name) { Remove-StagedItem $item }
    }
    # Keep the marker until the uploaded files are gone so cleanup can be retried.
    [IO.File]::Delete($owner.FullName)
    [IO.Directory]::Delete($owner.DirectoryName)
}

function Remove-Transfer {
    if ($null -eq (Get-IncomingRoot)) { return }
    $item = Get-CheckedItem $incoming $request.attempt
    if ($null -eq $item) { return }
    $owner = Get-TransferOwner $request.attempt
    if ($null -eq $owner) {
        throw "Cannot verify incoming directory ownership: $($item.FullName)"
    }
    Remove-OwnedTransfer $owner
}

function Remove-StaleTransfers {
    foreach ($item in Get-ChildItem -LiteralPath $incoming -Directory -Force) {
        if ($item.Name -cnotmatch $attemptPattern) { continue }
        try {
            $owner = Get-TransferOwner $item.Name
            # One day exceeds the client's entire time budget, including cleanup.
            if ($null -ne $owner -and $owner.LastWriteTimeUtc -lt [DateTime]::UtcNow.AddDays(-1)) {
                Remove-OwnedTransfer $owner
            }
        } catch {
            [Console]::Out.WriteLine("Could not clean stale transfer $($item.Name): $($_.Exception.Message)")
        }
    }

    # Old senders kept their incomplete payload under .temp-<guid>/stage and held
    # this same lock. Remove only that layout and only if its files match this plan.
    foreach ($item in Get-ChildItem -LiteralPath $backupRoot -Directory -Force) {
        if ($item.Name -cnotmatch '^\.temp-[a-f0-9]{32}$' -or (Test-ReparsePoint $item)) { continue }
        try {
            $children = @(Get-ChildItem -LiteralPath $item.FullName -Force)
            if ($children.Count -ne 1 -or $children[0].Name -cne 'stage' -or -not $children[0].PSIsContainer -or
                (Test-ReparsePoint $children[0])) { continue }
            $paths = @(Get-StagedFiles $children[0].FullName '')
            if ($paths.Count -gt 0 -and -not ($paths | Where-Object { $_ -notin $request.files.path })) {
                Remove-StagedItem $item
            }
        } catch {
            [Console]::Out.WriteLine("Could not clean old staging $($item.Name): $($_.Exception.Message)")
        }
    }
}

function Prepare-Transfer {
    [void](Get-IncomingRoot)
    [void][IO.Directory]::CreateDirectory($incoming)
    Remove-StaleTransfers
    if ($null -ne (Get-CheckedItem $incoming $request.attempt)) {
        throw "Incoming directory already exists: $transferPath"
    }
    [void][IO.Directory]::CreateDirectory($transferPath)
    [IO.File]::WriteAllText((Join-Path $transferPath '.nagoki-i01-owner'), $request.attempt)
    foreach ($row in $request.files) {
        [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName((Join-Path $stage $row.path)))
    }
}

function Assert-Received {
    if ($null -eq (Get-IncomingRoot) -or $null -eq (Get-TransferOwner $request.attempt)) {
        throw "Incoming directory is missing or unowned: $transferPath"
    }
    if (-not (Get-CheckedItem $transferPath 'files').PSIsContainer) { throw "Files are missing: $stage" }
    foreach ($item in Get-ChildItem -LiteralPath $transferPath -Force) {
        if ($item.Name -notin @('.nagoki-i01-owner', 'files')) { throw "Unexpected file: $($item.FullName)" }
    }
    foreach ($path in Get-StagedFiles $stage '') {
        if ($path -notin $request.files.path) { throw "Unexpected file: $path" }
    }
    Assert-Hashes $stage 'after'
}

function Save-Backup {
    $temporary = Join-Path $scratch 'backup'
    $files = Join-Path $temporary 'files'
    [void][IO.Directory]::CreateDirectory($files)
    $missingDirectories = @(
        foreach ($row in $request.files) {
            if ($row.before -ne '-') {
                Copy-Into (Join-Path $target $row.path) (Join-Path $files $row.path)
            } else {
                $parts = $row.path.Split('/')
                for ($i = 1; $i -lt $parts.Count; $i++) {
                    $dir = $parts[0..($i - 1)] -join '/'
                    if ($null -eq (Get-CheckedItem $target $dir)) { $dir }
                }
            }
        }
    )
    Assert-Hashes $files 'backup'
    $receipt = @{ tag = $request.tag; newDirectories = @($missingDirectories | Sort-Object -Unique) }
    [IO.File]::WriteAllText((Join-Path $temporary 'receipt.json'), (ConvertTo-Json $receipt -Compress))
    [IO.Directory]::Move($temporary, $backup)
}

function Undo-Trial {
    Assert-Hashes $target 'before-or-after'
    foreach ($row in $request.files) {
        if ((Get-Hash $target $row.path) -eq $row.before) { continue }
        if ($row.before -eq '-') {
            Assert-ACStopped
            [IO.File]::Delete((Join-Path $target $row.path))
        } else {
            Update-Target (Join-Path $backupFiles $row.path) $row.path
        }
    }
    foreach ($dir in $receipt.newDirectories | Sort-Object Length -Descending) {
        $item = Get-CheckedItem $target $dir
        if ($null -ne $item -and $item.PSIsContainer -and
            -not (Get-ChildItem -LiteralPath $item.FullName -Force)) {
            Assert-ACStopped
            [IO.Directory]::Delete($item.FullName)
        }
    }
    Assert-Hashes $target 'before'
}

$trackName = 'yabitsu_codex_validation'
if (([string]$request.track).ToLowerInvariant() -cne $trackName) {
    throw "Only yabitsu_codex_validation is allowed as the track name: $($request.track)"
}
if ($request.tag -cnotmatch '^[a-f0-9]{20}$' -or $request.action -cnotin @('prepare', 'apply', 'cleanup', 'unsend')) {
    throw 'Invalid request'
}
$attemptPattern = '^incoming-[a-f0-9]{20}-[a-f0-9]{32}$'
if ($request.action -ne 'unsend') {
    if ($request.attempt -cnotmatch $attemptPattern -or -not $request.attempt.StartsWith("incoming-$($request.tag)-")) {
        throw 'Invalid incoming directory name'
    }
    $transferPath = Join-Path $incoming $request.attempt
    $stage = Join-Path $transferPath 'files'
}
if ($request.action -ne 'cleanup') {
    Assert-ACStopped
    $target = Join-Path (Join-Path $content 'tracks') $trackName
    $targetItem = Get-CheckedItem $content "tracks/$trackName"
    if ($null -eq $targetItem -or -not $targetItem.PSIsContainer) { throw "Track directory is missing: $target" }
}
$backupRoot = Join-Path $content '.nagoki_i01_backups'
if ($request.action -eq 'cleanup' -and $null -eq (Get-CheckedItem $content '.nagoki_i01_backups')) {
    [Console]::Out.WriteLine('NAGOKI_COMPLETE')
    return
}
[void][IO.Directory]::CreateDirectory($backupRoot)
[void](Get-CheckedItem $content '.nagoki_i01_backups')
$backup = Join-Path $backupRoot "$trackName-$($request.tag)"
$backupFiles = Join-Path $backup 'files'
[void](Get-CheckedItem $backupRoot "$trackName.lock")
$lock = [IO.File]::Open((Join-Path $backupRoot "$trackName.lock"),
    [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
$scratch = Join-Path $backupRoot ('.temp-' + [guid]::NewGuid().ToString('N'))
try {
    if ($request.action -eq 'cleanup') {
        Remove-Transfer
        [Console]::Out.WriteLine('NAGOKI_COMPLETE')
        return
    }
    if ($request.action -eq 'prepare') {
        Assert-ACStopped
        Assert-Hashes $target 'before'
    }
    [void][IO.Directory]::CreateDirectory($scratch)
    if ($null -eq (Get-CheckedItem $backupRoot "$trackName-$($request.tag)")) {
        if ($request.action -ne 'prepare') { throw "Backup is missing: $backup" }
        Save-Backup
    }
    $receiptItem = Get-CheckedItem $backup 'receipt.json'
    if ($null -eq $receiptItem -or -not (Get-CheckedItem $backup 'files').PSIsContainer) {
        throw "Incomplete backup: $backup"
    }
    $receipt = Get-Content -LiteralPath $receiptItem.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($receipt.tag -ne $request.tag) { throw "Unexpected backup receipt: $backup" }
    foreach ($dir in $receipt.newDirectories) {
        if (-not ($request.files | Where-Object { $_.before -eq '-' -and $_.path.StartsWith("$dir/") })) {
            throw "Unexpected directory in the backup receipt: $dir"
        }
    }
    Assert-Hashes $backupFiles 'backup'
    if ($request.action -eq 'prepare') {
        Prepare-Transfer
        Assert-ACStopped
        [Console]::Out.WriteLine("Backup: $backup")
    } elseif ($request.action -eq 'apply') {
        Assert-Received
        Assert-ACStopped
        Assert-Hashes $target 'before'
        # Before any write, all remote originals and all received files are verified.
        # If a write stops partway, undo accepts the resulting mix of before and after hashes.
        foreach ($row in $request.files) {
            Update-Target (Join-Path $stage $row.path) $row.path
        }
        Assert-Hashes $target 'after'
    } else {
        Assert-ACStopped
        [Console]::Out.WriteLine("Backup: $backup")
        Undo-Trial
    }
} finally {
    try {
        try {
            if ($request.action -eq 'apply') { Remove-Transfer }
        } finally {
            if ([IO.Directory]::Exists($scratch)) { [IO.Directory]::Delete($scratch, $true) }
        }
    } finally {
        $lock.Dispose()
    }
}
[Console]::Out.WriteLine('NAGOKI_COMPLETE')
