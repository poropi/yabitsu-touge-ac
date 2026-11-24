"""Bundle the O08 cycle and bind it to the 42 O07 mesh names."""
from collections import Counter
from pathlib import Path
import re

from . import nagoki_start

SOURCES = nagoki_start.SOURCE / "nagoki_signals"
SCRIPT = "nagoki_signals.lua"
INI = f"[SCRIPT_...]\nACTIVE=1\nSCRIPT={SCRIPT}\n"


def bundle(mesh_names):
    layout = nagoki_start.read(nagoki_start.asset_source("signal") / "layout.json")
    expected = Counter(n for f in layout["fixtures"] for n in f.get("lamp_objects", []))
    actual = Counter(n for n in mesh_names if n.startswith("lamp_"))
    program = (SOURCES / "signal_program.lua").read_text()
    names = Counter()
    for group, heads in re.findall(r"id = '([^']+)'.*?heads = \{([^}]+)\}", program):
        for head in re.findall(r"'([^']+)'", heads):
            colors = ["green", "red"] if head.startswith("P") else ["green", "yellow", "red"]
            if head in ("V7", "V8"):
                colors.append("arrow_right")
            names.update(f"lamp_{group}_{head}_{color}" for color in colors)
    if len(expected) != 42 or actual != expected or names != expected:
        raise ValueError(f"O07/O08の灯の対応不一致: {actual - expected}, {expected - actual}, {names - expected}")
    source = []
    for var, name in (("SignalProgram", "signal_program.lua"), ("SignalCycle", "signal_cycle.lua")):
        code = (SOURCES / name).read_text()
        source.extend([f"local {var} = (function()\n", code, "\nend)()\n"])
    return "".join(source) + (SOURCES / SCRIPT).read_text()


def write(extension: Path, mesh_names):
    (extension / "parts").mkdir(parents=True, exist_ok=True)
    (extension / "parts/nagoki_signals.ini").write_text(INI, encoding="utf-8")
    (extension / SCRIPT).write_text(bundle(mesh_names), encoding="utf-8")
