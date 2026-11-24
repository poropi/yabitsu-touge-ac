local scriptPath, sourceDir = assert(arg[1]), assert(arg[2])
local program = dofile(sourceDir .. '/signal_program.lua')
local cycle = dofile(sourceDir .. '/signal_cycle.lua').new(program)

local function litAt(ms)
  local phase, blinkOn = cycle:stepAt(ms)
  local lit = {}
  for _, lamp in ipairs(cycle.lamps) do
    if cycle:isOn(phase, blinkOn, lamp) then
      lit[lamp.id] = lit[lamp.id] or {}
      lit[lamp.id][lamp.color] = true
    end
  end
  return lit
end

local function runs(ms, ranges)
  for _, range in ipairs(ranges) do
    if range[1] <= ms and ms < range[2] then return true end
  end
  return false
end

local function walk(ms, start, blink, stop)
  if start <= ms and ms < blink then return 'green' end
  if blink <= ms and ms < stop then
    return (ms - blink) % 1000 < 500 and 'green' or nil
  end
  return 'red'
end

assert(#cycle.lamps == 42, 'expected 8 vehicle heads, 8 pedestrian heads and 2 arrow lamps')
assert(cycle.periodMs == 84000, 'cycle duration')
local allRedMs, arrowMs = 0, 0
for ms = 0, 83999 do
  local lit = litAt(ms)
  local highwayGreen = ms < 34000
  local sideGreen = 41000 <= ms and ms < 69000
  local highwayYellow = runs(ms, {{34000, 38000}})
  local sideYellow = runs(ms, {{69000, 72000}})
  local southYellow = sideYellow or runs(ms, {{78000, 81000}})
  local arrow = runs(ms, {{72000, 78000}})
  for i = 1, 8 do
    local id = 'V' .. i
    local green = (i <= 5 and highwayGreen) or (i > 5 and sideGreen)
    local yellow = (i <= 5 and highwayYellow) or (i == 6 and sideYellow)
        or (i >= 7 and southYellow)
    local lamps = assert(lit[id], id .. ' has no main indication at ' .. ms)
    assert((lamps.green == true) == green, id .. ' green at ' .. ms)
    assert((lamps.yellow == true) == yellow, id .. ' yellow at ' .. ms)
    assert((lamps.red == true) == (not green and not yellow), id .. ' red at ' .. ms)
    assert((lamps.arrow_right == true) == (i >= 7 and arrow), id .. ' arrow at ' .. ms)
  end
  assert(not (lit.V1.green and lit.V6.green) and not (lit.V1.green and lit.V7.green))
  local allRed = lit.V1.red == true and lit.V6.red == true and lit.V7.red == true and not arrow
  assert(allRed == runs(ms, {{38000, 41000}, {81000, 84000}}), 'all-red at ' .. ms)
  if allRed then allRedMs = allRedMs + 1 end
  if arrow then arrowMs = arrowMs + 1 end
  for i = 1, 8 do
    local acrossHighway = i == 3 or i == 4 or i == 7 or i == 8
    local expected
    if acrossHighway then
      expected = walk(ms, 41000, 61000, 67000)
    else
      expected = walk(ms, 0, 26000, 32000)
    end
    local lamps = lit['P' .. i] or {}
    assert(lamps.green == (expected == 'green' and true or nil), 'P' .. i .. ' green at ' .. ms)
    assert(lamps.red == (expected == 'red' and true or nil), 'P' .. i .. ' red at ' .. ms)
    if arrow then assert(lamps.red, 'pedestrian red during arrow') end
  end
end
assert(allRedMs == 6000 and arrowMs == 6000)
local function compareTimes(a, b)
  local ap, ab = cycle:stepAt(a)
  local bp, bb = cycle:stepAt(b)
  assert(ap == bp and ab == bb)
end
compareTimes(84000, 0)
compareTimes(-1, 83999)
compareTimes(26500, 110500)
assert(cycle:stepAt(nil) == nil and cycle:stepAt(0/0) == nil and cycle:stepAt(math.huge) == nil)
print('84,000 ms: 42 lamps, exclusive vehicle colors, yellow 4/3/3 s, all-red 3/3 s, arrow 6 s, pedestrian blink and wrap OK')

local function startAdapter(missing, noMaterialApi)
  local meshes, finds, writes = {}, 0, 0
  local failNext
  for _, lamp in ipairs(cycle.lamps) do
    if lamp.mesh ~= missing then
      local mesh = {state = false}
      meshes[lamp.mesh] = {mesh}
      function mesh:setMaterialProperty(property, value)
        assert(property == 'ksEmissive')
        if failNext == lamp.mesh then
          failNext = nil
          error('injected material write failure')
        end
        self.state = value[1] > 0
        writes = writes + 1
      end
    end
  end
  local simState = {time = 0}
  _G.script = {}
  _G.rgb = function(...) return {...} end
  _G.ac = {
    findMeshes = function(name)
      finds = finds + 1
      local ref = meshes[name] or {}
      if noMaterialApi then return ref end
      return setmetatable(ref, {__index = {setMaterialProperty = function(self, ...)
        self[1]:setMaterialProperty(...)
      end}})
    end,
    getSim = function() return simState end,
    log = function() end,
  }
  dofile(scriptPath)
  return meshes, simState, function() return finds, writes end,
      function(name) failNext = name end
end

local meshGreen = 'lamp_r246_west_V1_green'
local meshRed = 'lamp_r246_west_V1_red'
local meshes, simState, calls = startAdapter()
script.update()
assert(meshes[meshGreen][1].state and not meshes[meshRed][1].state)
local finds, writes = calls()
script.update()
local laterFinds, laterWrites = calls()
assert(finds == 42 and laterFinds == finds and laterWrites == writes)
simState.time = 41000
script.update()
assert(not meshes[meshGreen][1].state and meshes[meshRed][1].state)
simState.time = 0
script.update()
assert(meshes[meshGreen][1].state and not meshes[meshRed][1].state)
simState.time = 41000
script.update()
simState.isReplayActive = true
script.update()
assert(not meshes[meshRed][1].state)
simState.isReplayActive, simState.isOnlineRace = false, true
simState.time = 0
script.update()
assert(not meshes[meshGreen][1].state)
simState.isOnlineRace = false
script.update()
assert(meshes[meshGreen][1].state)
local _, _, incompleteCalls = startAdapter(meshRed)
script.update()
local _, incompleteWrites = incompleteCalls()
assert(incompleteWrites == 0)
local _, _, oldApiCalls = startAdapter(nil, true)
script.update()
local _, oldApiWrites = oldApiCalls()
assert(oldApiWrites == 0)
print('CSP mock: scene lookup once, writes only when a lamp changes, missing mesh/old API/replay/online stay dark')

local brokenMeshes, sim, counts, failOnce = startAdapter()
script.update()
assert(brokenMeshes[meshGreen][1].state)
failOnce(meshGreen)
sim.time = 41000
script.update()
for _, value in pairs(brokenMeshes) do assert(not value[1].state) end
local _, failedWrites = counts()
sim.time = 0
script.update()
local _, stoppedWrites = counts()
assert(failedWrites == stoppedWrites)
print('CSP mock: a material write exception clears all 42 lamps and stops updates')
