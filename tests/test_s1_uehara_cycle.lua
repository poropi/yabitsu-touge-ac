local scriptPath, programPath, cyclePath = assert(arg[1]), assert(arg[2]), assert(arg[3])
local cycle = dofile(cyclePath).new(dofile(programPath))
assert(cycle.periodMs == 66000 and #cycle.lamps == 24)
for ms = 0, cycle.periodMs - 1 do
  local step, blink = cycle:stepAt(ms)
  local indications = {}
  for _, lamp in ipairs(cycle.lamps) do
    if cycle:isOn(step, blink, lamp) then
      assert(not indications[lamp.id], 'two indications on one head')
      indications[lamp.id] = lamp.color
    end
  end
  local main = ms < 32000 and 'green' or (ms < 35000 and 'yellow' or 'red')
  local side = (ms >= 37000 and ms < 61000) and 'green'
      or ((ms >= 61000 and ms < 64000) and 'yellow' or 'red')
  assert(indications.V1 == main and indications.V2 == main and indications.V4 == main)
  assert(indications.V3 == side)
  local function pedestrian(start, flash, finish)
    if ms < start or ms >= finish then return 'red' end
    if ms < flash or (ms - flash) % 1000 < 500 then return 'green' end
    return nil
  end
  local mainCross, sideCross = pedestrian(37000, 53000, 59000), pedestrian(0, 24000, 30000)
  for _, id in ipairs({'P1', 'P2', 'P4', 'P6'}) do assert(indications[id] == mainCross) end
  for _, id in ipairs({'P3', 'P5'}) do assert(indications[id] == sideCross) end
end
assert(cycle:stepAt(66000) == cycle:stepAt(0))
assert(cycle:stepAt(nil) == nil and cycle:stepAt(0/0) == nil)

local function adapter(missing)
  local sim, refs, writes, finds = {time = 0}, {}, 0, 0
  for _, lamp in ipairs(cycle.lamps) do
    local name = 's1_uehara_' .. lamp.mesh
    if name ~= missing then
      local ref = {{}}
      function ref:setMaterialProperty(key, value)
        assert(key == 'ksEmissive')
        self.on = value[1] > 0
        writes = writes + 1
      end
      refs[name] = ref
    end
  end
  _G.script = {}
  _G.rgb = function(...) return {...} end
  _G.ac = {
    findMeshes = function(name) finds = finds + 1; return refs[name] or {} end,
    getSim = function() return sim end,
    log = function() end,
  }
  dofile(scriptPath)
  return refs, sim, function() return writes, finds end
end
local refs, sim, counts = adapter()
script.update()
local main = refs.s1_uehara_lamp_main_V1_green
local side = refs.s1_uehara_lamp_side_V3_green
local writes, finds = counts()
assert(writes == 10 and finds == 24 and main.on and not side.on)
script.update()
assert(counts() == writes)
sim.time = 37000
script.update()
assert(not main.on and side.on)
sim.isReplayActive = true
script.update()
for _, ref in pairs(refs) do assert(not ref.on) end
sim.isReplayActive = false
sim.isOnlineRace = true
script.update()
for _, ref in pairs(refs) do assert(not ref.on) end
sim.isOnlineRace = false
script.update()
assert(side.on)
local _, _, brokenCounts = adapter('s1_uehara_lamp_main_V2_yellow')
script.update()
assert(brokenCounts() == 0)
print('66,000 ms / 24 lamps: indications, pedestrian blink, wraps, bindings and replay/online OK')
