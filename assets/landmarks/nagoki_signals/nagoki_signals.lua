-- CSPのコーススクリプト。消灯状態で書き出した、灯ごとに固有材質を持つKN5を前提とする。
local cycle
local bindings
local previousStep, previousBlink
local initialized = false
local off

local function bind()
  cycle = SignalCycle.new(SignalProgram)
  off = rgb(0, 0, 0)
  local colors = {
    green = rgb(0.8, 8, 4),
    yellow = rgb(8, 4, 0.4),
    red = rgb(8, 0.4, 0.2),
    arrow_right = rgb(0.8, 8, 4),
  }
  local refs = {}
  for i, lamp in ipairs(cycle.lamps) do
    local ref = ac.findMeshes(lamp.mesh)
    if #ref ~= 1 then
      error(string.format('expected one mesh for %s, found %d', lamp.mesh, #ref))
    end
    assert(type(ref.setMaterialProperty) == 'function', 'CSP mesh material API unavailable')
    refs[i] = {lamp = lamp, ref = ref, color = colors[lamp.color], on = false}
  end
  return refs
end

local function visualTimeMs()
  local state = ac.getSim()
  -- 保存リプレイの時刻とオンラインで共有できる時刻は実機で裏付けてから接続する。
  if state.isReplayActive or state.isOnlineRace then return nil end
  return tonumber(state.time)
end

local function applyStep(step, blinkOn)
  for _, binding in ipairs(bindings) do
    local on = cycle:isOn(step, blinkOn, binding.lamp)
    if on ~= binding.on then
      binding.ref:setMaterialProperty('ksEmissive', on and binding.color or off)
      binding.on = on
    end
  end
end

function script.update()
  if not initialized then
    initialized = true
    local ok, result = pcall(bind)
    if not ok then
      ac.log('Nagoki signals disabled: ' .. tostring(result))
      return
    end
    bindings = result
  end
  if not bindings then return end

  local step, blinkOn = cycle:stepAt(visualTimeMs())
  if step == previousStep and blinkOn == previousBlink then return end
  previousStep, previousBlink = step, blinkOn

  local ok, err = pcall(applyStep, step, blinkOn)
  if not ok then
    local failedBindings = bindings
    bindings = nil
    for _, binding in ipairs(failedBindings) do
      -- One broken reference must not prevent clearing the other lamps.
      pcall(function() binding.ref:setMaterialProperty('ksEmissive', off) end)
    end
    ac.log('Nagoki signals disabled: ' .. tostring(err))
  end
end
