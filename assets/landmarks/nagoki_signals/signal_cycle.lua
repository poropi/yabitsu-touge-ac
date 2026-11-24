-- CSPなしで実行できる、時刻から点灯を引く部分。
local Cycle = {}
Cycle.__index = Cycle

local colors = {
  vehicle = {'green', 'yellow', 'red'},
  pedestrian = {'green', 'red'},
}

function Cycle.new(program)
  local self = setmetatable({periodMs = 0, phases = {}, lamps = {}, blinkHalfMs = program.blinkHalfMs}, Cycle)
  for i, step in ipairs(program.phases) do
    local flashing = false
    for _, value in pairs(step) do
      if value == 'blink' then flashing = true end
    end
    self.phases[i] = {startMs = self.periodMs, step = step, flashing = flashing}
    self.periodMs = self.periodMs + step.seconds * 1000
  end
  for _, group in ipairs(program.groups) do
    for _, head in ipairs(group.heads) do
      local prefix = 'lamp_' .. group.id .. '_' .. head .. '_'
      for _, color in ipairs(colors[group.kind]) do
        self.lamps[#self.lamps + 1] = {id = head, mesh = prefix .. color, color = color, column = group.column}
      end
      if group.arrow then
        self.lamps[#self.lamps + 1] = {id = head, mesh = prefix .. 'arrow_right', color = 'arrow_right', arrow = group.arrow}
      end
    end
  end
  return self
end

function Cycle:stepAt(ms)
  if type(ms) ~= 'number' or ms ~= ms or math.abs(ms) == math.huge then return nil end
  local offset = ms % self.periodMs
  for i = #self.phases, 1, -1 do
    local phase = self.phases[i]
    if offset >= phase.startMs then
      local blinkOn = phase.flashing and (offset - phase.startMs) % (2 * self.blinkHalfMs) < self.blinkHalfMs
      return phase.step, blinkOn
    end
  end
end

function Cycle:isOn(step, blinkOn, lamp)
  if not step then return false end
  if lamp.arrow then return step[lamp.arrow] == true end
  local indication = step[lamp.column] or 'red'
  if indication == 'blink' then return blinkOn and lamp.color == 'green' end
  return indication == lamp.color
end

return Cycle
