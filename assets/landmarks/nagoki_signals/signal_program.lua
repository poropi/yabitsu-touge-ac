-- 仮の現示表。灯器IDと組はO07の確定した layout.jsonに合わせている。
-- 各行の省略欄は赤。矢印は arrowRight=true の間だけ独立して点灯する。
return {
  blinkHalfMs = 500,
  groups = {
    {id = 'r246_west', column = 'highway', kind = 'vehicle', heads = {'V1', 'V4', 'V5'}},
    {id = 'r246_east', column = 'highway', kind = 'vehicle', heads = {'V2', 'V3'}},
    {id = 'north_out', column = 'north', kind = 'vehicle', heads = {'V6'}},
    {id = 'south_out', column = 'south', kind = 'vehicle', heads = {'V7', 'V8'}, arrow = 'arrowRight'},
    {id = 'cross_n', column = 'walkSide', kind = 'pedestrian', heads = {'P5', 'P6'}},
    {id = 'cross_s', column = 'walkSide', kind = 'pedestrian', heads = {'P1', 'P2'}},
    {id = 'cross_w', column = 'walkHighway', kind = 'pedestrian', heads = {'P3', 'P4'}},
    {id = 'cross_e', column = 'walkHighway', kind = 'pedestrian', heads = {'P7', 'P8'}},
  },
  phases = {
    {seconds = 26, highway = 'green', walkSide = 'green'},
    {seconds = 6, highway = 'green', walkSide = 'blink'},
    {seconds = 2, highway = 'green'},
    {seconds = 4, highway = 'yellow'},
    {seconds = 3},
    {seconds = 20, north = 'green', south = 'green', walkHighway = 'green'},
    {seconds = 6, north = 'green', south = 'green', walkHighway = 'blink'},
    {seconds = 2, north = 'green', south = 'green'},
    {seconds = 3, north = 'yellow', south = 'yellow'},
    {seconds = 6, arrowRight = true},
    {seconds = 3, south = 'yellow'},
    {seconds = 3},
  },
}
