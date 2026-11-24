-- 上原入口の試験用周期。県道上下、枝道、県道横断、枝道横断を連動させる。
return {
  blinkHalfMs = 500,
  groups = {
    {id = 'main', kind = 'vehicle', column = 'main', heads = {'V1', 'V2', 'V4'}},
    {id = 'side', kind = 'vehicle', column = 'side', heads = {'V3'}},
    {id = 'cross_main', kind = 'pedestrian', column = 'crossMain', heads = {'P1', 'P2', 'P4', 'P6'}},
    {id = 'cross_side', kind = 'pedestrian', column = 'crossSide', heads = {'P3', 'P5'}},
  },
  phases = {
    {seconds = 24, main = 'green', crossSide = 'green'},
    {seconds =  6, main = 'green', crossSide = 'blink'},
    {seconds =  2, main = 'green'},
    {seconds =  3, main = 'yellow'},
    {seconds =  2},
    {seconds = 16, side = 'green', crossMain = 'green'},
    {seconds =  6, side = 'green', crossMain = 'blink'},
    {seconds =  2, side = 'green'},
    {seconds =  3, side = 'yellow'},
    {seconds =  2},
  },
}
