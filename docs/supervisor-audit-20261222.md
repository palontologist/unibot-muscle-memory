# Supervisor / calibration audit — 20261222

Replayed all saved flight records through BimanualGraspSupervisor.

## Summary
- Tasks with flight data: 25/32; no flights: ArrangePlates, FoldTowel, FruitCollection, FruitSorting, OrganizePencilCase, SpellRobot, StackBowls
- **Supervisor never sees a close command (inert)**: DisconnectEthernet, HangCup, OrganizeStationery, PaperCupStacking, PlacePhotoFrame, PlugCharger, PlugInEthernet, PourOutMedicine, StoreEarphones, SyringeWaterTransfer
- **Sees closes but 0 verified holds (width/ceiling rejects)**: ArrangeTestTubes, PackDoll, PickOutBatteries
- **held_width vs measured-width scale mismatch**: ConveyorSorting, DisconnectEthernet, HangCup, PickOutBatteries, PlugInEthernet, SyringeWaterTransfer

## Per task
| task | ep | cur cc | closing | holds | rel | cmd min | cmd p50 | suggested cc | sug holds | sug rel | width mismatch | pct seg | blind phases | img sizes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---|---|
| ArrangePlates | 0 | dflt | - | - | - | - | - | - | - | - |  | 0.004 | - | 96,128 |
| ArrangeTestTubes | 10 | 0.5 | 83 | 0 | 0 | -0.243 | 3.998 | 2.55 | 1635 | 172 |  | 0.999 | - | 128 |
| ColorArrangement | 45 | 3.0 | 2261 | 2091 | 1261 | 0.765 | 4.06 | 3.3 | 2145 | 1224 |  | 0.952 | - | 96,128 |
| ConveyorSorting | 8 | 0.5 | 46 | 27 | 34 | -0.229 | 4.408 | 2.17 | 45 | 34 | YES | 0.634 | 1,2 | 128 |
| DisconnectEthernet | 18 | 0.5 | 0 | 0 | 0 | 2.208 | 4.473 | 3.84 | 1630 | 95 | YES | 0.0 | - | 96,128 |
| FoldTowel | 0 | dflt | - | - | - | - | - | - | - | - |  | 0.006 | - | 64,128 |
| FruitCollection | 0 | 0.5 | - | - | - | - | - | - | - | - |  | 0.021 | 1,2 | 128 |
| FruitSorting | 0 | 0.5 | - | - | - | - | - | - | - | - |  | 0.944 | 1,2 | 128 |
| HangCup | 2 | 0.5 | 0 | 0 | 0 | 3.632 | 4.037 | 4.02 | 95 | 0 | YES | 0.376 | - | 96,128 |
| OrganizeBookshelf | 10 | 0.5 | 72 | 3 | 1434 | -0.114 | 4.026 | 2.93 | 1245 | 421 |  | 0.192 | 1,2 | 128 |
| OrganizePencilCase | 0 | dflt | - | - | - | - | - | - | - | - |  | 0.0 | 1,2 | 128 |
| OrganizeStationery | 12 | dflt | 0 | 0 | 0 | 2.915 | 4.019 | 3.81 | 1507 | 134 |  | 0.013 | 1,2 | 128 |
| OrganizeTools | 14 | dflt | 12 | 7 | 1405 | -0.173 | 4.151 | 2.64 | 1536 | 476 |  | 0.157 | 1,2 | 128 |
| PackBag | 5 | 0.5 | 510 | 157 | 6 | -0.358 | 0.376 | 0.7 | 503 | 11 |  | 0.007 | - | 128 |
| PackDoll | 13 | dflt | 1190 | 0 | 0 | -0.455 | 1.525 | 1.76 | 1243 | 377 |  | 0.008 | - | 96 |
| PackPhone | 10 | dflt | 539 | 14 | 453 | -0.857 | 0.903 | 2.0 | 835 | 62 |  | 0.0 | - | 128 |
| PaperCupStacking | 4 | 0.5 | 0 | 0 | 0 | 2.003 | 4.11 | 3.24 | 110 | 124 |  | 0.998 | 1,2 | 128 |
| PickOutBatteries | 12 | 0.5 | 179 | 0 | 0 | -0.312 | 4.096 | 2.94 | 1192 | 192 | YES | 0.025 | - | 96 |
| PlacePhotoFrame | 16 | 0.5 | 0 | 0 | 0 | 1.401 | 2.059 | 2.66 | 1514 | 81 |  | 0.941 | 1,2 | 128 |
| PlugCharger | 10 | 0.5 | 0 | 0 | 0 | 0.687 | 2.472 | 1.79 | 1328 | 197 |  | 0.552 | 1,2 | 128 |
| PlugInEthernet | 10 | 0.5 | 0 | 0 | 0 | 1.446 | 3.486 | 3.25 | 1389 | 53 | YES | 0.0 | - | 96 |
| PourOutMedicine | 10 | dflt | 0 | 0 | 0 | 2.117 | 4.244 | 3.2 | 1273 | 136 |  | 0.998 | - | 96 |
| RemovePinnedNote | 1 | dflt | 81 | 74 | 0 | -0.25 | 1.578 | 2.36 | 112 | 21 |  | 0.163 | - | 96 |
| SpellRobot | 0 | dflt | - | - | - | - | - | - | - | - |  | 0.958 | - | 128 |
| StackBowls | 0 | 0.5 | - | - | - | - | - | - | - | - |  | 0.0 | 1,2 | 128 |
| StoreCups | 3 | dflt | 123 | 28 | 34 | -0.211 | 3.66 | 2.25 | 170 | 57 |  | 0.004 | 1,2 | 128 |
| StoreEarphones | 19 | dflt | 0 | 0 | 0 | 0.658 | 2.586 | 3.13 | 982 | 701 |  | 0.652 | - | 96 |
| StorePaddle | 1 | dflt | 92 | 85 | 0 | -0.231 | 2.966 | 1.81 | 91 | 0 |  | 0.003 | - | 128 |
| SyringeWaterTransfer | 11 | 0.5 | 0 | 0 | 0 | 1.314 | 1.602 | 2.29 | 679 | 6 | YES | 0.098 | - | 96 |
| ToolboxStorage | 13 | dflt | 502 | 263 | 1234 | -0.267 | 2.741 | 2.01 | 842 | 850 |  | 0.0 | - | 128 |
| Unlock | 10 | 0.5 | 1055 | 330 | 206 | -0.643 | 0.378 | 1.43 | 1069 | 146 |  | 0.001 | 1,2 | 128 |
| ZipUp | 3 | 0.5 | 39 | 2 | 180 | -0.243 | 4.076 | 2.96 | 212 | 117 |  | 0.0 | - | 96,128 |

Notes: `suggested cc` = midpoint of 2-means split of observed gripper commands; `sug holds/rel` = replay with suggested cc + soft verify frames=6 + width gate disabled. Percentile ratio = share of demos whose phases were split by trajectory percentile rather than real contact events.
