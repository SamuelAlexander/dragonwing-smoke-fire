`.venv/bin/python scripts/eval_stock.py score --set fire_alone_s=8 --set smoke_alone_s=10 --summary results/eval/summary_corroborated.json`: the board run of 2026-12-10 re-scored offline with the rule this guide ships (fire alone 8 s, smoke alone 10 s).

| Clip | Kind | What | Alerted | Cause | Time to alert (s) |
|---|---|---|---|---|---|
| 10029955 | fire | building | yes | fire | 3.0 |
| 15184523 | fire | small | yes | fire | 3.0 |
| 4116863 | fire | building | yes | fire | 3.0 |
| 41456712 | fire | building | yes | fire | 3.0 |
| 5423095 | fire | small | yes | fire | 6.21 |
| 5622766 | fire | building | yes | fire | 3.0 |
| 7533265 | fire | wildfire | yes | fire | 3.0 |
| 15184525 | smoke | wildfire | yes | smoke | 10.01 |
| 29702250 | smoke | wildfire | yes | smoke | 5.0 |
| 34576404 | smoke | small | no |  |  |
| 39181393 | smoke | plume | yes | smoke | 10.01 |
| 4028453 | smoke | plume | yes | smoke | 10.01 |
| 41196020 | smoke | building | yes | fire | 3.0 |
| 10256007 | bait | lights | no |  |  |
| 14106695 | bait | red-clothing | no |  |  |
| 2004881 | bait | orange | no |  |  |
| 27896296 | bait | clouds | no |  |  |
| 31794185 | bait | dust | no |  |  |
| 34663220 | bait | fog | no |  |  |
| 3592541 | bait | sunset | no |  |  |
| 41024231 | bait | steam | yes | smoke | 10.0 |
| 4208220 | bait | lights | no |  |  |
| 4543121 | bait | sunset | no |  |  |
| 5382693 | bait | orange | no |  |  |
| 5835662 | bait | steam | no |  |  |
| 6269862 | bait | steam | no |  |  |
| 6527496 | bait | steam | yes | smoke | 10.0 |
| 7029584 | bait | fog | no |  |  |
| 32243438 | sparks | welding | no |  |  |

positives alerted 12/13, bait false alerts 2/16
