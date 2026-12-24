# Test clips

Every clip comes from Pexels under the Pexels License (https://www.pexels.com/license/):
free to use and modify, no credit required, no selling unaltered copies. We credit each
creator anyway. The clips are not in this repository: `scripts/get_clips.py` downloads
each one, takes the 1920x1080 file where Pexels offers it, cuts the segment below and
re-encodes it to H.264 for the board's hardware decoder.

Each clip was watched (four frames per clip on a contact sheet) on 2026-12-10 for people,
logos and whether the label is right. Clips marked "eval only" are scored but never shown
in an image or video of this project. Creator names were read from each clip's page on
2026-12-10.

Kinds: `fire` and `smoke` must raise an alert; `bait` (steam, fog, sunsets, lights, red and
orange things, dust, clouds) must not; `sparks` (welding) is reported on its own.

| ID | Kind | Scene | Title | Creator | Segment (s) | Notes |
|---|---|---|---|---|---|---|
| [5622766](https://www.pexels.com/video/video-of-a-house-on-fire-5622766/) | fire | building | Video of a House on Fire | Katy Landers | 0-40 | one firefighter on a ladder, small, at the start |
| [4116863](https://www.pexels.com/video/a-burning-apartment-4116863/) | fire | building | A Burning Apartment | C Ried | 0-7 | firefighters seen from behind; eval only, not shown |
| [41196020](https://www.pexels.com/video/firefighter-response-at-lufkin-resale-store-fire-41196020/) | smoke | building | Firefighter Response at Lufkin Resale Store Fire | Judas Isariot | 0-13 | store name and fire-department livery, firefighters; eval only, not shown |
| [41456712](https://www.pexels.com/video/emergency-response-to-building-fire-scene-41456712/) | fire | building | Emergency Response to Building Fire Scene | Judas Isariot | 0-9 | store name and fire-department livery; eval only, not shown |
| [39181393](https://www.pexels.com/video/dramatic-cityscape-with-rising-smoke-cloud-39181393/) | smoke | plume | Dramatic Cityscape with Rising Smoke Cloud | Mytho Digital | 0-36 | a political party's building; eval only, not shown |
| [4028453](https://www.pexels.com/video/time-lapse-of-black-smoke-above-leafless-trees-4028453/) | smoke | plume | Time Lapse of Black Smoke above Leafless Trees | Matthias Groeneveld | 0-30 |  |
| [15184525](https://www.pexels.com/video/wildfire-near-the-houses-15184525/) | smoke | wildfire | Wildfire Near the Houses | K (@kelly) | 0-15 | listed as wildfire; mostly smoke over a town, so scored as smoke |
| [15184523](https://www.pexels.com/video/footage-of-grass-burning-15184523/) | fire | small | Footage of Grass Burning | K (@kelly) | 0-17 |  |
| [29702250](https://www.pexels.com/video/forest-fire-smoke-rising-over-tree-canopy-29702250/) | smoke | wildfire | Forest Fire Smoke Rising Over Tree Canopy | Salim Da | 0-11 |  |
| [7533265](https://www.pexels.com/video/wildfire-in-a-forest-7533265/) | fire | wildfire | Wildfire in a Forest | Arnav Kainthola | 0-15 |  |
| [5423095](https://www.pexels.com/video/burning-slash-piles-in-the-forest-5423095/) | fire | small | Burning Slash Piles in the Forest | Everett Bumstead | 30-70 |  |
| [34576404](https://www.pexels.com/video/outdoor-smoking-pile-in-green-field-34576404/) | smoke | small | Outdoor Smoking Pile in Green Field | Алмаз Зарипов | 0-6 |  |
| [10029955](https://www.pexels.com/video/aerial-view-on-burning-building-on-field-10029955/) | fire | building | Aerial View on Burning Building on Field | gusat silviu | 0-29 |  |
| [5835662](https://www.pexels.com/video/a-steaming-kettle-5835662/) | bait | steam | A Steaming Kettle | Taryn Elliott | 0-8 |  |
| [6269862](https://www.pexels.com/video/the-steam-escaping-from-a-pot-of-boiling-hot-water-6269862/) | bait | steam | The Steam Escaping From A Pot Of Boiling Hot Water | Neil Hedley | 0-40 |  |
| [6527496](https://www.pexels.com/video/steam-on-street-at-night-6527496/) | bait | steam | Steam on Street at Night | なかむーちょ Nakamuhcho | 0-19 | a car's badge and number plate; tumbling camera; the plate is blurred in the still, and the alert snapshots are not in the repo |
| [41024231](https://www.pexels.com/video/steam-rising-from-outdoor-stone-structure-41024231/) | bait | steam | Steam Rising from Outdoor Stone Structure | Merve BOZ | 0-15 |  |
| [7029584](https://www.pexels.com/video/a-foggy-road-7029584/) | bait | fog | A Foggy Road | Matthias Groeneveld | 0-23 |  |
| [34663220](https://www.pexels.com/video/foggy-countryside-with-farmhouse-34663220/) | bait | fog | Foggy Countryside with Farmhouse | HisArt Studios | 0-28 |  |
| [3592541](https://www.pexels.com/video/the-colors-of-sunset-in-the-horizon-3592541/) | bait | sunset | The Colors Of Sunset In The Horizon | Ilya Klimenko | 0-10 |  |
| [4543121](https://www.pexels.com/video/evening-sky-4543121/) | bait | sunset | Evening Sky | Ronald Hayward | 0-10 |  |
| [10256007](https://www.pexels.com/video/cars-passing-by-at-night-10256007/) | bait | lights | Cars Passing By at Night | Alex Mesel | 0-13 | very dark; car roofs and lamps |
| [4208220](https://www.pexels.com/video/flashing-orange-light-of-a-traffic-lights-4208220/) | bait | lights | Flashing Orange Light Of A Traffic Lights | Kelly | 0-21 |  |
| [14106695](https://www.pexels.com/video/man-wearing-a-red-jacket-14106695/) | bait | red-clothing | Man Wearing a Red Jacket | Imad Clicks | 0-20 | one person seen from behind at a distance |
| [2004881](https://www.pexels.com/video/lava-lamp-2004881/) | bait | orange | Lava Lamp | Anthony | 0-20 |  |
| [31794185](https://www.pexels.com/video/dust-rising-in-abandoned-warehouse-31794185/) | bait | dust | Dust Rising in Abandoned Warehouse | Kelly | 0-16 |  |
| [27896296](https://www.pexels.com/video/clouds-timelapse-27896296/) | bait | clouds | Clouds Timelapse | USHIN BUM | 0-27 |  |
| [5382693](https://www.pexels.com/video/the-colors-of-the-leaves-in-autumm-5382693/) | bait | orange | The Colors Of The Leaves In Autumm | Usman AbdulrasheedGambo | 0-31 |  |
| [32243438](https://www.pexels.com/video/industrial-welding-at-night-with-sparks-32243438/) | sparks | welding | Industrial Welding at Night with Sparks | not shown on the page | 0-7 | welder, face hidden by the mask; workers in the background |

Gaps: no clip shows a fire indoors, in a kitchen or in a factory, and none shows smoke
slowly filling a room. Most fire clips are outdoor, several from drones. The results say how
far that is from a factory ceiling camera.
