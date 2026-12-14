# YOLO11n training v13: everything v12 (e84) misses, and the fix for each

Written 2026-12-03. Rule: v13 must not be worse than v12 e84 on any gate. No photos are dropped; labels are fixed instead. Training starts only after you approve.

## A. Wrong labels on the testing-team screenshots (fixed)
Script: scripts/v13/fix_team_screenshots.py. Backups are in runs/v13_prep/labelfix/backup/ and the change log is team_screenshot_fixes.csv.

| PDF # | What was wrong | Fix |
|---|---|---|
| 35 | Burning car labelled vehicle_in_flood | Changed to vehicle_fire |
| 90 | Jet-car exhaust labelled smoke | Smoke box removed |
| 107 | Smoke not labelled | Smoke box added |
| 109 | Smoke not labelled | Smoke box added, plus a car box on the drag car |
| 104 | Barrier scene: parked car labelled truck, no road_blocked box | truck → car, road_blocked added |
| 118 | vehicle_in_flood on a vehicle that is not in the water | Box removed |

## B. Classes v12 lost because the v12 balance step showed them less (cause found)
Exposure is images per epoch (runs/v13_prep/exposure_v11_v12.txt).

| Class | v11 → v12 exposure | Test AP: v8 / v11 / v12 |
|---|---|---|
| road_blocked | 26.7k → 15.1k (−44%) | 0.42 / 0.39 / 0.42 |
| road_construction | 32.1k → 20.4k (−37%) | 0.71 / 0.73 / 0.64 |
| pothole | 42.6k → 28.4k (−33%) | 0.72 / 0.73 / 0.70 |
| bicycle | 22.3k → 16.9k (−24%) | 0.63 / 0.63 / 0.61 |
| smoke | 44.6k → 38.5k (−14%) | 0.55 / 0.43 / 0.44 |

**Fix (v13 balance):**
- No class gets less exposure than its maximum of v11 and v12.
- Weak classes (road_blocked, road_debris, smoke, road_construction, vehicle_fire, pothole) get extra exposure.
- Testing-team images stay at 4× or more.

## C. road_debris: wrong kind of data added in v12 (cause found)
- v12 added about 1,200 garbage images as road_debris: wk_illegal-dumping, wk_illegal-dumping-detection and wk_garbage-*. They are fisheye footpath and garbage-dump shots of plastic bags and litter on grass.
- The test, and the road use case, mean objects lying on the road: tyre pieces, car parts, boxes, mufflers.
- The test AP fell from 0.53 (v8) to 0.37 (v12).
- **Fix (needs your OK):** keep the photos, but remove the road_debris boxes on litter that is off the road. Boxes on objects in the driving lane stay.

## D. Smoke (in progress)
- Test: 45 missing smoke boxes added (the set had 68).
- Val: 114 added.
- Train: 3,777 proposals; the Qwen check is running, then sample sheets for you.
- On the corrected test, v12's real smoke AP is 0.36 and recall 41%, not 0.44 and 58%.

## E. Missing labels for people and vehicles (proposals ready, waiting for your review)
- Label completion found 31,888 missing boxes in 23,504 train images:

  | Class | Missing boxes |
  |---|---|
  | person | 14,151 |
  | car | 10,739 |
  | truck | 2,979 |
  | motorcycle | 1,668 |
  | others | 2,351 |

- Sheets: runs/label_completion/{test,val,train}/sheets
- On the completed test labels, v12 scores 0.742 instead of 0.716 (people and vehicles go up a lot).

## F. Team screenshots v12 still misses although the labels are right
These are single photos among 287k, and they are photos of a monitor screen (moiré, glare).

| Report | PDF # |
|---|---|
| accident | 3, 120, 124 |
| clogged_drain | 51, 54 |
| fallen_pole | 31 |
| road_construction | 69 |
| vehicle_fire | 91 |
| road_blocked at night | 101 |
| smoke | 106, 108 |
| motorcycle | 44, 45 |
| toy truck | 112 |

**Fix:**
- Repeat the team screenshots more often (8× instead of 4×).
- Add screen-photo-style augmented copies of training images for these classes.
- The 22 held-out screenshots stay out of training so the gate stays fair.

## G. False alarms the team complained about (need no-box negative photos)
| What was flagged | Should be |
|---|---|
| Trolley | not truck (#89) |
| Jet exhaust | not smoke or person (#90) |
| Rock | not animal (#99) |
| Snake | not clogged_drain (#100) |
| Aerial flood | vehicle_in_flood boxes only on vehicles in the water (#118) |
| Pothole scene | no clogged_drain box (#48) |

**Fix:** collect 200–500 no-box photos per case from the existing image pools and check them with Qwen.

## H. Test-set size warning
- road_debris has only 21 test images, clogged_drain 55, and smoke had 63 images (68 boxes) before the fix.
- AP for these classes moves a lot by chance, so they are also judged on the team screenshots and the proof set.

## Gates for v13 (all must pass, compared with v12 e84)
- Fixed test: old labels 0.716, completed labels 0.739, completed + smoke 0.739.
- Proof set: 0.602.
- Team screenshots: 99/125 correct, held-out 17/22, wrong boxes no more than 10.
- No class AP lower than v12's by more than the noise margin.
