# Weak-class check, v13 epoch 40 vs v12 e84 (2026-12-09)

| Class | mAP50 old test (v12 → v13) | mAP50 corrected test (v12 → v13) | Verdict |
|---|---|---|---|
| smoke | 0.436 → 0.312 | 0.363 → 0.364 (recall 0.41 → 0.48) | NOT worse: old test misses smoke boxes, v13's correct smoke boxes count as false alarms there |
| vehicle_fire | 0.676 → 0.653 | same | 24 test images lost (23 nh5_): ~10 are not vehicle fires (buildings, house, tree, sunset), ~6 big smoke plumes where v13 says smoke, ~5-6 real vehicle-fire misses (close-up car/SUV/motorcycle) |
| hood_open | 0.912 → 0.847 | same | only 35 test images; difference = 3 images |
| fallen_tree | 0.711 → 0.694 | same | 22 lost / 8 gained; v13 sees the same trees at conf 0.10-0.24 (v12 0.25-0.38): borderline, many rotated test photos |
| fallen_pole | 0.799 → 0.779 | same | 10 lost / 1 gained |

Ruled out: label completion (0 of 31,888 added vehicle boxes on a hazard box); proof gate leak (0 identical files, 2-6 of 443 near-twin video frames, same as v12).
Sheets: green = test label, red = v13 e40, blue = v12 e84.
