# NH44 Traffic Monitoring – YOLO11n, 23 classes (training v13)

Latest detection model for NH44 traffic and incident monitoring.
Fine-tuned from YOLO11n (training v12, epoch 84) at 960 px. Deployment target: Rubik Pi (QCS6490).

## Classes (23)
animal, flood, pothole, clogged_drain, vehicle_in_flood, fallen_tree, fallen_pole, rock,
road_debris, road_blocked, accident, hood_open, vehicle_fire, smoke, road_construction,
person, bicycle, car, motorcycle, bus, truck, auto, license_plate

## Status
- Planned 100 epochs. Training stopped at **epoch 96** (GPU crash on 2026-12-12); not finished yet.
- `weights/last.pt` = end of epoch 96, `weights/best.pt` = best val mAP so far.
- Epoch 95 checks: test mAP50 0.725 (corrected test 0.756), vs YOLO11n (training v12 e84) 0.739 corrected.
  Smoke is still below v12 (0.330 vs 0.363 on corrected test). Full log: `results_and_checks/checks_and_monitoring/v13_prep/v13_gates.txt`.

## Folders
| Folder | What it is |
|---|---|
| `weights/` | `best.pt`, `last.pt` (YOLO11n, 23 classes) |
| `training_run/` | args.yaml, results.csv (per-epoch metrics), label and batch plots |
| `dataset_config/` | data.yaml (class list; dataset itself is not in git, ~300k images) |
| `scripts/` | train, resume, gate checks, analysis and deck scripts (the one-time data-build scripts are in git history, commit 5a4cfe5) |
| `results_and_checks/` | gate results per 5 epochs, per-class checks, data-collection lists |
| `presentation/` | v13 fixes + training plan slides |

## Use
```python
from ultralytics import YOLO
model = YOLO("weights/best.pt")
model.predict("image.jpg", imgsz=960)
```
To train on another machine (clone, add the dataset, train), follow [TRAINING.md](TRAINING.md):
`scripts/setup_dataset.sh` fixes the dataset paths, `scripts/train.py` trains with the v13 settings,
`scripts/check_gates.py` compares the result with v12. The older scripts use absolute paths from the training PC.
# new_vision
