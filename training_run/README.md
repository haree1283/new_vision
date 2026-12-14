# v13: YOLO11n, 23 classes (trained to epoch 96 of 100; stopped by a GPU crash on 12 Dec 2026)

Fine-tune of v12 epoch 84, 100 epochs, 960 px, same settings as v12. All changes are in the data
(`presentation/v13_vs_v12_what_changes.png`). Dataset: `datasets/23_classes_v13` (train 323,185 images,
307,067 in `train.txt`, 615,485 lines with balance repeats; val 27,514; test 13,441 = v12 test).

Goal: never worse than v12 e84 on any gate (fixed test, corrected test, testing-team proof set, the 125 report screenshots, per-class alerts).

Start (from the NH44 folder, only after approval):
```
touch NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/V13_APPROVED
nohup NH44_trainings/23_classes/v13_yolo11n/scripts/train_v13.sh &
```
The run files go straight into this folder (`weights/`, `results.csv`, ...). `gate_monitor.py` starts with it and writes
`checks_and_monitoring/v13_prep/v13_gates.txt` every 5 epochs.

| Folder | What it is |
|---|---|
| `scripts/` | train, resume and gate scripts (the one-time build and label-fix scripts are in git history, commit 5a4cfe5) |
| `checks_and_monitoring/v13_prep/` | build and label-check logs, smoke fix, gate references |
| `checks_and_monitoring/label_completion_e84_teacher/` | missing-label completion with e84 + COCO teacher |
| `data_collection/` | weak-class rounds 1–3 (`v13_weak`, logs and eye-check lists) and the phone-photo-of-screen copies |
| `presentation/` | fixes and training plan (8 slides), v13 vs v12 (1 slide + snapshot) |
