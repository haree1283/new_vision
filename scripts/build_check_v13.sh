#!/bin/bash
echo "2026-12-04: v13 is final and self-contained; its build sources were deleted. Do not rebuild."; exit 1
# v13 dataset build + check ONLY (user 2026-12-03: "don't start automatically; after my approval of the count you can start").
# Waits for: screen copies, weak-class collect (COLLECT_DONE) and my eye check (WEAK_REVIEWED). Then build, check every label,
# rebuild the one-slide summary, touch NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/V13_DATASET_READY. NO training here -> NH44_trainings/23_classes/v13_yolo11n/scripts/train_v13.sh after approval.
cd "/home/nikhil/VISION IQ/NH44_Traffic_Monitoring_and_Incident_Detection_Complete_Project_Flow"
L=NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/build_check_v13.log
until grep -q "^done" NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/screen_aug.log && [ -f NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final/COLLECT_DONE ] && [ -f NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final/WEAK_REVIEWED ]; do sleep 60; done
echo "$(date) inputs ready, building" >> $L
python3 NH44_trainings/23_classes/v13_yolo11n/scripts/build_v13.py >> $L 2>&1 || { echo "BUILD FAILED" >> $L; exit 1; }
python3 NH44_trainings/23_classes/v13_yolo11n/scripts/v13_make_selfcontained.py >> $L 2>&1 || { echo "COPY FAILED" >> $L; exit 1; }  # user 2026-12-04: v13 = one self-contained folder of real copies (no hard links)
python3 - >> $L 2>&1 <<'PY' || { echo "CHECK FAILED" >> $L; exit 1; }
import glob, os, sys
X = "datasets/23_classes_v13"; bad = 0
for s in ("train", "val", "test"):
    ims = glob.glob(f"{X}/images/{s}/*"); labs = glob.glob(f"{X}/labels/{s}/*.txt")
    miss = [i for i in ims if not os.path.exists(i)]; print(s, len(ims), "images", len(labs), "labels", len(miss), "broken links"); bad += len(miss)
for f in glob.glob(f"{X}/labels/train/*.txt") + glob.glob(f"{X}/labels/val/*.txt"):
    for l in open(f):
        p = l.split()
        if len(p) != 5 or not (0 <= int(p[0]) < 23) or any(not (-0.01 <= float(v) <= 1.01) for v in p[1:]): bad += 1; print("bad", f, l.strip()); break
print("label check:", "OK" if not bad else f"{bad} problems"); sys.exit(1 if bad else 0)
PY
(cd NH44_trainings/23_classes/v13_yolo11n/scripts && python3 v13_vs_v12_slide.py) >> $L 2>&1
echo "$(date) DATASET READY - waiting for the user's approval of the counts; training NOT started" >> $L
touch NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/V13_DATASET_READY
