#!/bin/bash
# 2026-12-04 (user: "start training automatically"): negatives -> v13 -> training, no user step needed.
# 1. wait for neg_collect.py (final/COLLECT_DONE)
# 2. wait for my eye check (final/EYE_DONE), no time limit; groups without final/<type>/EYE_OK are NOT added (never unchecked photos)
# 3. neg_add.py --do, label format check, V13_DATASET_READY + V13_APPROVED, train_v13.sh (100 epochs from v12 e84)
cd "/home/nikhil/VISION IQ/NH44_Traffic_Monitoring_and_Incident_Detection_Complete_Project_Flow"
V=NH44_trainings/23_classes/v13_yolo11n; F=$V/data_collection/v13_negatives/final; P=$V/checks_and_monitoring/v13_prep; L=$P/build_check_v13.log
until [ -f $F/COLLECT_DONE ]; do sleep 60; done
# user 2026-12-04 18:55: no deadline - training starts only after Claude's full eye check (final/EYE_DONE)
echo "$(date) negatives collected, waiting for the full eye check (EYE_DONE, no time limit)" >> $L
until [ -f $F/EYE_DONE ]; do sleep 60; done
echo "$(date) eye-checked groups: $(ls -d $F/*/EYE_OK 2>/dev/null | xargs -n1 dirname | xargs -n1 basename | tr '\n' ' ')" >> $L
python3 $V/scripts/neg_add.py --do >> $L 2>&1 || { echo "NEG ADD FAILED" >> $L; exit 1; }
grep -q "missing image/label 0" <(tail -n 3 $L) || { echo "CHECK FAILED: missing image/label after negatives" >> $L; exit 1; }
python3 - >> $L 2>&1 <<'PY' || { echo "LABEL CHECK FAILED" >> $L; exit 1; }
import glob, sys
bad = 0
for f in glob.glob("datasets/23_classes_v13/labels/train/v13n_*.txt"):
    for l in open(f):
        p = l.split()
        if len(p) != 5 or not (0 <= int(p[0]) < 23) or any(not (-0.01 <= float(v) <= 1.01) for v in p[1:]): bad += 1; print("bad", f, l.strip()); break
print("negatives label check:", "OK" if not bad else f"{bad} problems"); sys.exit(1 if bad else 0)
PY
echo "$(date) DATASET READY (with negatives); training starts automatically (user 2026-12-04: 'start training automatically')" >> $L
touch $P/V13_DATASET_READY $P/V13_APPROVED
nohup bash $V/scripts/train_v13.sh > /dev/null 2>&1 &
echo "$(date) train_v13.sh started, pid $!" >> $L
