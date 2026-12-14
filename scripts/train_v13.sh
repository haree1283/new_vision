#!/bin/bash
# v13 training, restarted 2026-12-07 with the FIX (user: "stop it and start training with the fix").
# First run (2026-12-04) left optimizer=auto -> Ultralytics ignored lr0=0.0005 and used MuSGD lr=0.01 (20x), wiping v12 e84's knowledge
# (archived in checks_and_monitoring/broken_run_MuSGD_lr0.01_2026-12-04). Now optimizer="SGD" explicitly, same as v12.
# YOLO11n from v12 e84, 100 epochs, imgsz 960. gate_monitor.py scores every 5-epoch checkpoint vs v12 e84.
# After a crash (e.g. GPU fault 2026-12-05) it resumes from weights/last.pt (3 tries). V13_TRAIN_DONE only when training really finished.
cd "/home/nikhil/VISION IQ/NH44_Traffic_Monitoring_and_Incident_Detection_Complete_Project_Flow"
V=NH44_trainings/23_classes/v13_yolo11n; P=$V/checks_and_monitoring/v13_prep; RUN="$PWD/$V"; L=$P/train_v13.log
[ -f $P/V13_DATASET_READY ] || { echo "dataset not ready"; exit 1; }
[ -f $P/V13_APPROVED ] || { echo "no user approval ($P/V13_APPROVED missing)"; exit 1; }
nohup python3 -u $V/scripts/gate_monitor.py "$RUN" >> $P/gate_monitor.log 2>&1 &
echo "$(date) start: fine-tune from v12 e84, optimizer SGD lr0 0.0005" >> $L
python3 - >> $L 2>&1 <<'PY' && ok=1
from ultralytics import YOLO
m = YOLO("NH44_trainings/23_classes/v12_yolo11n_e84_on_board/weights/v12_yolo11n_23cls_960.pt")
m.train(data="datasets/23_classes_v13/data.yaml", epochs=100, imgsz=960, batch=16, device=0, workers=8,
        optimizer="SGD", lr0=0.0005, lrf=0.1, momentum=0.937, weight_decay=0.0005,
        warmup_epochs=1, close_mosaic=20, patience=101, seed=0, deterministic=True, project="/home/nikhil/VISION IQ/NH44_Traffic_Monitoring_and_Incident_Detection_Complete_Project_Flow/NH44_trainings/23_classes", name="v13_yolo11n",
        exist_ok=True, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1, scale=0.5, fliplr=0.5, mosaic=1.0, amp=True, save_period=5)
PY
for try in 1 2 3; do
  [ -n "$ok" ] && break
  echo "$(date) training crashed, resume try $try in 5 min from weights/last.pt" >> $L; sleep 300
  python3 - >> $L 2>&1 <<PY && ok=1
from ultralytics import YOLO
YOLO("$RUN/weights/last.pt").train(resume=True)
PY
done
if [ -n "$ok" ]; then echo "$(date) training finished OK" >> $L; touch $P/V13_TRAIN_DONE
else echo "$(date) TRAINING STOPPED after 3 crashes - needs reboot / check" >> $L; fi
