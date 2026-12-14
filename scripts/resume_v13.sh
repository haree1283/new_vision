#!/bin/bash
# Resume the fixed v13 run (SGD lr0 0.0005) from weights/last.pt after a stop/reboot (user: "resume the training").
# 3 tries on crash; V13_TRAIN_DONE only when training really finished. Also restarts gate_monitor (skips checkpoints already scored).
cd "/home/nikhil/VISION IQ/NH44_Traffic_Monitoring_and_Incident_Detection_Complete_Project_Flow"
V=NH44_trainings/23_classes/v13_yolo11n; P=$V/checks_and_monitoring/v13_prep; RUN="$PWD/$V"; L=$P/train_v13.log
nohup python3 -u $V/scripts/gate_monitor.py "$RUN" >> $P/gate_monitor.log 2>&1 &
for try in 1 2 3; do
  echo "$(date) resume try $try from weights/last.pt" >> $L
  python3 - >> $L 2>&1 <<PY && { echo "\$(date) training finished OK" >> $L; touch $P/V13_TRAIN_DONE; exit 0; }
from ultralytics import YOLO
YOLO("$RUN/weights/last.pt").train(resume=True)
PY
  echo "$(date) training crashed (try $try), waiting 5 min" >> $L; sleep 300
done
echo "$(date) TRAINING STOPPED after 3 crashes - needs reboot / check" >> $L
