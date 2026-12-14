#!/bin/bash
# v13 third fetch, vehicle_fire + smoke only (user 2026-12-03: "collect more vehicle fire and smoke images also"). Runs after fetch2.
cd "/home/nikhil/VISION IQ/NH44_Traffic_Monitoring_and_Incident_Detection_Complete_Project_Flow"
F="python3 -I -u scripts/collect/openverse_fetch.py"; O=NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/fetch; L=NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/fetch3.log
while [ ! -f $O/FETCH2_DONE ]; do sleep 60; done
$F $O/vehicle_fire__b3 "car fire india" "bus fire india" "burning bus" "burning car highway" "car fire accident" "car fire road" "vehicle on fire street" "suv on fire" "van on fire" "lorry fire" "tanker fire highway" "truck on fire" "car blaze" "car engulfed in flames" "car burning roadside" "scooter fire" "bike on fire road" "auto rickshaw fire" "electric car fire" "car set on fire" "torched car" "riot burning car" "car fire parking" "firefighters car fire" "burning vehicle" >> $L 2>&1
$F $O/smoke__b3 "smoke from burning car" "smoke over highway" "thick smoke road" "black smoke rising" "smoke column city" "smoke from fire street" "roadside fire smoke" "garbage burning smoke road" "tyre fire smoke" "factory fire smoke" "building fire smoke street" "smoke plume traffic" "smoke accident highway" "brush fire smoke road" "smoke from truck fire" "car smoke engine fire" >> $L 2>&1
echo "$(date) fetch3 done" >> $L; touch $O/FETCH3_DONE
