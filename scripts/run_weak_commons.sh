#!/bin/bash
# v13 round 3 Wikimedia Commons (2026-12-04): vehicle_fire / fallen_pole / road_debris categories (+ direct subcategories).
cd "/home/nikhil/VISION IQ/NH44_Traffic_Monitoring_and_Incident_Detection_Complete_Project_Flow"
F="python3 -I -u scripts/collect/commons_fetch.py"; O=NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/commons; L=NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/commons.log; mkdir -p $O
$F $O/vehicle_fire 2500 "Vehicle fires" "Automobile fires" "Burning automobiles" "Car fires" "Bus fires" "Burning buses" "Truck fires" "Burning trucks" "Motorcycle fires" "Burned automobiles" >> $L 2>&1
$F $O/fallen_pole 2500 "Fallen utility poles" "Damaged utility poles" "Downed power lines" "Utility pole accidents" "Broken utility poles" "Storm damage to utility poles" "Leaning utility poles" "Fallen power line towers" >> $L 2>&1
$F $O/road_debris 2000 "Road debris" "Debris on roads" "Tire debris" "Lost loads" "Spilled cargo" "Objects on roads" >> $L 2>&1
echo "$(date) commons done" >> $L; touch $O/COMMONS_DONE
