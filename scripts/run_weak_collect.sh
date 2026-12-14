#!/bin/bash
# v13: fetch new Openverse photos for road_blocked / road_construction / fallen_tree, then label + Qwen-check (weak_collect.py)
cd "/home/nikhil/VISION IQ/NH44_Traffic_Monitoring_and_Incident_Detection_Complete_Project_Flow"
F="python3 -I -u scripts/collect/openverse_fetch.py"; O=NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/fetch; L=NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/run.log
$F $O/road_blocked "road closed barricade" "road closed sign street" "police barricade road" "street barricade" "jersey barrier road" "concrete barrier road closed" "road block police" "street closed barrier" "road closure" "detour road closed" "water filled barrier road" "metal barricade street" "barricade highway" "lane closed barrier" "flooded road closed sign" >> $L 2>&1
$F $O/road_construction "road works" "roadworks traffic cones" "road construction site" "asphalt paving crew" "road repair workers" "excavator street works" "street construction" "highway construction" "road roller asphalt" "work zone highway" "lane closure cones" "utility work street" "trench road works" "road resurfacing" >> $L 2>&1
$F $O/fallen_tree "fallen tree road" "tree fell on road" "storm fallen tree street" "uprooted tree road" "tree blocking road" "fallen tree on car" "tree across road" "fallen tree highway" "storm damage trees street" >> $L 2>&1
echo "$(date) fetch done" >> $L
export VLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct VLM_GPU_FRAC=0.72 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 -u NH44_trainings/23_classes/v13_yolo11n/scripts/weak_collect.py >> $L 2>&1
echo "$(date) collect finished" >> $L
