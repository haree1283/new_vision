#!/bin/bash
# 2026-12-04: same queries as run_negatives_fetch.sh, the 9 remaining types downloaded in parallel (one at a time was ~7 h).
# v13 negatives (2026-12-04, user: "add the negative photos"): Openverse photos of things v12 e84 mistakes for a hazard.
# One folder per look-alike type; neg_collect.py keeps only photos where the hazard is really absent (Qwen) and labels road users.
cd "/home/nikhil/VISION IQ/NH44_Traffic_Monitoring_and_Incident_Detection_Complete_Project_Flow"
F="python3 -I -u scripts/collect/openverse_fetch.py"; O=NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_negatives/download
L=NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_negatives/collection_logs/fetch.log; mkdir -p $O "$(dirname $L)"
$F $O/not_vehicle_fire "car tail lights night" "sunset highway" "orange street lights night road" "city traffic night lights" "red car street" "orange truck road" "diwali lights street" "neon signs street night" "sun glare road" "brake lights traffic jam night" >> "${L%.log}_not_vehicle_fire.log" 2>&1 &
$F $O/not_truck_trolley "hand cart street" "pushcart vendor" "luggage trolley" "shopping cart parking lot" "wheelbarrow road" "handcart india" "vegetable cart street" "fruit cart street vendor" "airport baggage cart" >> "${L%.log}_not_truck_trolley.log" 2>&1 &
$F $O/not_animal "boulder roadside" "statue roadside" "garbage bags roadside" "tree stump road" "haystack road" "stone wall road" "sculpture street" "sack on road side" >> "${L%.log}_not_animal.log" 2>&1 &
$F $O/not_clogged_drain "manhole cover street" "storm drain grate" "road crack asphalt" "puddle street" "drain cover road" "sewer grate" "gutter street clean" >> "${L%.log}_not_clogged_drain.log" 2>&1 &
$F $O/not_flood "wet road after rain" "rainy street reflections" "car wash" "river beside highway" "lake road" "rain night street" "puddle reflection street" "wet asphalt" >> "${L%.log}_not_flood.log" 2>&1 &
$F $O/not_road_debris "empty highway" "road markings" "tree shadows on road" "patched asphalt road" "speed bump" "litter sidewalk" "country road empty" "highway lanes" >> "${L%.log}_not_road_debris.log" 2>&1 &
$F $O/not_road_construction "toll plaza" "bus stop street" "petrol station" "street vendors stalls" "orange building street" "painted kerb road" "parked truck roadside" "roadside shops india" >> "${L%.log}_not_road_construction.log" 2>&1 &
$F $O/not_accident "traffic jam" "parking lot cars" "car dealership" "busy intersection" "cars queue toll" "car park street" "rush hour traffic" "parallel parking street" >> "${L%.log}_not_accident.log" 2>&1 &
$F $O/not_pothole "road shadow" "wet patch road" "tar patch road" "asphalt texture road" "oil stain road" "dark asphalt street" "road repair patch" >> "${L%.log}_not_pothole.log" 2>&1 &
wait
until ! pgrep -f "openverse_fetch.py .*download/not_smoke" > /dev/null; do sleep 30; done
echo "$(date) fetch done" >> $L; touch $O/FETCH_DONE
