#!/bin/bash
# 2026-12-04 evening: resume after the 16:53 reboot (user: "finish the negatives collection").
# Same queries as run_negatives_fetch.sh, one type at a time (parallel hit the Openverse 429 limit); already-downloaded ids are skipped.
# Types with the fewest photos first. Collector neg_collect.py runs alongside (restartable via progress.tsv).
cd "/home/nikhil/VISION IQ/NH44_Traffic_Monitoring_and_Incident_Detection_Complete_Project_Flow"
R=NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_negatives; O=$R/download; L=$R/collection_logs
F="python3 -I -u scripts/collect/openverse_fetch.py"
echo "$(date) resume fetch start" >> $L/fetch.log
$F $O/not_road_debris "empty highway" "road markings" "tree shadows on road" "patched asphalt road" "speed bump" "litter sidewalk" "country road empty" "highway lanes" >> $L/resume_not_road_debris.log 2>&1
$F $O/not_road_construction "toll plaza" "bus stop street" "petrol station" "street vendors stalls" "orange building street" "painted kerb road" "parked truck roadside" "roadside shops india" >> $L/resume_not_road_construction.log 2>&1
$F $O/not_vehicle_fire "car tail lights night" "sunset highway" "orange street lights night road" "city traffic night lights" "red car street" "orange truck road" "diwali lights street" "neon signs street night" "sun glare road" "brake lights traffic jam night" >> $L/resume_not_vehicle_fire.log 2>&1
$F $O/not_flood "wet road after rain" "rainy street reflections" "car wash" "river beside highway" "lake road" "rain night street" "puddle reflection street" "wet asphalt" >> $L/resume_not_flood.log 2>&1
$F $O/not_truck_trolley "hand cart street" "pushcart vendor" "luggage trolley" "shopping cart parking lot" "wheelbarrow road" "handcart india" "vegetable cart street" "fruit cart street vendor" "airport baggage cart" >> $L/resume_not_truck_trolley.log 2>&1
$F $O/not_pothole "road shadow" "wet patch road" "tar patch road" "asphalt texture road" "oil stain road" "dark asphalt street" "road repair patch" >> $L/resume_not_pothole.log 2>&1
$F $O/not_animal "boulder roadside" "statue roadside" "garbage bags roadside" "tree stump road" "haystack road" "stone wall road" "sculpture street" "sack on road side" >> $L/resume_not_animal.log 2>&1
$F $O/not_clogged_drain "manhole cover street" "storm drain grate" "road crack asphalt" "puddle street" "drain cover road" "sewer grate" "gutter street clean" >> $L/resume_not_clogged_drain.log 2>&1
$F $O/not_accident "traffic jam" "parking lot cars" "car dealership" "busy intersection" "cars queue toll" "car park street" "rush hour traffic" "parallel parking street" >> $L/resume_not_accident.log 2>&1
echo "$(date) fetch done (resume)" >> $L/fetch.log; touch $O/FETCH_DONE
