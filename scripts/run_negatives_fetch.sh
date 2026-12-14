#!/bin/bash
# v13 negatives (2026-12-04, user: "add the negative photos"): Openverse photos of things v12 e84 mistakes for a hazard.
# One folder per look-alike type; neg_collect.py keeps only photos where the hazard is really absent (Qwen) and labels road users.
cd "/home/nikhil/VISION IQ/NH44_Traffic_Monitoring_and_Incident_Detection_Complete_Project_Flow"
F="python3 -I -u scripts/collect/openverse_fetch.py"; O=NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_negatives/download
L=NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_negatives/collection_logs/fetch.log; mkdir -p $O "$(dirname $L)"
$F $O/not_smoke "steam street" "fog road" "misty highway" "dust road truck" "dusty road india" "car exhaust cold morning" "water spray highway rain" "steam manhole street" "jet car exhaust" "hazy city road" "clouds over highway" "road in fog morning" >> $L 2>&1
$F $O/not_vehicle_fire "car tail lights night" "sunset highway" "orange street lights night road" "city traffic night lights" "red car street" "orange truck road" "diwali lights street" "neon signs street night" "sun glare road" "brake lights traffic jam night" >> $L 2>&1
$F $O/not_truck_trolley "hand cart street" "pushcart vendor" "luggage trolley" "shopping cart parking lot" "wheelbarrow road" "handcart india" "vegetable cart street" "fruit cart street vendor" "airport baggage cart" >> $L 2>&1
$F $O/not_animal "boulder roadside" "statue roadside" "garbage bags roadside" "tree stump road" "haystack road" "stone wall road" "sculpture street" "sack on road side" >> $L 2>&1
$F $O/not_clogged_drain "manhole cover street" "storm drain grate" "road crack asphalt" "puddle street" "drain cover road" "sewer grate" "gutter street clean" >> $L 2>&1
$F $O/not_flood "wet road after rain" "rainy street reflections" "car wash" "river beside highway" "lake road" "rain night street" "puddle reflection street" "wet asphalt" >> $L 2>&1
$F $O/not_road_debris "empty highway" "road markings" "tree shadows on road" "patched asphalt road" "speed bump" "litter sidewalk" "country road empty" "highway lanes" >> $L 2>&1
$F $O/not_road_construction "toll plaza" "bus stop street" "petrol station" "street vendors stalls" "orange building street" "painted kerb road" "parked truck roadside" "roadside shops india" >> $L 2>&1
$F $O/not_accident "traffic jam" "parking lot cars" "car dealership" "busy intersection" "cars queue toll" "car park street" "rush hour traffic" "parallel parking street" >> $L 2>&1
$F $O/not_pothole "road shadow" "wet patch road" "tar patch road" "asphalt texture road" "oil stain road" "dark asphalt street" "road repair patch" >> $L 2>&1
echo "$(date) fetch done" >> $L; touch $O/FETCH_DONE
