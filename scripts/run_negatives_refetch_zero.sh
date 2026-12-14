#!/bin/bash
# 2026-12-04: queries that got 0 because of the rate limit, again one at a time (fetcher now waits on 429)
cd "/home/nikhil/VISION IQ/NH44_Traffic_Monitoring_and_Incident_Detection_Complete_Project_Flow"
O=NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_negatives/download; L=NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_negatives/collection_logs
python3 -I -u scripts/collect/openverse_fetch.py $O/not_flood "rainy street reflections" "car wash" "river beside highway" "lake road" "rain night street" "puddle reflection street" "wet asphalt"  >> $L/refetch_not_flood.log 2>&1
python3 -I -u scripts/collect/openverse_fetch.py $O/not_pothole "tar patch road" "asphalt texture road" "oil stain road" "dark asphalt street" "road repair patch"  >> $L/refetch_not_pothole.log 2>&1
python3 -I -u scripts/collect/openverse_fetch.py $O/not_road_construction "bus stop street" "petrol station" "street vendors stalls" "orange building street" "painted kerb road" "parked truck roadside" "roadside shops india"  >> $L/refetch_not_road_construction.log 2>&1
python3 -I -u scripts/collect/openverse_fetch.py $O/not_road_debris "road markings" "tree shadows on road" "patched asphalt road" "speed bump" "litter sidewalk" "country road empty" "highway lanes"  >> $L/refetch_not_road_debris.log 2>&1
python3 -I -u scripts/collect/openverse_fetch.py $O/not_truck_trolley "pushcart vendor" "luggage trolley" "shopping cart parking lot" "wheelbarrow road" "handcart india" "vegetable cart street" "fruit cart street vendor" "airport baggage cart"  >> $L/refetch_not_truck_trolley.log 2>&1
python3 -I -u scripts/collect/openverse_fetch.py $O/not_vehicle_fire "sunset highway" "orange street lights night road" "city traffic night lights" "red car street" "orange truck road" "diwali lights street" "neon signs street night" "sun glare road" "brake lights traffic jam night"  >> $L/refetch_not_vehicle_fire.log 2>&1
until ! pgrep -f "openverse_fetch.py .*download/not_(smoke|accident|animal|clogged)" > /dev/null; do sleep 30; done
echo "$(date) fetch done" >> $L/fetch.log; touch $O/FETCH_DONE
