"""Eye-check decisions on the v13 weak-class photos (2026-12-04 ~04:45, one random 24-photo sheet per source, 43 sources).
Dropped photos are MOVED to NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final_dropped/<reason>/ (not deleted). Report: final/clean_report.txt.
1. sources dropped (bad on the sheet):
   road_construction rf_road-hazard-detection-6  single traffic cones (the cone-only mistake)
   road_construction rf_road-hazard-detection    Korean dashcam mosaics, tiny excavator boxes, other work zones unlabelled
   smoke rf_smokeandfire                         annotation boxes / text burned into the pictures
   smoke rf_fire-gypje                           rotated 90 deg, many smoke boxes on wildfire flames
   road_debris ov, rf_idd_dataset-jhm58          tiny boxes on nothing / roadside sand bags (v12 debris already has 80 false-alarm images)
   fallen_pole rf_debris-nqrwm, ov               standing poles (rotated by augmentation), stumps
   road_blocked rf_blind-object-extra-ap3g1      crowd fences in one parking garage
   road_blocked rf_road-obstacle-detection-      sidewalk bollards / railings
2. near-duplicate video frames capped: vehicle_fire rf_fire-sftma 40, smoke rf_fire-sftma 60
3. road_blocked / road_construction: photo dropped when its biggest target box is < 1 % of the image (single drum / sign / far crane)
4. same-class target boxes inside each other (intersection >= 0.7 of the smaller): smaller one removed (fire+car union vs e84 box)
5. v12 e84 boxes of OTHER weak hazards (fallen_tree, fallen_pole, road_debris, road_blocked, vehicle_fire, smoke, road_construction)
   re-checked by Qwen2.5-VL-7B on the crop; removed if p < 0.5 (e.g. vehicle_fire on burning houses / wildfire)
Usage: VLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct VLM_GPU_FRAC=0.72 python3 -u NH44_trainings/23_classes/v13_yolo11n/scripts/weak_clean.py   (from 1_ROAD_HAZARD_23cls/)"""
import collections, glob, os, random, re, shutil, sys
from PIL import Image
sys.path.insert(0, "NH44_trainings/23_classes/v12_yolo11n_e84_on_board/data_collection/_v12_bugs")
F = "NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final"; D = "NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final_dropped"
CID = {"road_blocked": 9, "road_construction": 14, "fallen_tree": 5, "smoke": 13, "vehicle_fire": 12, "road_debris": 8, "fallen_pole": 6}
DROP = {("road_construction", "rf_road-hazard-detection-6"), ("road_construction", "rf_road-hazard-detection"), ("smoke", "rf_smokeandfire"),
        ("smoke", "rf_fire-gypje"), ("road_debris", "ov"), ("road_debris", "rf_idd_dataset-jhm58"), ("fallen_pole", "rf_debris-nqrwm"),
        ("fallen_pole", "ov"), ("road_blocked", "rf_blind-object-extra-ap3g1"), ("road_blocked", "rf_road-obstacle-detection-")}
CAP = {("vehicle_fire", "rf_fire-sftma"): 40, ("smoke", "rf_fire-sftma"): 60}
Q = {9: "Does this image show barricades, barriers, a road-closed sign or a police closure blocking a road or a lane?",
     14: "Does this image show road construction work (road works, machinery, work zone with cones or barriers)?",
     5: "Does this image show a fallen tree, a fallen tree trunk or large broken branches lying on or across a road?",
     13: "Is most of this picture SMOKE: a grey, black or white smoke cloud or plume from something burning or from a vehicle? Answer no if it is mainly flames, sky clouds, fog, mist, steam or dust.",
     12: "Does this image show a vehicle (car, truck, bus, motorcycle) on fire with visible flames?",
     8: "Does this image show debris, fallen cargo, tyre pieces, car parts or objects lying ON the road surface where vehicles drive? Answer no for litter on a footpath, grass or a garbage bin.",
     6: "Does this image show a fallen, broken or strongly leaning electric or utility pole? Answer no for a normal standing pole."}
cnt = collections.Counter()
def move(p, why):
    os.makedirs(f"{D}/{why}/images", exist_ok=True); os.makedirs(f"{D}/{why}/labels", exist_ok=True)
    shutil.move(p, f"{D}/{why}/images/"); lp = p.replace("/images/", "/labels/")[:-4] + ".txt"
    if os.path.exists(lp): shutil.move(lp, f"{D}/{why}/labels/")
    cnt[f"photos dropped: {why}"] += 1
def box(l): c, x, y, w, h = l.split(); x, y, w, h = map(float, (x, y, w, h)); return int(c), [x-w/2, y-h/2, x+w/2, y+h/2]
groups = collections.defaultdict(list)
for p in sorted(glob.glob(f"{F}/*/images/*.jpg")):
    c = p.split("/")[-3]; s = re.match(rf"v13w_{c}_(.+)_\d{{6}}\.jpg", os.path.basename(p)).group(1); groups[(c, s)].append(p)
keep = []
for (c, s), ps in groups.items():
    if (c, s) in DROP:
        for p in ps: move(p, f"source_{c}__{s}")
        continue
    if (c, s) in CAP:
        random.Random(13).shuffle(ps)
        for p in ps[CAP[(c, s)]:]: move(p, f"cap_{c}__{s}")
        ps = ps[:CAP[(c, s)]]
    for p in ps:
        L = [l.strip() for l in open(p.replace("/images/", "/labels/")[:-4] + ".txt") if l.strip()]
        if c in ("road_blocked", "road_construction"):
            big = max(((b[2]-b[0])*(b[3]-b[1]) for k, b in map(box, L) if k == CID[c]), default=0)
            if big < 0.01: move(p, f"small_{c}"); continue
        keep.append((p, c, L))
v = None; nrm = 0
from bug_ground import VLM
v = VLM()
for p, c, L in keep:
    B = [box(l) for l in L]; drop = set()
    for i, (ki, bi) in enumerate(B):       # 4. nested same-class target boxes
        for j, (kj, bj) in enumerate(B):
            if i != j and ki == kj == CID[c] and j not in drop and i not in drop:
                inter = max(0, min(bi[2], bj[2]) - max(bi[0], bj[0])) * max(0, min(bi[3], bj[3]) - max(bi[1], bj[1]))
                ai, aj = (bi[2]-bi[0])*(bi[3]-bi[1]), (bj[2]-bj[0])*(bj[3]-bj[1])
                if inter >= 0.7 * min(ai, aj): drop.add(i if ai < aj else j)
    cnt["nested duplicate target boxes removed"] += len(drop)
    other = [i for i, (k, b) in enumerate(B) if k in Q and k != CID[c] and i not in drop]
    if other:                                # 5. other weak-hazard boxes from e84 re-checked
        im = Image.open(p).convert("RGB"); W, H = im.size
        crops = []
        for i in other:
            b = B[i][1]; w, h = (b[2]-b[0])*W, (b[3]-b[1])*H
            crops.append(im.crop((max(0, b[0]*W-0.2*w), max(0, b[1]*H-0.2*h), min(W, b[2]*W+0.2*w), min(H, b[3]*H+0.2*h))))
        for i, pr in zip(other, [v.ask([cr], Q[B[i][0]])[0] for cr in crops]):
            if pr < 0.5: drop.add(i); cnt[f"other-hazard e84 boxes removed by Qwen: {['','','','','','fallen_tree','fallen_pole','','road_debris','road_blocked','','','vehicle_fire','smoke','road_construction'][B[i][0]]}"] += 1
            else: cnt["other-hazard e84 boxes confirmed by Qwen"] += 1
    if drop:
        open(p.replace("/images/", "/labels/")[:-4] + ".txt", "w").write("\n".join(l for i, l in enumerate(L) if i not in drop) + "\n")
per = collections.Counter(p.split("/")[-3] for p in glob.glob(f"{F}/*/images/*.jpg"))
R = ["v13 weak photos after the eye check (2026-12-04)", f"kept {sum(per.values())} of {sum(len(v_) for v_ in groups.values())}", ""] + \
    [f"  {c:18s} {per[c]}" for c in CID] + [""] + [f"{k}: {n}" for k, n in sorted(cnt.items())]
open(f"{F}/clean_report.txt", "w").write("\n".join(R) + "\n"); print("\n".join(R))
