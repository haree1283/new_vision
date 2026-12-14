"""v13 negative (look-alike) photos, 2026-12-04 (user: "add the negative photos").
v12 e84 false alarms are almost all "on background" (confusion_weak.json): steam/fog read as smoke, lights/sunsets as fire,
handcarts as trucks, wet roads as flood, plain asphalt as debris/pothole, shops/toll plazas as road_construction, traffic jams
as accident. Each type below is a photo of such a look-alike, with NO hazard box; real road users keep their boxes.

Per photo (download/<type>/images from run_negatives_fetch.sh):
  1. duplicate out: dHash <= 4 to any v13 photo (all_dhash.npy) or a photo kept here
  2. v12 e84 at 960: hard = it fires on the type's fake class (conf >= 0.25). Easy photos (no false alarm) are capped at 40 % of the kept
  3. any e84 hazard box of ANOTHER hazard class with conf >= 0.40 -> photo dropped (it may really have that hazard)
  4. Qwen2.5-VL-7B: upright real road/street photo, not aerial p >= 0.6; the look-alike is visible (LOOK) p >= 0.5; the type's hazard question p <= 0.15 (really absent)
  5. labels = road users only: e84 classes 15-22 conf >= 0.45, plus YOLOv8x COCO person/bicycle/car/motorcycle/bus/truck conf >= 0.6
     that no e84 box covers (IoU < 0.5). not_truck_trolley: every truck box is checked by Qwen on the crop (truck p >= 0.6 kept,
     <= 0.3 removed as a fake, otherwise the photo is dropped); YOLOv8x trucks are not added there.
Output: data_collection/v13_negatives/final/<type>/images|labels (v13n_<type>_NNNNNN), progress.tsv (restartable),
        fakes.tsv (the false boxes removed, for the eye-check sheets), COLLECT_DONE.
Usage (from the NH44 folder): VLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct VLM_GPU_FRAC=0.72 python3 -u NH44_trainings/23_classes/v13_yolo11n/scripts/neg_collect.py"""
import csv, glob, os, sys, time, collections
import numpy as np
from PIL import Image
sys.path.insert(0, "NH44_trainings/23_classes/v12_yolo11n_e84_on_board/data_collection/_v12_bugs")
from bug_ground import VLM
from ultralytics import YOLO

R = "NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_negatives"; D = f"{R}/download"; F = f"{R}/final"
os.makedirs(F, exist_ok=True)
QUOTA = int(os.environ.get("QUOTA", "600")); EASY_SHARE = 0.4
HAZ = set(range(15)); RU = set(range(15, 23))
TYPES = {  # type: (fake classes, question that must be answered no)
    "not_smoke": ({13}, "Does this image show smoke from a fire (a burning vehicle, building, rubbish or vegetation)? Answer no for steam, fog, mist, dust, clouds or normal engine exhaust."),
    "not_vehicle_fire": ({12, 13}, "Is anything in this image actually on fire, with real flames or smoke from a fire?"),
    "not_truck_trolley": ({20}, "Does this image show a fire, a crash, a flood or anything blocking the road?"),
    "not_animal": ({0}, "Is there a real live animal (dog, cow, buffalo, goat, horse, donkey, pig, monkey, bird) anywhere in this image, or rocks or boulders lying on the road surface?"),
    "not_clogged_drain": ({3}, "Is there a drain, gutter or culvert blocked by garbage, mud or dirty standing water in this image?"),
    "not_flood": ({1, 4}, "Is the road or ground flooded, with standing water covering the road surface or reaching vehicle wheels?"),
    "not_road_debris": ({8}, "Does this image show debris, fallen cargo, tyre pieces, car parts, wood, boxes, rocks or other objects lying on the road surface where vehicles drive?"),
    "not_road_construction": ({14, 9}, "Is there road construction or road work (work zone, traffic cones, barricades, road workers, digging machines) or a road closed or blocked by barriers?"),
    "not_accident": ({10}, "Does this image show a traffic accident (a crashed, damaged or overturned vehicle)?"),
    "not_pothole": ({2}, "Is there a pothole, hole or broken area in the road surface?"),
}
QS = "Is this an upright real photograph taken at ground level of a road, street, roadside, parking area or other outdoor place where vehicles or people move (not indoors, not a close-up of food, a face, a sign or an object, not a drawing, screenshot, poster or aerial view)?"
LOOK = {  # the look-alike must really be in the photo (v1 kept food, portraits and buildings from loose Openverse matches)
    "not_smoke": "Is there steam, fog, mist, dust, haze, low cloud or vehicle exhaust visible?",
    "not_vehicle_fire": "Are there bright orange or red lights, a sunset or sun glare, vehicle tail lights, street lights, neon signs or bright red or orange objects visible?",
    "not_truck_trolley": "Is there a hand cart, pushcart, vendor cart, trolley, wheelbarrow, luggage cart or shopping cart in this image?",
    "not_animal": "Is there a statue, sculpture, boulder, large stone, tree stump, sack, bag or haystack in this image?",
    "not_clogged_drain": "Is there a manhole cover, drain grate, gutter, crack or puddle on the road or pavement?",
    "not_flood": "Is the road wet, with puddles or reflections, or is there water (river, lake, sea, car wash) next to the road?",
    "not_road_debris": "Is the road surface clearly visible, with lane markings, shadows, patches, leaves, litter on the side or a speed bump?",
    "not_road_construction": "Is this a street or roadside with shops, stalls, a toll plaza, bus stop, petrol station, parked trucks or orange or red painted things?",
    "not_accident": "Are there many vehicles close together, in a traffic jam, a queue, a parking lot or a busy road?",
    "not_pothole": "Is the road surface visible, with shadows, dark stains, wet patches, oil stains or repaired patches?"}
QT = "Is this a motor truck or lorry (not a hand cart, pushcart, trolley, wheelbarrow, shopping cart or toy)?"
COCO = {0: 15, 1: 16, 2: 17, 3: 18, 5: 19, 7: 20}

def dh(im):
    px = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
    return int(sum(1 << i for i, v in enumerate((px[:, :-1] > px[:, 1:]).flatten()) if v))
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
REF = np.load("NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/download_source_lists/all_dhash.npy").astype(np.uint64)
MINE = np.zeros(0, dtype=np.uint64)
def near(h):
    x = np.uint64(h)
    return any(len(a) and POP[(a ^ x).view(np.uint8)].reshape(-1, 8).sum(1).min() <= 4 for a in (REF, MINE))
def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)
def crop(im, b, pad=0.15):
    W, H = im.size; w, h = b[2]-b[0], b[3]-b[1]
    return im.crop((int(max(0, b[0]-pad*w)*W), int(max(0, b[1]-pad*h)*H), int(min(1, b[2]+pad*w)*W), int(min(1, b[3]+pad*h)*H)))

P = f"{F}/progress.tsv"; done = set(); kept = collections.Counter(); easy = collections.Counter(); seq = collections.Counter()
if os.path.exists(P):
    for r in csv.reader(open(P), delimiter="\t"):
        done.add(r[0])
        if r[2].startswith("kept"):
            kept[r[1]] += 1; seq[r[1]] += 1; easy[r[1]] += r[2] == "kept_easy"
        if len(r) > 4 and r[4]: MINE = np.append(MINE, np.uint64(int(r[4])))
log = open(P, "a"); W = csv.writer(log, delimiter="\t")
fk = open(f"{F}/fakes.tsv", "a"); FK = csv.writer(fk, delimiter="\t")
e84 = YOLO("NH44_trainings/23_classes/v12_yolo11n_e84_on_board/weights/v12_yolo11n_23cls_960.pt")
v8x = YOLO("NH44_trainings/pretrained_coco/yolov8x_coco_helper_for_label_checks.pt")
vlm = VLM()

def boxes(res):
    b = res.boxes
    return [(int(c), float(s), [float(v) for v in xy]) for c, s, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxyn.tolist())]

def one(t, path):
    def out(res, hc="", h=""): W.writerow([path, t, res, hc, h]); log.flush(); done.add(path)
    fake, q = TYPES[t]
    try: im = Image.open(path).convert("RGB")
    except Exception: return out("bad_image")
    h = dh(im)
    if near(h): return out("duplicate")
    B = boxes(e84.predict(im, imgsz=960, conf=0.25, verbose=False)[0])
    hard = max([s for c, s, _ in B if c in fake], default=0.0)
    if hard < 0.25 and easy[t] >= EASY_SHARE * QUOTA: return out("easy_full", f"{hard:.2f}")
    if any(c in HAZ and c not in fake and s >= 0.40 for c, s, _ in B): return out("other_hazard", f"{hard:.2f}")
    if vlm.ask([im], QS)[0] < 0.6: return out("not_real_photo", f"{hard:.2f}")
    if vlm.ask([im], LOOK[t])[0] < 0.5: return out("no_lookalike", f"{hard:.2f}")
    p = vlm.ask([im], q)[0]
    if p > 0.15: return out(f"hazard_maybe_present_{p:.2f}", f"{hard:.2f}")
    lab, fakes = [], [(c, s, b) for c, s, b in B if c in fake and c in HAZ]
    X = boxes(v8x.predict(im, imgsz=960, conf=0.4, verbose=False)[0])
    for c, s, b in B:
        if c not in RU or s < 0.45: continue
        if c == 15 and s < 0.7 and not any(xc == 0 and iou(b, xb) >= 0.5 for xc, _, xb in X): continue
        if t == "not_truck_trolley" and c == 20:
            pt = vlm.ask([crop(im, b)], QT)[0]
            if pt <= 0.3: fakes.append((c, s, b)); continue
            if pt < 0.6: return out(f"truck_unsure_{pt:.2f}", f"{hard:.2f}")
        lab.append((c, b))
    for c, s, b in X:
        if s >= 0.6 and c in COCO and not (c == 0 and s < 0.8) and not (t == "not_truck_trolley" and COCO[c] == 20) and all(iou(b, x) < 0.5 for _, x in lab):
            lab.append((COCO[c], b))
    lab = [(c, b) for c, b in lab if (b[2]-b[0])*(b[3]-b[1]) >= 0.0005]
    hc = max([s for c, s, _ in fakes], default=0.0)
    res = "kept_hard" if hc >= 0.25 else "kept_easy"
    seq[t] += 1; name = f"v13n_{t}_{seq[t]:06d}"
    os.makedirs(f"{F}/{t}/images", exist_ok=True); os.makedirs(f"{F}/{t}/labels", exist_ok=True)
    im.save(f"{F}/{t}/images/{name}.jpg", quality=92)
    with open(f"{F}/{t}/labels/{name}.txt", "w") as o:
        for c, b in lab: o.write(f"{c} {(b[0]+b[2])/2:.6f} {(b[1]+b[3])/2:.6f} {b[2]-b[0]:.6f} {b[3]-b[1]:.6f}\n")
    for c, s, b in fakes: FK.writerow([name, t, c, f"{s:.3f}"] + [f"{v:.4f}" for v in b])
    fk.flush()
    global MINE; MINE = np.append(MINE, np.uint64(h)); kept[t] += 1; easy[t] += res == "kept_easy"
    out(res, f"{hc:.2f}", str(h))

while True:
    fetch_done = os.path.exists(f"{D}/FETCH_DONE"); work = 0
    for t in TYPES:
        if kept[t] >= QUOTA: continue
        todo = sorted(p for p in glob.glob(f"{D}/{t}/images/*") if p not in done)
        for p in todo:
            if kept[t] >= QUOTA: break
            one(t, p); work += 1
    print(time.strftime("%H:%M"), dict(kept), "easy", dict(easy), flush=True)
    if fetch_done and work == 0: break
    if work == 0: time.sleep(120)
open(f"{F}/COLLECT_DONE", "w").write(time.strftime("%F %T") + "\n" + str(dict(kept)) + "\n")
