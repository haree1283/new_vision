"""v13 round 3 collection, 2026-12-04 (user: "vehicle_fire 806, road_debris 420, fallen_pole 0 -> collect more and check labels correctly").
Only vehicle_fire, road_debris, fallen_pole. Same steps as weak_collect2.py, stricter, and every kept photo is eye-checked afterwards.
Sources (all new, none used in round 2):
  Roboflow  NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/rf_raw3/<ws>__<proj>   (NH44_trainings/23_classes/v13_yolo11n/scripts/rf_weak3_v13.txt), class names mapped by map_cls + MAP3 below
  Openverse NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/fetch4/<class>/images  (NH44_trainings/23_classes/v13_yolo11n/scripts/run_weak_fetch4.sh, new queries)
  YouTube   NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/yt/<class>/images      (NH44_trainings/23_classes/v13_yolo11n/scripts/yt_frames.py, frames of news / dashcam videos)
  Commons   NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/commons/<class>/images (scripts/collect/commons_fetch.py)
Per photo:
  1. duplicate out: dHash <= 4 to any v12 train/val/test image, any round-2 candidate (progress.tsv) or a photo taken earlier here
  2. Qwen2.5-VL-7B real ground-level road / street photo p >= 0.6
  3. Qwen on the WHOLE photo: does it show the hazard? p >= 0.5   (new: drops house fires, wildfires, standing poles, clean roads)
  4. other classes from v12 e84 (road users conf >= 0.45, hazards >= 0.5)
  5. target boxes: source boxes + e84 boxes, each kept only if Qwen on the crop p >= 0.6 (round 2: 0.5);
     generic source "fire" box + touching e84 car/bus/truck/motorcycle/auto box -> union = burning-vehicle proposal;
     photos without source boxes (Openverse / YouTube / Commons): Qwen grounding, kept if crop p >= 0.75 (round 2: 0.7)
  6. target box < 0.05 % of the photo dropped; nested same-class boxes: smaller one dropped
road_debris = objects lying on the driving surface (cargo, tyres, car parts, wood, boxes ...). NOT garbage dumps / litter / rocks
(rock is its own class 7), so the grounding text is not the old "pile of garbage" one.
Output: NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final3/<class>/images|labels (v13x_<class>_<src>_NNNNNN), progress.tsv (restartable),
        summary.txt (sheets: weak_sheets3.py), COLLECT_DONE.
Usage: VLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct VLM_GPU_FRAC=0.72 python3 -u NH44_trainings/23_classes/v13_yolo11n/scripts/weak_collect3.py   (from 1_ROAD_HAZARD_23cls/)"""
import collections, csv, datetime, glob, os, random, re, sys, time
import numpy as np, yaml
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "NH44_trainings/23_classes/v12_yolo11n_e84_on_board/data_collection/_v12_bugs"); sys.path.insert(0, "NH44_trainings/23_classes/v13_yolo11n/scripts")
from bug_ground import VLM
from ultralytics import YOLO

R = "NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak"; F = f"{R}/final3"; os.makedirs(f"{F}/review", exist_ok=True)
DEADLINE = datetime.datetime.fromisoformat(os.environ.get("DEADLINE", "2026-12-05 09:00"))
CID = {"vehicle_fire": 12, "road_debris": 8, "fallen_pole": 6}
QUOTA = {"vehicle_fire": 3000, "road_debris": 4000, "fallen_pole": 3000}
VEH = {17, 18, 19, 20, 21}
Q = {12: "Does this image show a vehicle (car, truck, bus, motorcycle, scooter, auto rickshaw) that is on fire with visible flames? Answer no for a burning house, building, forest or a burnt-out wreck with no flames.",
     8: "Does this image show debris, fallen cargo, tyre pieces, car parts, wood, boxes or other objects lying ON the road surface where vehicles drive? Answer no for traffic cones (standing or knocked over), litter on a footpath, a garbage heap or dump, rocks or stones, or an empty road.",
     6: "Does this image show a fallen, broken or strongly leaning electric or utility pole? Answer no for a normal standing pole."}
DESC = {"vehicle_fire": "vehicle on fire with flames (the whole burning car, bus, truck or motorcycle)",
        "road_debris": "object or debris lying on the road surface, such as fallen cargo, a tyre, car parts, wood or boxes",
        "fallen_pole": "fallen, broken or strongly leaning electric or utility pole"}
NOTDEB = "Is the main thing in this picture a traffic cone, a pothole or hole in the road, a rock or stone, a speed bump or road stud, an animal, or a fallen tree or branch?"
QS = "Is this an upright real photograph (not turned sideways or upside down) taken at ground level of a road, street or roadside (not a drawing, map, aerial or drone view, video game, or text only)?"  # upright added 2026-12-04: ghost05 Roboflow set has 90/180-degree rotated copies; a rotated standing pole looks fallen
# laasya-wdzur/road-obstacle-detection-pbirj removed 2026-12-04 11:45: eye check = knocked-over traffic cones, rotated, getty watermarks
SKIP = {"sohag-tupuw/debris-wmbbg",   # 2026-12-04 11:55: space-debris simulation (black noise + specks), not roads
        "kaustav-vd2tj/hazard-pe7fw",  # 12:20: vehicle fires = frames of one Korean TV news clip
        "rocklemon/unusal-road-obstacles-zeael"}  # 13:45: its "debris" class is mostly potholes / speed bumps
MAP3 = {"dequillaprojects/utility-pole-y8w7k": {"compromised-pole": "fallen_pole"},
        "geopig/russia-tilted": {"tilted long": "fallen_pole", "tilted short": "fallen_pole"},
        "infosys-uyzkr/electric-pole-damages": {"damaged": "fallen_pole"},
        "king-mongkut-university-technology-of-thonburi/tire-x4hgu": {"tire": "road_debris"},
        "t1tt7/tire-cakrn": {"tire": "road_debris"}, "yolo-ifyjn/tire-on-road-detection": {"tire": "road_debris"},
        "new-idvqb/obstacles-6iwij": {"obstacles": "road_debris"}}

def map_cls(name, slug):
    n0 = name.lower().strip()
    if n0 in MAP3.get(slug, {}): return MAP3[slug][n0]
    n = " " + n0.replace("_", " ").replace("-", " ") + " "
    if "pole" in n and any(k in n for k in ("fallen", "broken", "tilt", "leaning")): return "fallen_pole"
    if "vehicle fire" in n or "car fire" in n or any(k in n.replace(" ", "") for k in ("carfire", "busfire", "bikefire", "truckfire", "burningcar", "vehiclefire")): return "vehicle_fire"
    if n.strip() in ("debris", "road debris", "fallen cargo"): return "road_debris"
    return None

def dh(im):
    px = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
    return int(sum(1 << i for i, v in enumerate((px[:, :-1] > px[:, 1:]).flatten()) if v))
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
REF = np.load(f"{R}/all_dhash.npy").astype(np.uint64)
R2 = [int(r[4]) for r in csv.reader(open(f"{R}/final/progress.tsv"), delimiter="\t") if len(r) > 4 and r[4]]
REF = np.concatenate([REF, np.array(R2, dtype=np.uint64)]); MINE = np.zeros(0, dtype=np.uint64)
def near(h):
    x = np.uint64(h)
    for a in (REF, MINE):
        if len(a) and POP[(a ^ x).view(np.uint8)].reshape(-1, 8).sum(1).min() <= 4: return True
    return False

P = f"{F}/progress.tsv"; done = set(); kept = collections.Counter(); kept_src = collections.Counter(); seq = 0
if os.path.exists(P):
    for r in csv.reader(open(P), delimiter="\t"):
        done.add(r[0])
        if r[2].startswith("kept"): kept[r[1]] += 1; kept_src[(r[1], r[3])] += 1; seq += 1
        if len(r) > 4 and r[4]: MINE = np.append(MINE, np.uint64(int(r[4])))
YTCAP = 4; ytk = collections.Counter()  # at most 4 kept frames per YouTube video (first sheets: 10 frames of one burning car)
def vid_of(key): return os.path.basename(key).rsplit("_", 1)[0]
if os.path.exists(P):
    for r in csv.reader(open(P), delimiter="\t"):
        if r[3] == "yt" and r[2].startswith("kept"): ytk[vid_of(r[0])] += 1
def orig_of(key):  # Roboflow augmented copies share the original name before ".rf.<hash>" (12:45: 3 copies of one photo on a sheet)
    b = os.path.basename(key.split(":")[1] if key.startswith("rf:") else key); return re.sub(r"\.rf\.[0-9a-f]+.*$", "", b) if key.startswith("rf:") else None
ORIG = set()
if os.path.exists(P):
    for r in csv.reader(open(P), delimiter="\t"):
        if r[0].startswith("rf:") and r[2].startswith("kept"): ORIG.add(orig_of(r[0]))
log = open(P, "a", newline=""); W = csv.writer(log, delimiter="\t")

queues = collections.defaultdict(list); scanned = set()
def yolo_boxes(lp, names, slug):
    out = collections.defaultdict(list)
    if not os.path.exists(lp): return out
    for l in open(lp):
        p = l.split()
        if len(p) < 5: continue
        nm = str(names[int(p[0])]) if int(p[0]) < len(names) else ""
        v = list(map(float, p[1:]))
        if len(v) == 4: x, y, w, h = v; b = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
        else: xs, ys = v[0::2], v[1::2]; b = [min(xs), min(ys), max(xs), max(ys)]
        b = [max(0, b[0]), max(0, b[1]), min(1, b[2]), min(1, b[3])]
        c = map_cls(nm, slug)
        if c: out[c].append(b)
        elif nm.lower().strip() in ("fire", "flame", "flames"): out["_fire"].append(b)
    return out
def scan():
    for root, src, flag in ((f"{R}/fetch4", "ov", f"{R}/fetch4/FETCH4_DONE"), (f"{R}/yt", "yt", f"{R}/yt/YT_DONE"), (f"{R}/commons", "cm", f"{R}/commons/COMMONS_DONE")):
        for c in CID:  # folders are read in growing chunks: every new file is queued once
            if c == "road_debris" and src in ("ov", "cm"): continue  # 13:50 eye check: 5 of 40 Openverse debris photos usable
            fs = [f for f in glob.glob(f"{root}/{c}/images/*.jpg") if (src, f) not in scanned and time.time() - os.path.getmtime(f) > 60]
            for f in fs: scanned.add((src, f))
            random.Random(len(scanned)).shuffle(fs)
            queues[c] += [(f"{src}:{f}", c, src, f, [], []) for f in fs if f"{src}:{f}" not in done]
            if fs: print("queued", src, c, len(fs), flush=True)
    for d in sorted(glob.glob(f"{R}/rf_raw3/*")):
        slug = os.path.basename(d).replace("__", "/", 1)
        if ("rf", slug) in scanned or slug in SKIP: continue
        ys = glob.glob(f"{d}/**/data.yaml", recursive=True)
        if not ys or time.time() - max(os.path.getmtime(x) for x in glob.glob(f"{d}/**", recursive=True)) < 180: continue
        scanned.add(("rf", slug))
        names = yaml.safe_load(open(ys[0])).get("names", [])
        names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
        n = collections.Counter(); items = []
        for ip in glob.glob(f"{d}/**/images/*", recursive=True):
            bx = yolo_boxes(re.sub(r"/images/([^/]+)\.\w+$", r"/labels/\1.txt", ip), names, slug)
            for c, bs in bx.items():
                if c == "_fire": items.append((f"rf:{ip}:vehicle_fire", "vehicle_fire", "rf_" + slug.split("/")[1][:24], ip, [], bs)); n["vehicle_fire(fire)"] += 1
                else: items.append((f"rf:{ip}:{c}", c, "rf_" + slug.split("/")[1][:24], ip, bs, [])); n[c] += 1
        random.Random(slug).shuffle(items)
        for c2 in {it[1] for it in items}:  # Roboflow photos (source boxes, no slow grounding) go first (2026-12-04 11:50, 5 pm deadline)
            queues[c2] = [it for it in items if it[1] == c2 and it[0] not in done] + queues[c2]
        print("source ready", slug, dict(n), flush=True)
def downloads_finished():
    rf = not any(os.path.exists(f"/proc/{p}") for p in open(f"{R}/rf_download3.pid").read().split())
    return rf and os.path.exists(f"{R}/fetch4/FETCH4_DONE") and os.path.exists(f"{R}/yt/YT_DONE") and \
        (os.path.exists(f"{R}/commons/COMMONS_DONE") or not os.path.isdir(f"{R}/commons"))

m = YOLO("NH44_trainings/23_classes/v12_yolo11n_e84_on_board/weights/v12_yolo11n_23cls_960.pt"); v = VLM()
def crop(im, b, pad=0.2):
    Wd, H = im.size; x1, y1, x2, y2 = b[0]*Wd, b[1]*H, b[2]*Wd, b[3]*H; w, h = max(x2-x1, 16), max(y2-y1, 16)
    return im.crop((max(0, x1-pad*w), max(0, y1-pad*h), min(Wd, x2+pad*w), min(H, y2+pad*h)))
def inter(a, b): return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
def area(a): return (a[2]-a[0]) * (a[3]-a[1])
def iou(a, b): i = inter(a, b); return i / (area(a) + area(b) - i + 1e-9)

last_scan = 0; t0 = time.time(); n_proc = 0
while True:
    if time.time() - last_scan > 300: scan(); last_scan = time.time()
    if datetime.datetime.now() >= DEADLINE: break
    open_c = [c for c in QUOTA if queues[c] and kept[c] < QUOTA[c]]
    if not open_c:
        if downloads_finished() and time.time() - last_scan < 5: break
        time.sleep(60); last_scan = 0; continue
    c = min(open_c, key=lambda k: kept[k] / QUOTA[k]); key, c, src, f, sb, fire = queues[c].pop(0); cid = CID[c]
    n_proc += 1
    def out(res, h=""): W.writerow([key, c, res, src, h]); log.flush(); done.add(key)
    if src == "yt" and ytk[vid_of(key)] >= YTCAP: out("video_cap"); continue
    if key.startswith("rf:") and orig_of(key) in ORIG: out("augmented_copy"); continue
    try: im = Image.open(f).convert("RGB")
    except Exception: out("unreadable"); continue
    if min(im.size) < 240: out("too_small"); continue
    h = dh(im)
    if near(h): out("dup"); continue
    MINE = np.append(MINE, np.uint64(h))
    a_scene, a_haz = v.ask([im], QS)[0], v.ask([im], Q[cid])[0]
    if a_scene < 0.6: out("not_road_scene", h); continue
    if a_haz < 0.5: out("no_hazard_whole_photo", h); continue
    r = m.predict(im, imgsz=960, conf=0.25, device=0, verbose=False)[0]
    L = []; prop = list(sb); vehs = []
    for bx, k, s in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        k = int(k)
        if k in VEH: vehs.append(bx)
        if k == cid:
            if all(iou(bx, p) < 0.5 for p in prop): prop.append(bx)
        elif (k >= 15 and s >= 0.45) or (k < 15 and s >= 0.5):
            L.append((k, bx))
    for fb in fire:  # generic fire box + touching vehicle -> union
        tv = [b for b in vehs if inter(fb, b) > 0.1 * area(fb)]
        if tv: prop.append([min([fb[0]] + [b[0] for b in tv]), min([fb[1]] + [b[1] for b in tv]), max([fb[2]] + [b[2] for b in tv]), max([fb[3]] + [b[3] for b in tv])])
    prop = [b for b in prop if area(b) >= 0.0005][:12]
    ok = [bx for bx, p in zip(prop, v.ask([crop(im, bx) for bx in prop], Q[cid]) if prop else []) if p >= 0.6]; how = "src_e84"
    if not ok and src in ("ov", "yt", "cm"):
        g = [b for b in v.ground(im, DESC[c]) if area(b) >= 0.0005]
        ok = [bx for bx, p in zip(g, v.ask([crop(im, bx) for bx in g], Q[cid]) if g else []) if p >= 0.75]; how = "qwen_ground"
    if cid == 8 and ok:  # 2026-12-04 12:15 eye check: cones, potholes, rocks, speed bumps still passed -> second Qwen question on each crop
        ok = [bx for bx, p in zip(ok, v.ask([crop(im, bx) for bx in ok], NOTDEB)) if p < 0.5]
    ok = sorted(ok, key=area, reverse=True); keep_b = []
    for b in ok:
        if all(inter(b, k2) < 0.7 * area(b) for k2 in keep_b): keep_b.append(b)
    if not keep_b: out("no_confirmed_target", h); continue
    lines = [f"{k} {(bx[0]+bx[2])/2:.6f} {(bx[1]+bx[3])/2:.6f} {bx[2]-bx[0]:.6f} {bx[3]-bx[1]:.6f}" for k, bx in L + [(cid, b) for b in keep_b]]
    O = f"{F}/{c}"; os.makedirs(f"{O}/images", exist_ok=True); os.makedirs(f"{O}/labels", exist_ok=True)
    seq += 1; name = f"v13x_{c}_{src}_{seq:06d}"
    im.save(f"{O}/images/{name}.jpg", quality=92); open(f"{O}/labels/{name}.txt", "w").write("\n".join(lines) + "\n")
    kept[c] += 1; kept_src[(c, src)] += 1; ytk[vid_of(key)] += src == "yt"; ORIG.add(orig_of(key)) if key.startswith("rf:") else None; out(f"kept:{how}:{name}", h)
    if n_proc % 200 == 0:
        el = (time.time() - t0) / 3600
        print(f"{datetime.datetime.now():%H:%M} processed {n_proc} ({n_proc/max(el,1e-6):.0f}/h) kept {dict(kept)}", flush=True)

S = [f"v13 round-3 collection {datetime.datetime.now():%Y-%m-%d %H:%M}", ""] + [f"{c:14s} kept {kept[c]:6d}" for c in QUOTA] + [""] + \
    [f"  {c:14s} {s:30s} {n}" for (c, s), n in sorted(kept_src.items())]
open(f"{F}/summary.txt", "w").write("\n".join(S) + "\n"); print("\n".join(S), flush=True)
open(f"{F}/COLLECT_DONE", "w").write("done\n"); print("ALL DONE", flush=True)
