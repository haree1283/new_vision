"""v13 weak-class collection, overnight 2026-12-03 -> 04 (user: "collect till 25k images for weak classes, not for strong classes").
Replaces weak_collect.py (that one waited for all downloads and used Qwen grounding on every photo: too slow for 25k).
Sources, picked up as soon as they are ready:
  Openverse  NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/fetch/<class>[__b2]/images   (folder ready when no new file for 15 min, or FETCH2_DONE)
  Roboflow   NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/rf_raw/<ws>__<proj>          (ready when rf_download.log says "ok <slug>");
             only photos with a source box of a matching class; those source boxes are the proposals (their labels are NOT trusted)
Per photo:
  1. duplicate out: dHash <= 4 to any v12 train/val/test image (all_dhash.npy) or to a photo taken earlier tonight
  2. Qwen2.5-VL-7B: real ground-level road / street photo? p >= 0.6   (drops aerial, indoor, games, drawings)
  3. other classes from v12 e84 (road users conf >= 0.45, hazards >= 0.5)
  4. target class: source boxes + e84 boxes (conf >= 0.25), each kept only if Qwen yes/no on the crop p >= 0.5;
     Openverse photo with no proposal: Qwen grounding, kept if p >= 0.7
  5. road_blocked / road_construction: zone rule (NH44_trainings/23_classes/v13_yolo11n/scripts/zone_merge.py)
Quota per class (25,000 total, set by the gap to the strong classes); the class furthest below its quota is served first.
Stops at 25,000 kept, when every source is used up, or at DEADLINE. Restartable (progress.tsv).
Output: NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final/<class>/images|labels (v13w_<class>_<src>_NNNNNN), review sheets final/review/<class>__<src>_NNN.jpg,
        final/collect_summary.txt, final/COLLECT_DONE.
Usage: VLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct VLM_GPU_FRAC=0.72 python3 -u NH44_trainings/23_classes/v13_yolo11n/scripts/weak_collect2.py   (from 1_ROAD_HAZARD_23cls/)"""
import collections, csv, datetime, glob, os, random, re, sys, time
import numpy as np, yaml
from PIL import Image, ImageDraw
sys.path.insert(0, "NH44_trainings/23_classes/v12_yolo11n_e84_on_board/data_collection/_v12_bugs"); sys.path.insert(0, "NH44_trainings/23_classes/v13_yolo11n/scripts")
from bug_ground import VLM, DESC
from new_vision.new_vision.scripts.zone_merge import merge
from ultralytics import YOLO

R = "NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak"; F = f"{R}/final"; os.makedirs(f"{F}/review", exist_ok=True)
DEADLINE = datetime.datetime.fromisoformat(os.environ.get("DEADLINE", "2026-12-04 07:00"))
CID = {"road_blocked": 9, "road_construction": 14, "fallen_tree": 5, "smoke": 13, "vehicle_fire": 12, "road_debris": 8, "fallen_pole": 6}
QUOTA = {"road_debris": 6000, "road_blocked": 5000, "fallen_pole": 4000, "fallen_tree": 3500, "road_construction": 3500, "vehicle_fire": 3000, "smoke": 2500}  # fire/smoke raised 2026-12-03 18:45 (user)
TOTAL = 25000
Q = {9: "Does this image show barricades, barriers, a road-closed sign or a police closure blocking a road or a lane?",
     14: "Does this image show road construction work (road works, machinery, work zone with cones or barriers)?",
     5: "Does this image show a fallen tree, a fallen tree trunk or large broken branches lying on or across a road?",
     13: "Is most of this picture SMOKE: a grey, black or white smoke cloud or plume from something burning or from a vehicle? Answer no if it is mainly flames, sky clouds, fog, mist, steam or dust.",
     12: "Does this image show a vehicle (car, truck, bus, motorcycle) on fire with visible flames?",
     8: "Does this image show debris, fallen cargo, tyre pieces, car parts or objects lying ON the road surface where vehicles drive? Answer no for litter on a footpath, grass or a garbage bin.",
     6: "Does this image show a fallen, broken or strongly leaning electric or utility pole? Answer no for a normal standing pole."}
QS = "Is this a real photograph taken at ground level of a road, street or roadside (not a drawing, map, aerial or drone view, video game, or text only)?"

def map_cls(name):
    n = " " + name.lower().replace("_", " ").replace("-", " ") + " "
    if ("fallen" in n or "uprooted" in n) and "tree" in n: return "fallen_tree"
    if "pole" in n and any(k in n for k in ("fallen", "broken", "tilt", "leaning")): return "fallen_pole"
    if "vehicle fire" in n or "car fire" in n or any(k in n.replace(" ", "") for k in ("carfire", "busfire", "bikefire", "truckfire", "burningcar", "vehiclefire")): return "vehicle_fire"
    if n.strip() == "smoke" or n.replace(" ", "") in ("carsmoke", "bussmoke", "bikesmoke"): return "smoke"
    if any(k in n for k in ("barricade", "roadblock", "road block", "road closed", "channelizing", "gate barrier")) or n.strip() in ("barrier", "road barrier"): return "road_blocked"
    if any(k in n for k in ("roadwork", "road work", "excavator", "construction vehicle", "construction obstacle", "worksite", "arrow board")): return "road_construction"
    if n.strip() in ("debris", "road debris", "fallen cargo"): return "road_debris"
    return None

def dh(im):
    px = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
    return int(sum(1 << i for i, v in enumerate((px[:, :-1] > px[:, 1:]).flatten()) if v))
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
while not os.path.exists(f"{R}/all_dhash.npy"): time.sleep(30)
REF = np.load(f"{R}/all_dhash.npy").astype(np.uint64); MINE = np.zeros(0, dtype=np.uint64)
def near(h):
    x = np.uint64(h)
    for a in (REF, MINE):
        if len(a) and POP[(a ^ x).view(np.uint8)].reshape(-1, 8).sum(1).min() <= 4: return True
    return False

# ---------------- restart state
P = f"{F}/progress.tsv"; done = set(); kept = collections.Counter(); kept_src = collections.Counter(); seq = 0
if os.path.exists(P):
    for r in csv.reader(open(P), delimiter="\t"):
        done.add(r[0])
        if r[2].startswith("kept"): kept[r[1]] += 1; kept_src[(r[1], r[3])] += 1; seq += 1
        if len(r) > 4 and r[4]: MINE = np.append(MINE, np.uint64(int(r[4])))
log = open(P, "a", newline=""); W = csv.writer(log, delimiter="\t")

# ---------------- candidates: (key, class, src, image path, source boxes)
queues = collections.defaultdict(list); scanned = set()
def yolo_boxes(lp, names):
    out = collections.defaultdict(list); fire, veh = [], []
    if not os.path.exists(lp): return out
    for l in open(lp):
        p = l.split()
        if len(p) < 5: continue
        nm = str(names[int(p[0])]).lower() if int(p[0]) < len(names) else ""
        c = map_cls(nm)
        v = list(map(float, p[1:]))
        if not c:  # generic "fire" box + a vehicle box it touches -> burning-vehicle proposal (union), checked by Qwen later
            if len(v) == 4 and nm.strip() in ("fire", "flame", "flames"): x, y, w, h = v; fire.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
            elif len(v) == 4 and nm.strip() in ("car", "bus", "truck", "vehicle", "motorcycle", "bike", "van", "minibus"): x, y, w, h = v; veh.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
            continue
        if len(v) == 4: x, y, w, h = v; b = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
        else: xs, ys = v[0::2], v[1::2]; b = [min(xs), min(ys), max(xs), max(ys)]
        if (b[2] - b[0]) * (b[3] - b[1]) > 0.0004: out[c].append([max(0, b[0]), max(0, b[1]), min(1, b[2]), min(1, b[3])])
    for f in fire:
        tv = [b for b in veh if max(0, min(f[2], b[2]) - max(f[0], b[0])) * max(0, min(f[3], b[3]) - max(f[1], b[1])) > 0.1 * (f[2] - f[0]) * (f[3] - f[1])]
        if tv: out["vehicle_fire"].append([max(0, min([f[0]] + [b[0] for b in tv])), max(0, min([f[1]] + [b[1] for b in tv])), min(1, max([f[2]] + [b[2] for b in tv])), min(1, max([f[3]] + [b[3] for b in tv]))])
    return out
def scan():
    fetch_all = os.path.exists(f"{R}/fetch/FETCH3_DONE")
    for d in sorted(glob.glob(f"{R}/fetch/*/")):
        tag = os.path.basename(d[:-1]); c = tag.split("__")[0]
        if c not in CID or ("ov", tag) in scanned: continue
        fs = glob.glob(f"{d}images/*.jpg")
        if not fs: continue
        if not fetch_all and time.time() - max(os.path.getmtime(f) for f in fs) < 900: continue
        scanned.add(("ov", tag)); random.Random(tag).shuffle(fs)
        queues[c] += [(f"ov:{f}", c, "ov", f, []) for f in fs if f"ov:{f}" not in done]
        print("source ready", tag, len(fs), flush=True)
    for d in sorted(glob.glob(f"{R}/rf_raw/*")):  # ready = data.yaml present and nothing written for 3 min (log prints in list order only)
        slug = os.path.basename(d).replace("__", "/", 1)
        if ("rf", slug) in scanned: continue
        ys = glob.glob(f"{d}/**/data.yaml", recursive=True)
        if not ys or time.time() - max(os.path.getmtime(x) for x in glob.glob(f"{d}/**", recursive=True)) < 180: continue
        scanned.add(("rf", slug))
        names = yaml.safe_load(open(ys[0])).get("names", [])
        names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
        n = collections.Counter(); items = []
        for ip in glob.glob(f"{d}/**/images/*", recursive=True):
            bx = yolo_boxes(re.sub(r"/images/([^/]+)\.\w+$", r"/labels/\1.txt", ip), names)
            for c, bs in bx.items():
                items.append((f"rf:{ip}:{c}", c, "rf_" + slug.split("/")[1][:24], ip, bs)); n[c] += 1
        random.Random(slug).shuffle(items); queues_add = [it for it in items if it[0] not in done]
        for c2 in {it[1] for it in queues_add}:  # Roboflow photos (with source boxes, no slow grounding) go before Openverse ones
            queues[c2] = [it for it in queues[c2] if it[2] != "ov"] + [it for it in queues_add if it[1] == c2] + [it for it in queues[c2] if it[2] == "ov"]
        print("source ready", slug, dict(n), flush=True)

def downloads_finished():
    rf = os.path.exists(f"{R}/rf_download.log") and not any(os.path.exists(f"/proc/{p}") for p in open(f"{R}/rf_download.pid").read().split()) if os.path.exists(f"{R}/rf_download.pid") else True
    return os.path.exists(f"{R}/fetch/FETCH3_DONE") and rf

m = YOLO("NH44_trainings/23_classes/v12_yolo11n_e84_on_board/weights/v12_yolo11n_23cls_960.pt"); v = VLM()
def crop(im, b, pad=0.2):
    Wd, H = im.size; x1, y1, x2, y2 = b[0]*Wd, b[1]*H, b[2]*Wd, b[3]*H; w, h = max(x2-x1, 16), max(y2-y1, 16)
    return im.crop((max(0, x1-pad*w), max(0, y1-pad*h), min(Wd, x2+pad*w), min(H, y2+pad*h)))
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)

last_scan = 0; t0 = time.time(); n_proc = 0
while True:
    if time.time() - last_scan > 300: scan(); last_scan = time.time()
    if sum(kept.values()) >= TOTAL or datetime.datetime.now() >= DEADLINE: break
    open_c = [c for c in QUOTA if queues[c] and kept[c] < QUOTA[c] * 1.6]
    if not open_c:
        if downloads_finished() and time.time() - last_scan < 5: break
        time.sleep(60); last_scan = 0; continue
    c = min(open_c, key=lambda k: kept[k] / QUOTA[k]); key, c, src, f, sb = queues[c].pop(0); cid = CID[c]
    n_proc += 1
    def out(res, h=""): W.writerow([key, c, res, src, h]); log.flush(); done.add(key)
    try: im = Image.open(f).convert("RGB")
    except Exception: out("unreadable"); continue
    if min(im.size) < 200: out("too_small"); continue
    h = dh(im)
    if near(h): out("dup"); continue
    MINE = np.append(MINE, np.uint64(h))
    if v.ask([im], QS)[0] < 0.6: out("not_road_scene", h); continue
    r = m.predict(im, imgsz=960, conf=0.25, device=0, verbose=False)[0]
    L = []; prop = [b for b in sb]
    for bx, k, s in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        k = int(k)
        if k == cid:
            if all(iou(bx, p) < 0.5 for p in prop): prop.append(bx)
        elif (k >= 15 and s >= 0.45) or (k < 15 and s >= 0.5):
            L.append(f"{k} {(bx[0]+bx[2])/2:.6f} {(bx[1]+bx[3])/2:.6f} {bx[2]-bx[0]:.6f} {bx[3]-bx[1]:.6f}")
    prop = prop[:12]
    ok = [bx for bx, p in zip(prop, v.ask([crop(im, bx) for bx in prop], Q[cid]) if prop else []) if p >= 0.5]; how = "src_e84"
    if not ok and src == "ov":
        g = v.ground(im, DESC[c]); ok = [bx for bx, p in zip(g, v.ask([crop(im, bx) for bx in g], Q[cid]) if g else []) if p >= 0.7]; how = "qwen_ground"
    if not ok: out("no_confirmed_target", h); continue
    L += [f"{cid} {(bx[0]+bx[2])/2:.6f} {(bx[1]+bx[3])/2:.6f} {bx[2]-bx[0]:.6f} {bx[3]-bx[1]:.6f}" for bx in ok]
    if cid in (9, 14): L = merge(L)
    O = f"{F}/{c}"; os.makedirs(f"{O}/images", exist_ok=True); os.makedirs(f"{O}/labels", exist_ok=True)
    seq += 1; name = f"v13w_{c}_{src}_{seq:06d}"
    im.save(f"{O}/images/{name}.jpg", quality=92); open(f"{O}/labels/{name}.txt", "w").write("\n".join(L) + "\n")
    kept[c] += 1; kept_src[(c, src)] += 1; out(f"kept:{how}:{name}", h)
    if n_proc % 250 == 0:
        el = (time.time() - t0) / 3600
        print(f"{datetime.datetime.now():%H:%M} processed {n_proc} ({n_proc/max(el,1e-6):.0f}/h) kept {sum(kept.values())} {dict(kept)}", flush=True)

# ---------------- summary + review sheets (red = target class, blue = other classes)
S = [f"v13 weak collection {datetime.datetime.now():%Y-%m-%d %H:%M}: kept {sum(kept.values())} (goal {TOTAL})", ""]
S += [f"{c:18s} kept {kept[c]:6d}  quota {QUOTA[c]}" for c in QUOTA] + [""] + [f"  {c:18s} {s:30s} {n}" for (c, s), n in sorted(kept_src.items())]
open(f"{F}/collect_summary.txt", "w").write("\n".join(S) + "\n"); print("\n".join(S), flush=True)
for c in QUOTA:
    groups = collections.defaultdict(list)
    for p in sorted(glob.glob(f"{F}/{c}/images/*.jpg")): groups[re.match(rf"v13w_{c}_(.+)_\d{{6}}\.jpg", os.path.basename(p)).group(1)].append(p)
    for src, ims in groups.items():
        for s in range(0, len(ims), 20):
            sh = Image.new("RGB", (1920, 1080))
            for j, p in enumerate(ims[s:s+20]):
                t = Image.open(p).convert("RGB"); t.thumbnail((384, 270)); w, hh = t.size; d = ImageDraw.Draw(t)
                for l in open(p.replace("/images/", "/labels/")[:-4] + ".txt"):
                    k, x, y, bw, bh = l.split(); x, y, bw, bh = map(float, (x, y, bw, bh))
                    d.rectangle([(x-bw/2)*w, (y-bh/2)*hh, (x+bw/2)*w, (y+bh/2)*hh], outline=(255, 0, 0) if int(k) == CID[c] else (0, 128, 255), width=3)
                sh.paste(t, ((j % 5) * 384, (j // 5) * 270))
            sh.save(f"{F}/review/{c}__{src}_{s//20:03d}.jpg", quality=80)
open(f"{F}/COLLECT_DONE", "w").write("done\n"); print("ALL DONE", flush=True)
