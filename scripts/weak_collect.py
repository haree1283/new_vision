"""v13 new real photos for the classes v12 really misses at alert level (2026-12-03):
road_blocked (60 % of test images found), road_construction (76 %), fallen_tree (86 %).
Input: NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/fetch/<tag>/images (openverse_fetch.py) + ATTRIBUTION.csv
Steps per photo:
  1. duplicates out: same Openverse id/url as any earlier fetch (v11/v12 ATTRIBUTION.csv), or dHash <= 4 to any val/test image
     or to an earlier photo of this run
  2. scene: Qwen2.5-VL-7B "real ground-level road / street photo?" p >= 0.6
  3. labels: v12 e84 on all classes (road users conf >= 0.45, other hazards conf >= 0.5);
     target class: e84 boxes (conf >= 0.25) kept if Qwen yes/no on the crop p >= 0.5; if none, Qwen grounding proposals kept if p >= 0.7
  4. road_blocked / road_construction: zone rule (touching boxes merged, NH44_trainings/23_classes/v13_yolo11n/scripts/zone_merge.py)
  5. photo without a confirmed target box is not used (new download, nothing existing is dropped)
Output: NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final/<tag>/images|labels, collect.csv, review sheets final/review/<tag>_NN.jpg
Usage: VLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct VLM_GPU_FRAC=0.72 python3 NH44_trainings/23_classes/v13_yolo11n/scripts/weak_collect.py   (from 1_ROAD_HAZARD_23cls/)"""
import csv, glob, os, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, "NH44_trainings/23_classes/v12_yolo11n_e84_on_board/data_collection/_v12_bugs"); sys.path.insert(0, "scripts/collect"); sys.path.insert(0, "NH44_trainings/23_classes/v13_yolo11n/scripts")
from bug_ground import VLM, DESC
from new_vision.new_vision.scripts.zone_merge import merge
from ultralytics import YOLO
R = "NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak"; CID = {"road_blocked": 9, "road_construction": 14, "fallen_tree": 5, "smoke": 13, "vehicle_fire": 12, "road_debris": 8, "fallen_pole": 6}
import time
while not os.path.exists(f"{R}/fetch/FETCH2_DONE"): time.sleep(60)  # second, wider fetch (v13 weak classes) must finish first
TAGS = {os.path.basename(d): CID[os.path.basename(d).split("__")[0]] for d in sorted(glob.glob(f"{R}/fetch/*")) if os.path.isdir(d) and os.path.basename(d).split("__")[0] in CID}
print("tag folders", TAGS, flush=True)
Q = {9: "Does this image show barricades, barriers, a road-closed sign or a police closure blocking a road or a lane?",
     14: "Does this image show road construction work (road works, machinery, work zone with cones or barriers)?",
     5: "Does this image show a fallen tree, a fallen tree trunk or large broken branches lying on or across a road?",
     13: "Is most of this picture SMOKE: a grey, black or white smoke cloud or plume from something burning or from a vehicle? Answer no if it is mainly flames, sky clouds, fog, mist, steam or dust.",
     12: "Does this image show a vehicle (car, truck, bus, motorcycle) on fire with visible flames?",
     8: "Does this image show debris, fallen cargo, tyre pieces, car parts or objects lying ON the road surface where vehicles drive? Answer no for litter on a footpath, grass or a garbage bin.",
     6: "Does this image show a fallen, broken or strongly leaning electric or utility pole? Answer no for a normal standing pole."}
QS = "Is this a real photograph taken at ground level of a road, street or roadside (not a drawing, map, aerial view, or text only)?"
def dh(im):
    px = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
    return int(sum(1 << i for i, v in enumerate((px[:, :-1] > px[:, 1:]).flatten()) if v))
seen_ids = set()
for f in glob.glob("datasets/raw/v11_collect/openverse/**/ATTRIBUTION.csv", recursive=True) + \
         glob.glob("NH44_trainings/23_classes/v12_yolo11n_e84_on_board/data_collection/_smoke_ft/**/ATTRIBUTION.csv", recursive=True):
    for r in csv.reader(open(f)):
        seen_ids.update(x for x in r if x.startswith("http") or len(x) == 36)
print("earlier openverse ids/urls", len(seen_ids), flush=True)
cache = f"{R}/valtest_dhash.npy"
if os.path.exists(cache): ref = list(np.load(cache, allow_pickle=True))
else:
    ref = [dh(Image.open(p)) for p in glob.glob("datasets/dataset_23cls_v12/images/val/*") + glob.glob("datasets/dataset_23cls_v12/images/test/*")]
    np.save(cache, np.array(ref, dtype=object))
ref = np.array(ref, dtype=np.uint64); print("val/test hashes", len(ref), flush=True)
def near(h, arr): return len(arr) and int(np.min([bin(int(h) ^ int(x)).count("1") for x in arr])) <= 4
m = YOLO("NH44_trainings/23_classes/v12_yolo11n_e84_on_board/weights/v12_yolo11n_23cls_960.pt"); v = VLM()
def crop(im, b, pad=0.2):
    W, H = im.size; x1, y1, x2, y2 = b[0]*W, b[1]*H, b[2]*W, b[3]*H; w, h = max(x2-x1, 16), max(y2-y1, 16)
    return im.crop((max(0, x1-pad*w), max(0, y1-pad*h), min(W, x2+pad*w), min(H, y2+pad*h)))
rows = []; mine = []
for tag, cid in TAGS.items():
    O = f"{R}/final/{tag.split('__')[0]}"; os.makedirs(f"{O}/images", exist_ok=True); os.makedirs(f"{O}/labels", exist_ok=True)
    att = {}
    af = f"{R}/fetch/{tag}/ATTRIBUTION.csv"
    if os.path.exists(af):
        rd = csv.reader(open(af)); hdr = next(rd, [])
        for r in rd:
            if r: att[r[0]] = r
    fs = sorted(glob.glob(f"{R}/fetch/{tag}/images/*.jpg")); kept = 0
    for k, f in enumerate(fs):
        b = os.path.basename(f); name = f"v13w_{tag.replace('__', '_')}_{k:05d}"
        if any(x in seen_ids for x in att.get(b, [])): rows.append([b, tag, "dup_earlier_fetch"]); continue
        try: im = Image.open(f).convert("RGB")
        except Exception: rows.append([b, tag, "unreadable"]); continue
        h = dh(im)
        if near(h, ref) or near(h, mine): rows.append([b, tag, "dup_valtest_or_batch"]); continue
        mine.append(h)
        if v.ask([im], QS)[0] < 0.6: rows.append([b, tag, "not_road_scene"]); continue
        r = m.predict(im, imgsz=960, conf=0.25, device=0, verbose=False)[0]
        L = []; tgt = []
        for bx, c, s in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            c = int(c)
            if c == cid: tgt.append(bx)
            elif (c >= 15 and s >= 0.45) or (c < 15 and s >= 0.5):
                L.append(f"{c} {(bx[0]+bx[2])/2:.6f} {(bx[1]+bx[3])/2:.6f} {bx[2]-bx[0]:.6f} {bx[3]-bx[1]:.6f}")
        ok = [bx for bx, p in zip(tgt, v.ask([crop(im, bx) for bx in tgt], Q[cid]) if tgt else []) if p >= 0.5]
        src = "e84"
        if not ok:
            g = v.ground(im, DESC[tag.split("__")[0]]); ok = [bx for bx, p in zip(g, v.ask([crop(im, bx) for bx in g], Q[cid]) if g else []) if p >= 0.7]; src = "qwen_ground"
        if not ok: rows.append([b, tag, "no_confirmed_target"]); continue
        L += [f"{cid} {(bx[0]+bx[2])/2:.6f} {(bx[1]+bx[3])/2:.6f} {bx[2]-bx[0]:.6f} {bx[3]-bx[1]:.6f}" for bx in ok]
        if cid in (9, 14): L = merge(L)
        im.save(f"{O}/images/{name}.jpg", quality=92); open(f"{O}/labels/{name}.txt", "w").write("\n".join(L) + "\n")
        rows.append([b, tag, f"kept:{src}:{name}"]); kept += 1
        if k % 200 == 0: print(tag, k, len(fs), "kept", kept, flush=True)
    print(tag, "done, kept", kept, "of", len(fs), flush=True)
    # review sheets: red = target, blue = other
    ims = sorted(glob.glob(f"{O}/images/v13w_{tag.replace('__', '_')}_*.jpg")); os.makedirs(f"{R}/final/review", exist_ok=True)
    for s in range(0, len(ims), 20):
        sh = Image.new("RGB", (1920, 1080))
        for j, p in enumerate(ims[s:s+20]):
            t = Image.open(p).convert("RGB"); t.thumbnail((384, 270)); w, hh = t.size; d = ImageDraw.Draw(t)
            for l in open(p.replace("/images/", "/labels/")[:-4] + ".txt"):
                c, x, y, bw, bh = l.split(); x, y, bw, bh = map(float, (x, y, bw, bh))
                d.rectangle([(x-bw/2)*w, (y-bh/2)*hh, (x+bw/2)*w, (y+bh/2)*hh], outline=(255, 0, 0) if int(c) == cid else (0, 128, 255), width=3)
            sh.paste(t, ((j % 5) * 384, (j // 5) * 270))
        sh.save(f"{R}/final/review/{tag}_{s//20:03d}.jpg", quality=80)
with open(f"{R}/final/collect.csv", "w", newline="") as fh: w_ = csv.writer(fh); w_.writerow(["file", "tag", "result"]); w_.writerows(rows)
open(f"{R}/final/COLLECT_DONE", "w").write("done\n"); print("ALL DONE")
