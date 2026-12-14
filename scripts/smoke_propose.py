"""v13 step 1 (2026-12-03): propose MISSING smoke boxes with two models, sorted into trust tiers.
  e84  = YOLO11n training v12 epoch 84 (our labelling style), smoke conf >= 0.15
  mine = Mining project fire/smoke model training_v4 (best other smoke model on our fixed test, AP 0.54), smoke conf >= 0.25, imgsz 1088
Tiers per proposed box (never on top of an existing smoke label, IoU >= 0.3):
  agree      both models find it (IoU >= 0.3)                   -> box = e84's box
  mine_only  only the Mining model, conf >= 0.45
  e84_only   only e84, conf >= 0.35
Usage: python3 smoke_propose.py <name> <list-of-images.txt>   -> NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/smoke/<name>_proposals.json
Run from 1_ROAD_HAZARD_23cls/."""
import json, os, sys
import numpy as np
from ultralytics import YOLO
name, lst = sys.argv[1], sys.argv[2]; O = "NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/smoke"
imgs = [l.strip() for l in open(lst) if l.strip()]
E = YOLO("NH44_trainings/23_classes/v12_yolo11n_e84_on_board/weights/v12_yolo11n_23cls_960.pt")
Mn = YOLO("/home/nikhil/Mining/fire and smoke datasets/training/training_v4/run/weights/best.pt")
msid = [k for k, v in Mn.names.items() if v == "smoke"][0]
def iou(a, b):
    if len(a) == 0 or len(b) == 0: return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:]); i = np.clip(rb - lt, 0, None).prod(2)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1]); return i / (ar(a)[:, None] + ar(b)[None] - i + 1e-9)
def gt_smoke(f):
    p = f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    a = np.array([l.split()[1:5] for l in open(p) if l.split() and l.split()[0] == "13"], float).reshape(-1, 4) if os.path.exists(p) else np.zeros((0, 4))
    return np.stack([a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2, a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2], 1)
out = {}
for i in range(0, len(imgs), 32):
    b = imgs[i:i + 32]
    re = E.predict(b, imgsz=960, conf=0.15, classes=[13], device=0, half=True, verbose=False)
    rm = Mn.predict(b, imgsz=1088, conf=0.25, classes=[msid], device=0, half=True, verbose=False)
    for f, x, y in zip(b, re, rm):
        eb, ec = x.boxes.xyxyn.cpu().numpy(), x.boxes.conf.cpu().numpy(); mb, mc = y.boxes.xyxyn.cpu().numpy(), y.boxes.conf.cpu().numpy()
        g = gt_smoke(f); I = iou(eb, mb); props = []; usedm = set()
        for j in np.argsort(-ec):
            k = int(I[j].argmax()) if I.shape[1] else -1
            if k >= 0 and I[j, k] >= 0.3 and k not in usedm: usedm.add(k); props.append(("agree", eb[j], float(ec[j]), float(mc[k])))
            elif ec[j] >= 0.35: props.append(("e84_only", eb[j], float(ec[j]), 0.0))
        for k in range(len(mb)):
            if k not in usedm and mc[k] >= 0.45: props.append(("mine_only", mb[k], 0.0, float(mc[k])))
        keep = props if os.environ.get("KEEP_ALL") else [p for p in props if not (len(g) and iou(p[1][None], g).max() >= 0.3)]
        # drop proposals that mostly repeat another kept proposal
        final = []
        for p in sorted(keep, key=lambda p: ["agree", "mine_only", "e84_only"].index(p[0])):
            if all(iou(p[1][None], q[1][None])[0, 0] < 0.5 for q in final): final.append(p)
        out[f] = {"gt": g.round(4).tolist(), "props": [dict(tier=t, box=bx.round(4).tolist(), e84=round(c1, 3), mine=round(c2, 3)) for t, bx, c1, c2 in final]}
    if i % 3200 == 0: print(i, "/", len(imgs), flush=True)
json.dump(out, open(f"{O}/{name}_proposals.json", "w"))
print(name, len(out), "images;", sum(len(v["props"]) for v in out.values()), "proposals")
