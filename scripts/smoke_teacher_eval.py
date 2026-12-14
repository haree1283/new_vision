"""v13 step 1 (2026-12-03): which model can be trusted to add missing SMOKE boxes to the v12 train set?
Scores smoke AP50 on the fixed test (images with smoke or vehicle_fire labels + 2,000 random others) and smoke hits on the team's 4 smoke
screenshots, for v12 e84 and the fire/smoke detectors of the Mining project. Run from 1_ROAD_HAZARD_23cls/."""
import glob, json, os, random
import numpy as np
from ultralytics import YOLO
D = "datasets/dataset_23cls_v12"; O = "NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/smoke"
M = {"v12_e84": "NH44_trainings/23_classes/v12_yolo11n_e84_on_board/weights/v12_yolo11n_23cls_960.pt"}
for p in glob.glob("/home/nikhil/Mining/fire and smoke datasets/**/weights/best.pt", recursive=True):
    if "judge" in p: continue
    M["mining_" + p.split("/runs/")[-1].split("/weights")[0].replace("detect/", "").replace("/", "_") if "/runs/" in p else "mining_training_v4"] = p
imgs = sorted(glob.glob(f"{D}/images/test/*.jpg")); random.seed(0)
lab = lambda f: f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
G = {}
for f in imgs:
    a = [l.split() for l in open(lab(f))] if os.path.exists(lab(f)) else []
    G[f] = a
pos = [f for f in imgs if any(x[0] in ("12", "13") for x in G[f])]
sel = pos + random.sample([f for f in imgs if f not in set(pos)], 2000)
def boxes(f, c):
    a = np.array([x[1:5] for x in G[f] if x[0] == c], float).reshape(-1, 4)
    return np.stack([a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2, a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2], 1)
def iou(a, b):
    if len(a) == 0 or len(b) == 0: return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:]); i = np.clip(rb - lt, 0, None).prod(2)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1]); return i / (ar(a)[:, None] + ar(b)[None] - i + 1e-9)
def ap(tp, cf, npos):
    o = np.argsort(-np.array(cf)); tp = np.array(tp, float)[o]; c = np.cumsum(tp); rec = c / max(npos, 1); prec = c / np.arange(1, len(tp) + 1)
    mr = np.concatenate(([0.], rec, [1.])); mp = np.flip(np.maximum.accumulate(np.flip(np.concatenate(([1.], prec, [0.])))))
    x = np.linspace(0, 1, 101); return float(np.trapezoid(np.interp(x, mr, mp), x))
team = json.load(open("NH44_trainings/23_classes/v12_yolo11n_e84_on_board/checks_and_monitoring/v7_vs_v12_reports/judged.json"))
team = ["../" + i["file"] for i in team if "smoke" in i["e"]["must"]]
res = {}
for n, w in M.items():
    m = YOLO(w); sid = [k for k, v in m.names.items() if v.lower() == "smoke"]
    if not sid: print(n, "no smoke class", m.names); continue
    sid = sid[0]; npos = sum(len(boxes(f, "13")) for f in sel); r = {}
    for thr in (0.5, 0.3):
        tp, cf = [], []
        for i in range(0, len(sel), 32):
            for f, pr in zip(sel[i:i + 32], m.predict(sel[i:i + 32], imgsz=960 if "v12" in n else 640, conf=0.01, classes=[sid], device=0, verbose=False, half=True)):
                pb, pc = pr.boxes.xyxyn.cpu().numpy(), pr.boxes.conf.cpu().numpy(); I = iou(pb, boxes(f, "13")); used = set()
                for j in np.argsort(-pc):
                    k = max((g for g in range(I.shape[1]) if g not in used), key=lambda g: I[j, g], default=-1); hit = k >= 0 and I[j, k] >= thr
                    if hit: used.add(k)
                    tp.append(int(hit)); cf.append(pc[j])
        r[f"AP@{thr}"] = round(ap(tp, cf, npos), 3)
    tm = [max([float(c) for c in pr.boxes.conf.tolist()], default=0) for pr in m.predict(team, imgsz=960 if "v12" in n else 640, conf=0.05, classes=[sid], device=0, verbose=False)]
    r["team_smoke_best_conf"] = [round(x, 2) for x in tm]; r["names"] = m.names; res[n] = r; print(n, r, flush=True)
json.dump(res, open(f"{O}/teacher_eval.json", "w"), indent=1)
