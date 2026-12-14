"""Label-completeness check for the never-trained old images (NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/unused_audit.tsv, problem=ok/aug_copy).
They were left out only by the KEEP_COMMON=0.25 balance rule. e84 (v12 production) predicts each photo; per photo:
 missing = e84 boxes conf>=0.6 of a class with no label box of the same class at IoU>=0.3  (object not labelled)
 orphan  = label boxes with no e84 box (conf>=0.1) of same class at IoU>=0.3                 (wrong / doubtful box)
useful  = missing==0 and orphan<=max(1, 20% of boxes). Writes NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/unused_labelcheck.tsv"""
import numpy as np, os
from ultralytics import YOLO
W = "NH44_trainings/23_classes/v12_yolo11n_e84_on_board/weights/v12_yolo11n_23cls_960.pt"
rows = [l.rstrip("\n").split("\t") for l in open("NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/unused_audit.tsv")][1:]
rows = [r for r in rows if r[5] in ("ok", "aug_copy")]
def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return i / (aa[:, None] + bb[None, :] - i + 1e-9)
m = YOLO(W); out = open("NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/unused_labelcheck.tsv", "w"); out.write("name\timg\tlabel\tnbox\tmissing\torphan\tuseful\tmissing_classes\n")
B = 64; good = 0
for k in range(0, len(rows), B):
    chunk = rows[k:k + B]
    res = m.predict([r[1] for r in chunk], imgsz=960, conf=0.1, verbose=False, half=True, batch=32)
    for r, p in zip(chunk, res):
        lb = r[1].replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        g = np.array([list(map(float, l.split())) for l in open(lb) if l.strip()]).reshape(-1, 5)
        gc = g[:, 0].astype(int); gx = np.c_[g[:, 1] - g[:, 3] / 2, g[:, 2] - g[:, 4] / 2, g[:, 1] + g[:, 3] / 2, g[:, 2] + g[:, 4] / 2]
        pc = p.boxes.cls.cpu().numpy().astype(int); pf = p.boxes.conf.cpu().numpy(); px = p.boxes.xyxyn.cpu().numpy()
        miss = []; orph = 0
        for c in set(pc) | set(gc):
            P = px[pc == c]; F = pf[pc == c]; G = gx[gc == c]
            if len(P) and len(G): M = iou(P, G)
            else: M = np.zeros((len(P), len(G)))
            hi = F >= 0.6
            miss += [c] * int(((M.max(1) if len(G) else np.zeros(len(P))) < 0.3)[hi].sum())
            orph += int(((M.max(0) if len(P) else np.zeros(len(G))) < 0.3).sum())
        u = len(miss) == 0 and orph <= max(1, 0.2 * len(g)); good += u
        out.write(f"{r[0]}\t{r[1]}\t{lb}\t{len(g)}\t{len(miss)}\t{orph}\t{int(u)}\t{','.join(map(str, sorted(miss)))}\n")
    if k % 2048 == 0: print(k + len(chunk), "checked, useful so far", good, flush=True)
print("DONE useful", good, "of", len(rows))
