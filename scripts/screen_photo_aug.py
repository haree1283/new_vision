"""v13 (2026-12-03): 'photo of a monitor' copies of training images, like the testing-team screenshots
(phone photo of the board's HDMI screen: perspective, dark bezel/desk around the picture, moire, glare, colour cast, blur, JPEG).
Boxes are warped with the same perspective and clipped. Source images: train only, no aug_* copies.
Per class (hazards that v12 misses on the team photos get more): N_PER[class] images with that class.
Output: NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_screen_photos/{images,labels}/scr_<orig stem>.jpg + manifest.csv
Usage: python3 NH44_trainings/23_classes/v13_yolo11n/scripts/screen_photo_aug.py   (run from 1_ROAD_HAZARD_23cls/)"""
import csv, glob, os, random
import cv2, numpy as np
random.seed(13); np.random.seed(13)
D = "datasets/dataset_23cls_v12"; O = "NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_screen_photos"; os.makedirs(f"{O}/images", exist_ok=True); os.makedirs(f"{O}/labels", exist_ok=True)
N_PER = {0: 250, 1: 250, 2: 400, 3: 400, 4: 400, 5: 400, 6: 400, 7: 250, 8: 400, 9: 500, 10: 500, 11: 250, 12: 500, 13: 500, 14: 500,
         15: 150, 16: 200, 17: 150, 18: 300, 19: 200, 20: 300, 21: 150, 22: 0}
lab = {}
for f in glob.glob(f"{D}/labels/train/*.txt"):
    b = os.path.basename(f)
    if b.startswith(("aug_", "scr_")): continue
    cs = {int(l.split()[0]) for l in open(f) if l.strip()}
    if cs: lab[b[:-4]] = cs
used = set(); pick = []
for c, n in N_PER.items():
    cand = [s for s, cs in lab.items() if c in cs and s not in used]; random.shuffle(cand)
    for s in cand[:n]: used.add(s); pick.append(s)
print("source images", len(pick), flush=True)
def moire(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); a = random.uniform(0, np.pi); f = random.uniform(0.15, 0.45)
    return np.sin((xx * np.cos(a) + yy * np.sin(a)) * f) * random.uniform(4, 12)
rows = []
for k, s in enumerate(pick):
    ims = glob.glob(f"{D}/images/train/{s}.*")
    if not ims: continue
    im = cv2.imread(ims[0])
    if im is None: continue
    h, w = im.shape[:2]; sc = 960 / max(h, w); im = cv2.resize(im, (int(w * sc), int(h * sc))); h, w = im.shape[:2]
    # canvas = desk/bezel around the screen; screen corners jittered = phone held at an angle
    W, H = int(w * random.uniform(1.15, 1.45)), int(h * random.uniform(1.15, 1.5))
    ox, oy = random.randint(int(0.03 * W), W - w - int(0.03 * W)), random.randint(int(0.03 * H), H - h - int(0.03 * H))
    j = lambda: random.uniform(-0.06, 0.06)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[ox + j() * w, oy + j() * h], [ox + w + j() * w, oy + j() * h], [ox + w + j() * w, oy + h + j() * h], [ox + j() * w, oy + h + j() * h]])
    M = cv2.getPerspectiveTransform(src, dst)
    bg = np.full((H, W, 3), random.randint(10, 60), np.uint8); bg = cv2.add(bg, np.random.randint(0, 25, (H, W, 3), dtype=np.uint8))
    scr = im.astype(np.float32)
    scr = scr * random.uniform(0.75, 1.1) + random.uniform(-15, 20)                      # brightness
    scr[..., random.randint(0, 2)] *= random.uniform(0.85, 1.12)                          # colour cast
    scr += moire(h, w)[..., None]
    warped = cv2.warpPerspective(np.clip(scr, 0, 255).astype(np.uint8), M, (W, H))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))
    out = np.where(mask[..., None] > 0, warped, bg).astype(np.float32)
    gx, gy, gr = random.uniform(0, W), random.uniform(0, H), random.uniform(0.2, 0.6) * W   # glare blob
    yy, xx = np.mgrid[0:H, 0:W]; out += (np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * gr ** 2)) * random.uniform(15, 60))[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    if random.random() < 0.6: out = cv2.GaussianBlur(out, (0, 0), random.uniform(0.6, 1.6))
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, random.randint(45, 85)]); out = cv2.imdecode(enc, 1)
    L = []
    for l in open(f"{D}/labels/train/{s}.txt"):
        p = l.split()
        if len(p) < 5: continue
        c, x, y, bw, bh = int(p[0]), *map(float, p[1:5])
        pts = np.float32([[(x - bw / 2) * w, (y - bh / 2) * h], [(x + bw / 2) * w, (y - bh / 2) * h], [(x + bw / 2) * w, (y + bh / 2) * h], [(x - bw / 2) * w, (y + bh / 2) * h]])
        q = cv2.perspectiveTransform(pts[None], M)[0]
        x1, y1 = max(0, q[:, 0].min()), max(0, q[:, 1].min()); x2, y2 = min(W, q[:, 0].max()), min(H, q[:, 1].max())
        if x2 - x1 < 3 or y2 - y1 < 3: continue
        L.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    cv2.imwrite(f"{O}/images/scr_{s}.jpg", out); open(f"{O}/labels/scr_{s}.txt", "w").write("\n".join(L) + ("\n" if L else ""))
    rows.append([f"scr_{s}", s, len(L)])
    if k % 1000 == 0: print(k, len(pick), flush=True)
with open(f"{O}/manifest.csv", "w", newline="") as fh: w_ = csv.writer(fh); w_.writerow(["image", "source", "boxes"]); w_.writerows(rows)
print("done", len(rows))
