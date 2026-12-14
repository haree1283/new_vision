"""v12 e84 on the test set, one class: sheets of images with misses/false boxes. green = test label, magenta = e84 (conf>=0.25).
Usage: python3 fp_fn_sheet.py <class_id> <out.jpg> [n=16]"""
import glob, os, random, sys
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO
c = int(sys.argv[1]); out = sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 16; random.seed(5)
D = "datasets/dataset_23cls_v12"
def gt(f):
    p = f"{D}/labels/test/{os.path.basename(f).rsplit('.',1)[0]}.txt"
    a = [list(map(float, l.split()[1:5])) for l in open(p) if l.split()[:1] == [str(c)]] if os.path.exists(p) else []
    return np.array([[x - w/2, y - h/2, x + w/2, y + h/2] for x, y, w, h in a]).reshape(-1, 4)
def iou(a, b):
    if not len(a) or not len(b): return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:]); i = np.clip(rb - lt, 0, None).prod(2)
    ar = lambda x: (x[:, 2]-x[:, 0])*(x[:, 3]-x[:, 1]); return i / (ar(a)[:, None] + ar(b)[None] - i + 1e-9)
fs = glob.glob(f"{D}/images/test/*"); random.shuffle(fs)
m = YOLO("NH44_trainings/23_classes/v12_yolo11n_e84_on_board/weights/v12_yolo11n_23cls_960.pt"); bad = []
for i in range(0, len(fs), 64):
    for f, r in zip(fs[i:i+64], m.predict(fs[i:i+64], imgsz=960, conf=0.25, classes=[c], device=0, half=True, verbose=False)):
        g = gt(f); p = r.boxes.xyxyn.cpu().numpy(); I = iou(g, p)
        fn = (int((I.max(1) < 0.5).sum()) if len(p) else len(g)) if len(g) else 0; fp = (int((I.max(0) < 0.5).sum()) if len(g) else len(p)) if len(p) else 0
        if fn or fp: bad.append((f, g, p, fn, fp))
    if len(bad) >= n * 3: break
sh = Image.new("RGB", (1920, 1080 * ((n + 15) // 16)))
for j, (f, g, p, fn, fp) in enumerate(bad[:n]):
    im = Image.open(f).convert("RGB"); im.thumbnail((480, 270)); w, h = im.size; d = ImageDraw.Draw(im)
    for b in g: d.rectangle([b[0]*w, b[1]*h, b[2]*w, b[3]*h], outline=(0, 255, 0), width=3)
    for b in p: d.rectangle([b[0]*w+2, b[1]*h+2, b[2]*w-2, b[3]*h-2], outline=(255, 0, 255), width=3)
    d.text((4, 4), f"miss {fn} false {fp}", fill=(255, 255, 0))
    sh.paste(im, ((j % 4) * 480, (j // 4) * 270))
sh.save(out, quality=80); print(len(bad), "images with errors found in scanned part")
