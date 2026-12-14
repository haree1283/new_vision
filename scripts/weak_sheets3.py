"""Eye-check sheets for round-3 photos (every photo, not a sample).
12 photos per sheet (4 x 3, 1920 x 1080), each numbered; red = target class box, blue = other classes, yellow = vehicle_fire on other photos.
Sheet index: final3/review/index.tsv (sheet, number, image path). Only photos not on an earlier sheet are added (run again while collecting).
Usage: python3 NH44_trainings/23_classes/v13_yolo11n/scripts/weak_sheets3.py [class ...] [--final]   (--final also makes the last, partly filled sheet)   (from 1_ROAD_HAZARD_23cls/)"""
import glob, os, sys
from PIL import Image, ImageDraw, ImageFont
F = "NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final3"; RV = f"{F}/review"; os.makedirs(RV, exist_ok=True)
CID = {"vehicle_fire": 12, "road_debris": 8, "fallen_pole": 6}
IDX = f"{RV}/index.tsv"
seen = {l.split("\t")[2].strip() for l in open(IDX)} if os.path.exists(IDX) else set()
try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
except OSError: font = ImageFont.load_default()
idx = open(IDX, "a")
FINAL = "--final" in sys.argv; cls = [a for a in sys.argv[1:] if a in CID] or list(CID)
for c in cls:
    ims = [p for p in sorted(glob.glob(f"{F}/{c}/images/*.jpg")) if p not in seen]
    n0 = len(glob.glob(f"{RV}/{c}_*.jpg"))
    for s in range(0, len(ims) if FINAL else len(ims) - len(ims) % 12, 12):  # while collecting: full sheets only
        sh = Image.new("RGB", (1920, 1080), (40, 40, 40)); name = f"{c}_{n0 + s // 12:03d}"
        for j, p in enumerate(ims[s:s + 12]):
            t = Image.open(p).convert("RGB"); t.thumbnail((476, 356)); w, h = t.size; d = ImageDraw.Draw(t)
            for l in open(p.replace("/images/", "/labels/")[:-4] + ".txt"):
                if not l.strip(): continue
                k, x, y, bw, bh = l.split(); x, y, bw, bh = map(float, (x, y, bw, bh)); k = int(k)
                col = (255, 0, 0) if k == CID[c] else (0, 140, 255)
                d.rectangle([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h], outline=col, width=3 if k == CID[c] else 1)
            d.rectangle([0, 0, 44, 34], fill=(0, 0, 0)); d.text((4, 1), str(j), fill=(255, 255, 0), font=font)
            sh.paste(t, ((j % 4) * 480 + 2, (j // 4) * 360 + 2)); idx.write(f"{name}\t{j}\t{p}\n")
        sh.save(f"{RV}/{name}.jpg", quality=85)
idx.close(); print("sheets", len(glob.glob(f"{RV}/*.jpg")))
