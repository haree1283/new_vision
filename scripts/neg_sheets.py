"""Eye-check sheets for the v13 negatives: 48 photos per sheet (8 x 6), kept labels in green, the e84 false alarm that was
removed in red ("FAKE smoke 0.62"). Number on each tile = the photo number to drop in final/eye_drops.tsv (<name>\t<reason>).
Usage (from the NH44 folder): python3 NH44_trainings/23_classes/v13_yolo11n/scripts/neg_sheets.py [type ...]"""
import csv, glob, os, sys
from PIL import Image, ImageDraw
F = "NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_negatives/final"
NAMES = ["animal", "flood", "pothole", "clogged_drain", "vehicle_in_flood", "fallen_tree", "fallen_pole", "rock", "road_debris", "road_blocked",
         "accident", "hood_open", "vehicle_fire", "smoke", "road_construction", "person", "bicycle", "car", "motorcycle", "bus", "truck", "auto", "license_plate"]
fakes = {}
for r in csv.reader(open(f"{F}/fakes.tsv"), delimiter="\t"):
    fakes.setdefault(r[0], []).append((int(r[2]), float(r[3]), [float(v) for v in r[4:8]]))
TW, TH, C, RW = 400, 300, 8, 6
for t in sys.argv[1:] or sorted(d for d in os.listdir(F) if os.path.isdir(f"{F}/{d}")):
    ims = sorted(glob.glob(f"{F}/{t}/images/*.jpg")); os.makedirs(f"{F}/{t}/review", exist_ok=True)
    for s in range(0, len(ims), C * RW):
        sheet = Image.new("RGB", (C * TW, RW * TH), "white"); d = ImageDraw.Draw(sheet)
        for k, p in enumerate(ims[s:s + C * RW]):
            n = os.path.basename(p)[:-4]; im = Image.open(p).convert("RGB"); im.thumbnail((TW - 4, TH - 4))
            x0, y0 = (k % C) * TW + 2, (k // C) * TH + 2; sheet.paste(im, (x0, y0)); w, h = im.size
            lab = [l.split() for l in open(p.replace("/images/", "/labels/")[:-4] + ".txt") if l.strip()]
            for c, cx, cy, bw, bh in lab:
                cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
                d.rectangle([x0 + (cx - bw / 2) * w, y0 + (cy - bh / 2) * h, x0 + (cx + bw / 2) * w, y0 + (cy + bh / 2) * h], outline=(0, 200, 0), width=2)
            for c, sc, b in fakes.get(n, []):
                d.rectangle([x0 + b[0] * w, y0 + b[1] * h, x0 + b[2] * w, y0 + b[3] * h], outline=(255, 0, 0), width=3)
                d.text((x0 + b[0] * w + 3, y0 + b[1] * h + 2), f"FAKE {NAMES[c]} {sc:.2f}", fill=(255, 0, 0))
            d.rectangle([x0, y0, x0 + 62, y0 + 14], fill="black"); d.text((x0 + 2, y0 + 1), n.rsplit("_", 1)[1], fill="yellow")
        sheet.save(f"{F}/{t}/review/{t}_sheet_{s // (C * RW) + 1:03d}.jpg", quality=85)
    print(t, len(ims), "photos,", (len(ims) + C * RW - 1) // (C * RW), "sheets")
