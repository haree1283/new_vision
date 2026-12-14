"""v13 smoke fix: eye-check sheets of smoke proposals. Each tile = one proposal.
 green = existing smoke label, red = existing vehicle_fire label, magenta (thick) = the proposal (numbered).
Also writes <name>_review.csv with one row per proposal (id, file, tier, box, fire_iou) for accept/reject.
Usage: python3 smoke_sheets.py <name>   (reads NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/smoke/<name>_proposals.json)"""
import json, sys, os, csv
from PIL import Image, ImageDraw, ImageFont
name = sys.argv[1]; O = "NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/smoke"; SD = f"{O}/sheets_{name}"; os.makedirs(SD, exist_ok=True)
d = json.load(open(f"{O}/{name}_proposals.json"))
def lab(f, c):
    p = f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"; r = []
    for l in open(p) if os.path.exists(p) else []:
        s = l.split()
        if s and s[0] == c: x, y, w, h = map(float, s[1:5]); r.append([x - w/2, y - h/2, x + w/2, y + h/2])
    return r
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
rows = []; tiles = []
for f, v in d.items():
    for p in v["props"]:
        fire = lab(f, "12"); fi = max([iou(p["box"], q) for q in fire], default=0)
        pid = len(rows); rows.append(dict(id=pid, file=f, tier=p["tier"], e84=p["e84"], mine=p["mine"], box=" ".join(f"{x:.4f}" for x in p["box"]), fire_iou=round(fi, 3)))
        im = Image.open(f).convert("RGB"); W, H = im.size; im.thumbnail((480, 360)); w, h = im.size; dr = ImageDraw.Draw(im)
        S = lambda b: [b[0]*w, b[1]*h, b[2]*w, b[3]*h]
        for g in v["gt"]: dr.rectangle(S(g), outline=(0, 255, 0), width=3)
        for q in fire: dr.rectangle(S(q), outline=(255, 0, 0), width=3)
        dr.rectangle(S(p["box"]), outline=(255, 0, 255), width=5)
        t = Image.new("RGB", (480, 400), (30, 30, 30)); t.paste(im, (0, 0)); dt = ImageDraw.Draw(t)
        dt.text((4, 364), f"#{pid} {p['tier']} e{p['e84']:.2f} m{p['mine']:.2f} fire{fi:.2f}", fill=(255, 255, 0), font=font)
        tiles.append(t)
with open(f"{O}/{name}_review.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) + ["decision"]); wr.writeheader(); [wr.writerow(r | {"decision": ""}) for r in rows]
for k in range(0, len(tiles), 12):
    sh = Image.new("RGB", (480*4, 400*3), (0, 0, 0))
    for j, t in enumerate(tiles[k:k+12]): sh.paste(t, ((j % 4)*480, (j//4)*400))
    sh.save(f"{SD}/sheet_{k//12:03d}.jpg", quality=80)
print(name, len(rows), "proposals,", (len(tiles)+11)//12, "sheets")
