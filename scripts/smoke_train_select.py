"""v13 smoke step 3: choose train smoke additions automatically (rule calibrated on the 293 hand-checked val proposals, 2026-12-03):
 image has NO smoke label yet, image mean brightness >= 70 (night = 12% right), Qwen p_smoke >= 0.8, tier agree/mine_only (e84_only = 41% right).
Usage: python3 smoke_train_select.py <vlm.json> <out.tsv> [val_review.csv to report precision]"""
import json, sys, csv
from PIL import Image, ImageStat
v = json.load(open(sys.argv[1])); out = open(sys.argv[2], "w"); n = imgs = 0; keep_files = set()
def ok(f, x, p):
    if x["gt"] or p["tier"] == "e84_only" or p.get("p_smoke", 0) < 0.8: return False
    return True
bright = {}
for f, x in v.items():
    ps = [p for p in x["props"] if ok(f, x, p)]
    if not ps: continue
    if f not in bright: bright[f] = ImageStat.Stat(Image.open(f).convert("L")).mean[0]
    if bright[f] < 70: continue
    imgs += 1
    for p in ps:
        x1, y1, x2, y2 = [min(1, max(0, c)) for c in p["box"]]
        out.write(f"{f}\t13 {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}\t{p['tier']}\t{p.get('p_smoke')}\n"); n += 1
print("selected", n, "boxes in", imgs, "images")
if len(sys.argv) > 3:
    sel = {}
    for l in open(sys.argv[2]): f, line, *_ = l.rstrip("\n").split("\t"); sel.setdefault(f, []).append(list(map(float, line.split()[1:])))
    good = tot = 0
    for r in csv.DictReader(open(sys.argv[3])):
        b = list(map(float, r["box"].split())); c = [(b[0]+b[2])/2, (b[1]+b[3])/2]
        if any(abs(s[0]-c[0]) < 1e-3 and abs(s[1]-c[1]) < 1e-3 for s in sel.get(r["file"], [])): tot += 1; good += r["decision"] == "accept"
    print(f"check vs hand decisions: {good}/{tot} = {good/max(tot,1):.0%} correct")
