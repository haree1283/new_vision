"""v13 step 1b (2026-12-03): Qwen2.5-VL checks each proposed smoke box (crop with 20% context): is it really smoke?
Usage: python3 smoke_vlm_check.py <proposals.json> <out.json>   (adds 'p_smoke' to every proposal). Run from 1_ROAD_HAZARD_23cls/."""
import json, os, sys
sys.path.insert(0, "scripts/collect")
from harvest_v9 import Judge
from PIL import Image
Q = ("Is most of this picture SMOKE: a grey, black or white smoke cloud, plume or haze coming from something burning or from a vehicle? "
     "Answer no if it is mainly flames or fire glow, sky clouds, fog, mist, steam, a wall, the road surface or a vehicle.")
def crop(im, b, pad=0.2):
    W, H = im.size; x1, y1, x2, y2 = b[0] * W, b[1] * H, b[2] * W, b[3] * H; w, h = max(x2 - x1, 16), max(y2 - y1, 16)
    return im.crop((max(0, x1 - pad * w), max(0, y1 - pad * h), min(W, x2 + pad * w), min(H, y2 + pad * h)))
src, dst = sys.argv[1], sys.argv[2]; d = json.load(open(src)); j = Judge(); n = 0
done = json.load(open(dst)) if os.path.exists(dst) else {}
for f, v in d.items():
    if f in done: d[f] = done[f]; continue
    if v["props"]:
        im = Image.open(f).convert("RGB"); ps = j.ask([crop(im, p["box"]) for p in v["props"]], Q)
        for p, s in zip(v["props"], ps): p["p_smoke"] = round(s, 3)
    done[f] = v; n += 1
    if n % 500 == 0: json.dump(done, open(dst, "w")); print(n, len(d), flush=True)
json.dump(done, open(dst, "w")); print("done", len(done))
