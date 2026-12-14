"""Alert-level score (how the testing team judges): per class, on the fixed test set,
 hit  = images that contain the class AND the model puts >=1 box of that class anywhere (conf 0.25)
 false= images WITHOUT the class where the model puts a box of that class.
Usage: python3 image_level.py <weights> <name>  -> NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/image_level_<name>.json"""
import glob, json, os, sys, collections
from ultralytics import YOLO
w, name = sys.argv[1], sys.argv[2]; D = "datasets/23_classes_v13"  # was v12; test split identical (2026-12-04)
fs = sorted(glob.glob(f"{D}/images/test/*")); m = YOLO(w); N = m.names
has = collections.Counter(); hit = collections.Counter(); fa = collections.Counter(); neg = collections.Counter()
for i in range(0, len(fs), 16):
    for f, r in zip(fs[i:i+16], m.predict(fs[i:i+16], imgsz=960, conf=0.25, device=0, half=True, verbose=False)):
        p = f"{D}/labels/test/{os.path.basename(f).rsplit('.',1)[0]}.txt"
        g = {int(l.split()[0]) for l in open(p) if l.strip()} if os.path.exists(p) else set()
        pr = {int(c) for c in r.boxes.cls.tolist()}
        for c in range(15):
            if c in g: has[c] += 1; hit[c] += c in pr
            else: neg[c] += 1; fa[c] += c in pr
R = {N[c]: dict(images=has[c], found=round(hit[c] / max(has[c], 1), 3), false_alarm_images=fa[c], false_rate=round(fa[c] / max(neg[c], 1), 4)) for c in range(15)}
json.dump(R, open(f"NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/image_level_{name}.json", "w"), indent=1)
for k, v in R.items(): print(f"{k:18s} {v}")
