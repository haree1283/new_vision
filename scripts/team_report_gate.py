"""Team-report gate for v13 (user 2026-12-03: "we should not miss one image in the testing team report images").
All 125 testing-team report screenshots (judged.json), corrected labels from dataset_23cls_v13 train.
A screenshot PASSES when, at conf 0.25:
  - every hazard class (ids 0-14) in its labels is found: a box of that class with IoU >= 0.3 to a labelled box of that class
    (road_blocked / road_construction zones: IoU >= 0.1, zone boxes differ in extent), and
  - no wrong box: no hazard box of a class that is not in the labels, and no box that sits on a labelled object of
    another class (IoU >= 0.5, e.g. trolley -> truck, rock -> animal, car -> truck).
Output: NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/team_report_<name>.json (per screenshot) + one summary line.
Usage: python3 NH44_trainings/23_classes/v13_yolo11n/scripts/team_report_gate.py <weights> <name>   (from 1_ROAD_HAZARD_23cls/)"""
import glob, json, sys
from ultralytics import YOLO
W, NAME = sys.argv[1], sys.argv[2]; X = "datasets/23_classes_v13"
J = json.load(open("NH44_trainings/23_classes/v12_yolo11n_e84_on_board/checks_and_monitoring/v7_vs_v12_reports/judged.json"))
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)
def xyxy(l): c, x, y, w, h = l.split(); x, y, w, h = map(float, (x, y, w, h)); return int(c), [x-w/2, y-h/2, x+w/2, y+h/2]
m = YOLO(W); out = []
for it in J:
    img = glob.glob(f"{X}/images/train/{it['stem']}.*")[0]
    gt = [xyxy(l) for l in open(f"{X}/labels/train/{it['stem']}.txt") if l.strip()]
    r = m.predict(img, imgsz=960, conf=0.25, device=0, verbose=False)[0]
    pr = [(int(c), b) for c, b in zip(r.boxes.cls.tolist(), r.boxes.xyxyn.tolist())]
    need = {c for c, _ in gt if c < 15}; gcls = {c for c, _ in gt}
    miss = sorted(c for c in need if not any(pc == c and any(iou(pb, gb) >= (0.1 if c in (9, 14) else 0.3) for gc, gb in gt if gc == c) for pc, pb in pr))
    wrong = sorted({pc for pc, pb in pr if (pc < 15 and pc not in gcls) or
                    any(gc != pc and iou(pb, gb) >= 0.5 for gc, gb in gt) and not any(gc == pc and iou(pb, gb) >= 0.3 for gc, gb in gt)})
    out.append({"stem": it["stem"], "held_by_v12": it["held"], "missed": [r.names[c] for c in miss], "wrong": [r.names[c] for c in wrong],
                "pass": not miss and not wrong})
json.dump(out, open(f"NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/team_report_{NAME}.json", "w"), indent=1)
p = sum(o["pass"] for o in out); h = [o for o in out if o["held_by_v12"]]
print(f"{NAME}: team report pass {p}/{len(out)} (the 22 v12 held out: {sum(o['pass'] for o in h)}/22), "
      f"missed {sum(bool(o['missed']) for o in out)}, wrong {sum(bool(o['wrong']) for o in out)}")
