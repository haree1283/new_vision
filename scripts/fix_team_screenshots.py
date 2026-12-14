"""v13 (2026-12-03): hand fixes of training labels on 4 testing-team screenshots that the v7-vs-v12 PDF showed are wrong.
Applies to every copy of the same screenshot (same file content) in the v12 train labels. Old labels are backed up to
NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/labelfix/backup/ and every change is listed in NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/labelfix/team_screenshot_fixes.csv. Run from 1_ROAD_HAZARD_23cls/."""
import csv, hashlib, json, os, shutil
L = "datasets/dataset_23cls_v12/labels/train"; B = "NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/labelfix/backup"; os.makedirs(B, exist_ok=True)
items = json.load(open("NH44_trainings/23_classes/v12_yolo11n_e84_on_board/checks_and_monitoring/v7_vs_v12_reports/items.json"))
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
FIX = {  # PDF number: (what changes, function old_lines -> new_lines)
    35: ("burning car: 2x vehicle_in_flood -> 1x vehicle_fire (car and smoke boxes kept)",
         lambda ls: [l for l in ls if not l.startswith("4 ")] + ["12 0.480000 0.552000 0.160000 0.092000"]),
    90: ("jet-car exhaust flame is not smoke: smoke box removed", lambda ls: [l for l in ls if not l.startswith("13 ")]),
    107: ("light smoke/haze behind the tanker: smoke box added", lambda ls: ls + ["13 0.300000 0.590000 0.500000 0.230000"]),
    109: ("drag-car burnout smoke: smoke box added; drag car: car box added",
          lambda ls: ls + ["13 0.750000 0.500000 0.340000 0.200000", "17 0.375000 0.550000 0.590000 0.120000"]),
    104: ("barrier scene: 'truck' is a parked car -> car; cones+workers closing the lane -> road_blocked added",
          lambda ls: [("17" + l[2:]) if l.startswith("20 ") else l for l in ls] + ["9 0.560000 0.655000 0.120000 0.090000"]),
    118: ("aerial flood: vehicle_in_flood box is on a vehicle that is not in the water -> removed (flood kept)",
          lambda ls: [l for l in ls if not l.startswith("4 ")]),
}
rows = []
fr = list(csv.DictReader(open("/home/nikhil/VISION IQ/new classes/_v12_collect/frames/frames.csv")))
for i, (why, fn) in FIX.items():
    h = md5("/home/nikhil/VISION IQ/new classes/" + items[i]["file"])
    stems = set()
    for r in fr:
        if "report_screenshots" not in r["source"]: continue
        p = "/home/nikhil/VISION IQ/NH44_Traffic_Monitoring_and_Incident_Detection_Complete_Project_Flow/runs/v11_prep/" + r["source"].split("runs/v11_prep/")[1]
        if os.path.exists(p) and md5(p) == h: stems.add(os.path.splitext(os.path.basename(r["frame"]))[0])
    for st in sorted(stems):
        lp = f"{L}/{st}.txt"
        if not os.path.exists(lp): continue
        old = [l.strip() for l in open(lp) if l.strip()]
        if not os.path.exists(f"{B}/{st}.txt"): shutil.copy2(lp, f"{B}/{st}.txt")
        new = fn([l.strip() for l in open(f"{B}/{st}.txt") if l.strip()])  # always from the backup, so re-running is safe
        open(lp, "w").write("\n".join(new) + ("\n" if new else ""))
        rows.append([i, st, why, " | ".join(old), " | ".join(new)])
with open("NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/labelfix/team_screenshot_fixes.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["pdf_no", "stem", "change", "old", "new"]); w.writerows(rows)
for r in rows: print(r[0], r[1], "->", r[4])
