"""v13 smoke fix step 2 (2026-12-03): take the eye-checked smoke proposals (NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/smoke/<split>_review.csv, decision=accept)
 -> NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/smoke/smoke_added_<split>.tsv  (file, yolo line)
 -> draft datasets (v12 dataset is NOT touched; images = per-file symlinks, labels = copies):
      datasets/_draft_smokefix_<split>/            = v12 labels + accepted smoke
      datasets/_draft_completed_smokefix_<split>/  = label-completion draft (if it exists) + accepted smoke
 -> for test: scores v8 / v11 / v12_e84 on old, smokefix, completed+smokefix  -> NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/smoke/score_smokefix.{json,txt}
Usage: python3 NH44_trainings/23_classes/v13_yolo11n/scripts/smoke_apply_score.py <split> [--no-score]   (run from 1_ROAD_HAZARD_23cls/)"""
import csv, glob, json, os, shutil, sys, yaml
split = sys.argv[1]; S = "NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/smoke"; D = "datasets/dataset_23cls_v12"
NAMES = yaml.safe_load(open(f"{D}/data.yaml"))["names"]; NAMES = [NAMES[i] for i in range(len(NAMES))]
add = {}
for r in csv.DictReader(open(f"{S}/{split}_review.csv")):
    if r["decision"] != "accept": continue
    x1, y1, x2, y2 = map(float, r["box"].split()); x1, y1, x2, y2 = max(0, x1), max(0, y1), min(1, x2), min(1, y2)
    add.setdefault(os.path.basename(r["file"]).rsplit(".", 1)[0] + ".txt", []).append(f"13 {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}")
with open(f"{S}/smoke_added_{split}.tsv", "w") as f:
    for k, v in sorted(add.items()):
        for l in v: f.write(f"{k}\t{l}\n")
print(split, sum(map(len, add.values())), "smoke boxes in", len(add), "images")
def build(X, base_labels):
    if os.path.exists(X): shutil.rmtree(X)
    os.makedirs(f"{X}/images/{split}"); os.makedirs(f"{X}/labels/{split}")
    for p in glob.glob(f"{D}/images/{split}/*"): os.symlink(os.path.abspath(p), f"{X}/images/{split}/{os.path.basename(p)}")
    for p in glob.glob(f"{base_labels}/*.txt"):
        b = os.path.basename(p); t = open(p).read()
        if b in add: t = t + ("" if t.endswith("\n") or not t else "\n") + "\n".join(add[b]) + "\n"
        open(f"{X}/labels/{split}/{b}", "w").write(t)
    for b in add:
        if not os.path.exists(f"{X}/labels/{split}/{b}"): open(f"{X}/labels/{split}/{b}", "w").write("\n".join(add[b]) + "\n")
    yaml.safe_dump({"path": os.path.abspath(X), "train": f"images/{split}", "val": f"images/{split}", "test": f"images/{split}",
                    "nc": len(NAMES), "names": dict(enumerate(NAMES))}, open(f"{X}/data.yaml", "w"))
    return f"{X}/data.yaml"
sets = {"old": f"{D}/data.yaml", "smokefix": build(f"datasets/_draft_smokefix_{split}", f"{D}/labels/{split}")}
if os.path.isdir(f"datasets/_draft_completed_{split}/labels/{split}"):
    sets["completed+smoke"] = build(f"datasets/_draft_completed_smokefix_{split}", f"datasets/_draft_completed_{split}/labels/{split}")
print("draft sets:", sets)
if split == "test" and "--no-score" not in sys.argv:
    from ultralytics import YOLO
    TR = "TRAININGS"
    M = {"v8": f"{TR}/v08_yolo11n_23cls/1_weights_pt/v8_yolo11n_23cls_960.pt", "v11": f"{TR}/v11_yolo11n_23cls/1_weights_pt/v11_yolo11n_23cls_960.pt",
         "v12_e84": f"{TR}/v12_yolo11n_23cls/1_weights_pt/v12_yolo11n_23cls_960.pt"}
    J = f"{S}/score_smokefix.json"; R = json.load(open(J)) if os.path.exists(J) else {}
    for n, w in M.items():
        for t, data in sets.items():
            if f"{n}_{t}" in R: continue
            r = YOLO(w).val(data=data, split="test", imgsz=960, batch=8, device=0, workers=4, plots=False, verbose=False, project=f"{S}/val", name=f"{n}_{t}", exist_ok=True)
            R[f"{n}_{t}"] = {"mAP50": round(float(r.box.map50), 4), "smoke_P": round(float(r.box.class_result(list(r.ap_class_index).index(13))[0]), 4),
                             "smoke_R": round(float(r.box.class_result(list(r.ap_class_index).index(13))[1]), 4),
                             "per_class": {r.names[int(c)]: round(float(r.box.class_result(i)[2]), 4) for i, c in enumerate(r.ap_class_index)}}
            json.dump(R, open(J, "w"), indent=1); print(n, t, R[f"{n}_{t}"]["mAP50"], "smoke", R[f"{n}_{t}"]["per_class"]["smoke"], flush=True)
    cols = [(n, t) for n in M for t in sets]
    L = [f"{'':14s}" + "".join(f"{n+' '+t:>22s}" for n, t in cols), f"{'mAP50':14s}" + "".join(f"{R[f'{n}_{t}']['mAP50']:22.3f}" for n, t in cols)]
    for c in NAMES: L.append(f"{c:14s}" + "".join(f"{R[f'{n}_{t}']['per_class'].get(c, 0):22.3f}" for n, t in cols))
    L.append(f"{'smoke P/R':14s}" + "".join(f"{R[f'{n}_{t}']['smoke_P']:>14.3f}/{R[f'{n}_{t}']['smoke_R']:.3f}" for n, t in cols))
    open(f"{S}/score_smokefix.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
