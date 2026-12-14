"""v13 training watch (2026-12-03, user: "not just blindly train"): every checkpoint epochN.pt (save_period 5) and last.pt at the end
is scored against v12 e84 on the gates, so a bad run is seen after hours, not after 83 h:
  test_old        fixed test (13,441 images, unchanged labels)                 v12 e84 0.716
  test_corrected  fixed test + label completion + eye-checked smoke             v12 e84 0.739
  proof_honest    testing-team proof set without the 22 report screenshots that v13 trains on   v12 e84 0.563
  team_report     125 testing-team report screenshots, strict pass (NH44_trainings/23_classes/v13_yolo11n/scripts/team_report_gate.py)  v12 e84 91/125, goal 125
  alert           per hazard class: share of test images where the class is flagged (conf 0.25), v12 e84 in image_level_v12_e84.json
  per-class AP    on test_old: classes more than 0.02 below v12 e84 are listed
Output: NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/v13_gates.csv (one row per checkpoint) and v13_gates.txt (readable).
Usage: python3 NH44_trainings/23_classes/v13_yolo11n/scripts/gate_monitor.py <run dir>   (runs until <run dir>/weights/last.pt is final and V13_TRAIN_DONE exists)"""
import csv, glob, json, os, re, sys, time
from ultralytics import YOLO
RUN = sys.argv[1]; O = "NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep"; T = f"{O}/v13_gates.csv"
DS = {"test_old": "datasets/23_classes_v13/data.yaml",  # v13 test split == v12 test (same 13,441 images and labels, checked 2026-12-04)
      "test_corrected": "datasets/23_classes_v13/gates/test_corrected/data.yaml", "proof_honest": "datasets/23_classes_v13/gates/proof_honest/data.yaml"}
REF = {"test_old": 0.716, "test_corrected": 0.739, "proof_honest": 0.5628, "team_report": 91}
V12PC = json.load(open(f"{O}/smoke/score_smokefix.json"))["v12_e84_old"]["per_class"]
V12PC_COR = json.load(open(f"{O}/v12_e84_per_class_test_corrected.json"))  # 2026-12-09: per-class reference on the corrected test (old test misses smoke boxes)
V12AL = json.load(open(f"{O}/image_level_v12_e84.json"))
if not os.path.exists(T):  # v12 e84 reference row (proof_honest = proof set without the 22 report screenshots now in train)
    with open(T, "w", newline="") as fh:
        w0 = csv.writer(fh); w0.writerow(["ckpt", "test_old", "test_corrected", "proof_honest", "class_drops", "alert_found_avg", "alert_weak", "team_report", "beats_v12_all"])
        w0.writerow(["v12_e84_reference", 0.7159, 0.7391, 0.5628, "", 0.883, "road_blocked:0.60 road_construction:0.76 smoke:0.82 fallen_tree:0.85 vehicle_fire:0.87 road_debris:0.91", 91, ""])
done = {r["ckpt"] for r in csv.DictReader(open(T))} if os.path.exists(T) else set()
def score(w, tag):
    row = {"ckpt": tag}; m = YOLO(w)
    for k, d in DS.items():
        split = "test"
        r = m.val(data=d, split=split, imgsz=960, batch=4, device=0, plots=False, verbose=False, project=f"{O}/gates", name=f"{tag}_{k}", exist_ok=True)
        row[k] = round(float(r.box.map50), 4)
        if k == "test_old":
            pc = {r.names[int(c)]: float(r.box.class_result(i)[2]) for i, c in enumerate(r.ap_class_index)}
            row["class_drops"] = " ".join(f"{c}:{pc.get(c,0):.3f}<{v:.3f}" for c, v in V12PC.items() if pc.get(c, 0) < v - 0.02)
        if k == "test_corrected":
            pc = {r.names[int(c)]: float(r.box.class_result(i)[2]) for i, c in enumerate(r.ap_class_index)}
            row["class_drops_corrected"] = " ".join(f"{c}:{pc.get(c,0):.3f}<{v:.3f}" for c, v in V12PC_COR.items() if pc.get(c, 0) < v - 0.02)
    os.system(f'python3 NH44_trainings/23_classes/v13_yolo11n/scripts/image_level.py "{w}" v13_{tag} > /dev/null 2>&1')
    al = json.load(open(f"{O}/image_level_v13_{tag}.json"))
    row["alert_found_avg"] = round(sum(v["found"] for v in al.values()) / len(al), 3)
    row["alert_weak"] = " ".join(f"{c}:{al[c]['found']:.2f}({V12AL[c]['found']:.2f})" for c in ("road_blocked", "road_construction", "smoke", "fallen_tree", "vehicle_fire", "road_debris"))
    tr = os.popen(f'python3 NH44_trainings/23_classes/v13_yolo11n/scripts/team_report_gate.py "{w}" v13_{tag} 2>/dev/null | tail -1').read()
    row["team_report"] = int(re.search(r"pass (\d+)/", tr).group(1)) if "pass" in tr else -1
    row["beats_v12_all"] = all(row.get(k, -1) >= REF[k] for k in REF) and not row["class_drops_corrected"]  # 2026-12-09: judged on corrected labels; class_drops (old labels) kept for info
    return row
while True:
    cks = sorted(glob.glob(f"{RUN}/weights/epoch*.pt"), key=lambda p: int(re.findall(r"epoch(\d+)", p)[0]))
    final = os.path.exists(f"{O}/V13_TRAIN_DONE")
    todo = [(p, os.path.basename(p)[:-3]) for p in cks if os.path.basename(p)[:-3] not in done]
    if final: todo += [(f"{RUN}/weights/{n}.pt", n) for n in ("best", "last") if n not in done and os.path.exists(f"{RUN}/weights/{n}.pt")]
    for p, tag in todo:
        time.sleep(30)  # let the trainer finish writing the file
        try: row = score(p, tag)
        except Exception as e:  # 2026-12-07: GPU shared with other jobs -> out of memory killed the monitor; now retry next round
            print(f"{time.ctime()} {tag} scoring failed ({type(e).__name__}: {str(e)[:120]}), retry in 5 min", flush=True)
            import torch, gc; gc.collect(); torch.cuda.empty_cache(); continue
        done.add(tag); new = not os.path.exists(T)
        with open(T, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row) if new else next(csv.reader(open(T))), extrasaction="ignore"); (w.writeheader() if new else None); w.writerow(row)
        rows = list(csv.DictReader(open(T)))
        L = ["v13 gates per checkpoint (v12 e84: test_old 0.716, test_corrected 0.739, proof_honest 0.563, alert avg 0.883, team report 91/125; goal 125/125)", ""]
        for r in rows: L.append(" | ".join(f"{k}={v}" for k, v in r.items()))
        open(f"{O}/v13_gates.txt", "w").write("\n".join(L) + "\n"); print(row, flush=True)
    if final and not todo: break
    time.sleep(300)
