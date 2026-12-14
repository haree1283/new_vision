"""Score a model on the three mAP50 gates and compare with v12 epoch 84 (the model on the board).

Portable version of the mAP part of gate_monitor.py (no absolute paths). The team-screenshot and
alert-rate gates still need gate_monitor.py / team_report_gate.py on the training PC.

  python3 scripts/check_gates.py runs/v13_newpc/weights/best.pt
  python3 scripts/check_gates.py weights/best.pt --batch 8
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DS = REPO / "datasets" / "23_classes_v13"
GATES = {  # name: (data.yaml, split, v12 e84 mAP50)
    "fixed test": (DS / "data.yaml", "test", 0.716),
    "corrected test": (DS / "gates" / "test_corrected" / "data.yaml", "test", 0.739),
    "proof set (team photos)": (DS / "gates" / "proof_honest" / "data.yaml", "test", 0.5628),
}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("model")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--device", default="0")
a = ap.parse_args()

from ultralytics import YOLO

model = YOLO(a.model)
res, ok_all = {}, True
for name, (yaml, split, ref) in GATES.items():
    if not yaml.exists():
        print(f"skip {name}: {yaml} not found")
        continue
    m = model.val(data=str(yaml), split=split, imgsz=960, batch=a.batch, device=a.device, plots=False, verbose=False,
                  project=str(REPO / "runs" / "gates"), name=name.split()[0], exist_ok=True)
    v = round(float(m.box.map50), 4)
    ok = v >= ref
    ok_all &= ok
    res[name] = {"map50": v, "v12_e84": ref, "pass": ok}

print(f"\n{'gate':26s} {'model':>7s} {'v12 e84':>8s}")
for name, r in res.items():
    print(f"{name:26s} {r['map50']:7.3f} {r['v12_e84']:8.3f}  {'PASS' if r['pass'] else 'FAIL'}")
print("\nbeats v12 on all mAP gates" if ok_all and res else "\nNOT better than v12 on every gate: keep v12 on the board")
out = Path(a.model).with_suffix(".gates.json")
out.write_text(json.dumps(res, indent=1))
print(f"saved {out}")
