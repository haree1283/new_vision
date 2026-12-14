"""Train YOLO11n (23 classes) with the v13 settings on any machine, using paths inside this repo.

Same hyperparameters as scripts/train_v13.sh (the run on the training PC), without its absolute paths.
Run scripts/setup_dataset.sh once before the first training.

Examples (from the repo root):
  python3 scripts/train.py --start v12                 # repeat v13 exactly: fine-tune v12 epoch 84, 100 epochs
  python3 scripts/train.py --start v13 --epochs 20     # keep improving v13 (weights/last.pt)
  python3 scripts/train.py --weights my.pt --batch 8   # any start model, smaller batch for an 8-12 GB GPU
  python3 scripts/train.py --resume runs/v13_newpc     # continue a run of THIS machine after a crash
Results: runs/<name>/ (results.csv, weights/best.pt, last.pt, epochN.pt every 5 epochs).
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
START = {
    "v12": REPO / "weights" / "v12_yolo11n_23cls_960.pt",  # v12 epoch 84, the model on the board; v13 started here
    "v13": REPO / "weights" / "last.pt",                    # v13 at epoch 96
}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--start", choices=START, default="v12", help="start model (default v12 = repeat v13 exactly)")
ap.add_argument("--weights", help="start from this .pt instead of --start")
ap.add_argument("--data", default=str(REPO / "datasets" / "23_classes_v13" / "data.yaml"))
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--batch", type=int, default=16, help="16 as on the training PC; 8 if CUDA runs out of memory")
ap.add_argument("--device", default="0", help="GPU id, e.g. 0 or 0,1; 'cpu' only for a smoke test")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--name", default="v13_newpc", help="run folder under runs/")
ap.add_argument("--resume", metavar="RUN_DIR", help="resume runs/<name> from its weights/last.pt")
a = ap.parse_args()

from ultralytics import YOLO  # imported after argparse so --help works without ultralytics

if a.resume:
    last = Path(a.resume) / "weights" / "last.pt"
    if not last.exists():
        sys.exit(f"ERROR: {last} not found")
    YOLO(str(last)).train(resume=True)
    sys.exit(0)

start = Path(a.weights) if a.weights else START[a.start]
if not start.exists():
    sys.exit(f"ERROR: start model {start} not found")
data = Path(a.data)
if not data.exists():
    sys.exit(f"ERROR: {data} not found. Copy the dataset and run scripts/setup_dataset.sh first (TRAINING.md).")
if "VISION IQ" in data.read_text() and not Path("/home/nikhil/VISION IQ").exists():
    sys.exit("ERROR: data.yaml still points to the training PC. Run: bash scripts/setup_dataset.sh")

print(f"start model: {start}\ndata: {data}\nepochs {a.epochs}, batch {a.batch}, device {a.device}\n")
YOLO(str(start)).train(
    data=str(data), epochs=a.epochs, imgsz=960, batch=a.batch, device=a.device, workers=a.workers,
    optimizer="SGD", lr0=0.0005, lrf=0.1, momentum=0.937, weight_decay=0.0005,   # SGD explicitly: optimizer=auto ignores lr0
    warmup_epochs=1, close_mosaic=20, patience=a.epochs + 1, seed=0, deterministic=True,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1, scale=0.5, fliplr=0.5, mosaic=1.0,
    amp=True, save_period=5, project=str(REPO / "runs"), name=a.name, exist_ok=True,
)
