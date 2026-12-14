# Train on a new machine

Clone the repo, copy the dataset in, fix its paths once, then train with the same settings as v13.
All commands run from the repo root (`new_vision/`).

## What you need

| Item | Where it comes from |
|---|---|
| NVIDIA GPU with CUDA (16 GB for batch 16; 8 GB with `--batch 8`) | the new machine |
| Python 3.10+ and Ultralytics 8.4.211 (the training PC used PyTorch 2.12) | `pip`, step 1 |
| This repo, including the start models in `weights/` | `git clone`, step 2 |
| Dataset `23_classes_v13`, 64 GB: `images/`, `labels/`, `train.txt`, `data.yaml`, `gates/` | copied from the training PC, step 3 |

Training PC dataset folder:
`/home/nikhil/VISION IQ/NH44_Traffic_Monitoring_and_Incident_Detection_Complete_Project_Flow/datasets/23_classes_v13`

## 1. Python environment

```bash
python3 -m venv venv && source venv/bin/activate
pip install ultralytics==8.4.211
python3 -c "import torch; print(torch.cuda.is_available())"   # must print True
```

## 2. Clone

```bash
git clone git@github.com:haree1283/new_vision.git
cd new_vision
```

## 3. Copy the dataset into `datasets/`

From the training PC (or with a USB drive), into `new_vision/datasets/23_classes_v13`:

```bash
rsync -a --info=progress2 \
  "/home/nikhil/VISION IQ/NH44_Traffic_Monitoring_and_Incident_Detection_Complete_Project_Flow/datasets/23_classes_v13" \
  USER@NEW_PC:~/new_vision/datasets/
```

`datasets/` is in `.gitignore`: it is never committed.

## 4. Fix the dataset paths (once)

`train.txt` and the `data.yaml` files hold absolute paths of the training PC. This rewrites them to the new folder
(a backup `train.txt.orig` is kept) and checks that the images are found:

```bash
bash scripts/setup_dataset.sh
```

It ends with `OK` and the image counts: about 615k train lines, 27,514 val and 13,441 test images.

## 5. Train

Pick the start model:

| Option | Command | When |
|---|---|---|
| Repeat v13 exactly | `python3 scripts/train.py --start v12` | Reproduce v13 from v12 epoch 84, 100 epochs (~83 h on the training PC) |
| Improve v13 | `python3 scripts/train.py --start v13 --epochs 20` | Continue from v13 epoch 96 (`weights/last.pt`) |
| Any model | `python3 scripts/train.py --weights path/to/model.pt` | Another start point |

Run it in the background so it survives a closed terminal:

```bash
nohup python3 scripts/train.py --start v12 > train.log 2>&1 &
tail -f train.log
```

- `--batch 8` if you get `CUDA out of memory`.
- `--name myrun` to keep runs apart (default `v13_newpc`).
- Results go to `runs/<name>/`: `results.csv` per epoch, `weights/best.pt`, `last.pt`, and `epochN.pt` every 5 epochs.
- Settings are those of `scripts/train_v13.sh`: 960 px, SGD, lr0 0.0005, mosaic off for the last 20 epochs.

Do **not** use `resume=True` on `weights/last.pt` from the repo: it holds the training PC's paths and fails.

### After a crash or reboot

```bash
nohup python3 scripts/train.py --resume runs/v13_newpc >> train.log 2>&1 &
```

## 6. Check the gates

v13 only replaces v12 on the board if it beats v12 epoch 84 on every gate:

```bash
python3 scripts/check_gates.py runs/v13_newpc/weights/best.pt
```

| Gate (mAP50) | v12 epoch 84 | v13 epoch 95 |
|---|---|---|
| Fixed test | 0.716 | 0.725 |
| Corrected test | 0.739 | 0.756 |
| Proof set (team photos) | 0.563 | 0.559 |

The result is also saved next to the model as `best.gates.json`. The team-screenshot and alert-rate gates
(`team_report_gate.py`, `image_level.py`) still use training-PC paths.

## 7. Export for the Rubik Pi and push

```bash
python3 -c "from ultralytics import YOLO; YOLO('runs/v13_newpc/weights/best.pt').export(format='onnx', imgsz=960)"
cp runs/v13_newpc/weights/best.pt runs/v13_newpc/weights/last.pt weights/
git add weights/ && git commit -m "Retrained v13 on new PC" && git push
```

## New files for this process

| File | What it does |
|---|---|
| `scripts/setup_dataset.sh` | Rewrites the dataset's absolute paths to the new folder and checks the images exist |
| `scripts/train.py` | v13 training settings with repo-relative paths; `--start v12/v13`, `--resume` |
| `scripts/check_gates.py` | Fixed test, corrected test and proof set mAP50 vs v12 epoch 84 |
| `weights/v12_yolo11n_23cls_960.pt` | v12 epoch 84, the start model for `--start v12` (5.6 MB) |

The older scripts in `scripts/` (`train_v13.sh`, `resume_v13.sh`, `gate_monitor.py`, ...) are the record of the run
on the training PC and still use its absolute paths.
