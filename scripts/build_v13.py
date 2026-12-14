# 2026-12-04: DO NOT RE-RUN. Its sources (v12 dataset, raw downloads) were deleted after v13 became one self-contained folder of real copies. v13 is the base for the next fine-tune.
"""Build datasets/23_classes_v13 (2026-12-03): v12 + every fix in NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/V13_ALL_GAPS.md. v12 is NOT modified.
Images are per-file symlinks to the real files (no copies; disk is 90 % full); labels are new files.
Train labels = v12 train labels (already incl. the 6 team-screenshot fixes, backups in NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/labelfix/backup)
  - road_debris boxes removed on litter/garbage-dump sources (GARBAGE)                       [gap C]
  + label completion (NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/label_completion_e84_teacher/train/added.tsv); truck only if e84_conf >= 0.5    [gap E]
  + smoke additions (NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/smoke/train_smoke_selected.tsv)                             [gap D]
  + screen-photo copies (NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_screen_photos)                                              [gap F]
Val  = v12 val + label completion (same truck rule) + eye-checked smoke (smoke_added_val.tsv).
Test = v12 test, unchanged (gate numbers stay comparable; corrected-test drafts are scored separately).
Balance [gap B]: target exposure per class = max(v11, v12 exposure) x BOOST; repeats per image = max(base, needed),
  needed = target_c / n_images_c for the classes in the image (fraction rounded by a fixed random draw), CAP 8;
  base = 8 for the testing team's own photos (tfa_, tfv_, rep_, tc23_), 2 for screen-photo copies, else 1. No image removed.
Zone rule: road_blocked / road_construction boxes that touch are merged (one box per zone) in train and val [weak-class fix].
New real photos: NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final/<tag> (NH44_trainings/23_classes/v13_yolo11n/scripts/weak_collect.py), base repeat 2.
Report: datasets/23_classes_v13/BUILD_REPORT.txt.  Usage: python3 NH44_trainings/23_classes/v13_yolo11n/scripts/build_v13.py   (from 1_ROAD_HAZARD_23cls/)"""
import collections, csv, glob, math, os, random, shutil, sys, yaml
sys.path.insert(0, 'NH44_trainings/23_classes/v13_yolo11n/scripts'); from new_vision.new_vision.scripts.zone_merge import merge as zone_merge
random.seed(13)
V12 = os.path.realpath("datasets/dataset_23cls_v12"); X = "datasets/23_classes_v13"
N = yaml.safe_load(open(f"{V12}/data.yaml"))["names"]; N = [N[i] for i in range(23)]; ID = {n: i for i, n in enumerate(N)}
GARBAGE = ("wk_illegal-dumping", "wk_garbage-dumping", "wk_garbage-collector", "wk_garbage-r4fmq")
TEAM = ("tfa_", "tfv_", "rep_", "tc23_")
BOOST = {9: 1.4, 8: 1.3, 13: 1.4, 14: 1.3, 2: 1.2, 12: 1.2, 16: 1.2, 10: 1.2, 3: 1.2, 6: 1.2, 5: 1.1, 4: 1.1}
SKIP = {15, 17, 20, 22}  # person/car/truck/plate are everywhere; they never raise repeats
CAP = 8
EXPO_V11 = {}; EXPO_V12 = {}
for l in open("NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/exposure_v11_v12.txt").read().splitlines()[2:]:
    p = l.split(); EXPO_V11[ID[p[0]]] = int(p[1]); EXPO_V12[ID[p[0]]] = int(p[2])

def read(p): return [l.strip() for l in open(p) if l.strip()] if os.path.exists(p) else []
def completion(split):
    add = collections.defaultdict(list); n = collections.Counter(); skipped = 0
    for r in csv.DictReader(open(f"NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/label_completion_e84_teacher/{split}/added.tsv"), delimiter="\t"):
        if r["class"] == "truck" and float(r["e84_conf"]) < 0.5: skipped += 1; continue
        add[r["image"].rsplit(".", 1)[0]].append(f"{ID[r['class']]} {r['x']} {r['y']} {r['w']} {r['h']}"); n[r["class"]] += 1
    return add, n, skipped

if os.path.exists(X): shutil.rmtree(X)
for s in ("train", "val", "test"): os.makedirs(f"{X}/images/{s}"); os.makedirs(f"{X}/labels/{s}")
R = ["dataset_23cls_v13 build report (2026-12-03)", ""]

# ---------------- train
order = list(dict.fromkeys(l.strip() for l in open(f"{V12}/train.txt") if l.strip()))
comp, compn, comp_skip = completion("train")
smoke = collections.defaultdict(list)
for l in open("NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/smoke/train_smoke_selected.tsv"):
    f, line, *_ = l.rstrip("\n").split("\t"); smoke[os.path.basename(f).rsplit(".", 1)[0]].append(line)
cnt = collections.Counter(); cls = {}; paths = []
for p in order:
    real = os.path.realpath(p); b = os.path.basename(p); st = b.rsplit(".", 1)[0]
    L = read(os.path.realpath(f"{V12}/labels/train/{st}.txt"))
    if b.startswith(GARBAGE):
        k = sum(l.startswith("8 ") for l in L); L = [l for l in L if not l.startswith("8 ")]; cnt["road_debris boxes removed (garbage/litter)"] += k
        cnt["garbage/litter photos kept"] += 1
    if st in comp: L += comp[st]; cnt["completion boxes added"] += len(comp[st])
    if st in smoke: L += smoke[st]; cnt["smoke boxes added"] += len(smoke[st])
    if any(l.startswith(("9 ", "14 ")) for l in L):
        n0 = len(L); L = zone_merge(L); cnt["road_blocked/construction boxes merged into zones (zone rule)"] += n0 - len(L)
    os.symlink(real, f"{X}/images/train/{b}"); open(f"{X}/labels/train/{st}.txt", "w").write("\n".join(L) + ("\n" if L else ""))
    q = os.path.abspath(f"{X}/images/train/{b}"); paths.append(q); cls[q] = {int(l.split()[0]) for l in L}
# round 3 (2026-12-04, vehicle_fire / road_debris / fallen_pole, NH44_trainings/23_classes/v13_yolo11n/scripts/weak_collect3.py): only after every photo is eye-checked
R3 = sorted(glob.glob("NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final3/*/images/*.jpg")) if os.path.exists("NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final3/WEAK_REVIEWED") else []
for f in sorted(glob.glob("NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final/*/images/*.jpg")) + R3:
    b = os.path.basename(f); st = b[:-4]; L = read(f.replace("/images/", "/labels/")[:-4] + ".txt")
    os.symlink(os.path.realpath(f), f"{X}/images/train/{b}"); open(f"{X}/labels/train/{st}.txt", "w").write("\n".join(L) + ("\n" if L else ""))
    q = os.path.abspath(f"{X}/images/train/{b}"); paths.append(q); cls[q] = {int(l.split()[0]) for l in L}; cnt["new verified weak-class photos"] += 1
for f in sorted(glob.glob("NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_screen_photos/images/*.jpg")):
    b = os.path.basename(f); st = b[:-4]; L = read(f"NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_screen_photos/labels/{st}.txt")
    os.symlink(os.path.realpath(f), f"{X}/images/train/{b}"); open(f"{X}/labels/train/{st}.txt", "w").write("\n".join(L) + ("\n" if L else ""))
    q = os.path.abspath(f"{X}/images/train/{b}"); paths.append(q); cls[q] = {int(l.split()[0]) for l in L}; cnt["screen-photo copies added"] += 1
# the 22 testing-team report screenshots that v12 held out (user 2026-12-03: "we should not miss one image in the testing team
# report images") -> into train like the other 103 (base repeat 8). Labels from the proof set, eye-checked; one wrong box removed.
HELD_FIX = {"rep_hood_open_03382": lambda L: [l for l in L if not l.startswith("11 0.300929")]}  # 2nd hood_open box on the car's back half
import json
for x in json.load(open("NH44_trainings/23_classes/v12_yolo11n_e84_on_board/checks_and_monitoring/v7_vs_v12_reports/judged.json")):
    if not x["held"]: continue
    f = glob.glob(f"datasets/proof_v12_testing_team/images/*/{x['stem']}.*")[0]; b = os.path.basename(f); st = b.rsplit(".", 1)[0]
    L = read(glob.glob(f"datasets/proof_v12_testing_team/labels/*/{st}.txt")[0]); L = HELD_FIX.get(st, lambda L: L)(L)
    if any(l.startswith(("9 ", "14 ")) for l in L): L = zone_merge(L)
    os.symlink(os.path.realpath(f), f"{X}/images/train/{b}"); open(f"{X}/labels/train/{st}.txt", "w").write("\n".join(L) + ("\n" if L else ""))
    q = os.path.abspath(f"{X}/images/train/{b}"); paths.append(q); cls[q] = {int(l.split()[0]) for l in L}; cnt["team report screenshots held out by v12, now in train"] += 1
R += [f"train unique images: v12 {len(order)} -> v13 {len(paths)} (none removed)"] + [f"  {k}: {v}" for k, v in cnt.items()]
R += [f"  completion per class: {dict(compn)}; truck boxes skipped (e84 < 0.5): {comp_skip}", ""]

# ---------------- balance
nimg = collections.Counter(c for q in paths for c in cls[q])
target = {c: max(EXPO_V11[c], EXPO_V12[c]) * BOOST.get(c, 1.0) for c in range(23)}
def base(q):
    b = os.path.basename(q)
    return 8 if b.startswith(TEAM) else 2 if b.startswith(("scr_", "v13w_", "v13x_")) else 1
u = {q: random.random() for q in paths}
def reps(scale):
    r = {}
    for q in paths:
        need = max((target[c] * scale / nimg[c] for c in cls[q] if c not in SKIP and nimg[c]), default=1.0)
        r[q] = min(CAP, max(base(q), math.floor(need) + (1 if u[q] < need - math.floor(need) else 0)))
    return r
rep = reps(1.0)
expo = collections.Counter()
for q, k in rep.items():
    for c in cls[q]: expo[c] += k
with open(f"{X}/train.txt", "w") as fh:
    for q in paths: fh.write((q + "\n") * rep[q])
tot = sum(rep.values())
R += [f"balance: train.txt entries {tot} (v12: 453430), est. 100 epochs ~{tot * 4.87e-3 * 100 / 3600:.0f} h", "",
      f"{'class':18s}{'images':>8s}{'v11 expo':>10s}{'v12 expo':>10s}{'target':>9s}{'v13 expo':>10s}{'v13/max':>8s}"]
for c in range(23):
    m = max(EXPO_V11[c], EXPO_V12[c]); R.append(f"{N[c]:18s}{nimg[c]:8d}{EXPO_V11[c]:10d}{EXPO_V12[c]:10d}{target[c]:9.0f}{expo[c]:10d}{expo[c] / m:8.2f}")
R.append("")

# ---------------- val / test
comp_v, compn_v, _ = completion("val")
smoke_v = collections.defaultdict(list)
for l in open("NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/smoke/smoke_added_val.tsv"):
    b, line = l.rstrip("\n").split("\t"); smoke_v[b[:-4]].append(line)
for s in ("val", "test"):
    n_add = 0
    for f in glob.glob(f"{V12}/images/{s}/*"):
        b = os.path.basename(f); st = b.rsplit(".", 1)[0]; L = read(f"{V12}/labels/{s}/{st}.txt")
        if s == "val":
            L += comp_v.get(st, []) + smoke_v.get(st, []); n_add += len(comp_v.get(st, [])) + len(smoke_v.get(st, []))
            L = zone_merge(L) if any(l.startswith(("9 ", "14 ")) for l in L) else L
        os.symlink(os.path.realpath(f), f"{X}/images/{s}/{b}"); open(f"{X}/labels/{s}/{st}.txt", "w").write("\n".join(L) + ("\n" if L else ""))
    R.append(f"{s}: {len(glob.glob(f'{X}/images/{s}/*'))} images, boxes added {n_add}" + (" (test unchanged)" if s == "test" else ""))
yaml.safe_dump({"path": os.path.abspath(X), "train": "train.txt", "val": "images/val", "test": "images/test", "nc": 23,
                "names": dict(enumerate(N))}, open(f"{X}/data.yaml", "w"), sort_keys=False)
open(f"{X}/BUILD_REPORT.txt", "w").write("\n".join(R) + "\n"); print("\n".join(R))
