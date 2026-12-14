"""Make datasets/23_classes_v13 one self-contained dataset folder with REAL, independent image files
(user 2026-12-04: "keep v13 as single dataset ... all the images in one folder with v13" and "don't use hardlink,
create full complete v13 dataset").
build_v13.py makes images/<split>/ as symlinks into source folders (v12 dataset, raw/v13_screen, v13_weak/final*, ...).
Here every symlink AND every hard link (link count > 1) is replaced by a full byte copy (copy to tmp, then os.replace),
so v13 shares nothing with any other folder and old datasets can be deleted safely.
File names and paths do not change, so data.yaml / train.txt / test scripts stay valid. Safe to run again (resumable).
Needs ~58 GB free. Usage: python3 NH44_trainings/23_classes/v13_yolo11n/scripts/v13_make_selfcontained.py   (from 1_ROAD_HAZARD_23cls/)"""
import os, sys, shutil
X = "datasets/23_classes_v13/images"; n = bad = 0
for s in ("train", "val", "test"):
    for e in os.scandir(f"{X}/{s}"):
        if e.name.endswith(".cp_tmp"): os.remove(e.path); continue
        if e.is_symlink():
            t = os.path.realpath(e.path)
            if not os.path.isfile(t): bad += 1; print("BROKEN", e.path, flush=True); continue
        elif e.stat().st_nlink > 1: t = e.path
        else: continue
        tmp = e.path + ".cp_tmp"
        shutil.copy2(t, tmp); os.replace(tmp, e.path); n += 1
        if n % 25000 == 0: print(n, "copied", flush=True)
left = sum(1 for s in ("train", "val", "test") for e in os.scandir(f"{X}/{s}") if e.is_symlink() or e.stat().st_nlink > 1)
print(f"copied {n}, broken {bad}, symlinks/hardlinks left {left}"); sys.exit(1 if bad or left else 0)
