"""dHash (64-bit, same as weak_collect.dh) of every v12 train image + val + test, so new downloads that are already in
our data (Roboflow sets used in v11/v12, re-uploads) are dropped. Output: NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/all_dhash.npy (uint64).
Usage: python3 NH44_trainings/23_classes/v13_yolo11n/scripts/train_dhash.py   (from 1_ROAD_HAZARD_23cls/)"""
import glob, os
from multiprocessing import Pool
import numpy as np
from PIL import Image
V12 = os.path.realpath("datasets/dataset_23cls_v12")
def dh(p):
    try:
        px = np.asarray(Image.open(p).convert("L").resize((9, 8)), dtype=np.int16)
        return int(sum(1 << i for i, v in enumerate((px[:, :-1] > px[:, 1:]).flatten()) if v))
    except Exception: return None
if __name__ == "__main__":
    fs = list(dict.fromkeys(l.strip() for l in open(f"{V12}/train.txt") if l.strip()))
    fs += glob.glob(f"{V12}/images/val/*") + glob.glob(f"{V12}/images/test/*")
    with Pool(14) as pool: hs = pool.map(dh, fs, chunksize=256)
    a = np.array([h for h in hs if h is not None], dtype=np.uint64)
    np.save("NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/all_dhash.npy", a); print("hashes", len(a), "of", len(fs))
