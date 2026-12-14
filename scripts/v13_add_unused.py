"""Add the old never-trained photos that passed the label check (NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/unused_labelcheck.tsv useful=1) to
datasets/23_classes_v13 images/train + labels/train as real copies (user 2026-12-04: "check the labels, if useful add them to v13").
They hold only common classes (car/person/plate/...) and were left out by the KEEP_COMMON=0.25 balance rule, so they are
listed in common_only_extra.txt and NOT in train.txt (v13 training mix stays as approved). Failed ones: unused_rejected.tsv."""
import os, shutil
X = "datasets/23_classes_v13"; add = rej = skip = 0
rows = [l.rstrip("\n").split("\t") for l in open("NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/unused_labelcheck.tsv")][1:]
ex = open(f"{X}/common_only_extra.txt", "w"); rj = open("NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/unused_rejected.tsv", "w")
for nm, img, lb, nb, miss, orph, u, mc in rows:
    if u != "1": rj.write(f"{nm}\tmissing={miss}\torphan={orph}\tmissing_classes={mc}\n"); rej += 1; continue
    di = f"{X}/images/train/{nm}"; dl = f"{X}/labels/train/{os.path.splitext(nm)[0]}.txt"
    if os.path.exists(di): skip += 1; continue
    shutil.copy2(img, di); shutil.copy2(lb, dl); ex.write(os.path.realpath(di) + "\n"); add += 1
print(f"added {add}, rejected {rej}, already there {skip}")
