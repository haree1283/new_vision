"""Add the eye-checked v13 negatives (neg_collect.py + eye check) to datasets/23_classes_v13 as real copies (no links).
Skips every photo in final/eye_drops.tsv. train.txt: hard negatives (v12 e84 raised a false alarm on them) 2x, the rest 1x.
Appends a section to BUILD_REPORT.txt and checks that every train.txt line has an image and a label.
Usage (from the NH44 folder): python3 NH44_trainings/23_classes/v13_yolo11n/scripts/neg_add.py [--do]"""
import collections, csv, glob, os, shutil, sys, time
NH = os.getcwd(); DS = f"{NH}/datasets/23_classes_v13"
F = "NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_negatives/final"
DO = "--do" in sys.argv
drops = {r[0] for r in csv.reader(open(f"{F}/eye_drops.tsv"), delimiter="\t") if r} if os.path.exists(f"{F}/eye_drops.tsv") else set()
fk ={r[0] for r in csv.reader(open(f"{F}/fakes.tsv"), delimiter="\t") if r and float(r[3]) >= 0.25}
done = {l.strip() for l in open(f"{DS}/train.txt")}
n = collections.Counter(); lines = []
for p in sorted(glob.glob(f"{F}/*/images/*.jpg")):
    name = os.path.basename(p)[:-4]; t = name.split("_", 1)[1].rsplit("_", 1)[0]
    if name in drops: n[t, "dropped by eye"] += 1; continue
    if not os.path.exists(f"{F}/{t}/EYE_OK"): n[t, "not eye-checked, skipped"] += 1; continue  # only groups I eye-checked go in
    di, dl = f"{DS}/images/train/{name}.jpg", f"{DS}/labels/train/{name}.txt"
    if di in done: n[t, "already in"] += 1; continue
    assert not os.path.exists(di), di
    k = 2 if name in fk else 1
    n[t, "hard (2x)" if k == 2 else "easy (1x)"] += 1; lines += [di] * k
    if DO:
        shutil.copy2(p, di); shutil.copy2(p.replace("/images/", "/labels/")[:-4] + ".txt", dl)
rep = [f"\nv13 negatives (look-alike photos, no hazard box) added {time.strftime('%F %T')}" + ("" if DO else "  [DRY RUN]")]
for t in sorted({t for t, _ in n}):
    rep.append(f"  {t:24s} " + ", ".join(f"{k} {n[t, k]}" for k in ("hard (2x)", "easy (1x)", "dropped by eye", "not eye-checked, skipped") if n[t, k]))
rep.append(f"  photos added {sum(v for (t, k), v in n.items() if k in ('hard (2x)', 'easy (1x)'))}, train.txt lines added {len(lines)}")
if DO:
    with open(f"{DS}/train.txt", "a") as o: o.write("".join(l + "\n" for l in lines))
    allp = [l.strip() for l in open(f"{DS}/train.txt") if l.strip()]; u = set(allp)
    bad = [p for p in u if not os.path.isfile(p) or not os.path.isfile(p.replace("/images/", "/labels/")[:-4] + ".txt")]
    rep.append(f"  train.txt now {len(allp)} lines, {len(u)} unique photos, missing image/label {len(bad)}")
    with open(f"{DS}/BUILD_REPORT.txt", "a") as o: o.write("\n".join(rep) + "\n")
print("\n".join(rep))
