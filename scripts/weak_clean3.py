"""Apply the eye check to round-3 photos (NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final3), 2026-12-04.
1. every photo listed in final3/eye_drops.tsv (<photo name>\t<reason>) is MOVED to final3_dropped/eye_<reason>/ (not deleted)
2. YouTube: at most 4 frames per video (evenly spread over the frames left), the rest moved to final3_dropped/video_cap/
3. writes final3/clean_report.txt.  When every photo has been on a sheet: touch final3/WEAK_REVIEWED (then build_v13.py takes final3).
Usage: python3 NH44_trainings/23_classes/v13_yolo11n/scripts/weak_clean3.py   (from 1_ROAD_HAZARD_23cls/; safe to run again)"""
import collections, csv, glob, os, shutil
F = "NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final3"; D = "NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final3_dropped"; cnt = collections.Counter()
def move(p, why):
    for sub, q in (("images", p), ("labels", p.replace("/images/", "/labels/")[:-4] + ".txt")):
        os.makedirs(f"{D}/{why}/{sub}", exist_ok=True)
        if os.path.exists(q): shutil.move(q, f"{D}/{why}/{sub}/")
    cnt[why] += 1
where = {os.path.basename(p)[:-4]: p for p in glob.glob(f"{F}/*/images/*.jpg")}
if os.path.exists(f"{F}/eye_drops.tsv"):
    for l in open(f"{F}/eye_drops.tsv"):
        if not l.strip() or l.startswith("#"): continue
        n, why = l.rstrip("\n").split("\t")[:2]
        if n in where: move(where.pop(n), f"eye_{why}")
vid = {}
for r in csv.reader(open(f"{F}/progress.tsv"), delimiter="\t"):
    if r[3] == "yt" and r[2].startswith("kept"): vid[r[2].split(":")[-1]] = os.path.basename(r[0]).rsplit("_", 1)[0]
by = collections.defaultdict(list)
for n in sorted(where):
    if n in vid: by[vid[n]].append(n)
for v, ns in by.items():
    if len(ns) <= 4: continue
    keep = {ns[round(i * (len(ns) - 1) / 3)] for i in range(4)}
    for n in ns:
        if n not in keep: move(where.pop(n), "video_cap")
per = collections.Counter(p.split("/")[-3] for p in glob.glob(f"{F}/*/images/*.jpg"))
R = ["round-3 photos after the eye check", *[f"  {c:14s} {per[c]}" for c in ("vehicle_fire", "road_debris", "fallen_pole")], "", *[f"moved {k}: {n}" for k, n in sorted(cnt.items())]]
open(f"{F}/clean_report.txt", "a").write("\n".join(R) + "\n\n"); print("\n".join(R))
