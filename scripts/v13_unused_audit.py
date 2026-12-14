"""Audit images that sit in old dataset folders (v10/v11/v12 + rollbacks/drafts) but were never in any final train list.
Writes NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/unused_audit.tsv: name, source path, split, n_boxes, classes, problem.  (user 2026-12-04: check labels, add only useful)"""
import os, glob, collections, sys
S = sys.argv[1]  # missall.txt
names = [l.strip() for l in open(S) if l.strip()]
roots = ["NH44_trainings/23_classes/v12_yolo11n_e84_on_board/7_datasets/dataset_23cls_v12"] + sorted(glob.glob("datasets/dataset_23cls_v1[01]")) + sorted(glob.glob("rollback_copies/*")) + sorted(glob.glob("datasets/_draft_*"))
out = open("NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/unused_audit.tsv", "w"); out.write("name\timg\tsplit\tnbox\tclasses\tproblem\n")
cnt = collections.Counter()
for nm in names:
    hit = None
    for r in roots:
        for sp in ("train", "val", "test"):
            p = f"{r}/images/{sp}/{nm}"
            if os.path.exists(p): hit = (r, sp, p); break
        if hit: break
    if not hit: out.write(f"{nm}\t\t\t\t\tno_file\n"); cnt["no_file"] += 1; continue
    r, sp, p = hit; lb = f"{r}/labels/{sp}/{os.path.splitext(nm)[0]}.txt"
    prob = ""; cls = []; nb = 0
    if not os.path.exists(lb): prob = "no_label"
    else:
        for ln in open(lb):
            t = ln.split()
            if not t: continue
            try:
                c = int(t[0]); x, y, w, h = map(float, t[1:5])
            except Exception: prob = "bad_line"; break
            if len(t) != 5 or not 0 <= c <= 22 or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1): prob = "bad_box"; break
            cls.append(c); nb += 1
        if not prob and nb == 0: prob = "empty"
    if nm.startswith("aug_"): prob = prob or "aug_copy"
    out.write(f"{nm}\t{p}\t{sp}\t{nb}\t{','.join(map(str,sorted(set(cls))))}\t{prob or 'ok'}\n"); cnt[prob or "ok"] += 1
print(cnt)
