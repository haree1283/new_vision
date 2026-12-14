"""Per-class training exposure (box-images per epoch, counting repeats in train.txt) for v11 vs v12. -> NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/exposure_v11_v12.txt"""
import collections, os, yaml
N = yaml.safe_load(open("datasets/dataset_23cls_v12/data.yaml"))["names"]
def expo(ds):
    c = collections.Counter(); cache = {}
    for l in open(f"datasets/{ds}/train.txt"):
        p = l.strip()
        if not p: continue
        if p not in cache:
            lp = p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            cache[p] = {int(x.split()[0]) for x in open(lp) if x.strip()} if os.path.exists(lp) else set()
        for k in cache[p]: c[k] += 1
    return c, len(cache)
a, na = expo("dataset_23cls_v11"); b, nb = expo("dataset_23cls_v12")
L = [f"unique train images: v11 {na}, v12 {nb}", f"{'class':18s}{'v11':>9s}{'v12':>9s}{'v12/v11':>9s}"]
for i in range(23): L.append(f"{N[i]:18s}{a[i]:9d}{b[i]:9d}{b[i]/max(a[i],1):9.2f}")
open("NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/exposure_v11_v12.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
