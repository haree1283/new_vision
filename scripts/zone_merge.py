"""Zone rule for road_construction (14) and road_blocked (9): boxes of the same class that touch or lie within GAP of each other
are merged into one box (their union) = one box per work zone / blockage. Used to test whether these classes are weak because
of mixed labelling styles (one zone box vs one box per cone/barrier).
merge(lines) -> lines ; CLI: python3 zone_merge.py <src label dir> <dst label dir>"""
import glob, os, sys
GAP = 0.05; MAXA = 0.5; CLS = {"9", "14"}  # MAXA: never merge into a box larger than half the image (mosaic tiles, already-large zone boxes)
def merge(lines):
    keep, boxes = [], {}
    for l in lines:
        p = l.split()
        if p and p[0] in CLS:
            x, y, w, h = map(float, p[1:5]); boxes.setdefault(p[0], []).append([x - w/2, y - h/2, x + w/2, y + h/2])
        elif l.strip(): keep.append(l.strip())
    for c, bs in boxes.items():
        changed = True
        while changed:
            changed = False
            for i in range(len(bs)):
                for j in range(i + 1, len(bs)):
                    a, b = bs[i], bs[j]
                    u = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    if a[0] - GAP <= b[2] and b[0] - GAP <= a[2] and a[1] - GAP <= b[3] and b[1] - GAP <= a[3] and (u[2] - u[0]) * (u[3] - u[1]) <= MAXA:
                        bs[i] = u; del bs[j]; changed = True; break
                if changed: break
        for b in bs: keep.append(f"{c} {(b[0]+b[2])/2:.6f} {(b[1]+b[3])/2:.6f} {b[2]-b[0]:.6f} {b[3]-b[1]:.6f}")
    return keep
if __name__ == "__main__":
    s, d = sys.argv[1], sys.argv[2]; os.makedirs(d, exist_ok=True)
    for f in glob.glob(f"{s}/*.txt"):
        L = merge([l for l in open(f)]); open(f"{d}/{os.path.basename(f)}", "w").write("\n".join(L) + ("\n" if L else ""))
