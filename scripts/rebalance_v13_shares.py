"""2026-12-09 (user: "solve the problem now and resume the training now", no second training round).
Finding: every hazard class whose SHARE of an epoch fell from v12 to v13 got worse (hood_open -23% share, fallen_tree/pole,
vehicle_fire, accident -11%, rock/animal -25%); every class whose share rose improved (road_blocked, road_construction, pothole).
Fix inside the running v13 (resume reloads train.txt): no photo added or removed, only how often each photo is listed.
  v2 2026-12-10: ALL 23 classes >= v12 share, built from the original list (v1 hazard-only version cut bus to 0.70x v12 share)
  2. each hazard class gets share >= its v12 share, by listing photos that contain it one more time (max 4x per photo, 6x for classes with < 12k photos;
     testing-team 8x photos not raised further); photos of the class with the fewest other already-over-shared hazards first.
  3. trim: photos whose hazard classes are all far above v12 share lose a listing (keeps >= 1.10 x v12; road_blocked >= 1.6x, road_construction >= 1.3x), so epochs stay short
Usage: python3 NH44_trainings/23_classes/v13_yolo11n/scripts/rebalance_v13_shares.py [--do]   (from the NH44 folder)
Without --do: prints the new shares only. With --do: backs up train.txt and writes the new one."""
import collections, random, shutil, sys, os
random.seed(0)
D = "datasets/23_classes_v13"; BK = "NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/rebalance_2026-12-09"
N = ["animal","flood","pothole","clogged_drain","vehicle_in_flood","fallen_tree","fallen_pole","rock","road_debris","road_blocked","accident","hood_open","vehicle_fire","smoke","road_construction","person","bicycle","car","motorcycle","bus","truck","auto","license_plate"]
V12 = dict(zip(N, [18124,29062,28387,26600,34873,33745,29541,23802,20179,15054,45525,17015,42964,38459,20370,103222,16929,115593,20706,19822,48987,16930,39881])); T12 = 453430
K = len(N)  # v2 2026-12-10: all 23 classes (v1 protected only the 15 hazards -> bus/auto/bicycle/motorcycle/plate fell below v12 share)
SRC = f"{BK}/train_before_rebalance.txt"  # always start from the original v13 list
lines = [l.strip() for l in open(SRC) if l.strip()]
cnt = collections.Counter(lines); order = list(dict.fromkeys(lines))
info = {}
for p in cnt:
    lp = p.replace("/images/train/", "/labels/train/").rsplit(".", 1)[0] + ".txt"
    info[p] = {int(l.split()[0]) for l in open(lp) if l.strip()}
TEAM = lambda p: os.path.basename(p).startswith(("tfa_", "tfv_", "rep_", "tc23_"))
new = collections.Counter(cnt)
def exp(): 
    e = collections.Counter()
    for p, k in new.items():
        for c in info[p]: e[c] += k
    return e
target = {c: 1.00 * V12[N[c]] / T12 for c in range(K)}
pools = {c: [p for p in info if c in info[p] and not TEAM(p)] for c in range(K)}
for c in pools: random.shuffle(pools[c])
CAP = {c: (6 if len(pools[c]) < 15000 else 4) for c in range(K)}  # small classes (few photos) may be listed up to 6x
done = set()
for it in range(2000):
    e = exp(); tot = sum(new.values())
    deficit = {c: target[c] * tot - e[c] for c in range(K) if c not in done}
    if not deficit: break
    c = max(deficit, key=lambda k: deficit[k] / (target[k] * tot))
    if deficit[c] <= 0: break
    over = {k for k in range(K) if e[k] > target[k] * tot * 1.3}
    cand = sorted((p for p in pools[c] if new[p] < CAP[c]), key=lambda p: len(info[p] & over))
    if not cand: print("no more photos for", N[c]); done.add(c); continue
    for p in cand[:int(min(deficit[c], 2000)) + 1]: new[p] += 1
# 3. trim: photos whose hazard classes are ALL far above v12 share lose one listing (never below 1x, never below 1.25 x v12 share)
STRONG = {c: 1.10 for c in range(K)}; STRONG[9] = 1.6; STRONG[14] = 1.3; STRONG[15] = STRONG[17] = 1.03  # person/car are huge: keep them near v12 share  # road_blocked / road_construction keep more (weakest classes, v13 label fixes)
for it in range(200):
    e = exp(); tot = sum(new.values())
    big = {c for c in range(K) if e[c] / tot > STRONG[c] * V12[N[c]] / T12 + 0.003}
    cand = [p for p in new if info[p] and info[p] <= big and new[p] > 1 and not TEAM(p)]
    if not big or not cand: break
    random.shuffle(cand)
    room = min(e[c] - STRONG[c] * V12[N[c]] / T12 * tot for c in big)
    for p in cand[:int(max(200, min(room, 3000)))]: new[p] -= 1
e = exp(); tot = sum(new.values()); e0 = collections.Counter(); tot0 = sum(cnt.values())
for p, k in cnt.items():
    for c in info[p]: e0[c] += k
print(f"entries {tot0} -> {tot} ({tot/tot0-1:+.1%})")
for c in range(K): print(f"{N[c]:18} share v12 {V12[N[c]]/T12:6.2%}  v13 now {e0[c]/tot0:6.2%}  -> new {e[c]/tot:6.2%}  ({'OK' if e[c]/tot >= V12[N[c]]/T12 else 'LOW'})")
if "--do" in sys.argv:
    os.makedirs(BK, exist_ok=True); shutil.copy2(f"{D}/train.txt", f"{BK}/train_rebalance_v1_hazards_only.txt")
    out = []
    for p in order: out += [p] * new[p]
    random.shuffle(out); open(f"{D}/train.txt", "w").write("\n".join(out) + "\n")
    print("written", len(out), "lines; v1 list kept as", f"{BK}/train_rebalance_v1_hazards_only.txt")
