"""v13 round 3 (2026-12-04, user: "collect more and check labels correctly" for vehicle_fire / road_debris / fallen_pole).
YouTube news / dashcam videos -> still frames. Frames are only CANDIDATES: weak_collect3.py checks every one with Qwen + e84,
and every kept photo is then eye-checked on sheets.
Per query: yt-dlp search (ytsearchN), videos 8 s .. 15 min, video only <= 720p. One frame every STEP s, a frame is skipped when
its dHash is within 10 bits of a frame already taken from the same video, at most CAP frames per video. The video file is deleted.
Output: NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/yt/<class>/images/<videoid>_<sec>.jpg (longest side <= 1280), yt/<class>/videos.tsv, yt/YT_DONE.
Usage: python3 -u NH44_trainings/23_classes/v13_yolo11n/scripts/yt_frames.py [class ...]   (from 1_ROAD_HAZARD_23cls/)"""
import glob, os, subprocess, sys
import numpy as np
from PIL import Image

O = "NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/yt"; STEP, CAP, N = 3, 20, 25
Q = {"vehicle_fire": ["car fire highway", "car on fire road dashcam", "bus fire road", "bus catches fire india", "truck fire highway", "lorry fire national highway",
                      "car catches fire india road", "car fire news india", "scooter fire road", "bike catches fire road", "electric scooter fire road",
                      "tanker fire highway", "car fire parking street", "burning car street riot", "car fire traffic jam", "car engine fire roadside",
                      "auto rickshaw fire", "ev car fire road", "car fire flyover", "car fire toll plaza"],
     "road_debris": ["debris on highway dashcam", "tire on highway dashcam", "load falls off truck highway", "cargo spill highway", "objects falling from truck dashcam",
                     "road debris hit dashcam", "mattress on highway", "ladder on highway dashcam", "tyre in middle of road", "rocks on road dashcam",
                     "stones on road after landslide", "spilled load road india", "bricks fell from truck road", "lost load motorway", "debris on road after accident"],
     "fallen_pole": ["electric pole fell on road", "fallen electric pole road", "utility pole down street", "power pole fallen storm road", "electric pole collapsed road india",
                     "cyclone electric poles fallen", "storm power lines down street", "pole fell on car", "leaning electric pole road", "broken utility pole street",
                     "electric pole uprooted rain", "hurricane downed power poles", "typhoon fallen poles street", "power line down road blocked", "truck hits electric pole"]}

def dh(im):
    px = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
    return int(sum(1 << i for i, v in enumerate((px[:, :-1] > px[:, 1:]).flatten()) if v))

seen = set()
for c in Q:
    for t in glob.glob(f"{O}/{c}/videos.tsv"): seen |= {l.split("\t")[0] for l in open(t)}
ONLY = sys.argv[1:] or list(Q)  # e.g. road_debris fallen_pole: a second process for those classes (2026-12-04, 5 pm deadline)
for c, qs in Q.items():
    if c not in ONLY: continue
    os.makedirs(f"{O}/{c}/images", exist_ok=True); tsv = open(f"{O}/{c}/videos.tsv", "a")
    for q in qs:
        try:
            ls = subprocess.run(["yt-dlp", "--flat-playlist", "--print", "%(id)s\t%(duration)s\t%(title)s", f"ytsearch{N}:{q}"],
                                capture_output=True, text=True, timeout=300).stdout.splitlines()
        except Exception as e: print("search fail", q, e, flush=True); continue
        for l in ls:
            p = l.split("\t")
            if len(p) < 3 or p[0] in seen: continue
            vid, dur, title = p[0], p[1], p[2]; seen.add(vid)
            try: dur = float(dur)
            except ValueError: continue
            if not 8 <= dur <= 900: continue
            tmp = f"{O}/_tmp_{vid}.mp4"
            try:
                subprocess.run(["yt-dlp", "-q", "--no-warnings", "-f", "bv*[height<=720][ext=mp4]/bv*[height<=720]/b[height<=720]", "-o", tmp, f"https://www.youtube.com/watch?v={vid}"],
                               timeout=600, capture_output=True)
                fs = glob.glob(f"{O}/_tmp_{vid}*")
                if not fs: tsv.write(f"{vid}\t{c}\t0\tno download\t{title}\n"); tsv.flush(); continue
                fd = f"{O}/_fr_{vid}"; os.makedirs(fd, exist_ok=True)
                subprocess.run(["ffmpeg", "-loglevel", "error", "-i", fs[0], "-vf", f"fps=1/{STEP}", "-q:v", "2", f"{fd}/%05d.jpg"], timeout=900)
                hs, n = [], 0
                for i, f in enumerate(sorted(glob.glob(f"{fd}/*.jpg"))):
                    if n >= CAP: break
                    im = Image.open(f).convert("RGB"); h = dh(im)
                    if any(bin(h ^ x).count("1") <= 10 for x in hs): continue
                    hs.append(h); im.thumbnail((1280, 1280)); im.save(f"{O}/{c}/images/{vid}_{i*STEP:05d}.jpg", quality=92); n += 1
                tsv.write(f"{vid}\t{c}\t{n}\t{q}\t{title}\n"); tsv.flush()
            except Exception as e:
                tsv.write(f"{vid}\t{c}\t0\terror {str(e)[:80]}\t{title}\n"); tsv.flush()
            finally:
                subprocess.run(f"rm -rf '{O}/_tmp_{vid}'* '{O}/_fr_{vid}'", shell=True)
        print(c, q, "frames so far", len(glob.glob(f"{O}/{c}/images/*.jpg")), flush=True)
if ONLY == list(Q): open(f"{O}/YT_DONE", "w").write("done\n"); print("YT DONE", flush=True)
