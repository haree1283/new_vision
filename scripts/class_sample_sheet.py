"""Sample sheet: 12 images of <class_id> from files matching a name prefix in a split, boxes of that class drawn.
Usage: python3 class_sample_sheet.py <split> <class_id> <prefix|ALL> <out.jpg> [seed]"""
import glob, os, random, sys
from PIL import Image, ImageDraw
split, cid, pre, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]; random.seed(int(sys.argv[5]) if len(sys.argv) > 5 else 0)
L = f"datasets/dataset_23cls_v12/labels/{split}"
fs = [f for f in glob.glob(f"{L}/*.txt") if (pre == "ALL" or os.path.basename(f).startswith(pre)) and any(l.split()[:1] == [cid] for l in open(f))]
random.shuffle(fs); sh = Image.new("RGB", (1920, 1080))
for j, f in enumerate(fs[:12]):
    b = os.path.basename(f)[:-4]; ims = glob.glob(f"datasets/dataset_23cls_v12/images/{split}/{b}.*")
    if not ims: continue
    im = Image.open(ims[0]).convert("RGB"); im.thumbnail((480, 360)); w, h = im.size; d = ImageDraw.Draw(im)
    for l in open(f):
        s = l.split()
        if s[:1] == [cid]: x, y, bw, bh = map(float, s[1:5]); d.rectangle([(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h], outline=(255, 0, 255), width=4)
    sh.paste(im, ((j % 4) * 480, (j // 4) * 360))
sh.save(out, quality=80); print(len(fs), "files")
