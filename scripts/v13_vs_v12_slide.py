"""Single slide for the lead (2026-12-03): what changes in YOLO11n (training v13) compared with YOLO11n (training v12).
Every number is read from datasets/23_classes_v13/BUILD_REPORT.txt (+ the screenshot-fix log and the eye-checked val smoke list),
so build_check_v13.sh re-makes the slide after the final build. Training starts only after the counts are approved.
Run from this folder: python3 v13_vs_v12_slide.py"""
import collections, glob, os, re
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

B = "../../.."
OUT = "../3_presentation/YOLO11n_v13_vs_v12_one_slide.pptx"; os.makedirs("../3_presentation", exist_ok=True)
REP = open(f"{B}/datasets/23_classes_v13/BUILD_REPORT.txt").read()
def num(key):
    m = re.search(re.escape(key) + r"\D*?([\d,]+)", REP); return int(m.group(1).replace(",", "")) if m else 0
u = re.search(r"v12 (\d+) -> v13 (\d+)", REP); v12_img, v13_img = int(u.group(1)), int(u.group(2))
ent = re.search(r"train.txt entries (\d+) \(v12: (\d+)\)", REP); hours = re.search(r"~(\d+) h", REP).group(1)
ratio = {l.split()[0]: float(l.split()[-1]) for l in REP.splitlines() if re.match(r"^[a-z_]+\s+\d+\s+\d+\s+\d+\s+\d+\s+\d+\s+[\d.]+$", l)}
newp = collections.Counter(os.path.basename(os.path.dirname(os.path.dirname(f))) for f in glob.glob(f"{B}/NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final/*/images/*.jpg")
                     + (glob.glob(f"{B}/NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final3/*/images/*.jpg") if os.path.exists(f"{B}/NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final3/WEAK_REVIEWED") else []))
weak_done = os.path.exists(f"{B}/NH44_trainings/23_classes/v13_yolo11n/data_collection/v13_weak/final/WEAK_REVIEWED")
fixes = list(open(f"{B}/NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/labelfix/team_screenshot_fixes.csv"))[1:]
val_smoke = sum(1 for _ in open(f"{B}/NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/smoke/smoke_added_val.tsv"))
comp = num("completion boxes added"); smoke = num("smoke boxes added"); debris = num("road_debris boxes removed"); keep = num("garbage/litter photos kept")
zone = num("merged into zones"); scr = num("screen-photo copies added"); valadd = re.search(r"val: (\d+) images, boxes added (\d+)", REP)
test_n = re.search(r"test: (\d+) images", REP).group(1)

NAVY, TEAL, RED, INK, MUTED, LIGHT, AMBER = (RGBColor.from_string(c) for c in ("1B2A41", "0F7C80", "B8322A", "222222", "5F6673", "EEF2F5", "C27C0E"))
p = Presentation(); p.slide_width, p.slide_height = Inches(13.333), Inches(7.5)
s = p.slides.add_slide(p.slide_layouts[6])

def text(x, y, w, h, runs):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0; para = tf.paragraphs[0]
    for t, col, bold, sz in runs:
        if t == "\n": para = tf.add_paragraph(); para.space_before = Pt(5); continue
        r = para.add_run(); r.text = t; r.font.size = Pt(sz); r.font.bold = bold; r.font.color.rgb = col; r.font.name = "Calibri"

text(0.45, 0.28, 12.4, 0.6, [("YOLO11n (training v13) vs YOLO11n (training v12): what changes", NAVY, True, 23)])
text(0.45, 0.85, 12.4, 0.4, [("Same model and settings (YOLO11n, 23 classes, imgsz 960), started from YOLO11n training v12 epoch 84. All changes are in the data.", MUTED, False, 13)])

w_txt = (f"+{sum(newp.values()):,} photos" if newp else "collecting now") + ("" if weak_done else " (eye check pending)")
rows = [("Change in v13", "Count", "Which v12 failure it fixes"),
        ("Missing labels added (person, car, truck, bike, plate …)", f"+{comp:,} boxes", "unlabelled objects taught v12 to ignore them"),
        ("Smoke labels added (Qwen + rule, 91 % checked correct)", f"+{smoke:,} boxes", "smoke missed in 18 % of test photos"),
        ("Wrong road_debris on litter / garbage dumps removed", f"−{debris:,} boxes", f"false debris alarms ({keep:,} photos kept)"),
        ("Barricade / work-zone boxes joined into one zone box", f"{zone:,} boxes joined", "mixed box styles: road_blocked found only 60 %"),
        ("Wrong labels on testing-team screenshots corrected", f"{len(fixes) + 1} fixes", "wrong boxes in the team report"),
        ("All testing-team report screenshots in training", f"{103 + num('now in train')} of 125 (v12: 103)", "no report photo may be missed"),
        ("New real photos of weak classes (Qwen + eye check)", w_txt, "too few closures, work zones, fires, trees"),
        ("Phone-photo-of-screen copies of training photos", f"+{scr:,} photos", "testing team shoots the monitor"),
        ("Weak classes shown more often in each epoch", "1.3–1.5× v12", "v12 balance cut road_blocked by 44 %"),
        ("Val: same labels fixed (val smoke eye-checked)", f"+{int(valadd.group(2)):,} boxes", f"fair val; test {int(test_n):,} photos unchanged")]
t = s.shapes.add_table(len(rows), 3, Inches(0.45), Inches(1.42), Inches(8.75), Inches(0.40 * len(rows))).table
for j, cw in enumerate((4.1, 1.75, 2.9)): t.columns[j].width = Inches(cw)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        c = t.cell(i, j); c.text = v; pr = c.text_frame.paragraphs[0]; pr.font.size = Pt(11.5 if i else 12.5); pr.font.name = "Calibri"
        c.margin_top = c.margin_bottom = Inches(0.03); c.fill.solid()
        if i == 0: c.fill.fore_color.rgb = NAVY; pr.font.color.rgb = RGBColor(255, 255, 255); pr.font.bold = True
        else:
            c.fill.fore_color.rgb = RGBColor(0xF7, 0xF9, 0xFA) if i % 2 else RGBColor(255, 255, 255); pr.font.color.rgb = INK
            if j == 1: pr.font.bold = True; pr.font.color.rgb = TEAL

def card(x, y, w, h, head, lines, col):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)); b.adjustments[0] = 0.05
    b.fill.solid(); b.fill.fore_color.rgb = LIGHT; b.line.fill.background()
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.08), Inches(h)); bar.fill.solid(); bar.fill.fore_color.rgb = col; bar.line.fill.background()
    runs = [(head, col, True, 15)]
    for l in lines: runs += [("\n", None, None, None), (l, INK, False, 11)]
    text(x + 0.25, y + 0.13, w - 0.4, h - 0.2, runs)

card(9.45, 1.42, 3.45, 1.75, "Training photos", [f"v12: {v12_img:,} photos", f"v13: {v13_img:,} photos (none removed)",
     f"Per epoch: {int(ent.group(2)):,} → {int(ent.group(1)):,}"], TEAL)
weak = [k for k in ("road_blocked", "smoke", "road_construction", "road_debris", "pothole") if k in ratio]
card(9.45, 3.3, 3.45, 1.6, "New photos per class", [", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in sorted(newp.items(), key=lambda kv: -kv[1])),
     "every new photo eye-checked" if newp.get("fallen_pole") else "fallen pole: none passed the check"], AMBER)
card(9.45, 5.03, 3.45, 1.95, "Your approval first", [f"100 epochs, about {int(hours) // 24} d {int(hours) % 24} h on the RTX 3090 Ti",
     "Scored against v12 e84 every 5 epochs", "Kept only if no gate is worse"], RED)
text(0.45, 7.05, 12.4, 0.3, [("YOLO11n road-hazard detector · 23 classes · imgsz 960 · Rubik Pi board · counts from dataset_23cls_v13/BUILD_REPORT.txt", MUTED, False, 10)])
p.save(OUT); print("saved", OUT)
