"""Deck for the lead (2026-12-03): YOLO11n (training v13) - what was wrong in YOLO11n (training v12), what is fixed, how v13 is trained
and checked, and the honest road to 80 %. Numbers: NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep (image_level_v12_e84.json, score_smokefix.json, exposure_v11_v12.txt,
v13_gates.csv reference row), dataset_23cls_v13/BUILD_REPORT.txt, judged.json (v7_vs_v12 PDF).
Run from this folder: python3 v13_fixes_deck.py"""
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt
import os

OUT = "../3_presentation/YOLO11n_v13_fixes_and_training_plan.pptx"; os.makedirs("../3_presentation", exist_ok=True)
NAVY, TEAL, GREY, RED, INK, MUTED, LIGHT, AMBER = (RGBColor.from_string(c) for c in ("1B2A41", "0F7C80", "9AA3AE", "B8322A", "222222", "5F6673", "EEF2F5", "C27C0E"))
p = Presentation(); p.slide_width, p.slide_height = Inches(13.333), Inches(7.5)


def slide(title, sub=None):
    s = p.slides.add_slide(p.slide_layouts[6])
    text(s, 0.5, 0.3, 12.3, 0.7, [(title, NAVY, True, 30)])
    if sub: text(s, 0.5, 0.98, 12.3, 0.4, [(sub, MUTED, False, 15)])
    text(s, 0.5, 7.05, 12.3, 0.3, [("YOLO11n road-hazard detector · 23 classes · imgsz 960 · Rubik Pi board", MUTED, False, 10)])
    return s


def text(s, x, y, w, h, runs, size=14):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    para = tf.paragraphs[0]
    for t, col, bold, sz in runs:
        if t == "\n": para = tf.add_paragraph(); para.space_before = Pt(6); continue
        r = para.add_run(); r.text = t; r.font.size = Pt(sz or size); r.font.bold = bold; r.font.color.rgb = col; r.font.name = "Calibri"
    return tb


def card(s, x, y, w, h, head, body, col=TEAL):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid(); b.fill.fore_color.rgb = LIGHT; b.line.fill.background(); b.adjustments[0] = 0.06
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.09), Inches(h)); bar.fill.solid(); bar.fill.fore_color.rgb = col; bar.line.fill.background()
    text(s, x + 0.25, y + 0.15, w - 0.4, 0.4, [(head, col, True, 17)])
    runs = []
    for i, line in enumerate(body):
        if i: runs.append(("\n", None, None, None))
        runs.append((line, INK, False, 13))
    text(s, x + 0.25, y + 0.62, w - 0.4, h - 0.7, runs)


def table(s, x, y, w, rows, widths, hl=None, size=13):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.38 * len(rows))).table
    for j, cw in enumerate(widths): t.columns[j].width = Inches(cw)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j); c.text = str(v); pr = c.text_frame.paragraphs[0]; pr.font.size = Pt(size); pr.font.name = "Calibri"
            c.margin_top = c.margin_bottom = Inches(0.03)
            if i == 0: c.fill.solid(); c.fill.fore_color.rgb = NAVY; pr.font.color.rgb = RGBColor(255, 255, 255); pr.font.bold = True
            else:
                c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0xF7, 0xF9, 0xFA) if i % 2 else RGBColor(255, 255, 255); pr.font.color.rgb = INK
                if hl and hl(i, j, v): pr.font.color.rgb = RED; pr.font.bold = True
    return t


# 1 title
s = p.slides.add_slide(p.slide_layouts[6])
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, p.slide_width, p.slide_height); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
text(s, 0.8, 2.2, 11.7, 1.0, [("YOLO11n (training v13)", RGBColor(255, 255, 255), True, 44)])
text(s, 0.8, 3.25, 11.7, 0.8, [("What was wrong in YOLO11n (training v12), what is fixed, and how v13 is trained and checked", RGBColor(0xCF, 0xE3, 0xE6), False, 22)])
text(s, 0.8, 4.4, 11.7, 0.5, [("Starts from YOLO11n training v12 epoch 84 (sent to the board 3 Dec).  YOLOv8n (training v7) shown where useful.", RGBColor(0xCF, 0xE3, 0xE6), False, 15)])
text(s, 0.8, 6.6, 11.7, 0.4, [("3 December 2026", RGBColor(0xCF, 0xE3, 0xE6), False, 13)])

# 2 where v12 fails
s = slide("Where YOLO11n (training v12) still fails", "Judged like the testing team: is the hazard flagged anywhere in a test image that has it? (13,441 test photos, conf 0.25)")
cd = CategoryChartData()
cls = ["road_blocked", "road_construction", "smoke", "fallen_tree", "vehicle_fire", "fallen_pole", "accident", "road_debris", "pothole", "animal"]
val = [60, 76, 82, 85, 87, 88, 90, 91, 92, 95]
cd.categories = cls; cd.add_series("images where v12 finds the hazard", val)
ch = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.4), Inches(1.5), Inches(7.6), Inches(5.4), cd).chart
ch.has_legend = False; ch.has_title = False; ch.plots[0].gap_width = 45
ser = ch.series[0]; ser.format.fill.solid(); ser.format.fill.fore_color.rgb = TEAL
for i, v in enumerate(val):
    if v < 80: pt = ser.points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = RED
ser.data_labels.show_value = True; ser.data_labels.number_format = '0"%"'; ser.data_labels.number_format_is_linked = False
ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END; ser.data_labels.font.size = Pt(13); ser.data_labels.font.bold = True
ch.category_axis.reverse_order = True; ch.category_axis.tick_labels.font.size = Pt(13)
va = ch.value_axis; va.minimum_scale, va.maximum_scale = 0, 100; va.visible = False; va.major_gridlines.format.line.fill.background()
card(s, 8.3, 1.55, 4.6, 2.55, "Testing-team screenshots", ["99 of 125 right; 17 of 22 never-trained ones (77 %).",
     "Still wrong: smoke 0 of 4, roadblock at night, trolley called truck, jet exhaust called smoke, accidents, drains."], RED)
card(s, 8.3, 4.3, 4.6, 2.55, "Box score (mAP50)", ["Fixed test 71.6 %. Below 50 %: road_debris 37, road_blocked 42, smoke 44.",
     "For pothole and drains the hazard IS found (92-98 %); the low box score is box-size disagreement, not misses."], NAVY)
s.notes_slide.notes_text_frame.text = "Alert-level rates from NH44_trainings/23_classes/v13_yolo11n/scripts/image_level.py on v12 e84; screenshot numbers from the v7-vs-v12 testing-team PDF."

# 3 root causes
s = slide("Why training v12 is weak: 5 causes in the data", "Every cause was checked on samples by eye before fixing")
card(s, 0.5, 1.5, 6.1, 1.65, "1. Balance step cut the weak classes", ["v12 showed road_blocked 44 % less than v11, road_construction 37 %, pothole 33 %, bicycle 24 %, smoke 14 %."], RED)
card(s, 6.8, 1.5, 6.1, 1.65, "2. Wrong data taught as road_debris", ["v12 added 2,388 garbage-dump / footpath-litter photos as road_debris. Road debris = objects in the lane. Result: 80 false-alarm test images vs 19 right."], RED)
card(s, 0.5, 3.3, 6.1, 1.65, "3. Missing labels", ["Smoke not labelled in many fire photos (test had only 68 smoke boxes; 45 more were missing).",
                                                     "30,126 people / vehicles unlabelled in training."], RED)
card(s, 6.8, 3.3, 6.1, 1.65, "4. Mixed box style", ["road_blocked / road_construction: some sources box the whole zone, others each cone or barrier. The model gets opposite lessons."], RED)
card(s, 0.5, 5.1, 6.1, 1.75, "5. Board photos look different", ["The team photographs the HDMI screen: moire, glare, tilt, bezel. Almost no training photo looks like that."], RED)
card(s, 6.8, 5.1, 6.1, 1.75, "+ 6 wrong labels on team screenshots", ["Burning car labelled flood vehicle, jet exhaust labelled smoke, smoke unlabelled (2), barrier scene car labelled truck, dry vehicle labelled vehicle_in_flood."], AMBER)

# 4 fixes
s = slide("Fixes in the training v13 data", "No photo removed; every change logged with backups; v13 is a new dataset folder")
rows = [["Problem", "Fix in v13", "Size"],
        ["Team-screenshot labels wrong", "Corrected by hand (#35, #90, #104, #107, #109, #118)", "6 photos"],
        ["Garbage taught as road_debris", "Debris boxes removed, photos kept as 'no debris' examples", "5,893 boxes"],
        ["Smoke missing (train)", "Two smoke models + Qwen-7B check; rule calibrated on 350 hand-checked boxes (91 % right)", "+1,002 boxes"],
        ["Smoke missing (val / test)", "Every proposal checked by eye", "+114 / +45"],
        ["People / vehicles missing", "Label completion; truck only when v12 also agrees (drops rock / SUV as truck)", "+30,126 boxes"],
        ["Mixed zone / cone boxes", "One box per road_blocked / road_construction zone", "train + val"],
        ["Balance cut weak classes", "Every class >= its best of v11/v12; weak ones 1.2-1.5x; team photos 8x", "613k entries"],
        ["Board-screen look missing", "Copies rendered as 'photo of a monitor' (moire, glare, tilt, bezel)", "7,350 photos"]]
table(s, 0.5, 1.5, 12.3, rows, [3.2, 7.2, 1.9], size=13)

# 5 more data for weak classes
s = slide("More real photos for the weak classes", "Collected now; nothing enters training without passing every check below and an eye check")
card(s, 0.5, 1.5, 5.9, 5.3, "Being collected", [
    "road_blocked: road-closed barricades, police barricades, jersey barriers, closed lanes (incl. India)",
    "road_construction: road works, paving, digging, metro / flyover works",
    "fallen_tree, fallen_pole: storm and monsoon damage on roads",
    "smoke, vehicle_fire: burning and smoking vehicles on roads",
    "road_debris: objects IN the lane (tyres, cargo, car parts) - not litter",
    "Downloaded so far: 4,700+ photos, about 95 search terms still running"], TEAL)
card(s, 6.7, 1.5, 6.2, 5.3, "Checks for every new photo", [
    "1. Duplicate of an earlier download or of any val / test photo -> out (test stays fair)",
    "2. Qwen-7B: real ground-level road photo? (drawings, maps, aerial, text -> out)",
    "3. Boxes: YOLO11n v12 proposes, Qwen-7B confirms each box; if v12 finds nothing, Qwen draws it and a second question confirms",
    "4. Same zone-box rule as the cleaned training data",
    "5. Eye check of every review sheet; whole search terms with bad photos are dropped",
    "Watched for the team's mistakes: trolley as truck, rock as animal, exhaust / cloud as smoke, standing pole as fallen."], NAVY)

# 6 training plan
s = slide("How training v13 runs: not blind", "Starting point, settings and a check every 5 epochs against training v12")
card(s, 0.5, 1.5, 6.1, 2.6, "Start from YOLO11n v12, epoch 84", [
    "Same 23 classes; best so far on the team's own photos (proof set 60.2 %, screenshots 99/125).",
    "Fine-tuning keeps what v12 already does well while the cleaned data corrects its mistakes.",
    "Same settings as v12: imgsz 960, batch 16, lr 0.0005, 100 epochs (~83 h)."], TEAL)
card(s, 6.8, 1.5, 6.1, 2.6, "Checked every 5 epochs (automatic)", [
    "Fixed test, corrected test, testing-team proof set, alert rate per hazard class, per-class drop list.",
    "Same check on training v12 gives 71.6 / 73.9 / 60.2 / 88.3 %: v13 must beat all."], NAVY)
rows = [["Gate (must pass all)", "YOLO11n v12 e84", "v13 must be"],
        ["Fixed test mAP50", "71.6 %", ">= 71.6 %"], ["Corrected test mAP50", "73.9 %", ">= 73.9 %"], ["Proof set (team photos)", "60.2 %", ">= 60.2 %"],
        ["Team screenshots / never-trained", "99/125 · 17/22", ">= both"], ["Wrong boxes on screenshots", "10", "<= 10"], ["Any class AP", "-", "no drop > 2 pts"]]
table(s, 0.5, 4.3, 7.6, rows, [3.6, 2.0, 2.0], size=13)
card(s, 8.4, 4.3, 4.5, 2.55, "If a check goes the wrong way", ["Stop early, find the cause, fix data, restart; the best checkpoint by the gates is kept, not just the last one.",
                                                              "v12 e84 stays the delivered model until v13 passes every gate."], AMBER)

# 7 road to 80
s = slide("Road to 80 %", "Where training v12 is, and what v13 aims for")
cd = CategoryChartData(); cd.categories = ["Never-trained team\nscreenshots right", "Fixed test\nmAP50", "Corrected test\nmAP50", "Alert rate,\nall hazards", "Alert rate,\nroad_blocked"]
cd.add_series("YOLOv8n · training v7 (board before)", (32, 67, 0, 0, 0)); cd.add_series("YOLO11n · training v12 e84", (77, 72, 74, 88, 60)); cd.add_series("Goal for YOLO11n · training v13", (80, 75, 80, 90, 80))
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.4), Inches(1.45), Inches(8.2), Inches(5.4), cd).chart
ch.has_legend = True; ch.has_title = False; ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(12)
ch.plots[0].gap_width = 60
for ser, col in zip(ch.series, (GREY, TEAL, NAVY)):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = col
    ser.data_labels.show_value = True; ser.data_labels.number_format = '0"%";;;'; ser.data_labels.number_format_is_linked = False
    ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END; ser.data_labels.font.size = Pt(12); ser.data_labels.font.bold = True
va = ch.value_axis; va.minimum_scale, va.maximum_scale = 0, 100; va.visible = False; va.major_gridlines.format.line.fill.background()
ch.category_axis.tick_labels.font.size = Pt(12)
card(s, 8.9, 1.5, 4.0, 5.35, "Honest view", [
    "80 % on never-trained screenshots and on the corrected test is the v13 goal: data fixes target exactly the misses.",
    "Fixed-test mAP50 80 % is not realistic yet: part of its gap is wrong test labels (single cone or a reporter labelled road_blocked; 45 smoke boxes were missing).",
    "Next after v13: correct the test labels of the weak classes by eye, so the score measures the model, not the labels."], AMBER)
s.notes_slide.notes_text_frame.text = "v7 not measured on corrected test / alert rate (left empty). Goals are targets, not results."

# 8 timeline
s = slide("Timeline")
rows = [["When", "Step", "Status"],
        ["3 Dec", "Causes found, label fixes, smoke fix, label completion, screen-photo copies", "done"],
        ["3 Dec night", "New weak-class photos: download -> Qwen checks -> eye check", "running"],
        ["3 Dec night", "Build dataset v13 + automatic check of every label", "automatic"],
        ["3 Dec night -> 7 Dec", "Train YOLO11n v13 from v12 e84, 100 epochs; gate check every 5 epochs", "automatic"],
        ["~7-8 Dec", "Final gates (incl. team screenshots) -> ONNX / INT8 for the board if all pass", "after training"]]
table(s, 0.5, 1.5, 12.3, rows, [2.4, 8.0, 1.9], size=14)
p.save(OUT); print("saved", OUT)
