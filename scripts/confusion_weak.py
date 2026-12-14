"""v12 e84 on the fixed test: where do the weak classes go? (confusion matrix rows/cols, conf 0.25, IoU 0.5)"""
import json, numpy as np
from ultralytics import YOLO
r = YOLO("NH44_trainings/23_classes/v12_yolo11n_e84_on_board/weights/v12_yolo11n_23cls_960.pt").val(data="datasets/dataset_23cls_v12/data.yaml", split="test", imgsz=960, batch=8, device=0, conf=0.25, plots=True, verbose=False, project="NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep", name="conf_e84", exist_ok=True)
M = r.confusion_matrix.matrix  # [pred, true], last = background
N = r.names; B = len(N)
out = {}
for c in [8, 9, 14, 13, 2, 12, 16, 3, 10]:
    col = M[:, c]; tot = col.sum()
    miss = {("MISSED (background)" if i == B else N[i]): round(float(col[i] / tot), 3) for i in np.argsort(-col)[:5] if col[i] > 0 and i != c}
    row = M[c, :]; fp = row.sum() - row[c]
    fps = {("on background" if i == B else N[i]): int(row[i]) for i in np.argsort(-row)[:5] if row[i] > 0 and i != c}
    out[N[c]] = dict(gt=int(tot), found=round(float(col[c] / tot), 3), gt_went_to=miss, false_boxes=int(fp), false_from=fps)
    print(N[c], out[N[c]])
json.dump(out, open("NH44_trainings/23_classes/v13_yolo11n/checks_and_monitoring/v13_prep/confusion_weak.json", "w"), indent=1)
