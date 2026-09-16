"""Image-wise macro metrics, including the original empty-mask convention."""
import numpy as np

def metrics(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    ps = int(pred.sum())
    gs = int(gt.sum())
    pred_area = ps / pred.size
    gt_area = gs / gt.size

    if gs == 0:
        value = 1.0 if ps == 0 else 0.0
        return value, value, value, value, pred_area, gt_area

    iou = inter / max(union, 1)
    precision = inter / max(ps, 1)
    recall = inter / gs
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    return iou, precision, recall, f1, pred_area, gt_area
