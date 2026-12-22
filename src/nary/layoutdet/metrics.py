"""Layout scores: average precision at IoU 0.5 per label (all-point interpolation, as PASCAL VOC 2010+),
their mean over labels present in the ground truth (mAP@0.5), and precision / recall at one score
threshold.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .targets import box_iou


class LayoutScore:
    def __init__(self, labels: tuple[str, ...], iou: float = 0.5, thresh: float = 0.3):
        self.labels, self.iou, self.thresh = labels, iou, thresh
        self.preds = defaultdict(list)          # label id -> [(score, is_true_positive)]
        self.n_gt = defaultdict(int)

    def add(self, pred: list[tuple[np.ndarray, int, float]], gt_boxes: np.ndarray, gt_ids: np.ndarray) -> None:
        for lab in {int(x) for x in gt_ids} | {p[1] for p in pred}:
            g = gt_boxes[gt_ids == lab]
            self.n_gt[lab] += len(g)
            ps = sorted([p for p in pred if p[1] == lab], key=lambda p: -p[2])
            used = np.zeros(len(g), bool)
            iou = box_iou(np.asarray([p[0] for p in ps], np.float32).reshape(-1, 4), g)
            for i, p in enumerate(ps):
                j = int(np.argmax(iou[i])) if len(g) else -1
                ok = j >= 0 and iou[i, j] >= self.iou and not used[j]
                if ok:
                    used[j] = True
                self.preds[lab].append((p[2], ok))

    def ap(self, lab: int) -> float:
        n = self.n_gt[lab]
        if not n:
            return float("nan")
        ps = sorted(self.preds[lab], key=lambda t: -t[0])
        if not ps:
            return 0.0
        tp = np.cumsum([ok for _, ok in ps])
        fp = np.cumsum([not ok for _, ok in ps])
        rec, prec = tp / n, tp / np.maximum(tp + fp, 1)
        mrec = np.concatenate([[0.0], rec, [1.0]])
        mpre = np.concatenate([[0.0], prec, [0.0]])
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
        return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    def summary(self) -> dict:
        out, aps = {}, []
        tp = fp = fn = 0
        for lab, name in enumerate(self.labels):
            if not self.n_gt[lab] and not self.preds[lab]:
                continue
            ap = self.ap(lab)
            if self.n_gt[lab]:
                aps.append(ap)
            kept = [ok for s, ok in self.preds[lab] if s >= self.thresh]
            t = sum(kept)
            tp += t; fp += len(kept) - t; fn += self.n_gt[lab] - t
            out[name] = {"ap50": ap, "gt": self.n_gt[lab], "found": t, "extra": len(kept) - t}
        out["_all"] = {"map50": float(np.mean(aps)) if aps else 0.0, "precision": tp / max(tp + fp, 1),
                       "recall": tp / max(tp + fn, 1)}
        return out


def table(summary: dict) -> str:
    """Markdown table of a LayoutScore summary."""
    rows = ["| label | AP@0.5 | regions | found | extra |", "|---|---|---|---|---|"]
    for k, v in summary.items():
        if k != "_all":
            ap = "-" if v["ap50"] != v["ap50"] else f"{100 * v['ap50']:.1f}%"
            rows.append(f"| {k} | {ap} | {v['gt']} | {v['found']} | {v['extra']} |")
    a = summary["_all"]
    rows.append(f"| **all** | **{100 * a['map50']:.1f}%** (mAP) | | precision {100 * a['precision']:.1f}% | "
                f"recall {100 * a['recall']:.1f}% |")
    return "\n".join(rows)
