"""Training targets and decoding for the layout detector (numpy; no torch).

Targets at stride 4 for a page with boxes (x0, y0, x1, y1) and label ids:
  heat    L x h x w: an elliptical Gaussian per region on its label's map, peak 1 at the centre cell,
          sigma = ALPHA * (width, height) / 6 in cells (TTFNet), maximum where regions overlap
  size    2 x h x w: log(width / 4), log(height / 4) at the centre cell
  offset  2 x h x w: centre minus the centre cell (0..1)
  mask    h x w: 1 at centre cells (size and offset are only learnt there)
"""
from __future__ import annotations

import numpy as np

STRIDE = 4              # one output cell per 4 x 4 input pixels (heat, size and offset maps)
ALPHA = 0.54
MIN_SIDE = 4.0          # px: boxes smaller than this on a side are dropped from training


def page_boxes(regions: list[dict], labels: dict[str, int], scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned boxes (N x 4, scaled) and label ids (N) of the regions whose label is known."""
    boxes, ids = [], []
    for r in regions:
        if r["label"] not in labels:
            continue
        p = np.asarray(r["polygon"], np.float32).reshape(-1, 2) * scale
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        if x1 - x0 >= MIN_SIDE and y1 - y0 >= MIN_SIDE:
            boxes.append((x0, y0, x1, y1))
            ids.append(labels[r["label"]])
    return np.asarray(boxes, np.float32).reshape(-1, 4), np.asarray(ids, np.int64)


NEAR_ONE = 0.999          # heat the focal loss ignores: not a positive (1), and (1 - 0.999)^4 is no penalty


def _gaussian(heat: np.ndarray, cx: int, cy: int, sx: float, sy: float) -> None:
    h, w = heat.shape
    rx, ry = max(1, int(3 * sx)), max(1, int(3 * sy))
    x0, x1, y0, y1 = max(0, cx - rx), min(w, cx + rx + 1), max(0, cy - ry), min(h, cy + ry + 1)
    if x0 >= x1 or y0 >= y1:
        return
    xs = np.arange(x0, x1, dtype=np.float32) - cx
    ys = np.arange(y0, y1, dtype=np.float32) - cy
    g = np.exp(-(xs[None, :] ** 2) / (2 * sx * sx) - (ys[:, None] ** 2) / (2 * sy * sy))
    np.maximum(heat[y0:y1, x0:x1], g, out=heat[y0:y1, x0:x1])


def make_targets(boxes: np.ndarray, ids: np.ndarray, H: int, W: int, n_labels: int,
                 twins: dict[int, int] | None = None) -> dict:
    """twins {label: other label}: at the centre of a `label` region the other label is neither taught nor
    punished (its heat is just under 1, where the focal loss has no weight). For sources that draw the
    line between two labels elsewhere: DocLayNet calls logos and charts pictures, Nary calls them figures."""
    h, w = H // STRIDE, W // STRIDE
    heat = np.zeros((n_labels, h, w), np.float32)
    size = np.zeros((2, h, w), np.float32)
    offset = np.zeros((2, h, w), np.float32)
    mask = np.zeros((h, w), np.float32)
    # big regions first, so a small region's centre (written later) wins a shared cell
    order = np.argsort(-((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))) if len(boxes) else []
    for i in order:
        x0, y0, x1, y1 = boxes[i] / STRIDE
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        ix, iy = min(w - 1, max(0, int(cx))), min(h - 1, max(0, int(cy)))
        bw, bh = max(x1 - x0, 1e-3), max(y1 - y0, 1e-3)
        _gaussian(heat[ids[i]], ix, iy, max(ALPHA * bw / 6, 0.5), max(ALPHA * bh / 6, 0.5))
        heat[ids[i], iy, ix] = 1.0
        if twins and int(ids[i]) in twins:
            other = heat[twins[int(ids[i])]]
            np.maximum(other, np.minimum(heat[ids[i]], NEAR_ONE), out=other, where=other < 1.0)
        size[:, iy, ix] = np.log(bw), np.log(bh)
        offset[:, iy, ix] = cx - ix, cy - iy
        mask[iy, ix] = 1.0
    return {"heat": heat, "size": size, "offset": offset, "mask": mask}


def _maxpool3(x: np.ndarray) -> np.ndarray:
    p = np.pad(x, ((0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
    out = x.copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            np.maximum(out, p[:, dy:dy + x.shape[1], dx:dx + x.shape[2]], out=out)
    return out


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in a (N x 4) with every box in b (M x 4)."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-6)


def decode(heat: np.ndarray, size: np.ndarray, offset: np.ndarray, thresh: float = 0.3, top_k: int = 300,
           nms_iou: float = 0.7, scale: float = 1.0) -> list[tuple[np.ndarray, int, float]]:
    """Model outputs for one page (heat L x h x w, size and offset 2 x h x w) -> [(box x0 y0 x1 y1 in page
    pixels / scale, label id, score)], best first. Peaks are 3 x 3 local maxima above `thresh`; a box that
    overlaps a better one by more than `nms_iou` (any label) is dropped."""
    peaks = (heat >= _maxpool3(heat)) & (heat >= thresh)
    lab, ys, xs = np.nonzero(peaks)
    if not len(lab):
        return []
    scores = heat[lab, ys, xs]
    keep = np.argsort(-scores)[:top_k]
    lab, ys, xs, scores = lab[keep], ys[keep], xs[keep], scores[keep]
    cx = (xs + offset[0, ys, xs]) * STRIDE
    cy = (ys + offset[1, ys, xs]) * STRIDE
    bw = np.exp(np.clip(size[0, ys, xs], -2, 8)) * STRIDE
    bh = np.exp(np.clip(size[1, ys, xs], -2, 8)) * STRIDE
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1) / scale
    chosen = []
    iou = box_iou(boxes, boxes)
    for i in range(len(boxes)):
        if all(iou[i, j] <= nms_iou for j in chosen):
            chosen.append(i)
    return [(boxes[i], int(lab[i]), float(scores[i])) for i in chosen]
