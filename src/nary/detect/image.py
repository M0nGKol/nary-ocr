"""Image helpers that need neither torch nor the model."""
from __future__ import annotations

import cv2
import numpy as np


def resize_pad(img: np.ndarray, long_side: int, multiple: int = 32, square: bool = True) -> tuple[np.ndarray, float]:
    """Resize so the long side is `long_side`; pad right/bottom with the median grey to a square
    (or to multiples of 32). Returns the padded image and the scale applied."""
    h, w = img.shape
    s = long_side / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    if square:
        H = W = -(-long_side // multiple) * multiple
    else:
        H, W = -(-nh // multiple) * multiple, -(-nw // multiple) * multiple
    fill = int(np.median(small[:: max(1, nh // 64), :: max(1, nw // 64)]))
    out = np.full((H, W), fill, np.uint8)
    out[:nh, :nw] = small
    return out, s
