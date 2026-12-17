"""Line images as the reader sees them: 48 px high, fitted to a width bucket (no torch needed)."""
from __future__ import annotations

import cv2
import numpy as np

HEIGHT, SQUEEZE = 48, 1.25
BUCKETS = [128, 256, 384, 512, 640, 768, 1024, 1280]


def bucket_width(w: int, buckets: list[int], squeeze: float = SQUEEZE) -> int | None:
    for b in buckets:
        if w <= b * squeeze:
            return b
    return None


def fit(img: np.ndarray, bucket: int) -> tuple[np.ndarray, int]:
    """Squeeze or right-pad a (48, w) line to (48, bucket); returns the image and its real width."""
    w = img.shape[1]
    if w >= bucket:
        return cv2.resize(img, (bucket, HEIGHT), interpolation=cv2.INTER_AREA), bucket
    fill = int(np.median(np.concatenate([img[0], img[-1], img[:, -1]])))
    out = np.full((HEIGHT, bucket), fill, np.uint8)
    out[:, :w] = img
    return out, w
