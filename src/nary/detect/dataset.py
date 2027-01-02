"""Detector batches: page folders -> augmented grey crops with DBNet targets.

Training sample (one page):
  scale so the long side is U(long_side) px, with up to 10% different x and y scale
  p=0.5 rotate U(-4, 4) degrees; p=0.15 small perspective tilt
  partly labelled photo pages only: p=rot90 turned 90 degrees either way (vertical sign text)
  p=leaders dotted rules drawn under and between the texts of a row, p=bend curled paper (augment.py; both 0 unless set)
  -> one perspective warp straight into a crop x crop window (70% of the time centred on a
     random line, so crops are rarely empty), border filled with the page's median grey
  -> photometric: contrast/brightness, gamma, blur, noise, low resolution, JPEG, rarely inverted
  -> targets (targets.py) from the warped polygons
Validation sample: long side resized to `val_long_side`, padded to a square of that size.
"""
from __future__ import annotations

import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import bend, leaders
from .data import Page
from .image import resize_pad  # noqa: F401  (re-exported for older imports)
from .targets import make_targets


def read_gray(page: Page, with_ignore: bool = False):
    img = cv2.imread(str(page.image), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(page.image)
    polys, ignore = page.polygons, page.ignore or []
    h, w = img.shape
    if (w, h) != (page.width, page.height):  # labels in record size, picture stored at another size
        s = np.float32([w / page.width, h / page.height])
        polys, ignore = [p * s for p in polys], [p * s for p in ignore]
    return (img, polys, ignore) if with_ignore else (img, polys)


def photometric(img: np.ndarray, rng: random.Random) -> np.ndarray:
    x = img.astype(np.float32)
    x = x * rng.uniform(0.7, 1.2) + rng.uniform(-30, 30)
    if rng.random() < 0.3:
        x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** rng.uniform(0.6, 1.6)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.2))
    if rng.random() < 0.15:
        h, w = x.shape
        f = rng.uniform(0.5, 0.8)
        x = cv2.resize(cv2.resize(x, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA),
                       (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.2:
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 8), x.shape)
        x = np.clip(x + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 90)])
        if ok:
            x = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if rng.random() < 0.05:
        x = 255 - x
    return x


def train_matrix(w: int, h: int, polys: list[np.ndarray], crop: int, long_side, rng: random.Random,
                 rot90: float = 0.0) -> np.ndarray:
    s = rng.uniform(*long_side) / max(w, h)
    sx, sy = s * rng.uniform(0.95, 1.05), s * rng.uniform(0.95, 1.05)
    M = np.diag([sx, sy, 1.0])
    W, H = w * sx, h * sy
    if rot90 and rng.random() < rot90:
        R = cv2.getRotationMatrix2D((W / 2, H / 2), rng.choice((90, -90)), 1.0)
        M = np.vstack([R, [0, 0, 1]]) @ M
    if rng.random() < 0.5:
        R = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-4, 4), 1.0)
        M = np.vstack([R, [0, 0, 1]]) @ M
    if rng.random() < 0.15:
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        j = 0.03 * max(W, H)
        dst = src + np.float32([[rng.uniform(-j, j), rng.uniform(-j, j)] for _ in range(4)])
        M = cv2.getPerspectiveTransform(src, dst).astype(np.float64) @ M
    # crop window centre, in transformed coordinates
    if polys and rng.random() < 0.7:
        p = polys[rng.randrange(len(polys))]
        c = cv2.perspectiveTransform(p.mean(0).reshape(1, 1, 2).astype(np.float64), M)[0, 0]
        c = c + np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]) * crop
    else:
        corners = cv2.perspectiveTransform(np.float64([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]]), M).reshape(-1, 2)
        lo, hi = corners.min(0), corners.max(0)
        c = np.array([rng.uniform(lo[0], max(lo[0], hi[0])), rng.uniform(lo[1], max(lo[1], hi[1]))])
    T = np.array([[1, 0, crop / 2 - c[0]], [0, 1, crop / 2 - c[1]], [0, 0, 1]])
    return T @ M


def warp_polys(polys: list[np.ndarray], M: np.ndarray) -> list[np.ndarray]:
    return [cv2.perspectiveTransform(p.reshape(-1, 1, 2).astype(np.float64), M).reshape(-1, 2).astype(np.float32)
            for p in polys]


class DetectDataset(Dataset):
    def __init__(self, pages: list[Page], train: bool = True, crop: int = 640, long_side=(768, 1536),
                 val_long_side: int = 1024, seed: int = 0, rot90: float = 0.0, leaders: float = 0.0, bend: float = 0.0):
        self.pages, self.train, self.crop, self.rot90 = pages, train, crop, rot90
        self.leaders, self.bend = leaders, bend                  # shares of training pages; 0 = as before
        self.long_side, self.val_long_side, self.seed = tuple(long_side), val_long_side, seed
        self._epoch = 0

    def __len__(self):
        return len(self.pages)

    def _train_item(self, i: int, rng: random.Random) -> dict:
        page = self.pages[i]
        img, polys, ignore = read_gray(page, with_ignore=True)
        if not page.partial and rng.random() < self.leaders:     # dotted rules of receipts and forms (augment.py)
            img = leaders(img, polys, rng)
        if rng.random() < self.bend:                             # curled paper
            img, both = bend(img, list(polys) + list(ignore), rng)
            polys, ignore = both[:len(polys)], both[len(polys):]
        h, w = img.shape
        M = train_matrix(w, h, polys, self.crop, self.long_side, rng, self.rot90 if page.partial else 0.0)
        fill = int(np.median(img[:: max(1, h // 64), :: max(1, w // 64)]))
        out = cv2.warpPerspective(img, M, (self.crop, self.crop), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        out = photometric(out, rng)
        t = make_targets(self.crop, self.crop, warp_polys(polys, M), warp_polys(ignore, M), page.partial)
        return {"image": torch.from_numpy(out)[None], "key": page.key,
                **{k: torch.from_numpy(v)[None] for k, v in t.items()}}

    def _val_item(self, i: int) -> dict:
        page = self.pages[i]
        img, polys, ignore = read_gray(page, with_ignore=True)
        image, scale = resize_pad(img, self.val_long_side)
        return {"image": torch.from_numpy(image)[None], "key": page.key, "scale": scale,
                "polygons": [p * scale for p in polys], "ignore": [p * scale for p in ignore], "partial": page.partial}

    def __getitem__(self, i: int) -> dict:
        if not self.train:
            return self._val_item(i)
        info = torch.utils.data.get_worker_info()
        rng = random.Random(hash((self.seed, i, info.id if info else 0, random.random())))
        return self._train_item(i, rng)


def collate_train(items: list[dict]) -> dict:
    out = {k: torch.stack([it[k] for it in items]) for k in ("image", "prob", "prob_mask", "thresh", "thresh_mask")}
    out["keys"] = [it["key"] for it in items]
    return out


def collate_val(items: list[dict]) -> dict:
    return {"image": torch.stack([it["image"] for it in items]), "keys": [it["key"] for it in items],
            "scales": [it["scale"] for it in items], "polygons": [it["polygons"] for it in items],
            "ignore": [it.get("ignore", []) for it in items], "partial": [it.get("partial", False) for it in items]}


def weighted_sampler(pages: list[Page], weights: dict[str, float], num_samples: int, seed: int = 0):
    counts: dict[str, int] = {}
    for p in pages:
        counts[p.source] = counts.get(p.source, 0) + 1
    w = [weights.get(p.source, 1.0) / counts[p.source] for p in pages]
    g = torch.Generator().manual_seed(seed)
    return torch.utils.data.WeightedRandomSampler(w, num_samples=num_samples, replacement=True, generator=g)
