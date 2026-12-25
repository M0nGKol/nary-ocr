"""Layout pages -> training batches.

A page (nary.layout format) is read grey, resized so its long side is a random length in
`long_side` (training) or `val_long_side`, and padded with white to a multiple of 32. Training
pages also get light photometric changes (contrast, brightness, blur or noise), or become a phone
photo or a turned scan (nary.layoutdet.photo) for a share of the samples (`photo` per source, `scan`);
pages the renderer already made as photos keep the light changes only. A batch is padded
to its largest page; targets come from nary.layoutdet.targets.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch

from ..layout import LABELS, load_layout
from .photo import photo, scan
from .targets import make_targets, page_boxes

LABEL_ID = {k: i for i, k in enumerate(LABELS)}
# DocLayNet has one label for photos, logos, charts and diagrams; in Nary's guide only photos are "picture"
TWINS = {"doclaynet": {LABEL_ID["picture"]: LABEL_ID["figure"]}}


def load_pages(path: str | Path, source: str) -> list[dict]:
    pages = list(load_layout(path).values())
    for p in pages:
        p["source"] = source
    return pages


def _pad32(n: int) -> int:
    return (n + 31) // 32 * 32


def _photometric(img: np.ndarray, rng: random.Random) -> np.ndarray:
    a, b = rng.uniform(0.75, 1.25), rng.uniform(-25, 25)
    img = cv2.convertScaleAbs(img, alpha=a, beta=b)
    r = rng.random()
    if r < 0.2:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.0))
    elif r < 0.35:
        noise = np.random.default_rng(rng.randrange(2 ** 31)).normal(0, rng.uniform(3, 10), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


class LayoutDataset(torch.utils.data.Dataset):
    def __init__(self, pages: list[dict], train: bool, long_side=(768, 1152), val_long_side: int = 1024,
                 seed: int = 0, photo_share: dict | None = None, scan_share: float = 0.0):
        self.photo_share, self.scan_share, self.calls = dict(photo_share or {}), scan_share, 0
        self.pages, self.train, self.long_side, self.val_long_side, self.seed = pages, train, long_side, val_long_side, seed

    def __len__(self):
        return len(self.pages)

    def __getitem__(self, i):
        page = self.pages[i]
        # `calls` counts this worker's samples: without it a page drawn again looked the same again
        self.calls += 1
        rng = random.Random(hash((self.seed, i, torch.initial_seed(), self.calls) if self.train else (self.seed, i)))
        img = cv2.imread(page["image"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(page["image"])
        L = rng.randint(*self.long_side) if self.train else self.val_long_side
        kind = rng.random() if self.train and page.get("style") != "photo" else float("inf")
        p_photo = self.photo_share.get(page["source"], 0.0)
        regions = page["regions"] + page.get("items", [])
        if kind < p_photo + self.scan_share:
            boxes, ids = page_boxes(regions, LABEL_ID, 1.0)
            img, boxes, ids = (photo if kind < p_photo else scan)(img, boxes, ids, L, rng)
            return self._sample(page, img, boxes, ids, 1.0)
        s = L / max(img.shape)
        img = cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        if self.train:
            img = _photometric(img, rng)
        boxes, ids = page_boxes(regions, LABEL_ID, s)
        return self._sample(page, img, boxes, ids, s)

    def _sample(self, page: dict, img: np.ndarray, boxes: np.ndarray, ids: np.ndarray, s: float) -> dict:
        H, W = _pad32(img.shape[0]), _pad32(img.shape[1])
        canvas = np.full((H, W), 255, np.uint8)
        canvas[: img.shape[0], : img.shape[1]] = img
        out = {"image": canvas, "boxes": boxes, "ids": ids, "key": page["key"], "scale": s}
        if self.train:
            out.update(make_targets(boxes, ids, H, W, len(LABELS), TWINS.get(page["source"])))
        return out


def collate(samples: list[dict]) -> dict:
    H = max(s["image"].shape[0] for s in samples)
    W = max(s["image"].shape[1] for s in samples)
    img = np.full((len(samples), 1, H, W), 255, np.uint8)
    for i, s in enumerate(samples):
        img[i, 0, : s["image"].shape[0], : s["image"].shape[1]] = s["image"]
    batch = {"image": torch.from_numpy(img), "boxes": [s["boxes"] for s in samples], "ids": [s["ids"] for s in samples],
             "keys": [s["key"] for s in samples], "scale": [s["scale"] for s in samples]}
    if "heat" in samples[0]:
        h, w = H // 4, W // 4
        for k in ("heat", "size", "offset", "mask"):
            first = samples[0][k]
            shape = (len(samples),) + first.shape[:-2] + (h, w)
            t = np.zeros(shape, np.float32)
            for i, s in enumerate(samples):
                t[i, ..., : s[k].shape[-2], : s[k].shape[-1]] = s[k]
            batch[k] = torch.from_numpy(t)
    return batch


def weighted_sampler(pages: list[dict], weights: dict[str, float], n: int, seed: int):
    """Samples drawn so that each source makes up its weight's share, whatever its size."""
    counts = {}
    for p in pages:
        counts[p["source"]] = counts.get(p["source"], 0) + 1
    w = torch.tensor([weights.get(p["source"], 1.0) / counts[p["source"]] for p in pages], dtype=torch.double)
    return torch.utils.data.WeightedRandomSampler(w, n, replacement=True, generator=torch.Generator().manual_seed(seed))
