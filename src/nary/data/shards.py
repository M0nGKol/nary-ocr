"""WebDataset line-shard reader with width buckets and pixel-budget batches.

Shards are tar files of KEY.webp (grey, 48 px tall) + KEY.json ({"key", "text", "modality",
"split", ...}), one folder per source, under `shard_root`: a local folder, or
hf://datasets/<repo> to stream the private shards repo (the token comes from `hf auth login`
or HF_TOKEN).

Per line: decode WebP to grey, CPU augmentation, encode the label with the vocabulary, then
fit the line into a width bucket: a line wider than its bucket is squeezed (at most 1.25x),
a narrower one is padded on the right with its own background. Training lines that need more
than the largest bucket allows, labels longer than `max_label_clusters` ids, labels CTC cannot
fit in the line's columns, and empty labels are dropped. Lines from the same bucket are
batched until the batch reaches `batch_pixel_budget` pixels.

    loader = make_loader(cfg.data, vocab, "train")      # or "val"
    batch = {"images": uint8 (B, 1, 48, W), "widths": (B,), "targets": list of id lists,
             "target_flat": (sum L,), "target_lengths": (B,), "texts": list[str],
             "modality": long (B,), "keys": list[str]}

Images stay uint8 until they are on the GPU (a quarter of the transfer); the training step
scales them to [0, 1] and runs the GPU augmentation there.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .augment import cpu_augment
from .mix import MODALITIES, generic_prob, train_streams, val_streams

HEIGHT, SQUEEZE = 48, 1.25
BUCKETS = [128, 256, 384, 512, 640, 768, 1024, 1280]
ROOT = Path(__file__).resolve().parents[3]


def list_shards(root: str, name: str, split: str) -> list[str]:
    if root.startswith("hf://"):
        from huggingface_hub import HfFileSystem
        return sorted("hf://" + p for p in HfFileSystem().glob(f"{root[5:]}/{name}/{split}-*.tar"))
    return sorted(str(p) for p in Path(root, name).glob(f"{split}-*.tar"))


def open_shard(path: str):
    if path.startswith("hf://"):
        from huggingface_hub import HfFileSystem
        return HfFileSystem().open(path[5:], "rb", block_size=8 << 20)
    return open(path, "rb")


def read_shard(path: str):
    """Yield (key, webp bytes, meta) in file order."""
    with open_shard(path) as f, tarfile.open(fileobj=f, mode="r|") as tf:
        webp = {}
        for m in tf:
            if not m.isfile():
                continue
            key, ext = m.name.rsplit(".", 1)
            data = tf.extractfile(m).read()
            if ext == "webp":
                webp = {key: data}
            elif ext == "json" and key in webp:
                yield key, webp.pop(key), json.loads(data)


def decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("cannot decode image")
    h, w = img.shape
    if h != HEIGHT:
        img = cv2.resize(img, (max(1, round(w * HEIGHT / h)), HEIGHT), interpolation=cv2.INTER_AREA)
    return img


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


def ctc_columns_needed(ids: list[int]) -> int:
    return len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))


def _dir(path) -> Path | None:
    """A list folder: absolute, else relative to the repo root if it exists there, else to the cwd."""
    if not path:
        return None
    p = Path(str(path))
    return p if p.is_absolute() or not (ROOT / p).exists() else ROOT / p


def load_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def collate(samples: list[dict]) -> dict:
    ids = [s["ids"] for s in samples]
    return {
        "images": torch.from_numpy(np.stack([s["image"] for s in samples]))[:, None],
        "widths": torch.tensor([s["width"] for s in samples], dtype=torch.long),
        "targets": ids,
        "target_flat": torch.tensor([i for x in ids for i in x], dtype=torch.long),
        "target_lengths": torch.tensor([len(x) for x in ids], dtype=torch.long),
        "texts": [s["text"] for s in samples],
        "modality": torch.tensor([s["modality"] for s in samples], dtype=torch.long),
        "keys": [s["key"] for s in samples],
        "sources": [s.get("source", "") for s in samples],
    }


class LineDataset(IterableDataset):
    """Yields whole batches; use with DataLoader(batch_size=None)."""

    def __init__(self, cfg_data, vocab, split: str = "train", seed: int = 0,
                 limit_lines: int | None = None, root: str | None = None):
        self.vocab, self.split, self.seed = vocab, split, seed
        self.root = root or str(cfg_data.get("shard_root", "data/shards"))
        self.buckets = list(cfg_data.get("width_buckets", BUCKETS))
        self.budget = int(cfg_data.get("batch_pixel_budget", 6291456))
        self.max_ids = int(cfg_data.get("max_label_clusters", 128))
        self.stride = int(cfg_data.get("ctc_stride", 8))
        fb = cfg_data.get("fallback_spelling") or {}
        self.spell_p, self.spell_rank = float(fb.get("p", 0.0)), int(fb.get("min_rank", 1000))
        aug = cfg_data.get("augment", {}) or {}
        self.strength = aug.get("strength", "light") if split == "train" else "none"
        self.elastic = float((aug.get("handwriting") or {}).get("elastic", 0.0))
        self.generic = generic_prob(cfg_data, split)
        self.shuffle_buffer = int(cfg_data.get("shuffle_buffer", 2000)) if split == "train" else 0
        self.limit = limit_lines or cfg_data.get("limit_lines")
        if self.limit:
            self.strength = "none"
        if split == "train":
            self.streams = train_streams(cfg_data)
            default = sum(float(s.lines) for s in cfg_data.sources) if cfg_data.get("sources") else 400000
            self.lines_per_epoch = int(cfg_data.get("lines_per_epoch") or default)
        else:
            self.quotas = val_streams(cfg_data)
        self.skip_dir = _dir(cfg_data.get("skip_lists"))
        self.keep_dir = _dir(cfg_data.get("keep_lists"))
        self.stats = defaultdict(int)
        self._fixed = None

    def per_bucket(self, b: int) -> int:
        return max(1, self.budget // (HEIGHT * b))

    def _skip(self, name: str) -> set[str]:
        return load_keys(self.skip_dir / f"{name}.txt.gz") if self.skip_dir and self.split == "train" else set()

    def _keep(self, name: str) -> set[str] | None:
        if not self.keep_dir or self.split != "train":
            return None
        path = self.keep_dir / f"{name}.txt.gz"
        if not path.exists():
            return None
        keys = load_keys(path)
        if not keys:
            raise ValueError(f"keep list {path} is empty: no line of {name} would be used")
        return keys

    def _source(self, name, rng, wid, nw, loop=True):
        shards = list_shards(self.root, name, self.split)
        if not shards:
            if loop:
                raise FileNotFoundError(f"no {self.split} shards for {name} under {self.root}")
            print(f"[nary.data] no {self.split} shards for {name} under {self.root}", file=sys.stderr)
            return
        if loop and len(shards) >= nw:
            shards = shards[wid::nw]
        skip, keep = self._skip(name), self._keep(name)
        while True:
            order = rng.permutation(len(shards)) if loop else range(len(shards))
            for i in order:
                try:
                    for key, data, meta in read_shard(shards[i]):
                        if key not in skip and (keep is None or key in keep):
                            yield key, data, meta
                except (OSError, tarfile.TarError, EOFError) as e:
                    print(f"[nary.data] skipped shard {shards[i]}: {e}", file=sys.stderr, flush=True)
            if not loop:
                return

    def process(self, key, data, meta, modality, rng) -> dict | None:
        text = meta.get("text") or ""
        spell = (rng, self.spell_p, self.spell_rank) if self.split == "train" and self.spell_p > 0 else None
        ids = self.vocab.encode(text, spell)
        if not ids:
            self.stats["drop_empty"] += 1
            return None
        if len(ids) > self.max_ids and self.split == "train":
            self.stats["drop_long_label"] += 1
            return None
        tag = modality or meta.get("modality") or "print"
        img = decode(data)
        img = cpu_augment(img, self.strength, rng, tag, self.elastic)
        b = bucket_width(img.shape[1], self.buckets)
        if b is None:
            if self.split == "train":
                self.stats["drop_too_wide"] += 1
                return None
            b = self.buckets[-1]
        image, width = fit(img, b)
        if self.split == "train" and ctc_columns_needed(ids) > math.ceil(width / self.stride):
            self.stats["drop_label_longer_than_line"] += 1
            return None
        if self.generic and rng.random() < self.generic:
            tag = "generic"
        self.stats["kept"] += 1
        return {"key": key, "image": image, "width": width, "bucket": b, "ids": ids[: self.max_ids],
                "text": text, "modality": MODALITIES.index(tag) if tag in MODALITIES else 0}

    def _mixed(self, rng, wid, nw):
        gens = [self._source(s.name, np.random.default_rng(rng.integers(1 << 31)), wid, nw)
                for s in self.streams]
        p = np.array([s.weight for s in self.streams])
        while True:
            i = rng.choice(len(gens), p=p)
            key, data, meta = next(gens[i])
            yield key, data, meta, self.streams[i].modality

    def _fixed_lines(self):
        """The first `limit_lines` training lines, read once (the overfit test)."""
        if self._fixed is None:
            rng = np.random.default_rng(self.seed)
            out, gens = [], [self._source(s.name, rng, 0, 1, loop=False) for s in self.streams]
            for g, s in zip(gens, self.streams):
                for key, data, meta in g:
                    item = self.process(key, data, meta, s.modality, rng)
                    if item:
                        out.append(item)
                    if len(out) >= self.limit:
                        break
                if len(out) >= self.limit:
                    break
            self._fixed = out
        return self._fixed

    def _collate(self, samples):
        batch = collate(samples)
        batch["drops"] = dict(self.stats)
        self.stats.clear()
        return batch

    def _batches(self, items, flush: bool):
        buf = defaultdict(list)
        for it in items:
            b = it["bucket"]
            buf[b].append(it)
            if len(buf[b]) >= self.per_bucket(b):
                yield self._collate(buf.pop(b))
        if flush:
            for b in sorted(buf):
                yield self._collate(buf[b])

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        self._epoch = getattr(self, "_epoch", -1) + 1
        rng = np.random.default_rng([self.seed, wid, self._epoch, torch.initial_seed() % (1 << 31)])
        if self.split != "train":
            yield from self._batches(self._val_items(wid, nw, rng), flush=True)
            return
        if self.limit:
            items = list(self._fixed_lines()) if wid == 0 else []
            rng.shuffle(items)
            yield from self._batches(items, flush=True)
            return
        yield from self._batches(self._train_items(rng, wid, nw), flush=False)

    def _train_items(self, rng, wid, nw):
        n = self.lines_per_epoch // nw
        pool, made = [], 0
        for key, data, meta, modality in self._mixed(rng, wid, nw):
            try:
                item = self.process(key, data, meta, modality, rng)
            except (ValueError, cv2.error):
                self.stats["drop_bad_image"] += 1
                continue
            if item is None:
                continue
            if self.shuffle_buffer:
                pool.append(item)
                if len(pool) < self.shuffle_buffer:
                    continue
                j = rng.integers(len(pool))
                pool[j], pool[-1] = pool[-1], pool[j]
                item = pool.pop()
            yield item
            made += 1
            if made >= n:
                return

    def _val_items(self, wid, nw, rng):
        for i, (name, quota, modality) in enumerate(self.quotas):
            if i % nw != wid:
                continue
            got = 0
            for key, data, meta in self._source(name, rng, 0, 1, loop=False):
                item = self.process(key, data, meta, modality, rng)
                if item:
                    yield item
                    got += 1
                if got >= quota:
                    break


class ScanDataset(LineDataset):
    """Every line of the given sources once, in shard order, without augmentation or drops (only
    empty labels and broken images are skipped): for scoring lines with a trained model."""

    def __init__(self, cfg_data, vocab, sources: list[str], shard_split: str = "train", root: str | None = None):
        super().__init__(cfg_data, vocab, "val", root=root)
        self.split, self.shard_split, self.sources = "scan", shard_split, list(sources)
        self.strength, self.generic, self.limit = "none", 0.0, None

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        jobs = [(n, p) for n in self.sources for p in list_shards(self.root, n, self.shard_split)]
        rng = np.random.default_rng(0)

        def items():
            for name, path in jobs[wid::nw]:
                for key, data, meta in read_shard(path):
                    try:
                        item = self.process(key, data, meta, None, rng)
                    except (ValueError, cv2.error):
                        continue
                    if item:
                        item["source"] = name
                        yield item
        yield from self._batches(items(), flush=True)


def make_scan_loader(cfg_data, vocab, sources: list[str], shard_split: str = "train", num_workers=None,
                     root: str | None = None) -> DataLoader:
    ds = ScanDataset(cfg_data, vocab, sources, shard_split, root)
    nw = worker_count(num_workers if num_workers is not None else cfg_data.get("num_workers", "auto"))
    kw = {"prefetch_factor": 4} if nw > 0 else {}
    return DataLoader(ds, batch_size=None, num_workers=nw, **kw)


def worker_count(value) -> int:
    if value in (None, "auto"):
        return max(1, min(16, (os.cpu_count() or 2) - 1))
    return int(value)


def make_loader(cfg_data, vocab, split: str = "train", num_workers=None, seed: int = 0,
                limit_lines: int | None = None, root: str | None = None) -> DataLoader:
    ds = LineDataset(cfg_data, vocab, split, seed, limit_lines, root)
    nw = worker_count(num_workers if num_workers is not None else cfg_data.get("num_workers", "auto"))
    if split != "train":
        nw = min(nw, len(ds.quotas))
    if ds.limit:
        nw = 0
    kw = {}
    if nw > 0:
        kw = {"persistent_workers": bool(cfg_data.get("persistent_workers", True)) and split == "train",
              "prefetch_factor": int(cfg_data.get("prefetch_factor", 4))}
    return DataLoader(ds, batch_size=None, num_workers=nw, pin_memory=bool(cfg_data.get("pin_memory", False))
                      and torch.cuda.is_available(), **kw)

