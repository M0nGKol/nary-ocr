"""Write the validation lines a data config trains against as line images, for scripts/predict.py.

    python scripts/make_devsets.py                         # configs/data/phase2.yaml -> data/devsets/
    python scripts/make_devsets.py --data phase1 --shard-root /content/data/shards

For every source in the config's `validation` block, the first N lines of its val shards (the same
lines, in the same order, that training validates on) go to data/devsets/<source>/: images/*.png and
labels.jsonl rows {"key", "image", "text", "modality"}. Then:

    python scripts/predict.py --ckpt ... --dev                  # clean dev CER per source
    python scripts/predict.py --ckpt ... --dev --box-jitter 0   # the same lines, cropped as a detector might

Dev sets are for choosing settings; the locked test sets (splits/, KHOB) are not.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    from nary.data.mix import val_streams
    from nary.data.shards import decode, list_shards, read_shard
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="phase2", help="configs/data/<name>.yaml")
    ap.add_argument("--shard-root", default=None, help="default: the config's shard_root with data_root=data")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "devsets")
    a = ap.parse_args()
    cfg = OmegaConf.load(ROOT / "configs" / "data" / f"{a.data}.yaml")
    root = a.shard_root or str(ROOT / "data" / "shards")
    for name, quota, modality in val_streams(cfg):
        shards = list_shards(root, name, "val")
        if not shards:
            print(f"{name}: no val shards under {root}, skipped")
            continue
        odir = a.out / name
        (odir / "images").mkdir(parents=True, exist_ok=True)
        rows = []
        for path in shards:
            for key, data, meta in read_shard(path):
                if len(rows) >= quota:
                    break
                if not (meta.get("text") or "").strip():
                    continue
                img = decode(data)
                cv2.imwrite(str(odir / "images" / f"{key}.png"), np.ascontiguousarray(img))
                rows.append({"key": key, "image": f"images/{key}.png", "text": meta["text"],
                             "modality": modality or meta.get("modality") or "print"})
            if len(rows) >= quota:
                break
        with open(odir / "labels.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{name}: {len(rows)} lines -> {odir}")


if __name__ == "__main__":
    main()
