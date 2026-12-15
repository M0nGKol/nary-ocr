"""Load Nary checkpoints: a local .ckpt path, or "repo_id[:path/in/repo.ckpt]" on the Hub.

Training checkpoints carry the resolved config (`nary_cfg`), so a model can be rebuilt from the
file alone; the EMA weights are used when present.

    model, cfg = model_from_checkpoint("checkpoints/phase1a_small/last.ckpt")
"""
from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]


def fetch(source: str) -> str:
    if Path(source).exists():
        return source
    from huggingface_hub import hf_hub_download
    repo, _, name = source.partition(":")
    return hf_hub_download(repo, name or "last.ckpt")


def read(source: str) -> dict:
    return torch.load(fetch(source), map_location="cpu", weights_only=False)


def ema_shadow(ck: dict) -> dict | None:
    for k, v in (ck.get("callbacks") or {}).items():
        if k.startswith("EMA") and v.get("shadow"):
            return v["shadow"]
    return None


def model_state(ck: dict, ema: bool = True, prefix: str = "model.") -> dict:
    """Weights under `prefix` with the prefix removed; EMA values replace the raw ones."""
    state = {k[len(prefix):]: v for k, v in ck.get("state_dict", ck).items() if k.startswith(prefix)}
    shadow = ema_shadow(ck) if ema else None
    if shadow:
        state.update({k: v for k, v in shadow.items() if k in state})
    return state


def model_from_checkpoint(source: str, vocab=None, ema: bool = True, map_location="cpu"):
    from .model.nary import NaryOCR
    from .vocab import Vocab
    ck = read(source)
    if "nary_cfg" not in ck:
        raise ValueError(f"{source} has no nary_cfg; it was not saved by nary.train")
    cfg = OmegaConf.create(ck["nary_cfg"])
    vocab = vocab or Vocab.load(_path(cfg.vocab_path))
    model = NaryOCR.from_config(cfg.model, vocab)
    model.load_state_dict(model_state(ck, ema), strict=True)
    return model.to(map_location).eval(), cfg, vocab


def _path(p: str) -> Path:
    return Path(p) if Path(p).is_absolute() or Path(p).exists() else ROOT / p
