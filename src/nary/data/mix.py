"""Which shard folders a loader reads, and how often: Phase 1 weights by lines, Phase 2 fixed shares.

Phase 1 (configs/data/phase1.yaml, `sources`): each source is drawn in proportion to its `lines`,
and keeps the modality stored in its shards.
Phase 2 (configs/data/phase2.yaml, `slices`): each slice gets its fixed share of every batch
(replay 53%, printed 15%, scene 20%, handwriting 12%), split inside the slice by `lines`, so small
real sets are oversampled; the slice's modality tag is used, and on `generic_tag_prob` of lines
(20%) it is replaced by "generic".
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf

MODALITIES = ["print", "scene", "handwriting", "whiteboard", "generic"]
PHASE1 = Path(__file__).resolve().parents[3] / "configs" / "data" / "phase1.yaml"


@dataclass(frozen=True)
class Stream:
    name: str
    weight: float
    modality: str | None = None


def _phase1_sources(cfg_data) -> dict[str, float]:
    sources = cfg_data.get("sources")
    if sources is None:
        sources = OmegaConf.load(PHASE1).sources
    return {s.name: float(s.lines) for s in sources}


def train_streams(cfg_data) -> list[Stream]:
    """Streams with weights summing to 1."""
    if cfg_data.get("slices"):
        out = []
        for sl in cfg_data.slices.values():
            src = _phase1_sources({}) if sl.sources == "phase1" else {k: float(v) for k, v in sl.sources.items()}
            total = sum(src.values())
            out += [Stream(n, sl.share * w / total, sl.modality) for n, w in src.items()]
    else:
        src = _phase1_sources(cfg_data)
        total = sum(src.values())
        out = [Stream(n, w / total) for n, w in src.items()]
    s = sum(x.weight for x in out)
    return [Stream(x.name, x.weight / s, x.modality) for x in out]


def val_streams(cfg_data) -> list[tuple[str, int, str | None]]:
    """(source, lines, modality override) for the validation set."""
    modality = {}
    for sl in (cfg_data.get("slices") or {}).values():
        if sl.sources != "phase1":
            modality.update({k: sl.modality for k in sl.sources})
    return [(n, int(q), modality.get(n)) for n, q in (cfg_data.get("validation") or {}).items()]


def generic_prob(cfg_data, split: str) -> float:
    return float(cfg_data.get("generic_tag_prob", 0.0)) if split == "train" else 0.0


def mixed_loader(cfg_data, vocab, **kw):
    from .shards import make_loader
    return make_loader(cfg_data, vocab, "train", **kw)
