"""The full Nary OCR model.

Shapes: B batch, T columns, L target length, V vocabulary size.
"""
from __future__ import annotations

import torch
from torch import nn

from ..vocab import SPECIALS
from .decoder import Decoder
from .encoder import Encoder, count_parameters
from .heads import CompositionalCTCHead, PlainCTCHead, RowAttentionPool

MODALITIES = ["print", "scene", "handwriting", "whiteboard", "generic"]


def output_stride(cfg_model) -> int:
    """Image columns per CTC frame: the stem's 4, times the width strides of the downsamples."""
    stride = 4
    for s in cfg_model.get("downsample_strides", [[2, 2], [2, 1]]):
        stride *= int(s[1])
    return stride


class NaryOCR(nn.Module):
    """Encoder -> row-attention pooling -> CTC head, plus the decoder, which reads the encoder's
    2-D stage-3 features.

        model = NaryOCR.from_config(cfg.model, vocab)
        out = model(images, modality, widths, dec_in=None)
        out["ctc_logits"]   (B, T, V)   always
        out["ctc_lengths"]  (B,)        valid columns per line
        out["dec_logits"]   (B, L, V)   only when dec_in is given and the decoder is on
    """

    def __init__(self, encoder: Encoder, ctc_head: nn.Module, decoder: Decoder | None,
                 modalities: list[str]):
        super().__init__()
        self.encoder = encoder
        self.pool = RowAttentionPool(encoder.out_dim)
        self.ctc_head = ctc_head
        self.decoder = decoder
        self.modalities = list(modalities)

    @classmethod
    def from_config(cls, cfg, vocab) -> "NaryOCR":
        tags = list(cfg.get("modality_tags", MODALITIES))
        conv = cfg.get("conv_mixer", {})
        enc = Encoder(
            in_channels=cfg.in_channels, stem_channels=list(cfg.stem.channels), dims=list(cfg.dims),
            depths=list(cfg.depths), mixers=[list(m) for m in cfg.mixers], num_modalities=len(tags),
            drop_path=cfg.get("drop_path", 0.1), conv_kernel=list(conv.get("kernel", [5, 5])),
            groups_per_channel=conv.get("groups_per_channel", 1 / 32), conv_layers=conv.get("layers", 2),
            heads_per_channel=cfg.get("heads_per_channel", 1 / 32),
            downsample_strides=[list(s) for s in cfg.get("downsample_strides", [[2, 2], [2, 1]])],
            mlp_ratio=cfg.get("mlp_ratio", 4), layer_scale=cfg.get("layer_scale", None))
        head_cfg = cfg.get("ctc_head", {"type": "compositional"})
        head_cls = CompositionalCTCHead if head_cfg.get("type", "compositional") == "compositional" else PlainCTCHead
        head = head_cls(enc.out_dim, vocab.units, residual_init=head_cfg.get("residual_init", 0.0),
                        specials=len(SPECIALS))
        dec = None
        d = cfg.get("decoder", None)
        if d is not None and d.get("enabled", True):
            dec = Decoder(len(vocab), layers=d.layers, d=d.d, heads=d.heads, ffn=d.ffn,
                          max_len=d.max_len, memory_dim=enc.out_dim, dropout=d.get("dropout", 0.1))
        return cls(enc, head, dec, tags)

    def features(self, images, modality, widths=None):
        return self.encoder(images, modality, widths)

    def forward(self, images: torch.Tensor, modality: torch.Tensor, widths: torch.Tensor | None = None,
                dec_in: torch.Tensor | None = None) -> dict:
        feats, mask = self.encoder(images, modality, widths)
        out = {"ctc_logits": self.ctc_head(self.pool(feats))}
        T = out["ctc_logits"].shape[1]
        out["ctc_lengths"] = (mask.sum(1) if mask is not None
                              else torch.full((images.shape[0],), T, dtype=torch.long, device=images.device))
        if dec_in is not None and self.decoder is not None:
            out["dec_logits"] = self.decoder(dec_in, feats, mask)
        out["features"], out["mask"] = feats, mask
        return out

    def parameter_counts(self) -> dict[str, int]:
        ctc = count_parameters(self.encoder) + count_parameters(self.pool) + count_parameters(self.ctc_head)
        dec = count_parameters(self.decoder) if self.decoder is not None else 0
        return {"ctc_path": ctc, "decoder": dec, "total": ctc + dec}
