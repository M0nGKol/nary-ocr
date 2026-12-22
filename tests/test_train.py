from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from nary.model.nary import NaryOCR
from nary.train import EMA, decoder_tensors, lr_lambda, param_groups
from nary.vocab import BOS, EOS, PAD, Vocab

ROOT = Path(__file__).resolve().parents[1]


def test_decoder_tensors_shift_and_pad():
    dec_in, dec_out = decoder_tensors([[7, 8], [9]], 128, "cpu")
    assert dec_in.tolist() == [[BOS, 7, 8], [BOS, 9, PAD]]
    assert dec_out.tolist() == [[7, 8, EOS], [9, EOS, PAD]]


def test_schedule_warms_up_then_decays_to_final_fraction():
    f = lr_lambda(1000, 0.1, 0.01)
    assert f(0) == pytest.approx(0.01)
    assert f(99) == pytest.approx(1.0)
    assert f(550) == pytest.approx(0.505, abs=0.01)
    assert f(999) == pytest.approx(0.01, abs=1e-3)


def test_no_weight_decay_on_norms_biases_embeddings():
    m = NaryOCR.from_config(OmegaConf.load(ROOT / "configs/model/tiny.yaml"), Vocab.load(ROOT / "vocab/vocab.json"))
    decay, no_decay = param_groups(m, 0.05)
    names = {id(p): n for n, p in m.named_parameters()}
    nd = {names[id(p)] for p in no_decay["params"]}
    d = {names[id(p)] for p in decay["params"]}
    assert "encoder.modality.weight" in nd and "decoder.embed.weight" in nd and "ctc_head.parts" in nd
    assert "ctc_head.residual" in d and "encoder.stages.2.0.mixer.qkv.weight" in d
    assert not any("norm" in n for n in d)


def test_ema_tracks_and_swaps_weights():
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Linear(2, 2)

    class T:
        global_step = 1000

    pl = M()
    ema = EMA(0.5)
    ema.on_fit_start(None, pl)
    old = pl.model.weight.detach().clone()
    with torch.no_grad():
        pl.model.weight.add_(2.0)
    ema.on_train_batch_end(T(), pl)
    ema.on_validation_start(None, pl)
    assert torch.allclose(pl.model.weight, old + 1.0)
    ema.on_validation_end(None, pl)
    assert torch.allclose(pl.model.weight, old + 2.0)


def test_ema_foreach_matches_plain_lerp():
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Linear(3, 2)
            self.device = torch.device("cpu")

    class T:
        global_step = 1000

    m = M()
    ema = EMA(0.9)
    ema.on_fit_start(None, m)
    before = {n: t.clone() for n, t in ema.shadow.items()}
    with torch.no_grad():
        for p in m.model.parameters():
            p.add_(1.0)
    ema.on_train_batch_end(T(), m)
    for n, p in m.model.named_parameters():
        assert torch.allclose(ema.shadow[n], before[n] + 0.1 * (p - before[n]))


def test_grow_vocab_keeps_old_outputs_and_copies_similar_rows():
    from nary.train import NEW_UNIT_BIAS, grow_vocab_rows
    from nary.vocab import EXTRA_UNITS, extended
    cfg = OmegaConf.load(ROOT / "configs/model/tiny.yaml")
    old_v = Vocab.load(ROOT / "vocab/vocab.json")
    new_v = extended(old_v)
    assert new_v.units[: len(old_v)] == old_v.units and len(new_v) == len(old_v) + len(EXTRA_UNITS)
    torch.manual_seed(0)
    old = NaryOCR.from_config(cfg, old_v).eval()
    new = NaryOCR.from_config(cfg, new_v).eval()
    state = {k: v.clone() for k, v in old.state_dict().items()}
    grown = grow_vocab_rows(state, new, new_v)
    assert any(k.endswith("ctc_head.parts") for k in grown) and any(k.endswith("ctc_head.bias") for k in grown)
    new.load_state_dict(state, strict=True)
    x, mod = torch.rand(2, 1, 48, 160), torch.zeros(2, dtype=torch.long)
    with torch.no_grad():
        lo, ln = old(x, mod)["ctc_logits"], new(x, mod)["ctc_logits"]
    assert torch.allclose(ln[..., : len(old_v)], lo, atol=1e-5)              # same scores for old units
    w_old, w_new = old.ctc_head.weight(), new.ctc_head.weight()
    n = len(old_v)
    assert torch.allclose(w_new[:n], w_old, atol=1e-6)                      # old units unchanged
    i, j = new_v.index["²"], old_v.index["2"]
    assert torch.allclose(w_new[i], w_old[j], atol=1e-6)                    # ² starts as 2
    assert torch.isclose(new.ctc_head.bias[i], old.ctc_head.bias[j] + NEW_UNIT_BIAS)
