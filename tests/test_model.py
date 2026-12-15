from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from nary.model.heads import CompositionalCTCHead, unit_parts
from nary.model.nary import NaryOCR
from nary.vocab import BOS, EOS, SPECIALS, Vocab

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def vocab():
    return Vocab.load(ROOT / "vocab" / "vocab.json")


@pytest.mark.parametrize("name,total,ctc", [("small", 11.08e6, 7.97e6), ("tiny", 6.43e6, 4.49e6)])
def test_sizes_match_the_plan(vocab, name, total, ctc):
    m = NaryOCR.from_config(OmegaConf.load(ROOT / f"configs/model/{name}.yaml"), vocab)
    counts = m.parameter_counts()
    assert counts["total"] == pytest.approx(total, rel=0.02)
    assert counts["ctc_path"] == pytest.approx(ctc, rel=0.02)


def test_shapes_and_lengths(vocab):
    m = NaryOCR.from_config(OmegaConf.load(ROOT / "configs/model/tiny.yaml"), vocab).eval()
    x = torch.randn(2, 1, 48, 256)
    out = m(x, torch.tensor([0, 4]), torch.tensor([256, 100]), torch.randint(5, 50, (2, 7)))
    assert out["ctc_logits"].shape == (2, 32, len(vocab))
    assert out["ctc_lengths"].tolist() == [32, 13]
    assert out["dec_logits"].shape == (2, 7, len(vocab))
    assert out["features"].shape == (2, 3, 32, 192)


def test_padding_is_masked_out_of_attention(vocab):
    """Pixels far beyond a line's real width (past the convolutions' reach) must not change
    its outputs: attention never looks at padded columns."""
    torch.manual_seed(0)
    m = NaryOCR.from_config(OmegaConf.load(ROOT / "configs/model/tiny.yaml"), vocab).eval()
    a = torch.randn(1, 1, 48, 1280)
    b = a.clone()
    b[..., 768:] = torch.randn(1, 1, 48, 512)
    w = torch.tensor([256])
    with torch.no_grad():
        fa = m(a, torch.tensor([0]), w)["ctc_logits"][0, :8]
        fb = m(b, torch.tensor([0]), w)["ctc_logits"][0, :8]
    assert torch.allclose(fa, fb, atol=1e-4)


def test_compositional_weights_share_parts(vocab):
    names, parts = unit_parts(vocab.units, len(SPECIALS))
    head = CompositionalCTCHead(8, vocab.units)
    i = vocab.index["ប្រ"]
    assert [names[j] for j in parts[i]] == ["ប", "្រ"]
    w = head.weight()
    expect = head.parts[names.index("ប")] + head.parts[names.index("្រ")]
    assert torch.allclose(w[i], expect)


def test_decoder_language_model_mode_and_generate(vocab):
    m = NaryOCR.from_config(OmegaConf.load(ROOT / "configs/model/tiny.yaml"), vocab).eval()
    tokens = torch.tensor([[BOS, 10, 11, 12]])
    assert m.decoder(tokens).shape == (1, 4, len(vocab))
    out = m(torch.randn(1, 1, 48, 128), torch.tensor([0]))
    gen = m.decoder.generate(out["features"], out["mask"], BOS, EOS, max_len=5)
    assert len(gen) == 1 and len(gen[0]) <= 5


def test_output_stride_follows_downsample_strides():
    from omegaconf import OmegaConf

    from nary.model.nary import output_stride
    assert output_stride(OmegaConf.create({"downsample_strides": [[2, 2], [2, 1]]})) == 8
    assert output_stride(OmegaConf.create({"downsample_strides": [[2, 1], [2, 1]]})) == 4
