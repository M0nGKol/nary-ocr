"""Output vocabulary: Khmer clusters plus a single-code-point fallback, so any text can be encoded."""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from .text import clusters, normalize

SPECIALS = ["<blank>", "<pad>", "<bos>", "<eos>", "<unk>"]
BLANK, PAD, BOS, EOS, UNK = range(len(SPECIALS))


def default_fallback() -> list[str]:
    """Every Khmer code point, Khmer symbols, and printable ASCII."""
    chars = [chr(c) for c in range(0x1780, 0x1800)]
    chars += [chr(c) for c in range(0x19E0, 0x1A00)]
    chars += [chr(c) for c in range(0x20, 0x7F)]
    chars += ["«", "»", "“", "”", "‘", "’", "–", "—", "…", "•", "°", "×", "÷", "√", "∞", "៛"]
    return list(dict.fromkeys(chars))


class Vocab:
    def __init__(self, units: list[str]):
        self.units = list(units)
        self.index = {u: i for i, u in enumerate(self.units)}
        if len(self.index) != len(self.units):
            raise ValueError("duplicate units in vocabulary")
        self.first_cluster = next((i for i, u in enumerate(self.units) if i >= len(SPECIALS) and len(u) > 1),
                                  len(self.units))

    @classmethod
    def build(cls, texts: Iterable[str], size: int = 3500,
              fallback: list[str] | None = None) -> "Vocab":
        """Keep the `size` most frequent multi-character clusters, plus the fallback set."""
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(c for c in clusters(normalize(t)) if len(c) > 1)
        return cls.from_counts(counts, size, fallback)

    @classmethod
    def from_counts(cls, counts: Counter[str], size: int = 3500,
                    fallback: list[str] | None = None) -> "Vocab":
        """Specials, then the fallback characters, then the `size` most frequent multi-character clusters."""
        fallback = fallback or default_fallback()
        top = [c for c, _ in counts.most_common() if len(c) > 1][:size]
        return cls(SPECIALS + list(dict.fromkeys(fallback + top)))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"units": self.units}, ensure_ascii=False, indent=0),
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["units"])

    def __len__(self) -> int:
        return len(self.units)

    def encode(self, text: str, spell=None) -> list[int]:
        """Cluster ids, with single code points for clusters outside the vocabulary.

        spell = (rng, p, min_rank): during training, a cluster ranked min_rank or lower in
        frequency is also written as code points with probability p, so the model learns the
        spelling it must use for clusters it has no id for.
        """
        ids: list[int] = []
        for c in clusters(normalize(text)):
            i = self.index.get(c)
            if i is not None and spell is not None and len(c) > 1 and i - self.first_cluster >= spell[2] \
                    and spell[0].random() < spell[1]:
                i = None
            if i is not None:
                ids.append(i)
            else:
                ids.extend(self.index.get(ch, UNK) for ch in c)
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.units[i] for i in ids if i >= len(SPECIALS))

    def ctc_decode(self, ids: Iterable[int]) -> str:
        """Greedy CTC: merge repeats, drop blanks."""
        out, prev = [], None
        for i in ids:
            if i != prev and i != BLANK:
                out.append(i)
            prev = i
        return self.decode(out)


# ---------------------------------------------------------------- Retrain D (v0.3): maths and signs
# 175 single-character units added after the 3,775 of vocab/vocab.json (vocab/vocab_d.json), each
# with the old unit whose output row it starts from (Retrain D copies that row; nary.train).
def _pairs(new: str, old: str) -> dict[str, str]:
    assert len(new) == len(old), (new, old)
    return dict(zip(new, old))


EXTRA_UNITS: dict[str, str] = {
    **_pairs("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ", "0123456789+-=()ni"),                       # superscripts (17)
    **_pairs("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ", "0123456789+-=()aeoxhklmnpst"),  # subscripts (27)
    **_pairs("".join(chr(c) for c in range(0x2460, 0x2474)), "12345678911111111112"),  # ① .. ⑳ (20)
    **_pairs("±∓·≤≥≠≈≡∝∛∑∏∫∂∇′″∠⊥∥△∘∴∵‰", "+-.<>=~=~√EnfdV'\"<T|Ao..%"),          # operators (25)
    **_pairs("∈∉⊂⊃⊆⊇∪∩∅∀∃¬∧∨", "eecccDunOAE-^v"),                                # sets, logic (14)
    **_pairs("→←↔⇒⇐⇔⇌↑↓", "---===-||"),                                            # arrows (9)
    **_pairs("αβγδεζηθικλμνξοπρστυφχψωΓΔΘΛΞΠΣΦΨΩ", "aByde5n0ikluvEonpotuoxyw" + "rA0AEnEOYO"),  # Greek (34)
    **_pairs("ℓ℃℉€£¥₫฿©®™§¶№", "lCFELYdBcRTSPN"),                                   # units, currency (14)
    **_pairs("●○■□▪▫◆◇★☆✓✗☐☑☒", "•o•o•o•o**vxovx"),                                 # marks (15)
}
assert len(EXTRA_UNITS) == 175


def extended(vocab: "Vocab", extra: dict[str, str] = EXTRA_UNITS) -> "Vocab":
    """The vocabulary with `extra` appended (old ids unchanged)."""
    return Vocab(vocab.units + [u for u in extra if u not in vocab.index])


def allowed_chars() -> set[str]:
    """Characters a training label may hold (scripts/prepare_datasets.py): the fallback set plus
    the Retrain D units. Lines with these characters need vocab_d.json to be trained on."""
    return set(default_fallback()) | set(EXTRA_UNITS)
