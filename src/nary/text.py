"""Khmer cluster rule and normalization; the cluster rule must match the khmer-renderer's (tests check it)."""
import re
import unicodedata

BASE = "[ក-ឳ]"
TAIL = "(?:្[ក-ឳ]|[ា-៑៓៝‌‍])"
CLUSTER_RE = re.compile(f"{BASE}{TAIL}*|.", re.S)

KHMER_RE = re.compile("[ក-៿᧠-᧿]")

INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u00ad\ufeff"))

# Order inside a cluster, after SIL's khnormal (Copyright (c) 2021-2024 SIL Global, MIT license;
# https://github.com/sillsdev/khmer-character-specification/blob/master/python/scripts/khnormal):
ROBAT, SUBSCRIPT, SUBSCRIPT_RO, SHIFTER = 2, 3, 3.5, 4
PRE, BELOW, ABOVE, POST, SIGN, FINAL = 6, 7, 8, 9, 10, 11
RANK = {chr(c): r for lo, hi, r in [
    (0x17B6, 0x17B6, POST), (0x17B7, 0x17BA, ABOVE), (0x17BB, 0x17BD, BELOW),
    (0x17BE, 0x17C5, PRE), (0x17C6, 0x17C6, SIGN), (0x17C7, 0x17C8, FINAL),
    (0x17C9, 0x17CA, SHIFTER), (0x17CB, 0x17CB, SIGN), (0x17CC, 0x17CC, ROBAT),
    (0x17CD, 0x17D1, SIGN), (0x17D3, 0x17D3, SIGN), (0x17DD, 0x17DD, SIGN),
] for c in range(lo, hi + 1)}
MARK_RE = re.compile("្.|.", re.S)
SPLIT_VOWELS = [(re.compile("េ([ុ-ួ]?)ី"), r"ើ\1"), (re.compile("េ([ុ-ួ]?)ា"), r"ោ\1")]


def _rank(mark: str) -> float:
    if mark[0] == "្":
        return SUBSCRIPT_RO if mark == "្រ" else SUBSCRIPT
    return RANK[mark]


def _order(m: re.Match) -> str:
    c = m.group(0)
    if len(c) < 3:
        return c
    c = c[0] + "".join(sorted(MARK_RE.findall(c[1:]), key=_rank))
    for split, joined in SPLIT_VOWELS:
        c = split.sub(joined, c)
    return c


def clusters(text: str) -> list[str]:
    """Split text into Khmer character clusters; any other character is its own unit."""
    return CLUSTER_RE.findall(text)


def normalize(text: str) -> str:
    """NFC, drop invisible characters, one fixed order inside every Khmer cluster, join split
    vowels, collapse whitespace."""
    text = unicodedata.normalize("NFC", text).translate(INVISIBLE)
    text = CLUSTER_RE.sub(_order, text)
    return re.sub(r"\s+", " ", text).strip()


def is_khmer(text: str) -> bool:
    return bool(KHMER_RE.search(text))
