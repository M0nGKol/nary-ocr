import re
from pathlib import Path

import pytest

from nary.text import CLUSTER_RE, clusters, is_khmer, normalize


@pytest.mark.parametrize("word, expected", [
    ("ព្រះ", ["ព្រះ"]),
    ("ខ្ញុំ", ["ខ្ញុំ"]),
    ("កើត", ["កើ", "ត"]),
    ("ស្ត្រី", ["ស្ត្រី"]),
    ("ABC ១២", ["A", "B", "C", " ", "១", "២"]),
])
def test_clusters(word, expected):
    assert clusters(word) == expected


def test_clusters_rejoin_to_the_input():
    s = "ជាតិ សាសនា ព្រះមហាក្សត្រ 2026"
    assert "".join(clusters(s)) == s


def test_normalize():
    assert normalize("  ក​ខ \t\n គ  ") == "កខ គ"
    assert is_khmer("abc ក") and not is_khmer("abc 123")


@pytest.mark.parametrize("a, b", [
    ("ស\u17d2\u179a\u17d2\u178f\u17b8", "ស\u17d2\u178f\u17d2\u179a\u17b8"),
    ("ប\u17b8\u17ca", "ប\u17ca\u17b8"),
    ("ច\u17c6\u17b6", "ច\u17b6\u17c6"),
    ("ខ\u17c6\u17bb\u17d2\u1789", "ខ\u17d2\u1789\u17bb\u17c6"),
    ("ព\u17d2\u178e\u17cc", "ព\u17cc\u17d2\u178e"),
    ("ក\u17c1\u17b8ត", "ក\u17beត"),
    ("ក\u17c1\u17b6\u17c7", "ក\u17c4\u17c7"),
    ("ក\u17b6\u17c1\u17c7", "ក\u17c4\u17c7"),
    ("ស\u200bួ\u200cស\u200dី\u00ad\ufeff", "សួសី"),
])
def test_normalize_puts_one_order_inside_clusters(a, b):
    assert a != b and normalize(a) == normalize(b)


def test_normalize_keeps_well_typed_text_and_is_idempotent():
    s = "ជាតិ សាសនា ព្រះមហាក្សត្រ ខ្ញុំ ស្ត្រី ប៉ុន្តែ គ្រឿង កើត កោះ ធម៌ ចាំ ABC ១២៣"
    assert normalize(s) == s
    assert normalize(normalize("ក\u17c1\u17b8ស\u17d2\u179a\u17d2\u178f\u17b8")) == normalize("ក\u17c1\u17b8ស\u17d2\u179a\u17d2\u178f\u17b8")


def test_same_rules_as_renderer():
    """Only the cluster regex must match the renderer's khmer_core.py; normalize() may differ
    (skipped if the renderer is absent)."""
    for root in [Path(__file__).resolve().parents[2] / "khmer-renderer", Path.home() / "Downloads/khmer-renderer"]:
        core = root / "khmer_core.py"
        if core.exists():
            break
    else:
        pytest.skip("khmer-renderer not found next to this repo")
    src = core.read_text(encoding="utf-8")
    ns = {"re": re}
    for name in ("BASE", "TAIL"):
        exec(re.search(rf"^{name} = .*$", src, re.M).group(0), ns)
    assert re.compile(f"{ns['BASE']}{ns['TAIL']}*|.", re.S).pattern == CLUSTER_RE.pattern


def test_collapse_leaders():
    from nary.text import collapse_leaders
    assert collapse_leaders("ឈ្មោះសិស្ស៖ ............ ថ្នាក់ទី៖ ១១ក") == "ឈ្មោះសិស្ស៖ … ថ្នាក់ទី៖ ១១ក"
    assert collapse_leaders("ឈ្មោះ៖ . . . . . . ថ្ងៃ") == "ឈ្មោះ៖ … ថ្ងៃ"
    assert collapse_leaders("A__________B") == "A…B"
    assert collapse_leaders("ក ... ខ") == "ក ... ខ" and collapse_leaders("១.៥ គ.ម") == "១.៥ គ.ម"
    assert collapse_leaders("……………… ៖ ____") == "… ៖ …" and collapse_leaders("___") == "___"


def test_lookalikes_merge_but_superscripts_stay():
    from nary.text import normalize
    assert normalize("x² − 5 µm ∆t ✔ ✘ a⋅b") == "x² - 5 μm Δt ✓ ✗ a·b"
