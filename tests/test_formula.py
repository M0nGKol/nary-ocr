import random

import numpy as np
import pytest

from nary.formula.infer import ink, ink_box, prepare
from nary.formula.school import formula
from nary.formula.tex import balanced, canonical, join


@pytest.mark.parametrize("a,b", [("x ^ { 2 } _ { 1 }", "x_1^2"), ("{ \\bf C } _ { i } \\, = 1", "\\mathbf{C}_i=1"), ("\\dfrac ab", "\\frac{a}{b}"),
                                 ("f ^ { \\prime \\prime } ( x )", "f''(x)"), ("\\sqrt [ 3 ] { x + 1 }", "\\sqrt[3]{x+1}"), ("\\mu x", "\\mu x"), ("x\\geq 0", "x\\ge 0")])
def test_one_way_of_writing(a, b):
    assert join(canonical(a)) == b


def test_school_formulas_are_sound():
    r = random.Random(0)
    for _ in range(500):
        t = canonical(formula(r))
        assert t and balanced(t) and canonical(join(t)) == t


def test_picture_is_cut_to_its_ink_on_shaded_paper():
    g = np.tile(np.linspace(235, 150, 300), (80, 1))
    g[30:50, 60:240] -= 110
    x0, y0, x1, y1 = ink_box(ink(g.clip(0, 255).astype(np.uint8)))
    assert abs(x0 - 60) < 5 and abs(x1 - 240) < 5 and abs(y0 - 30) < 5 and abs(y1 - 50) < 5
    assert prepare(np.full((40, 90), 200, np.uint8)) is None
    assert all(v % 32 == 0 for v in prepare(g.astype(np.uint8)).shape[2:])
