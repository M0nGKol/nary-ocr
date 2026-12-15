import importlib.util
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

spec = importlib.util.spec_from_file_location("prepare_khob", Path(__file__).resolve().parents[1] / "scripts/prepare_khob.py")
pk = importlib.util.module_from_spec(spec); spec.loader.exec_module(pk)


def _page():
    rnd = random.Random(0)
    im = Image.new("RGB", (800, 1100), "white"); dr = ImageDraw.Draw(im)
    for y in range(60, 1040, 40):
        x = 50
        while x < 720:
            w = rnd.randint(15, 70)
            dr.rectangle((x, y, x + w, y + rnd.randint(8, 22)), fill=rnd.choice(["black", "#333", "#555"]))
            x += w + rnd.randint(6, 20)
    return im


def _check(T):
    ref = _page()
    size = tuple(int(v) for v in cv2.perspectiveTransform(np.float32([[[800, 1100]]]), T)[0, 0])
    im = Image.fromarray(cv2.warpPerspective(np.array(ref), T, size, borderValue=(255, 255, 255)))
    H, why = pk.register(ref, im)
    assert H is not None, why
    corners = np.float32([[[50, 60], [720, 60], [720, 1000], [50, 1000]]])
    assert np.abs(cv2.perspectiveTransform(corners, H) - cv2.perspectiveTransform(corners, T)).max() < 1.0
    poly = np.float32([[50, 60], [720, 60], [720, 85], [50, 85]])
    assert pk.line_match(ref, im, H, [poly]) > 0.9
    return why


def test_register_recovers_a_known_warp():
    assert _check(np.float64([[1.15, 0.03, 25], [-0.02, 1.12, -18], [2e-5, 1e-5, 1]])).startswith("SIFT")


def test_ecc_fallback_when_sift_is_rejected(monkeypatch):
    monkeypatch.setattr(pk, "MIN_INLIERS", 10 ** 9)
    assert "ECC" in _check(np.float64([[1.02, 0.01, 6], [-0.01, 1.01, -5], [0, 0, 1]]))
