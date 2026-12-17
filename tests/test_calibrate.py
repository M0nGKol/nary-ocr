import importlib.util
import math
from pathlib import Path

import numpy as np

from nary.infer import Reader, calibrated, feature, scores

ROOT = Path(__file__).resolve().parents[1]


def _calibrate():
    spec = importlib.util.spec_from_file_location("calibrate", ROOT / "scripts" / "calibrate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scores_and_features():
    top = np.array([0.99, 0.6, 0.95, 0.99, 0.8])
    nb = np.array([False, True, False, True, True])
    sc = scores(top, nb)
    assert math.isclose(sc["min"], 0.6) and math.isclose(sc["path"], float(np.log(top).mean()))
    assert scores(np.array([]), np.array([], bool)) == {"min": 0.0, "path": -20.0}
    assert math.isclose(feature({"min": 0.5}, "min"), math.log(0.5))
    assert math.isclose(feature({"chars": 20}, "chars"), math.log(20)) and feature({"chars": 0}, "chars") == 0.0
    cal = {"features": ["min", "chars"], "weights": [2.0, -1.0], "bias": 1.0}
    z = 1.0 + 2.0 * math.log(0.5) - math.log(20)
    assert math.isclose(calibrated({"min": 0.5, "chars": 20}, cal), 1 / (1 + math.exp(-z)))


def test_reader_confidence_uses_the_calibration():
    r = object.__new__(Reader)
    r.run = lambda images, widths, modality="print": [("ក" * 5, 0.4, 0.9, {"min": 0.7, "path": -0.1})] * len(images)
    r.stretch, r.dense = 2.0, 0.6
    r.meta = {}
    out = r.read_scored([np.full((48, 200), 255, np.uint8)])
    assert out[0]["text"] == "ក" * 5 and out[0]["confidence"] == 0.9 and not out[0]["reread"]
    assert out[0]["scores"]["chars"] == 5 and out[0]["scores"]["min"] == 0.7
    r.meta = {"calibration": {"features": ["min"], "weights": [1.0], "bias": 0.0}}
    assert math.isclose(r.read_scored([np.full((48, 200), 255, np.uint8)])[0]["confidence"], round(0.7 / 1.7, 4))


def test_logistic_fit_and_report():
    cal = _calibrate()
    rng = np.random.default_rng(0)
    x = rng.normal(size=4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(2 * x + 0.5)))).astype(float)
    w = cal.logistic(x[:, None], y)
    assert abs(w[0] - 2) < 0.2 and abs(w[1] - 0.5) < 0.15
    rep = cal.report(cal._sig(w[0] * x + w[1]), y)
    assert rep["ece"] < 0.03 and 0.8 < rep["auroc"] < 1 and rep["lines"] == 4000
    assert cal._half("page-1") in ("fit", "check") and cal._half("page-1") == cal._half("page-1")
