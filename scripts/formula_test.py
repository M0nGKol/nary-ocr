"""Score the finished formula reader (ONNX) as it is released: once on the closed im2latex test part, and on drawn
school formulas in a font that training never saw.

    python scripts/formula_test.py outputs/hub/formula --n 2000
    python scripts/formula_test.py --fill            # put the scores into the model card and the changelog

"exact": every token right. "token_error": wrong tokens per true token, in percent. CPU; about 2000 x 0.1-0.3 s per set.
im2latex test is a random sample of --n formulas (always the same one).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

from nary.formula.infer import FormulaReader
from nary.formula.tex import canonical


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?", help="formula.json, encoder.onnx, step.onnx")
    ap.add_argument("--fill", action="store_true", help="only replace the TBD_ marks in docs/MODEL_CARD.md and CHANGELOG.md with the scores in --out")
    ap.add_argument("--data", type=Path, default=Path("im2latex"), help="folder with the parquet files; downloaded when missing")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("outputs/formula_test.json"))
    a = ap.parse_args()
    if a.fill:
        res = json.loads(a.out.read_text())
        for f in (Path("docs/MODEL_CARD.md"), Path("CHANGELOG.md")):
            t = f.read_text(encoding="utf-8")
            for mark, name in (("TEX", "im2latex_test"), ("SCHOOL", "school")):
                for end, key in (("N", "formulas"), ("EXACT", "exact"), ("ERR", "token_error")):
                    t = t.replace(f"TBD_{mark}_{end}", f"{res[name][key]:,}")
            f.write_text(t, encoding="utf-8")
        return
    if a.folder is None:
        ap.error("give the formula reader's folder")
    from nary.formula.train import distance, load_rows, validation
    rows = load_rows("test", a.data)
    rows = random.Random(7).sample(rows, min(a.n, len(rows)))
    sets = {"im2latex_test": [(t, cv2.imdecode(np.frombuffer(b, np.uint8), 0)) for t, b in rows],
            "school": validation(a.data, min(a.n, 500))["school"]}
    reader, res = FormulaReader(a.folder), {}
    for name, items in sets.items():
        t0, err, n, exact, sure = time.time(), 0, 0, 0, []
        for want, g in items:
            got = reader.read(g)
            d = distance(canonical(got["latex"]) if got["latex"] else [], want)
            err, n, exact = err + d, n + len(want), exact + (d == 0)
            sure.append((got["confidence"], d == 0))
        high = [ok for c, ok in sure if c >= 0.9]
        res[name] = {"formulas": len(items), "exact": round(100 * exact / len(items), 2), "token_error": round(100 * err / n, 2),
                     "seconds_each": round((time.time() - t0) / len(items), 3), "sure_0.9": len(high),
                     "sure_0.9_exact": round(100 * sum(high) / max(1, len(high)), 2)}
        print(name, res[name], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
