"""Score predictions with the KHOB official CER and standard CER (definitions: docs/DATA_RULES.md).

    python -m nary.evaluate --pred preds.tsv --labels data/khob/labels.jsonl    # preds: key<TAB>text
    python -m nary.evaluate --pred ours.tsv --pred-b chakkhu.tsv                  # paired comparison

95% confidence intervals resample whole documents (KHOB's "source" page, with every capture of
it), not lines: lines of one page share layout, font and capture, so line-level resampling would
make the intervals too narrow. Sets without a document field fall back to lines.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .text import clusters, normalize

try:
    import Levenshtein as _lev
except ImportError:  # pragma: no cover - fallback keeps the module importable
    _lev = None


def _editops_counts(a: str, b: str) -> tuple[int, int]:
    """(edit distance, insertions) turning a into b."""
    if _lev is not None:
        ops = _lev.editops(a, b)
        return len(ops), sum(1 for op in ops if op[0] == "insert")
    n, m = len(a), len(b)
    d = [[(0, 0)] * (m + 1) for _ in range(n + 1)]
    for j in range(1, m + 1):
        d[0][j] = (j, j)
    for i in range(1, n + 1):
        d[i][0] = (i, 0)
        for j in range(1, m + 1):
            sub = d[i - 1][j - 1]
            sub = (sub[0] + (a[i - 1] != b[j - 1]), sub[1])
            dele = (d[i - 1][j][0] + 1, d[i - 1][j][1])
            ins = (d[i][j - 1][0] + 1, d[i][j - 1][1] + 1)
            d[i][j] = min(sub, dele, ins, key=lambda x: x[0])
    return d[n][m]


def distance(a: str, b: str) -> int:
    if _lev is not None:
        return _lev.distance(a, b)
    return _editops_counts(a, b)[0]


def khob_official_cer(prediction: str, label: str, case_sensitive: bool = False) -> float:
    """Exactly the per-line formula of KHOB's scripts/evaluate.py."""
    prediction, label = prediction.strip(), label.strip()
    if not case_sensitive:
        prediction, label = prediction.lower(), label.lower()
    dist, inserts = _editops_counts(prediction, label)
    denom = len(prediction) + inserts
    return 0.0 if denom == 0 else dist / denom


def khob_exact_match(prediction: str, label: str) -> int:
    return int(prediction.strip().lower() == label.strip().lower())


def standard_cer(predictions: list[str], labels: list[str]) -> float:
    """Total edits / total label characters, after normalization."""
    edits = chars = 0
    for p, t in zip(predictions, labels):
        p, t = normalize(p), normalize(t)
        edits += distance(p, t)
        chars += len(t)
    return edits / max(chars, 1)


def cluster_error_rate(predictions: list[str], labels: list[str]) -> float:
    """Like standard CER, but counted in Khmer clusters instead of code points."""
    edits = units = 0
    for p, t in zip(predictions, labels):
        pc, tc = clusters(normalize(p)), clusters(normalize(t))
        vocab = {u: chr(0xE000 + i) for i, u in enumerate(dict.fromkeys(pc + tc))}
        edits += distance("".join(vocab[u] for u in pc), "".join(vocab[u] for u in tc))
        units += len(tc)
    return edits / max(units, 1)


def score(predictions: list[str], labels: list[str]) -> dict[str, float]:
    n = max(len(labels), 1)
    return {
        "lines": len(labels),
        "khob_official_cer": sum(khob_official_cer(p, t) for p, t in zip(predictions, labels)) / n,
        "khob_exact_match": sum(khob_exact_match(p, t) for p, t in zip(predictions, labels)) / n,
        "standard_cer": standard_cer(predictions, labels),
        "cluster_error_rate": cluster_error_rate(predictions, labels),
    }


def line_stats(predictions: list[str], labels: list[str]) -> np.ndarray:
    """Per line: KHOB official CER, standard edits, standard label characters."""
    out = np.zeros((len(labels), 3))
    for i, (p, t) in enumerate(zip(predictions, labels)):
        pn, tn = normalize(p), normalize(t)
        out[i] = khob_official_cer(p, t), distance(pn, tn), len(tn)
    return out


def _metrics(stats: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """weights: how many times each line is drawn -> (KHOB CER, standard CER)."""
    return np.array([(weights * stats[:, 0]).sum() / max(weights.sum(), 1),
                     (weights * stats[:, 1]).sum() / max((weights * stats[:, 2]).sum(), 1)])


def doc_bootstrap(stats: np.ndarray, docs: list[str], stats_b: np.ndarray | None = None,
                  n: int = 2000, seed: int = 0) -> dict:
    """95% intervals of KHOB CER and standard CER, resampling documents; with stats_b (a second
    system on the same lines) also the interval of the difference A - B."""
    names = sorted(set(docs))
    idx = np.array([names.index(d) for d in docs])
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=n)
    a, b = [], []
    for counts in draws:
        w = counts[idx].astype(float)
        a.append(_metrics(stats, w))
        if stats_b is not None:
            b.append(_metrics(stats_b, w))
    a = np.array(a)
    out = {"documents": len(names), "resamples": n}
    for j, m in enumerate(("khob_official_cer", "standard_cer")):
        out[m] = [float(np.percentile(a[:, j], 2.5)), float(np.percentile(a[:, j], 97.5))]
        if stats_b is not None:
            d = a[:, j] - np.array(b)[:, j]
            out[f"{m}_diff"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            out[f"{m}_p_a_not_better"] = float((d >= 0).mean())
    return out


def doc_of(r: dict) -> str:
    return str(r.get("doc") or r.get("source") or r["key"])


def load_predictions(path: str | Path) -> dict[str, str]:
    preds = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            key, _, text = line.partition("\t")
            preds[key] = text
    return preds


def report(pred_path: str, labels_path: str, label_field: str = "text_clean",
           worst_path: str | None = None, pred_b: str | None = None, resamples: int = 2000,
           seen_keys: set[str] | None = None) -> dict:
    """seen_keys: lines whose text also occurs in the training text (scripts/leak_check.py); they
    get their own group, and "ALL (text not seen in training)" leaves them out."""
    rows = [json.loads(l) for l in Path(labels_path).read_text(encoding="utf-8").splitlines() if l]
    preds = load_predictions(pred_path)
    missing = [r["key"] for r in rows if r["key"] not in preds]
    if missing:
        raise SystemExit(f"{len(missing)} labels have no prediction, e.g. {missing[:3]}")

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        task = f"{r.get('level', '')}-{r.get('task', '')}".strip("-") or "all"
        groups[task].append(r)
        groups["ALL"].append(r)
        if not r.get("blank_crop", False):
            groups["ALL (no blank crops)"].append(r)
        if seen_keys is not None:
            groups["ALL (text seen in training)" if r["key"] in seen_keys
                   else "ALL (text not seen in training)"].append(r)

    preds_b = load_predictions(pred_b) if pred_b else None
    out = {}
    for name, rs in groups.items():
        labels = [r[label_field] for r in rs]
        out[name] = score([preds[r["key"]] for r in rs], labels)
        if preds_b is not None:
            out[name]["b"] = score([preds_b.get(r["key"], "") for r in rs], labels)
        if name.startswith("ALL") and resamples:
            sb = line_stats([preds_b.get(r["key"], "") for r in rs], labels) if preds_b is not None else None
            out[name]["ci95"] = doc_bootstrap(line_stats([preds[r["key"]] for r in rs], labels),
                                              [doc_of(r) for r in rs], sb, resamples)

    print(f"label field: {label_field}")
    print(f"{'group':24s} {'lines':>6s} {'KHOB CER':>9s} {'exact':>7s} {'std CER':>8s} {'cluster ER':>10s}")
    for name in sorted(out, key=lambda k: (k.startswith("ALL"), k)):
        s = out[name]
        print(f"{name:24s} {s['lines']:6d} {s['khob_official_cer']:9.2%} {s['khob_exact_match']:7.1%} "
              f"{s['standard_cer']:8.2%} {s['cluster_error_rate']:10.2%}")
    for name in ("ALL", "ALL (no blank crops)", "ALL (text not seen in training)"):
        ci = out.get(name, {}).get("ci95")
        if not ci:
            continue
        k, st = ci["khob_official_cer"], ci["standard_cer"]
        print(f"{name}: 95% interval over {ci['documents']} documents: KHOB CER {k[0]:.2%} to {k[1]:.2%}, "
              f"std CER {st[0]:.2%} to {st[1]:.2%}")
        if "khob_official_cer_diff" in ci:
            d, b = ci["khob_official_cer_diff"], out[name]["b"]["khob_official_cer"]
            print(f"  vs B (KHOB CER {b:.2%}): difference A - B {d[0]:+.2%} to {d[1]:+.2%}, "
                  f"share of resamples where A is not better {ci['khob_official_cer_p_a_not_better']:.3f}")

    if worst_path:
        worst = sorted(rows, key=lambda r: -khob_official_cer(preds[r["key"]], r[label_field]))[:50]
        with open(worst_path, "w", encoding="utf-8") as f:
            for r in worst:
                f.write(f"{khob_official_cer(preds[r['key']], r[label_field]):.3f}\t{r['key']}\t"
                        f"{preds[r['key']]}\t{r[label_field]}\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="key<TAB>prediction file")
    ap.add_argument("--labels", default="data/khob/labels.jsonl")
    ap.add_argument("--label-field", default="text_clean", choices=["text_clean", "text"])
    ap.add_argument("--worst", default=None, help="write the 50 worst lines here")
    ap.add_argument("--json", default=None, help="also save all scores as JSON")
    ap.add_argument("--pred-b", default=None, help="a second system's predictions, for a paired comparison")
    ap.add_argument("--resamples", type=int, default=2000, help="document resamples for the 95%% intervals; 0 = none")
    ap.add_argument("--seen", default=None, help="keys whose text occurs in training (splits/<set>_seen.txt)")
    a = ap.parse_args()
    seen = set(Path(a.seen).read_text(encoding="utf-8").split()) if a.seen else None
    out = report(a.pred, a.labels, a.label_field, a.worst, a.pred_b, a.resamples, seen)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
