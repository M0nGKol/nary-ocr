"""Page-level scoring: line detection, page CER in reading order and without it, and order agreement.

    python -m nary.pages --gt data/pages/dev_rendered.jsonl --pred outputs/pages/oracle/dev_rendered.jsonl

A page file (ground truth or predictions) is JSON lines, one page per line:
    {"key", "image", "set", "width", "height", "partial": false, "ordered": true,
     "lines": [{"polygon": [[x, y], ...], "text": "...", "order": 0, "ignore": false}, ...]}
Predictions use the same shape (extra fields such as "confidence" are kept, not used).

Matching: a predicted line and a ground-truth line match when their polygons overlap with
IoU >= 0.5 (convex hulls, greedy by IoU), each line at most once.
  ignore   a ground-truth line marked "ignore" (no text visible there, e.g. a KHOB blank crop):
           not a miss if not found, and a prediction matching it is not a false detection.
  partial  the page is not fully annotated (KHOB Level 2): unmatched predictions may be real
           text, so they count neither as false detections nor as extra characters; precision
           and order-free CER then only say how well annotated lines were read.
  ordered  false: the annotation order is not a reading order (scene photos); no ordered CER.

Metrics, summed over pages before dividing:
  precision, recall, F1     detection at IoU 0.5
  line_cer                  edits on matched lines / their ground-truth characters
  page_cer_unordered        (edits on matched lines + characters of missed lines + characters of
                            extra predictions) / all ground-truth characters
  page_cer_ordered          edit distance between the page texts, lines joined with "\\n" in
                            ground-truth order and in predicted order / ground-truth characters
                            (reading errors, missed and extra lines and ordering errors together)
  order_agreement           share of matched line pairs that the prediction puts in the
                            ground-truth order (1.0 = same order; Kendall-style concordance)
  seconds_per_page          from the prediction file's "seconds", when present
Text-only pages ("text_only": true, a page "text" and no "lines": KhmerEduDoc) have no boxes, so
only page_cer_ordered is scored: the predicted lines joined in predicted order against the page
text, with all whitespace removed on both sides (the transcripts join a paragraph's lines into one
line, so line breaks and spaces cannot be compared). Detection metrics stay empty for these pages.
Texts are compared after nary.text.normalize(). With leaders="collapse" (--leaders collapse), a run
of 4 or more dots, underscores or ellipses (fill-in lines such as "ចម្លើយ៖ ......") counts as one "…"
on both sides, so a few long leaders do not outweigh the rest of a page; report both.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .evaluate import distance
from .text import collapse_leaders, normalize

IOU = 0.5
def _norm(text: str, leaders: str = "keep") -> str:
    t = normalize(text)
    return collapse_leaders(t) if leaders == "collapse" else t


def load_pages(path: str | Path) -> dict[str, dict]:
    pages = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                pages[p["key"]] = p
    return pages


def _hull(poly) -> np.ndarray:
    return cv2.convexHull(np.asarray(poly, np.float32).reshape(-1, 2)).reshape(-1, 2)


def poly_iou(a, b) -> float:
    """IoU of the convex hulls of two polygons."""
    pa, pb = _hull(a), _hull(b)
    area_a, area_b = cv2.contourArea(pa), cv2.contourArea(pb)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(pa, pb)
    return float(inter / (area_a + area_b - inter)) if inter > 0 else 0.0


def match(gt: list[dict], pred: list[dict], thr: float = IOU) -> list[tuple[int, int, float]]:
    """(gt index, pred index, IoU) pairs, greedy by IoU, each line used once."""
    if not gt or not pred:
        return []
    def boxes(ls):
        return np.array([[*np.min(np.reshape(x["polygon"], (-1, 2)), 0), *np.max(np.reshape(x["polygon"], (-1, 2)), 0)]
                         for x in ls])
    g, p = boxes(gt), boxes(pred)
    cands = []
    for i in range(len(gt)):           # bounding-box overlap first: pages hold up to a few hundred lines
        ov = np.where((p[:, 0] < g[i, 2]) & (p[:, 2] > g[i, 0]) & (p[:, 1] < g[i, 3]) & (p[:, 3] > g[i, 1]))[0]
        for j in ov:
            iou = poly_iou(gt[i]["polygon"], pred[j]["polygon"])
            if iou >= thr:
                cands.append((iou, i, int(j)))
    used_g, used_p, out = set(), set(), []
    for iou, i, j in sorted(cands, reverse=True):
        if i not in used_g and j not in used_p:
            used_g.add(i); used_p.add(j); out.append((i, j, iou))
    return out


def _ordered(lines: list[dict]) -> list[dict]:
    return sorted(lines, key=lambda x: x.get("order", 0))


def order_agreement(pairs: list[tuple[int, int]]) -> tuple[int, int]:
    """(concordant, total) over all pairs of matched lines; pairs are (gt order, pred order)."""
    if len(pairs) < 2:
        return 0, 0
    g = np.array([a for a, _ in pairs]); p = np.array([b for _, b in pairs])
    dg = np.sign(g[:, None] - g[None, :]); dp = np.sign(p[:, None] - p[None, :])
    iu = np.triu_indices(len(pairs), 1)
    return int((dg[iu] == dp[iu]).sum()), len(iu[0])


_WS = re.compile(r"\s+")


def score_text_only(gt_page: dict, pred_page: dict | None, leaders: str = "keep") -> dict:
    pred = sorted(enumerate((pred_page or {}).get("lines", [])), key=lambda kv: kv[1].get("order", kv[0]))
    g = _WS.sub("", _norm(gt_page.get("text", ""), leaders))
    p = _WS.sub("", "".join(_norm(x.get("text", ""), leaders) for _, x in pred))
    s = {"pages": 1, "pred_lines": len(pred), "ordered_edits": distance(p, g), "ordered_chars": len(g)}
    if pred_page and "seconds" in pred_page:
        s["seconds"] = float(pred_page["seconds"])
        s["timed_pages"] = 1
    return s


def score_page(gt_page: dict, pred_page: dict | None, leaders: str = "keep") -> dict:
    if gt_page.get("text_only"):
        return score_text_only(gt_page, pred_page, leaders)
    gt = gt_page["lines"]
    pred = (pred_page or {}).get("lines", [])
    partial, ordered = bool(gt_page.get("partial")), gt_page.get("ordered", True)
    gt_text = [_norm(x.get("text", ""), leaders) for x in gt]
    pr_text = [_norm(x.get("text", ""), leaders) for x in pred]
    ignore = [bool(x.get("ignore")) for x in gt]
    pairs = match(gt, pred)
    mg, mp = {i for i, _, _ in pairs}, {j for _, j, _ in pairs}
    s = defaultdict(float)
    s["pages"] = 1
    s["gt_lines"] = sum(not x for x in ignore)
    s["pred_lines"] = len(pred)
    s["tp"] = sum(1 for i, _, _ in pairs if not ignore[i])
    s["fn"] = s["gt_lines"] - s["tp"]
    s["fp"] = 0 if partial else sum(1 for j in range(len(pred)) if j not in mp)
    s["gt_chars"] = sum(len(t) for t, ig in zip(gt_text, ignore) if not ig)
    s["matched_chars"] = sum(len(gt_text[i]) for i, _, _ in pairs if not ignore[i])
    s["matched_edits"] = sum(distance(pr_text[j], gt_text[i]) for i, j, _ in pairs if not ignore[i])
    s["missed_chars"] = sum(len(t) for i, (t, ig) in enumerate(zip(gt_text, ignore)) if i not in mg and not ig)
    s["extra_chars"] = 0 if partial else sum(len(pr_text[j]) for j in range(len(pred)) if j not in mp)
    if ordered:
        ignored_pred = {j for i, j, _ in pairs if ignore[i]}
        g_join = "\n".join(_norm(x.get("text", ""), leaders) for x in _ordered(gt) if not x.get("ignore"))
        p_join = "\n".join(_norm(x.get("text", ""), leaders) for k, x in sorted(enumerate(pred), key=lambda kv: kv[1].get("order", kv[0]))
                           if k not in ignored_pred and (not partial or k in mp))
        s["ordered_edits"] = distance(p_join, g_join)
        s["ordered_chars"] = len(g_join)
        conc, tot = order_agreement([(gt[i].get("order", i), pred[j].get("order", j)) for i, j, _ in pairs if not ignore[i]])
        s["order_concordant"], s["order_pairs"] = conc, tot
    if pred_page and "seconds" in pred_page:
        s["seconds"] = float(pred_page["seconds"])
        s["timed_pages"] = 1
    return dict(s)


def summarize(per_page: list[dict]) -> dict:
    t = defaultdict(float)
    for s in per_page:
        for k, v in s.items():
            t[k] += v
    def div(a, b):
        return (a / b) if b else None
    p, r = div(t["tp"], t["tp"] + t["fp"]), div(t["tp"], t["tp"] + t["fn"])
    return {
        "pages": int(t["pages"]), "gt_lines": int(t["gt_lines"]), "pred_lines": int(t["pred_lines"]),
        "precision": p, "recall": r, "f1": div(2 * p * r, p + r) if p is not None and r is not None else None,
        "line_cer": div(t["matched_edits"], t["matched_chars"]),
        "page_cer_unordered": div(t["matched_edits"] + t["missed_chars"] + t["extra_chars"], t["gt_chars"]),
        "page_cer_ordered": div(t["ordered_edits"], t["ordered_chars"]),
        "order_agreement": div(t["order_concordant"], t["order_pairs"]),
        "seconds_per_page": div(t["seconds"], t["timed_pages"]),
    }


def evaluate(gt_path: str | Path, pred_path: str | Path, by: str | None = "set", leaders: str = "keep") -> dict:
    """Overall summary plus one per value of the page field `by` (set, layout, style...)."""
    gt, pred = load_pages(gt_path), load_pages(pred_path)
    missing = [k for k in gt if k not in pred]
    per = {k: score_page(g, pred.get(k), leaders) for k, g in gt.items()}
    out = {"ALL": summarize(list(per.values())), "missing_pages": len(missing), "leaders": leaders}
    if by:
        groups = defaultdict(list)
        for k, g in gt.items():
            groups[str(g.get(by, "?"))].append(per[k])
        if len(groups) > 1:
            out[f"by_{by}"] = {v: summarize(s) for v, s in sorted(groups.items())}
    return out


def _fmt(x) -> str:
    return "-" if x is None else f"{100 * x:.2f}%" if isinstance(x, float) and x <= 1.5 else f"{x:.3g}" if isinstance(x, float) else str(x)


def table(summary: dict) -> str:
    cols = ["pages", "gt_lines", "precision", "recall", "f1", "line_cer", "page_cer_unordered", "page_cer_ordered",
            "order_agreement", "seconds_per_page"]
    rows = [("ALL", summary["ALL"])] + [(f"{k}={v}", s) for key in summary if key.startswith("by_")
                                         for v, s in summary[key].items() for k in [key[3:]]]
    out = ["| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, s in rows:
        out.append(f"| {name} | " + " | ".join(_fmt(s[c]) if c != "seconds_per_page" or s[c] is None else f"{s[c]:.2f}s"
                                                for c in cols) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--by", nargs="*", default=["set"], help="page fields to break results down by (set layout style ...)")
    ap.add_argument("--leaders", choices=["keep", "collapse"], default="keep",
                    help="collapse: a run of 4+ dots or underscores counts as one character")
    ap.add_argument("--out", default=None, help="write the summary JSON here")
    a = ap.parse_args()
    summary = evaluate(a.gt, a.pred, a.by[0] if a.by else None, a.leaders)
    for extra in a.by[1:]:
        summary.update({k: v for k, v in evaluate(a.gt, a.pred, extra, a.leaders).items() if k.startswith("by_")})
    print(table(summary))
    if summary["missing_pages"]:
        print(f"{summary['missing_pages']} ground-truth pages have no prediction (scored as all lines missed)")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
