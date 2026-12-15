"""Turn the official KHOB download into 4,018 aligned line crops (rules: docs/DATA_RULES.md).

    python3 prepare_khob.py [TASK | --merge]    # run inside the unzipped KHOB folder
"""
import re
ZW = re.compile("[\u200b\u200c\u200d\ufeff]")

def clean(t):
    t = t.replace("\\t", " ")
    t = t.replace("t\\", " ")
    t = ZW.sub("", t)
    return re.sub(" +", " ", t).strip()
import glob, json, os, random
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

PAD = 4
MIN_INLIERS, MAX_ERR, MIN_ECC, MIN_NCC = 40, 2.0, 0.5, 0.3
REG_SIDE = 2000
TASKS = {
    ("khob-level-1-edit", "task-1"): ("L1", "pdf"),
    ("khob-level-1-edit", "task-2"): ("L1", "messenger"),
    ("khob-level-1-edit", "task-3"): ("L1", "scanner"),
    ("khob-level-1-edit", "task-4"): ("L1", "scanner_app"),
    ("level-2", "task-1"): ("L2", "day"),
    ("level-2", "task-2"): ("L2", "night"),
}

def load(path):
    im = ImageOps.exif_transpose(Image.open(path))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, "white"); bg.alpha_composite(im); im = bg
    return im.convert("RGB")

def _small_grey(im):
    g = np.array(im.convert("L")); s = min(1.0, REG_SIDE / max(g.shape))
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s

def register(ref, im):
    """(H, why): H maps ref pixels to im pixels; H is None and why says why when it fails."""
    a, sa = _small_grey(ref); b, sb = _small_grey(im)
    sift = cv2.SIFT_create(8000)
    k1, d1 = sift.detectAndCompute(a, None); k2, d2 = sift.detectAndCompute(b, None)
    why = "no SIFT features"
    if d1 is not None and d2 is not None and len(k1) > 1 and len(k2) > 1:
        m = [p[0] for p in cv2.BFMatcher().knnMatch(d1, d2, k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        why = f"{len(m)} SIFT matches"
        if len(m) >= MIN_INLIERS:
            p1 = np.float32([k1[x.queryIdx].pt for x in m]); p2 = np.float32([k2[x.trainIdx].pt for x in m])
            H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
            if H is not None:
                ok = mask.ravel() == 1
                err = float(np.median(np.linalg.norm(cv2.perspectiveTransform(p1[ok][None], H)[0] - p2[ok], axis=1)))
                why = f"SIFT {ok.sum()} inliers, {err:.2f} px"
                if ok.sum() >= MIN_INLIERS and err <= MAX_ERR:
                    return np.diag([1 / sb, 1 / sb, 1]) @ H @ np.diag([sa, sa, 1]), why
    bb = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(a, bb, warp, cv2.MOTION_AFFINE,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
    except cv2.error:
        return None, why + "; ECC did not converge"
    why += f"; ECC correlation {cc:.2f}"
    if cc < MIN_ECC:
        return None, why
    to_b = np.diag([b.shape[1] / a.shape[1] / sb, b.shape[0] / a.shape[0] / sb, 1])
    return to_b @ np.vstack([warp, [0, 0, 1]]) @ np.diag([sa, sa, 1]), why

def line_match(ref, im, H, polys):
    """Median correlation between each line in ref and the same line of im mapped back."""
    a = np.array(ref.convert("L"), np.float32)
    back = cv2.warpPerspective(np.array(im.convert("L")), np.linalg.inv(H), (a.shape[1], a.shape[0]), borderValue=255)
    scores = []
    for p in polys:
        x0, y0 = np.maximum(p.min(0).astype(int), 0); x1, y1 = p.max(0).astype(int) + 1
        A = a[y0:y1, x0:x1]; B = back[y0:y1, x0:x1].astype(np.float32)
        A, B = A - A.mean(), B - B.mean()
        scores.append(float((A * B).sum() / (np.sqrt((A * A).sum() * (B * B).sum()) + 1e-6)))
    return float(np.median(scores)) if scores else 0.0

def crop_tasks(only=None):
    os.makedirs("crops/images", exist_ok=True)
    align_dir = os.environ.get("ALIGN_DIR", "crops/khob_align")
    os.makedirs(align_dir, exist_ok=True)
    excluded = []
    for (folder, task), (level, kind) in TASKS.items():
        if only and f"{level}-{kind}" not in only:
            continue
        rows = []
        files = sorted(glob.glob(f"{folder}/{task}/*.json"))
        lo, hi = int(os.environ.get("START", 0)), int(os.environ.get("END", len(files)))
        part = "" if (lo, hi) == (0, len(files)) else f".{lo:04d}"
        for jf in files[lo:hi]:
            stem = os.path.splitext(jf)[0]
            imgs = [p for p in glob.glob(stem + ".*") if not p.lower().endswith(".json")]
            if not imgs:
                print("no image for", jf); continue
            d = json.load(open(jf, encoding="utf-8"))
            im = load(imgs[0])
            sx, sy = im.width / d["imageWidth"], im.height / d["imageHeight"]
            polys = [np.float32(s["points"]) * [sx, sy] for s in d["shapes"]]
            if level == "L1" and task != "task-1":
                ref_json = f"{folder}/task-1/{os.path.basename(jf)}"
                rd = json.load(open(ref_json, encoding="utf-8"))
                assert (rd["imageWidth"], rd["imageHeight"]) == (d["imageWidth"], d["imageHeight"]), jf
                ref = load([p for p in glob.glob(ref_json[:-5] + ".*") if not p.lower().endswith(".json")][0])
                ref_polys = [np.float32(s["points"]) * [ref.width / d["imageWidth"], ref.height / d["imageHeight"]]
                             for s in d["shapes"]]
                H, why = register(ref, im)
                if H is not None:
                    ncc = line_match(ref, im, H, ref_polys)
                    why += f", line match {ncc:.2f}"
                    if ncc < MIN_NCC:
                        H, why = None, why + " (the picture shows a different page)"
                    polys = [cv2.perspectiveTransform(p[None], H)[0] for p in ref_polys] if H is not None else ref_polys
                over = im.copy(); dr = ImageDraw.Draw(over)
                for p in polys:
                    dr.polygon([tuple(map(float, q)) for q in p], outline="lime" if H is not None else "red", width=4)
                over.thumbnail((1600, 1600)); over.save(f"{align_dir}/{level}-{kind}-{os.path.basename(stem)}.jpg", quality=85)
                print(f"{level}-{kind} {os.path.basename(stem)}: {'ok' if H is not None else 'EXCLUDED'} ({why})")
                if H is None:
                    excluded.append((f"{level}-{kind}-{os.path.basename(stem)}", len(polys), why)); continue
            for i, (s, p) in enumerate(zip(d["shapes"], polys)):
                xs, ys = p[:, 0], p[:, 1]
                box = (max(0, int(min(xs)) - PAD), max(0, int(min(ys)) - PAD),
                       min(im.width, int(max(xs)) + PAD + 1), min(im.height, int(max(ys)) + PAD + 1))
                key = f"{level}-{kind}-{os.path.basename(stem)}-{i:03d}"
                im.crop(box).save(f"crops/images/{key}.png")
                rows.append({"key": key, "image": f"images/{key}.png", "text": s["label"],
                             "level": level, "task": kind, "source": os.path.basename(stem),
                             "points": len(s["points"]), "width": box[2] - box[0], "height": box[3] - box[1]})
        with open(f"crops/labels_{level}-{kind}.jsonl{part}", "w", encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{level}-{kind}: {len(rows)} lines")
    for page, n, why in excluded:
        print(f"excluded {page} ({n} lines): {why}")

def merge():
    rows, counts = [], {}
    for (folder, task), (level, kind) in TASKS.items():
        part = f"crops/labels_{level}-{kind}.jsonl"
        pieces = sorted(glob.glob(part + ".*"))
        if pieces and not os.path.exists(part):
            with open(part, "w", encoding="utf-8") as out:
                for pc in pieces: out.write(open(pc, encoding="utf-8").read())
        if not os.path.exists(part):
            print("missing", part); continue
        for line in open(part, encoding="utf-8"):
            rows.append(json.loads(line)); counts[f"{level}-{kind}"] = counts.get(f"{level}-{kind}", 0) + 1
    for r in rows:
        r["text_clean"] = clean(r["text"])
        lo, hi = Image.open(f"crops/{r['image']}").convert("L").getextrema()
        r["blank_crop"] = hi - lo < 10
    with open("crops/labels.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    changed = sum(r["text"] != r["text_clean"] for r in rows)
    print(f"text_clean differs from text on {changed} lines; blank crops: {sum(r['blank_crop'] for r in rows)}")
    random.seed(0); pick = random.sample(rows, 60)
    sheet = Image.new("RGB", (900, 70 * len(pick)), "white"); dr = ImageDraw.Draw(sheet)
    for j, r in enumerate(pick):
        c = Image.open(f"crops/{r['image']}"); c.thumbnail((880, 48))
        dr.text((5, 70 * j + 2), f"{r['key']}", fill="red"); sheet.paste(c, (5, 70 * j + 16))
    sheet.save("crops/contact_sheet.png")
    print(counts, "total", len(rows))

if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    if args == ["--merge"]:
        merge()
    else:
        crop_tasks(set(args) or None)
        if not args:
            merge()
