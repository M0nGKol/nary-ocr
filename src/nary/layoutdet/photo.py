"""Turn a flat page into something like a phone photo, on the fly, in grey.

    img, boxes, ids = photo(img, boxes, ids, long_side, rng)

The page may first fade like thermal paper, get fold lines and bend a little; it is then turned (up to
about 8 degrees), seen at an angle and laid on a background (wood, tiles, cloth, a plain desk, a
keyboard, a desk with things on it) that fills 5-45% of the picture, or runs off its edge; last come
uneven light, soft shadows, blur, noise and JPEG. Boxes follow the page: each becomes the upright box
around its moved outline; a box less than half inside the picture is dropped. `scan` is the mild
version: a slightly turned page on the scanner's white or dark glass, uneven grey, no perspective.

Everything on the background is drawn by code: no photo of anyone's desk is used.
"""
from __future__ import annotations

import math
import random

import cv2
import numpy as np

BANK_SIZE, BANK_SIDE = 24, 1280   # backgrounds drawn once per worker, then cropped, turned and re-lit
VISIBLE = 0.5                     # a box stays when at least this share of it is inside the picture
_bank: list[np.ndarray] = []


# --- backgrounds ---------------------------------------------------------------------------------

def _cloud(h: int, w: int, cells: int, r: np.random.Generator, stretch: float = 1.0) -> np.ndarray:
    """Smooth noise in 0..1 with about `cells` spots across; stretch > 1 draws it out along x."""
    g = r.random((max(2, cells), max(2, round(cells / stretch)))).astype(np.float32)
    return np.clip(cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0, 255).astype(np.uint8)


def _wood(n: int, r: np.random.Generator) -> np.ndarray:
    base, amp = r.uniform(60, 190), r.uniform(15, 45)
    img = base + amp * (_cloud(n, n, 200, r, 60) - .5) + amp * (_cloud(n, n, 40, r, 20) - .5)
    if r.random() < .7:                                          # planks
        step = int(r.integers(n // 7, n // 3))
        for y in range(int(r.integers(0, step)), n, step):
            img[y:y + int(r.integers(2, 6))] -= 35
            img[y:y + step] += r.uniform(-14, 14)
    return _u8(img)


def _plain(n: int, r: np.random.Generator) -> np.ndarray:
    return _u8(r.uniform(35, 225) + 24 * (_cloud(n, n, 4, r) - .5) + r.normal(0, r.uniform(1, 6), (n, n)))


def _cloth(n: int, r: np.random.Generator) -> np.ndarray:
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    p, q = r.uniform(4, 14), r.uniform(4, 14)
    img = r.uniform(50, 190) + r.uniform(6, 20) * (np.sin(2 * np.pi * x / p) + np.sin(2 * np.pi * y / q))
    if r.random() < .5:                                          # a checked or striped cloth (krama-like)
        s = r.uniform(40, 130)
        img += r.uniform(15, 40) * np.sign(np.sin(2 * np.pi * x / s))
        if r.random() < .7:
            img += r.uniform(15, 40) * np.sign(np.sin(2 * np.pi * y / s))
    return _u8(img + 40 * (_cloud(n, n, 5, r) - .5))


def _tiles(n: int, r: np.random.Generator) -> np.ndarray:
    img = r.uniform(120, 220) + 50 * (_cloud(n, n, 9, r) - .5) + 24 * (_cloud(n, n, 60, r) - .5)
    s = int(r.integers(n // 5, n // 2))
    g = r.uniform(50, 130)
    for v in range(int(r.integers(0, s)), n, s):
        w = int(r.integers(3, 8))
        img[v:v + w] = g
        img[:, v:v + w] = g
    return _u8(img)


def _keyboard(n: int, r: np.random.Generator) -> np.ndarray:
    """Rows of keys with letters: text that belongs to no page."""
    dark = r.random() < .65
    body, key, ink = (40, r.uniform(15, 60), 210) if dark else (175, r.uniform(205, 245), 60)
    img = np.full((n, n), body, np.uint8)
    k = int(r.integers(70, 130))
    gap = max(4, k // 9)
    rows = ("1234567890-=", "QWERTYUIOP[]", "ASDFGHJKL;'", "ZXCVBNM,./")
    y, i = -int(r.integers(0, k)), 0
    while y < n:
        x, text = -int(r.integers(0, k)), rows[i % 4]
        j = 0
        while x < n:
            w = k if r.random() < .93 else int(k * 1.8)
            cv2.rectangle(img, (x + gap // 2, y + gap // 2), (x + w - gap, y + k - gap), int(key), -1)
            if w == k:
                cv2.putText(img, text[j % len(text)], (x + k // 4, y + k // 2), cv2.FONT_HERSHEY_SIMPLEX, k / 75, ink,
                            max(1, k // 45), cv2.LINE_AA)
            x, j = x + w, j + 1
        y, i = y + k, i + 1
    return img


def _things(n: int, r: np.random.Generator) -> np.ndarray:
    """A desk with a phone, cups, pens and cards on it."""
    img = (_wood if r.random() < .5 else _plain)(n, r)
    for _ in range(int(r.integers(5, 12))):
        c = tuple(int(v) for v in r.integers(0, n, 2))
        tone, kind = int(r.integers(10, 245)), r.random()
        if kind < .3:                                            # a cup or a plate
            a = int(r.integers(50, 170))
            cv2.circle(img, c, a, tone, -1, cv2.LINE_AA)
            cv2.circle(img, c, int(a * .8), int(r.integers(10, 245)), -1, cv2.LINE_AA)
        elif kind < .65:                                         # a pen, a cable
            d = r.integers(-420, 420, 2)
            cv2.line(img, c, (int(c[0] + d[0]), int(c[1] + d[1])), tone, int(r.integers(6, 26)), cv2.LINE_AA)
        else:                                                    # a phone, a card, a notebook
            box = cv2.boxPoints((c, (float(r.uniform(90, 300)), float(r.uniform(150, 420))), float(r.uniform(0, 180))))
            cv2.fillPoly(img, [box.astype(np.int32)], tone, cv2.LINE_AA)
    return img


KINDS = (_wood, _plain, _cloth, _tiles, _keyboard, _things)


def background(w: int, h: int, rng: random.Random) -> np.ndarray:
    if len(_bank) < BANK_SIZE:
        img = KINDS[len(_bank) % len(KINDS)](BANK_SIDE, np.random.default_rng(rng.randrange(2 ** 31)))
        _bank.append(img)
    else:
        img = _bank[rng.randrange(len(_bank))]
    s, a = max(w, h) / BANK_SIDE * rng.uniform(1.05, 1.9), rng.choice((0, 90, 180, 270)) + rng.uniform(-15, 15)
    M = cv2.getRotationMatrix2D((BANK_SIDE / 2, BANK_SIDE / 2), a, s)
    M[:, 2] += (w / 2 - BANK_SIDE / 2, h / 2 - BANK_SIDE / 2)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return cv2.convertScaleAbs(out, alpha=rng.uniform(.6, 1.15), beta=rng.uniform(-10, 25))


# --- the paper -----------------------------------------------------------------------------------

def fade(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Thermal paper: ink gone grey, weaker in some bands across the page."""
    h, w = img.shape
    r = np.random.default_rng(rng.randrange(2 ** 31))
    k = np.clip(rng.uniform(.35, .75) + .5 * (cv2.resize(r.random((rng.randint(3, 9), 3)).astype(np.float32), (w, h),
                                                         interpolation=cv2.INTER_LINEAR) - .5), .18, 1)
    return cv2.bitwise_not(cv2.multiply(cv2.bitwise_not(img), k, dtype=cv2.CV_8U))


def folds(img: np.ndarray, rng: random.Random) -> np.ndarray:
    img = img.copy()
    for _ in range(rng.randint(1, 3)):
        across = rng.random() < .6
        size = img.shape[0] if across else img.shape[1]
        n, w, d = rng.randrange(size // 8, size - size // 8), rng.randint(1, 3), rng.choice((-45, -30, 25))
        band = img[n:n + w] if across else img[:, n:n + w]
        band[:] = _u8(band.astype(np.int16) + d)
        shade = img[n + w:] if across else img[:, n + w:]
        shade[:] = cv2.convertScaleAbs(shade, alpha=rng.uniform(.93, 1.0)).reshape(shade.shape)
    return img


# --- geometry ------------------------------------------------------------------------------------

def _outline(b: np.ndarray, n: int = 9) -> np.ndarray:
    """Points along the top and bottom edges (and so the corners) of a box."""
    xs = np.linspace(b[0], b[2], n)
    return np.concatenate([np.stack([xs, np.full(n, b[1])], 1), np.stack([xs, np.full(n, b[3])], 1)]).astype(np.float32)


def _place(w: int, h: int, W: int, H: int, fill: float, angle: float, tilt: float, rng: random.Random) -> np.ndarray:
    """The homography that lays a w x h page on a W x H picture."""
    a = math.radians(angle)
    c, s = abs(math.cos(a)), abs(math.sin(a))
    k = fill * min(W / (w * c + h * s), H / (w * s + h * c))
    q = np.float32([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) * k
    q = q @ np.float32([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    q += np.float32([[rng.uniform(-tilt, tilt) * w * k, rng.uniform(-tilt, tilt) * h * k] for _ in range(4)])
    x0, y0 = q.min(0)
    x1, y1 = q.max(0)
    slack_x, slack_y = W - (x1 - x0), H - (y1 - y0)
    q += (-x0 + slack_x * rng.uniform(.15, .85), -y0 + slack_y * rng.uniform(.15, .85))
    return cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), q.astype(np.float32))


def _move_boxes(boxes, ids, M, bend, w, W, H):
    out, keep = [], []
    for b, i in zip(boxes, ids):
        p = _outline(b)
        if bend:
            p[:, 1] += bend[0] * np.sin(np.pi * p[:, 0] / w * bend[1] + bend[2])
        p = cv2.perspectiveTransform(p[None], M)[0]
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        area = max(x1 - x0, 1e-3) * max(y1 - y0, 1e-3)
        if cx1 - cx0 >= 4 and cy1 - cy0 >= 4 and (cx1 - cx0) * (cy1 - cy0) >= VISIBLE * area:
            out.append((cx0, cy0, cx1, cy1))
            keep.append(i)
    return np.asarray(out, np.float32).reshape(-1, 4), np.asarray(keep, np.int64)


def _warp(img, M, bend, W, H):
    """The page and its mask on the picture. bend = (height, waves, phase): the page's rows moved up
    and down by a sine along x."""
    h, w = img.shape
    if not bend:
        return (cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR),
                cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H), flags=cv2.INTER_LINEAR))
    N = np.linalg.inv(M).astype(np.float32)
    x, y = np.arange(W, dtype=np.float32)[None], np.arange(H, dtype=np.float32)[:, None]
    d = N[2, 0] * x + N[2, 1] * y + N[2, 2]
    u = (N[0, 0] * x + N[0, 1] * y + N[0, 2]) / d
    v = (N[1, 0] * x + N[1, 1] * y + N[1, 2]) / d
    v -= bend[0] * np.sin(np.pi / w * bend[1] * u + bend[2], dtype=np.float32)
    u, v = u.astype(np.float32), v.astype(np.float32)
    return (cv2.remap(img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT),
            cv2.remap(np.full((h, w), 255, np.uint8), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT))


# --- light and camera ----------------------------------------------------------------------------

def light(img: np.ndarray, rng: random.Random, strength: float = 1.0) -> np.ndarray:
    """A slope of light across the picture, and sometimes the soft shadow of a hand or a phone."""
    H, W = img.shape
    n = 32
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / (n - 1) - .5
    a, d = rng.uniform(0, 2 * math.pi), rng.uniform(0, .45) * strength
    g = rng.uniform(.75, 1.05) + d * (math.cos(a) * x + math.sin(a) * y)
    if rng.random() < .4 * strength:
        m = np.zeros((n, n), np.float32)
        c = np.float32([rng.uniform(0, n), rng.uniform(0, n)])
        pts = [c + rng.uniform(.25, .8) * n * np.float32([math.cos(t), math.sin(t)]) for t in np.linspace(0, 2 * math.pi, 7)[:-1]]
        cv2.fillPoly(m, [np.int32(pts)], 1.0)
        g *= 1 - rng.uniform(.15, .5) * cv2.GaussianBlur(m, (0, 0), rng.uniform(.8, 3.5))
    return cv2.multiply(img, cv2.resize(g.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR), dtype=cv2.CV_8U)


def camera(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Blur (out of focus or moved), noise, JPEG."""
    r = rng.random()
    if r < .3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(.4, 1.3))
    elif r < .42:
        n = rng.randint(3, 6)
        k = np.zeros((n, n), np.float32)
        t = rng.uniform(0, math.pi)
        c = (n - 1) / 2
        cv2.line(k, (round(c - c * math.cos(t)), round(c - c * math.sin(t))), (round(c + c * math.cos(t)), round(c + c * math.sin(t))), 1.0)
        img = cv2.filter2D(img, -1, k / max(k.sum(), 1))
    if rng.random() < .4:
        z = np.empty(img.shape, np.int16)
        cv2.setRNGSeed(rng.randrange(2 ** 31 - 1))
        cv2.randn(z, 0, rng.uniform(2, 9))
        img = cv2.add(img, z, dtype=cv2.CV_8U)
    if rng.random() < .6:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 85)])[1], cv2.IMREAD_GRAYSCALE)
    return img


def photo(img: np.ndarray, boxes: np.ndarray, ids: np.ndarray, long_side: int, rng: random.Random):
    """A phone photo of the page, `long_side` pixels on its long side, and its boxes."""
    h, w = img.shape
    if rng.random() < .3:
        img = fade(img, rng)
    if rng.random() < .25:
        img = folds(img, rng)
    if rng.random() < .7:                                        # paper is not 255 white
        img = cv2.convertScaleAbs(img, alpha=rng.uniform(.72, .97))
    own = min(max(w / h, .5), 2.0)
    aspect = rng.choice((4 / 3, 4 / 3, 4 / 3, 3 / 4, own) if w > 1.1 * h else (3 / 4, 3 / 4, 9 / 16, own, 4 / 3 if w > .8 * h else 3 / 4))
    W, H = (round(long_side * aspect), long_side) if aspect <= 1 else (long_side, round(long_side / aspect))
    fill = rng.uniform(.96, 1.08) if rng.random() < .2 else rng.uniform(.72, .97)
    angle = rng.gauss(0, 3.0) if rng.random() < .8 else rng.uniform(-9, 9)
    M = _place(w, h, W, H, fill, max(-9, min(9, angle)), rng.uniform(0, .035), rng)
    bend = (rng.uniform(.004, .016) * h * rng.choice((-1, 1)), rng.uniform(.6, 1.6), rng.uniform(0, math.pi)) if rng.random() < .35 else None
    page, mask = _warp(img, M, bend, W, H)
    bg = background(W, H, rng)
    if rng.random() < .7:                                        # the paper's own shadow on the desk
        q = cv2.resize(mask, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        q = cv2.GaussianBlur(q, (0, 0), rng.uniform(1.5, 5))
        T = np.float32([[1, 0, rng.uniform(-3, 3)], [0, 1, rng.uniform(-1, 4)]])
        q = cv2.resize(cv2.warpAffine(q, T, (W // 4, H // 4)), (W, H), interpolation=cv2.INTER_LINEAR)
        dark = cv2.bitwise_not(cv2.convertScaleAbs(q, alpha=rng.uniform(.25, .6)))
        bg = cv2.multiply(bg, dark, scale=1 / 255)
    out = cv2.add(cv2.multiply(page, mask, scale=1 / 255), cv2.multiply(bg, cv2.bitwise_not(mask), scale=1 / 255))
    boxes, ids = _move_boxes(boxes, ids, M, bend, w, W, H)
    return camera(light(out, rng), rng), boxes, ids


def scan(img: np.ndarray, boxes: np.ndarray, ids: np.ndarray, long_side: int, rng: random.Random):
    """A flatbed scan or a photocopy: a page turned by up to 2 degrees on white (or dark) glass."""
    h, w = img.shape
    if rng.random() < .15:
        img = fade(img, rng)
    s = long_side / max(h, w)
    W, H = max(8, round(w * s)), max(8, round(h * s))
    M = _place(w, h, W, H, rng.uniform(.95, 1.03), rng.uniform(-2, 2), 0.0, rng)
    glass = rng.randint(235, 255) if rng.random() < .8 else rng.randint(0, 60)
    page = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=glass)
    boxes, ids = _move_boxes(boxes, ids, M, None, w, W, H)
    return camera(light(page, rng, .3) if rng.random() < .5 else page, rng), boxes, ids
