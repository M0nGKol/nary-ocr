"""Opt-in corrections: a visitor fixes the text of one line and sends it to a private dataset.

Off until the Space has both settings (Settings > Variables and secrets):
    CORRECTIONS_REPO   variable  a PRIVATE Hugging Face dataset, for example Nary-ocr/nary-corrections
    CORRECTIONS_TOKEN  secret    a fine-grained token that can write to that dataset and nothing else

What is stored, and only after the visitor ticks the consent box and presses Send: the picture of that
one line, what Nary read, the corrected text, the confidence, the kind of text, the date and the
version. Never the page, the file name, or anything about the visitor. docs/CORRECTIONS.md
"""
from __future__ import annotations

import datetime
import io
import json
import os
import threading
import time
import unicodedata
import uuid

import cv2
import numpy as np

REPO, TOKEN = os.environ.get("CORRECTIONS_REPO", "").strip(), os.environ.get("CORRECTIONS_TOKEN", "").strip()
ENABLED = bool(REPO and TOKEN)
MAX_CHARS = 400
MAX_SIDE = 2000          # stored line picture, long side
PER_HOUR = 60            # for the whole Space: the Hub allows about 128 commits an hour per dataset
CONSENT = ("I may share this line, it holds nothing private, and it may be used to test and train Nary "
           "(open models, CC BY-NC 4.0).")

_sent: list[float] = []
_lock = threading.Lock()


class Refused(ValueError):
    """A correction that is not stored; the message is for the visitor."""


def encode(gray: np.ndarray) -> bytes:
    """One line crop as JPEG bytes (what is kept while the visitor looks at the result)."""
    s = min(1.0, MAX_SIDE / max(gray.shape[:2]))
    if s < 1:
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes()


def record(item: dict, text: str, consent: bool) -> dict:
    """The JSON stored next to the picture, or Refused. item: {jpeg, text, confidence, modality, rotation}."""
    if not consent:
        raise Refused("Tick the box first: a line is stored only with your permission.")
    fixed = " ".join(unicodedata.normalize("NFC", text or "").split())
    if not fixed:
        raise Refused("Type the text you see in the picture.")
    if len(fixed) > MAX_CHARS:
        raise Refused(f"One line only, please: at most {MAX_CHARS} characters.")
    if fixed == " ".join(unicodedata.normalize("NFC", item["text"]).split()):
        raise Refused("That is what Nary already read. Change the text, then send it.")
    return {"id": uuid.uuid4().hex[:12], "read": item["text"], "correct": fixed,
            "confidence": item.get("confidence"), "modality": item.get("modality"), "rotation": item.get("rotation", 0),
            "date": datetime.datetime.now(datetime.timezone.utc).date().isoformat(),
            "version": item.get("version", ""), "consent": CONSENT}


def _slot(now: float) -> None:
    with _lock:
        _sent[:] = [t for t in _sent if now - t < 3600]
        if len(_sent) >= PER_HOUR:
            raise Refused("Many corrections came in this hour. Please try again later.")
        _sent.append(now)


def send(item: dict, text: str, consent: bool, api=None) -> str:
    """Store one correction and return its id. One commit per correction: nothing is lost when the
    Space goes to sleep."""
    if not ENABLED and api is None:
        raise Refused("Corrections are not switched on in this Space.")
    rec = record(item, text, consent)
    _slot(time.time())
    from huggingface_hub import CommitOperationAdd, HfApi
    api = api or HfApi(token=TOKEN)
    folder = f"lines/{rec['date'][:7]}"
    api.create_commit(repo_id=REPO, repo_type="dataset", commit_message=f"correction {rec['id']}", operations=[
        CommitOperationAdd(f"{folder}/{rec['id']}.jpg", io.BytesIO(item["jpeg"])),
        CommitOperationAdd(f"{folder}/{rec['id']}.json", json.dumps(rec, ensure_ascii=False, indent=1).encode()),
    ])
    return rec["id"]
