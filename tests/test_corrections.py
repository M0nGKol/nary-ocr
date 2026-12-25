"""The Space's opt-in corrections (space/corrections.py): what is refused and what is stored."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))
import corrections as C  # noqa: E402

ITEM = {"jpeg": C.encode(np.full((40, 300), 255, np.uint8)), "text": "កម្ពុជ", "confidence": .4, "modality": "print",
        "rotation": 0, "where": "line 3", "version": "x"}


class Api:
    def __init__(self):
        self.files = {}

    def create_commit(self, operations, **k):
        for o in operations:
            f = o.path_or_fileobj
            self.files[o.path_in_repo] = f if isinstance(f, bytes) else f.getvalue()


def test_nothing_is_stored_without_consent_or_a_real_change():
    api = Api()
    for text, ok in (("កម្ពុជា", False), ("", True), (" កម្ពុជ ", True), ("ក" * 500, True)):
        with pytest.raises(C.Refused):
            C.send(ITEM, text, ok, api=api)
    assert not api.files


def test_a_correction_holds_the_line_and_nothing_about_the_visitor(monkeypatch):
    pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(C, "_sent", [])
    api = Api()
    n = C.send(ITEM, " កម្ពុជា  ១ ", True, api=api)
    js = json.loads(next(v for k, v in api.files.items() if k.endswith(f"{n}.json")))
    assert len(api.files) == 2 and js["read"] == "កម្ពុជ" and js["correct"] == "កម្ពុជា ១"
    assert set(js) == {"id", "read", "correct", "confidence", "modality", "rotation", "date", "version", "consent"}
    monkeypatch.setattr(C, "PER_HOUR", 1)
    with pytest.raises(C.Refused):
        C.send(ITEM, "កម្ពុជា", True, api=api)


def test_off_without_settings():
    if not C.ENABLED:
        with pytest.raises(C.Refused):
            C.send(ITEM, "កម្ពុជា", True)
