import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_detect  # noqa: E402
from nary.detect.data import load_folder, split_of, stable_val  # noqa: E402


def record(boxes, classes, split="train"):
    return {"image_id": "kh_doc_000001", "split": split, "width": 800, "height": 1000,
            "annotations": {"bbox": boxes, "cls_id": classes}}


def test_darayut_box_to_polygon_with_shrink():
    page = prepare_detect.darayut_rows(record([[0.5, 0.1, 0.5, 0.04]], [0]), "v1")
    (x0, y0), _, (x1, y1), _ = page["lines"][0]["polygon"]
    assert (x0, x1) == (200.0, 600.0)
    d = prepare_detect.SHRINK * 40
    assert abs(y0 - (80 + d)) < 0.11 and abs(y1 - (120 - d)) < 0.11
    assert page["key"] == "v1_kh_doc_000001" and page["split"] == "train"


def test_darayut_drops_logos_and_empty_pages():
    page = prepare_detect.darayut_rows(record([[0.5, 0.1, 0.5, 0.04], [0.2, 0.2, 0.1, 0.1]], [0, 1], "val"), "v2")
    assert len(page["lines"]) == 1 and page["split"] == "val"
    assert prepare_detect.darayut_rows(record([[0.2, 0.2, 0.1, 0.1]], [1]), "v2") is None


def test_split_rule():
    assert split_of({"key": "x", "split": "val"}) == "val"
    keys = [f"page_{i:05d}" for i in range(20000)]
    val = sum(stable_val(k) for k in keys)
    assert 120 < val < 280
    assert all(split_of({"key": k}) == split_of({"key": k}) for k in keys[:50])


def test_load_folder_check_and_stats(tmp_path, capsys):
    (tmp_path / "images").mkdir()
    rows = []
    for i in range(3):
        cv2.imwrite(str(tmp_path / "images" / f"p{i}.jpg"), np.full((200, 150, 3), 255, np.uint8))
        rows.append({"key": f"p{i}", "image": f"images/p{i}.jpg", "width": 150, "height": 200,
                     "split": "val" if i == 0 else "train",
                     "lines": [{"polygon": [[10, 10], [140, 10], [140, 30], [10, 30]]},
                               {"polygon": [[1, 1], [2, 2]]}]})
    (tmp_path / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    pages = load_folder(tmp_path)
    assert len(pages) == 3 and all(len(p.polygons) == 1 for p in pages)
    assert [p.key for p in load_folder(tmp_path, "val")] == [f"{tmp_path.name}/p0"]
    prepare_detect.check([tmp_path], 2, 0)
    assert len(list((tmp_path / "check").glob("*.jpg"))) == 2
    prepare_detect.stats([tmp_path])
    assert "train pages" in capsys.readouterr().out


def test_unpack_parquet_pages(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    hub = tmp_path / "hub"
    (hub / "data").mkdir(parents=True)
    _, buf = cv2.imencode(".jpg", np.full((40, 30), 200, np.uint8))
    rows = [{"key": f"page_{i:05d}", "image": {"bytes": buf.tobytes(), "path": f"page_{i:05d}.jpg"},
             "layout": "form", "style": "scan", "width": 30, "height": 40,
             "lines": [{"id": 0, "order": 0, "text": "ក", "polygon": [[1.0, 1.0], [20.0, 1.0], [20.0, 9.0], [1.0, 9.0]]}]}
            for i in range(3)]
    pq.write_table(pa.Table.from_pylist(rows), hub / "data" / "train-00000-of-00001.parquet")
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(hub))
    prepare_detect.unpack("x/y", tmp_path / "out")
    pages = load_folder(tmp_path / "out")
    assert [p.key for p in pages] == [f"out/page_{i:05d}" for i in range(3)]
    assert pages[0].image.read_bytes() == buf.tobytes() and len(pages[0].polygons) == 1
