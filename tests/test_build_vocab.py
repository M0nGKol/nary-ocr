import gzip
import io
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_vocab  # noqa: E402
import collect_labels  # noqa: E402
from nary.vocab import Vocab  # noqa: E402


def make_tar(path, items):
    with tarfile.open(path, "w") as tf:
        for key, text, split in items:
            for ext, data in (("webp", b"x"), ("json", json.dumps(
                    {"key": key, "text": text, "split": split, "modality": "print", "width": 9}).encode())):
                ti = tarfile.TarInfo(f"{key}.{ext}"); ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))


def test_collect_reads_only_labels(tmp_path):
    src = tmp_path / "shards" / "demo"; src.mkdir(parents=True)
    make_tar(src / "train-000000.tar", [("a", "ព្រះ", "train"), ("b", "ស្ត្រី", "train")])
    make_tar(src / "val-000000.tar", [("c", "កម្ពុជា", "val")])
    out = tmp_path / "labels"; out.mkdir()
    shards = collect_labels.local_shards(tmp_path / "shards")
    r = collect_labels.collect("demo", shards["demo"], collect_labels.tar_labels, out, 2)
    assert (r["train"], r["val"]) == (2, 1)
    got = [json.loads(x) for x in gzip.open(out / "demo.jsonl.gz", "rt", encoding="utf-8")]
    assert {g["key"] for g in got} == {"a", "b", "c"} and set(got[0]) == set(collect_labels.FIELDS)


def test_count_uses_train_only_and_caps_copies(tmp_path):
    f = tmp_path / "s.jsonl"
    lines = [{"text": "ព្រះ", "split": "train"}] * 5 + [{"text": "ស្ត្រី", "split": "val"}]
    f.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    clu, _, stats = build_vocab.count([str(f)], "train", max_copies=3)
    assert clu["ព្រះ"] == 3 and "ស្ត្រី" not in clu
    assert stats["s"] == {"lines": 3, "capped": 2}


def test_coverage_counts_whole_clusters_and_unknown_chars():
    v = Vocab.build(["ព្រះ"], size=10)
    r = build_vocab.coverage(v, ["ព្រះ ស្ត្រី 中"])
    assert r["clusters"] == 5 and r["unk_chars"] == 1
    assert abs(r["whole"] - 3 / 5) < 1e-9
