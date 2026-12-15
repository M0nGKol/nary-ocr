"""Collect every shard label (no images) into one gzipped JSONL per source.

    python scripts/collect_labels.py --out data/labels [--from-dir outputs/prepare_limit1000] [--push]

Without --from-dir the tar shards are downloaded from the private shards repo, a few at a time,
and deleted once read. Each output line is {"key", "text", "split", "modality"}.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

FIELDS = ("key", "text", "split", "modality")


def tar_labels(path: str | Path) -> list[dict]:
    out = []
    with tarfile.open(path, "r|") as tf:
        for m in tf:
            if m.isfile() and m.name.endswith(".json"):
                j = json.loads(tf.extractfile(m).read())
                out.append({k: j.get(k) for k in FIELDS})
    return out


def local_shards(folder: Path) -> dict[str, list[Path]]:
    return {d.name: sorted(d.glob("*.tar")) for d in sorted(folder.iterdir())
            if d.is_dir() and any(d.glob("*.tar"))}


def push_repo() -> str:
    from prepare_datasets import PUSH_REPO
    return PUSH_REPO


def hub_shards() -> dict[str, list[str]]:
    from huggingface_hub import HfApi
    by: dict[str, list[str]] = {}
    for f in HfApi().list_repo_files(push_repo(), repo_type="dataset"):
        parts = f.split("/")
        if len(parts) == 2 and parts[1].endswith(".tar"):
            by.setdefault(parts[0], []).append(f)
    return {k: sorted(v) for k, v in sorted(by.items())}


def hub_reader(tmp: str):
    from huggingface_hub import hf_hub_download
    repo = push_repo()

    def read(path: str) -> list[dict]:
        p = hf_hub_download(repo, path, repo_type="dataset", local_dir=tmp)
        try:
            return tar_labels(p)
        finally:
            os.remove(p)
    return read


def collect(name: str, shards: list, read, out: Path, workers: int) -> dict:
    counts = {"train": 0, "val": 0}
    tmp = out / f"{name}.jsonl.gz.part"
    with gzip.open(tmp, "wt", encoding="utf-8") as g, ThreadPoolExecutor(workers) as ex:
        for i, rows in enumerate(ex.map(read, shards), 1):
            for r in rows:
                g.write(json.dumps(r, ensure_ascii=False) + "\n")
                counts[r["split"]] = counts.get(r["split"], 0) + 1
            if i % 50 == 0 or i == len(shards):
                print(f"  {name}: {i}/{len(shards)} shards, {sum(counts.values()):,} lines", flush=True)
    final = out / f"{name}.jsonl.gz"
    tmp.replace(final)
    return {"source": name, "shards": len(shards), **counts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/labels")
    ap.add_argument("--from-dir", help="read local shard folders instead of the Hub")
    ap.add_argument("--source", nargs="*", help="only these sources")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--push", action="store_true", help="upload labels/ to the private shards repo")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix="shards-", dir=out)
    if a.from_dir:
        shards, read = local_shards(Path(a.from_dir)), tar_labels
    else:
        shards, read = hub_shards(), hub_reader(tmpdir)
    if a.source:
        shards = {k: v for k, v in shards.items() if k in a.source}
    summary = []
    for name, files in shards.items():
        if (out / f"{name}.jsonl.gz").exists():
            print(f"{name}: already collected, skipped")
            continue
        summary.append(collect(name, files, read, out, a.workers))
        print(json.dumps(summary[-1]), flush=True)
    shutil.rmtree(tmpdir, ignore_errors=True)
    if a.push:
        from huggingface_hub import CommitOperationAdd, HfApi
        from prepare_datasets import PUSH_REPO, ensure_private
        api = HfApi()
        ensure_private(api)
        files = sorted(out.glob("*.jsonl.gz"))
        api.create_commit(PUSH_REPO, repo_type="dataset", commit_message=f"labels: {len(files)} sources",
                          operations=[CommitOperationAdd(f"labels/{f.name}", str(f)) for f in files])
        print(f"pushed {len(files)} files to {PUSH_REPO}/labels/")


if __name__ == "__main__":
    main()
