"""Real pages with checked labels -> a short last training of the layout detector (`layout_small4`).

On the Mac, after checking the drafts in labelme in the order of the list:
    python scripts/real_pages.py pack --src ~/Downloads/nary-datasets/6-real-pages-to-download/pages --last P060_p0003
    scp -P PORT ~/Downloads/nary-real-train.tgz root@HOST:~/
Only the pages up to and including --last are packed (`--last all` for every page), so no unchecked page is
trained on. The file also holds this script and its config, so nothing else has to be copied.

On the GPU machine, after `gpu_layout.py all` has ended (HF_TOKEN is still set in that window):
    cd ~/nary-ocr && tar xzf ~/nary-real-train.tgz && python scripts/real_pages.py train

One document in eight is kept for validation, whole documents only, so no document is on both sides.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
RUN = "layout_small4"
FILES = ("scripts/real_pages.py", "configs/layout_small4.yaml")


def pack(a) -> None:
    from layout_data import labelme
    src = a.src.expanduser()
    pages = sorted(p.stem for p in src.glob("*.json"))
    if a.last != "all":
        last = Path(a.last).stem
        if last not in pages:
            raise SystemExit(f"{last} is not in {src}. Give the name as in the list, for example {pages[len(pages) // 2]}")
        pages = pages[: pages.index(last) + 1]
    docs = sorted({p.split("_")[0] for p in pages})
    held = set(docs[3::8])
    unsure = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for split in ("train", "val"):
            (tmp / "in" / split).mkdir(parents=True)
        for p in pages:
            d = json.loads((src / f"{p}.json").read_text(encoding="utf-8"))
            unsure += sum("?" in (s.get("description") or "") for s in d["shapes"])
            to = tmp / "in" / ("val" if p.split("_")[0] in held else "train")
            for f in src.glob(p + ".*"):
                shutil.copyfile(f, to / f.name)
        count = Counter()
        for split in ("train", "val"):
            r = labelme(tmp / "in" / split, tmp / "real" / split)
            count[split] = r["pages"]
            bad = [x for x in r["problems"] if "'frame'" not in x and ".csv" not in x]
            print(f"  {split}: {r['pages']} pages, {len(bad)} problems to look at")
        out = a.out.expanduser()
        with tarfile.open(out, "w:gz") as t:
            for f in FILES:
                t.add(ROOT / f, f)
            t.add(tmp / "real", "real_data")
    print(f"\n{count['train']} training and {count['val']} validation pages from {len(docs)} documents, "
          f"{unsure} boxes still marked '?' -> {out} ({out.stat().st_size / 1e6:.0f} MB)")


def train(a) -> None:
    from gpu_layout import CKPT, count, say, sh, workers
    work = a.work.expanduser().resolve()
    data, new = work / "data/layout/real", ROOT / "real_data"
    if new.exists():
        shutil.rmtree(data, ignore_errors=True)
        shutil.copytree(new, data)
    n = count(data / "train/layout.jsonl")
    if not n:
        raise SystemExit("no real pages: unpack nary-real-train.tgz in the nary-ocr folder first")
    ck = work / "checkpoints"
    init = a.init or next((str(p) for p in (ck / "layout_small3/best.ckpt", ck / "layout_small2/best.ckpt") if p.exists()),
                          f"{CKPT}:layout_small3/best.ckpt")
    say(f"{RUN}: {n} real training pages, {count(data / 'val/layout.jsonl')} for validation, starting from {init}")
    hub = "null" if a.no_upload else CKPT
    sh([sys.executable, "-m", "nary.layoutdet.train", "--config-name", RUN, f"trainer={a.trainer}", f"data_root={work / 'data'}",
        f"data.workers={workers()}", f"checkpoint.dir={ck}", f"log_dir={work / 'logs'}", f"hydra.run.dir={work / 'hydra'}",
        f"init_from={init}", f"checkpoint.hub_repo={hub}", *a.extra])
    best, onnx = ck / RUN / "best.ckpt", work / "onnx" / RUN
    if not best.exists():
        shutil.copyfile(best.parent / "last.ckpt", best)
    sh([sys.executable, "-m", "nary.layoutdet.infer", "export", best, "--out", onnx])
    if not a.no_upload:
        from huggingface_hub import HfApi
        api = HfApi()
        for tries in range(5):
            try:
                api.upload_folder(folder_path=str(onnx), path_in_repo=f"{RUN}/onnx", repo_id=CKPT)
                api.upload_file(path_or_fileobj=str(best), path_in_repo=f"{RUN}/best.ckpt", repo_id=CKPT)
                break
            except Exception as e:
                say(f"upload failed ({type(e).__name__}), try {tries + 1} of 5")
        else:
            raise SystemExit(f"trained but not uploaded. Copy by hand: {best} and {onnx}")
    say(f"{RUN}: finished. Score it on the 53 dev pages, on the Mac")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--last", required=True, help="the last page checked, or `all`")
    p.add_argument("--out", type=Path, default=Path("~/Downloads/nary-real-train.tgz"))
    t = sub.add_parser("train")
    t.add_argument("--work", type=Path, default=Path.home() / "nary_work")
    t.add_argument("--trainer", default="l4")
    t.add_argument("--init", default=None)
    t.add_argument("--no-upload", action="store_true")
    t.add_argument("extra", nargs="*", help="more training settings, e.g. schedule.max_steps=1500")
    a = ap.parse_args()
    {"pack": pack, "train": train}[a.cmd](a)


if __name__ == "__main__":
    main()
