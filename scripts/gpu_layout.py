"""Train the layout detector on a rented GPU (Linux, SSH), without Colab: Run 1 = Retrain 2 (`layout_small2`,
the same settings as notebooks/colab_layout.ipynb), Run 2 = `layout_small3` (configs/layout_small3.yaml).

On the Mac: pack the committed code (no git history, so no GitHub token is needed on the other machine)
    git archive --format=tar.gz --prefix=nary-ocr/ -o ~/Downloads/nary-code.tgz HEAD
    scp ~/Downloads/nary-code.tgz USER@HOST:~/

On the rented machine:
    tmux new -s nary                                  # keeps running if the connection drops
    tar xzf nary-code.tgz && cd nary-ocr
    python3 -m venv .venv && source .venv/bin/activate
    pip install -q torch pyarrow && pip install -q -e ".[train]"
    read -rs HF_TOKEN && export HF_TOKEN              # paste the token, press Enter; it is not shown or saved
    python scripts/gpu_layout.py check                # GPU, disk, memory, token, uploaded data
    python scripts/gpu_layout.py all                  # check, data, smoke, run1, run2, score
(smoke = 40 steps of both runs on a few pages, nothing uploaded: it finds problems before the long runs start)

Every step can be started again: finished work is skipped, and training goes on from its last checkpoint (saved
every 20 minutes, also to the Hub). Each run uploads best.ckpt and onnx/ to Nary-ocr/nary-ocr-ckpt/<run>/ as
soon as it ends; `score` adds dev/scores.json and prints one table with the current model beside the new ones.
All files stay in --work (default ~/nary_work), so deleting that folder and nary-ocr removes everything.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CKPT = "Nary-ocr/nary-ocr-ckpt"
DATA = "Nary-ocr/nary-layout"
SETS = {"train": 6000, "train2": 8000, "train3_damage": 4000, "train3_hand": 4000, "train3_forms": 5000,
        "val": 300, "val2": 300, "val2_photo": 268, "val3_damage": 300, "val3_hand": 300, "val3_forms": 500}
OUTER = ("paragraph", "header", "footer", "heading", "title", "list_item")
STEPS = ("check", "data", "smoke", "run1", "run2", "score")


def say(msg: str) -> None:
    print(f"[gpu_layout {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd: list[str]) -> None:
    say("$ " + " ".join(map(str, cmd)))
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT)
    if r.returncode:
        raise SystemExit(f"FAILED (exit {r.returncode}): {' '.join(map(str, cmd))}")


def count(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for s in f if s.strip())


def ram_gb() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9


# ---------------------------------------------------------------- steps

def check(a) -> None:
    """Stop before the paid hours when something is missing."""
    import torch
    bad = []
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU: check `nvidia-smi` and the driver")
    free, total = (x / 1e9 for x in torch.cuda.mem_get_info())
    say(f"GPU {torch.cuda.get_device_name(0)}: {total:.0f} GB, {free:.0f} GB free; bf16 {torch.cuda.is_bf16_supported()}")
    if free < 0.85 * total:
        bad.append(f"only {free:.0f} of {total:.0f} GB GPU memory is free: another program is using this GPU")
    if not torch.cuda.is_bf16_supported():
        bad.append("this GPU has no bf16")
    a.work.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(a.work).free / 1e9
    say(f"CPU cores {os.cpu_count()}, RAM {ram_gb():.0f} GB, free disk {disk:.0f} GB, data workers {workers()}")
    if disk < 25 and not (a.work / "data/.ready").exists():
        bad.append(f"{disk:.0f} GB free disk, at least 25 GB is needed for the data and checkpoints")
    if ram_gb() < 14:
        bad.append(f"{ram_gb():.0f} GB RAM, at least 16 GB is needed")
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is not set: read -rs HF_TOKEN && export HF_TOKEN")
    from huggingface_hub import HfApi
    api = HfApi()
    try:
        have = set(api.list_repo_files(DATA, repo_type="dataset"))
        for s in SETS:
            if f"{s}-000.tar" not in have:
                bad.append(f"{DATA} has no {s}-000.tar: convert, pack and upload that set first")
    except Exception as e:
        bad.append(f"cannot read {DATA}: {type(e).__name__} (token needs read access)")
    try:
        have = set(api.list_repo_files(CKPT))
        if "layout_small/best.ckpt" not in have:
            bad.append(f"{CKPT} has no layout_small/best.ckpt")
        if "layout_small2/best.ckpt" in have:
            say("layout_small2/best.ckpt is already on the Hub: run1 will be skipped (use --force to train it again)")
        api.upload_file(path_or_fileobj=b"token check\n", path_in_repo="gpu_check.txt", repo_id=CKPT)
        say("token can write to the checkpoint repo")
    except Exception as e:
        bad.append(f"cannot read or write {CKPT}: {type(e).__name__} (token needs write access)")
    if bad:
        raise SystemExit("NOT READY:\n  - " + "\n  - ".join(bad))
    say("check passed")


def workers() -> int:
    """One core stays free; each worker may hold a copy of the page labels (about 3 GB)."""
    return max(2, min((os.cpu_count() or 4) - 1, int(ram_gb() // 3), 12))


def box_of(r: dict) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in r["polygon"]], [p[1] for p in r["polygon"]]
    return min(xs), min(ys), max(xs), max(ys)


def join_inline(regions: list[dict], lines: list[dict]) -> tuple[list[dict], int]:
    """A form_value box whose words continue a sentence, header or footer (the printed words beside it belong to
    a text region, not to a field name) goes into that region, and the region grows around it. Empty slots
    inside a text region go too. Real field values keep their box. Returns (regions, boxes joined)."""
    owner = {i: k for k, r in enumerate(regions) for i in r.get("lines", [])}
    into, n = {}, 0

    def shared(a, b):                       # share of the lower box's height that both boxes have in common
        return (min(a[3], b[3]) - max(a[1], b[1])) / max(min(a[3] - a[1], b[3] - b[1]), 1e-6)

    for k, r in enumerate(regions):
        if r["label"] != "form_value":
            continue
        b = box_of(r)
        if not r.get("lines"):              # an empty slot
            area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
            for j, o in enumerate(regions):
                if o["label"] in OUTER:
                    q = box_of(o)
                    if max(0, min(b[2], q[2]) - max(b[0], q[0])) * max(0, min(b[3], q[3]) - max(b[1], q[1])) >= 0.6 * area:
                        into[k] = j
                        break
            continue
        i = min(r["lines"])
        for step in (-1, 1):                # the printed words before it, then the ones after it
            j = i + step
            while 0 <= j < len(lines) and (j not in owner or regions[owner[j]]["label"] == "form_value"):
                j += step
            if not 0 <= j < len(lines):
                continue
            o = owner[j]
            near = max(shared(b, box_of(lines[j])), shared(b, box_of(regions[o]))) > 0.3
            if regions[o]["label"] in OUTER and near:
                into[k] = o
                break
            if step == -1 and near:         # beside a field name or in a table: a real field value
                break
    grown = {}
    for k, o in into.items():
        x0, y0, x1, y1 = box_of(regions[k])
        g = grown.get(o) or box_of(regions[o])
        grown[o] = (min(g[0], x0), min(g[1], y0), max(g[2], x1), max(g[3], y1))
    out = []
    for k, r in enumerate(regions):
        if k in into:
            n += 1
            continue
        if k in grown:
            x0, y0, x1, y1 = grown[k]
            r = dict(r, polygon=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        out.append(r)
    return out, n


def flatten(folder: Path) -> tuple[int, int]:
    """layout.jsonl -> layout_flat.jsonl with join_inline. Returns (form_value boxes, boxes joined)."""
    n = cut = 0
    out = folder / "layout_flat.jsonl"
    tmp = out.with_suffix(".tmp")
    with open(folder / "layout.jsonl", encoding="utf-8") as f, open(tmp, "w", encoding="utf-8") as g:
        for s in f:
            if s.strip():
                row = json.loads(s)
                n += sum(r["label"] == "form_value" for r in row["regions"])
                row["regions"], c = join_inline(row["regions"], row.get("lines", []))
                cut += c
                g.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    return n, cut


def data(a) -> None:
    ready = a.work / "data/.ready"
    if ready.exists():
        return say("data is ready")
    lay = a.work / "data/layout"
    # our own pages first: small, and the ones that may be missing
    sh([sys.executable, "scripts/layout_data.py", "unpack", "--repo", DATA, "--out", lay / "rendered"])
    for s, want in SETS.items():
        got = count(lay / "rendered" / s / "layout.jsonl")
        if got < want:
            raise SystemExit(f"{s}: {got} pages, expected {want}. Upload it again, then run `data` again")
    for s in ("train3_hand", "val3_hand"):
        n, cut = flatten(lay / "rendered" / s)
        say(f"{s}: {cut} of {n} form_value boxes belong to a text line and are joined with it")
    for split, extra in (("validation", ["--max-pages", "1000"]), ("train", ["--every", "3"])):
        for tries in range(3):              # a dropped connection: the script goes on where it stopped
            r = subprocess.run([sys.executable, "scripts/prepare_layout.py", "--split", split, *extra,
                                "--out", str(lay / "doclaynet")], cwd=ROOT)
            if not r.returncode:
                break
            say(f"DocLayNet {split} stopped (try {tries + 1} of 3)")
            time.sleep(10)
        else:
            raise SystemExit(f"DocLayNet {split} failed 3 times")
    n = count(lay / "doclaynet/train/layout.jsonl")
    if n < 20000:
        raise SystemExit(f"DocLayNet train has {n} pages, expected about 23,000")
    ready.touch()
    say("data is ready")


def train(a, run: str, smoke: bool = False) -> Path:
    """One run; returns its best.ckpt."""
    import torch
    out = a.work / ("smoke" if smoke else "checkpoints")
    best = out / run / "best.ckpt"
    cmd = [sys.executable, "-m", "nary.layoutdet.train", f"trainer={a.trainer}", f"data_root={a.work / 'data'}",
           f"data.workers={workers()}", f"checkpoint.dir={out}", f"log_dir={a.work / 'logs'}", f"run_name={run}",
           f"hydra.run.dir={a.work / 'hydra'}"]
    if run == "layout_small2":              # as in colab_layout.ipynb, STEP 'small2'
        D, R = "layout/doclaynet", "layout/rendered"
        cmd += ["data.sources=["
                f"{{name: doclaynet, train: {D}/train/layout.jsonl, val: {D}/validation/layout.jsonl, weight: 0.25}}, "
                f"{{name: rendered, train: {R}/train/layout.jsonl, val: {R}/val/layout.jsonl, weight: 0.15, skip_layouts: [form, receipt]}}, "
                f"{{name: rendered2, train: {R}/train2/layout.jsonl, val: {R}/val2/layout.jsonl, weight: 0.6}}, "
                f"{{name: rendered2_photo, val: {R}/val2_photo/layout.jsonl, weight: 0}}]",
                "schedule.max_steps=8000", "optim.lr=0.001", f"init_from={a.init or CKPT + ':layout_small/best.ckpt'}"]
    else:
        prev = out / "layout_small2/best.ckpt"
        cmd[3:3] = ["--config-name", "layout_small3"]
        cmd += [f"init_from={prev if prev.exists() else CKPT + ':layout_small2/best.ckpt'}"]
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 20e9:
        cmd += ["data.batch_size=8", "data.val_batch_size=4"]
    if smoke:                               # real page and batch sizes, few pages, nothing on the Hub
        cmd = [c for c in cmd if not c.startswith("schedule.max_steps")]
        cmd += ["schedule.max_steps=40", "eval.every_n_steps=40", "data.max_pages=60", "print_every_n_steps=10",
                "data.val_pages_per_source=10", "+resume=false"]
    else:
        cmd += [f"checkpoint.hub_repo={CKPT}"]
    sh(cmd + a.extra)
    if not best.exists() and (best.parent / "last.ckpt").exists():
        shutil.copyfile(best.parent / "last.ckpt", best)      # went on from the Hub copy and never beat its old best
        say(f"{run}: using last.ckpt as best.ckpt")
    if not best.exists():
        raise SystemExit(f"{run}: training ended without {best}")
    return best


def smoke(a) -> None:
    t = time.time()
    shutil.rmtree(a.work / "smoke", ignore_errors=True)
    for run in ("layout_small2", "layout_small3"):
        best = train(a, run, smoke=True)
        sh([sys.executable, "-m", "nary.layoutdet.infer", "export", best, "--out", a.work / "smoke" / run / "onnx"])
    say(f"smoke test passed in {(time.time() - t) / 60:.1f} minutes: both runs train, save and export")


def full(a, run: str) -> None:
    onnx = a.work / "onnx" / run
    if (onnx / ".uploaded").exists() and not a.force:
        return say(f"{run} is finished")
    from huggingface_hub import HfApi
    api = HfApi()
    if run == "layout_small2" and not a.force and not (a.work / "checkpoints" / run).exists() \
            and api.file_exists(CKPT, f"{run}/best.ckpt"):
        return say(f"{run}/best.ckpt is already on the Hub: skipped (--force trains it again)")
    t = time.time()
    best = train(a, run)
    sh([sys.executable, "-m", "nary.layoutdet.infer", "export", best, "--out", onnx])
    for tries in range(5):
        try:
            api.upload_file(path_or_fileobj=str(best), path_in_repo=f"{run}/best.ckpt", repo_id=CKPT)
            api.upload_folder(folder_path=str(onnx), path_in_repo=f"{run}/onnx", repo_id=CKPT)
            break
        except Exception as e:
            say(f"upload failed ({type(e).__name__}), try {tries + 1} of 5")
            time.sleep(20)
    else:
        raise SystemExit(f"{run} is trained but not uploaded. Copy it by hand: {best} and {onnx}")
    (onnx / ".uploaded").touch()
    say(f"{run}: trained and uploaded in {(time.time() - t) / 60:.0f} minutes")


def score(a) -> None:
    """The current model and the new ones on the same validation pages (drawn pages and DocLayNet, not real Khmer)."""
    from huggingface_hub import HfApi, hf_hub_download
    lay = a.work / "data/layout"
    sets = {"doclaynet": lay / "doclaynet/validation/layout.jsonl"}
    for s in SETS:
        if s.startswith("val"):
            flat = lay / "rendered" / s / "layout_flat.jsonl"
            sets[s] = flat if flat.exists() else lay / "rendered" / s / "layout.jsonl"
    got = {}
    for run in ("layout_small", "layout_small2", "layout_small3"):
        onnx = a.work / "onnx" / run / "layout.onnx"
        if not onnx.exists():
            try:
                for f in ("layout.onnx", "layout.json"):
                    p = hf_hub_download(CKPT, f"{run}/onnx/{f}")
                    onnx.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(p, onnx.parent / f)
            except Exception as e:
                say(f"{run}: no onnx here or on the Hub ({type(e).__name__}), left out")
                continue
        js = a.work / "scores" / f"{run}.json"
        js.parent.mkdir(parents=True, exist_ok=True)
        if not js.exists() or js.stat().st_mtime < onnx.stat().st_mtime:
            sh([sys.executable, "-m", "nary.layoutdet.infer", "score", onnx, "--pages", *sets.values(),
                "--limit", str(a.limit), "--json", js])
        got[run] = json.loads(js.read_text())
    lines = ["| validation pages | " + " | ".join(got) + " |", "|---|" + "---|" * len(got)]
    for name, path in sets.items():
        lines.append(f"| {name} | " + " | ".join(f"{100 * g[str(path)]['_all']['map50']:.1f}%" for g in got.values()) + " |")
    md = "\n".join(lines) + f"\n\nmAP@0.5, first {a.limit} pages of each set. In val3_hand, values inside a text line count as part of that line.\n"
    (a.work / "scores/compare.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    api = HfApi()
    for run in got:
        if run != "layout_small":
            api.upload_file(path_or_fileobj=str(a.work / "scores" / f"{run}.json"), path_in_repo=f"{run}/dev/scores.json", repo_id=CKPT)
    api.upload_file(path_or_fileobj=str(a.work / "scores/compare.md"), path_in_repo="layout_small3/dev/compare.md", repo_id=CKPT)
    say("scores uploaded. The real test is your 53 checked dev pages, on the Mac")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=(*STEPS, "all"))
    ap.add_argument("--work", type=Path, default=Path.home() / "nary_work")
    ap.add_argument("--trainer", default="l4", help="configs/trainer/<name>.yaml (l4: one GPU, bf16)")
    ap.add_argument("--limit", type=int, default=300, help="score: pages per validation set")
    ap.add_argument("--init", default=None, help="run1: start from this checkpoint instead of layout_small")
    ap.add_argument("--force", action="store_true", help="run again although it is finished")
    ap.add_argument("extra", nargs="*", help="more training settings, e.g. data.batch_size=12")
    a = ap.parse_args()
    a.work = a.work.expanduser().resolve()
    os.environ.setdefault("HF_HOME", str(a.work / "hf"))      # downloads and cache stay in the work folder
    os.environ["PYTHONPATH"] = str(ROOT / "src")
    t = time.time()
    for s in (STEPS if a.step == "all" else (a.step,)):
        {"check": check, "data": data, "smoke": smoke, "score": score,
         "run1": lambda a: full(a, "layout_small2"), "run2": lambda a: full(a, "layout_small3")}[s](a)
    say(f"done in {(time.time() - t) / 60:.0f} minutes")


if __name__ == "__main__":
    main()
