"""The trainings of January 2027 on a rented GPU, one after the other: layout Run 5 (`layout_small5`, 10,000 steps with all
data), layout Run 6 (`layout_small6`, 3,000 steps, mostly real pages) and the formula reader (nary.formula, 40,000 steps). Everything it needs is in nary-gpu.tgz and on the Hub.

On the rented machine (Linux, SSH):
    tmux new -s nary                                  # keeps running if the connection drops
    tar xzf nary-gpu.tgz && cd nary-ocr && bash scripts/gpu_setup.sh
    source .venv/bin/activate
    read -rs HF_TOKEN && export HF_TOKEN              # paste the token, press Enter; it is not shown or saved
    python scripts/gpu_final.py all                   # check, data, smoke, run5, run6, formula

Each step can be started again: finished work is skipped and training goes on from its last checkpoint, which is
also on the Hub (so even a new machine can go on). Each run uploads best.ckpt and onnx/ to
Nary-ocr/nary-ocr-ckpt/<run>/ as soon as it ends. Then score both on the 53 dev pages, on the Mac.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gpu_layout import CKPT, DATA, count, flatten, ram_gb, say, sh, workers  # noqa: E402

SETS = {"train2": 8000, "train3_damage": 4000, "train3_hand": 4000, "train3_forms": 5000,
        "train4_khmer": 5000, "val4_khmer": 300, "train4_bafco": 291, "train4_cord": 795}
REAL = {"train": 340, "val": 40}        # at least this many real pages
RUNS = {"run5": "layout_small5", "run6": "layout_small6"}
BEFORE = {"layout_small5": "layout_small4", "layout_small6": "layout_small5"}
STEPS = ("check", "data", "smoke", "run5", "run6", "formula")


def tars(files) -> dict[str, list[str]]:
    return {s: sorted(f for f in files if f.startswith(f"{s}-") and f.endswith(".tar")) for s in SETS}


def check(a) -> None:
    """Stop before the paid hours when something is missing."""
    import torch
    from huggingface_hub import HfApi
    bad = []
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU: check `nvidia-smi`. Destroy this machine and rent another one")
    free, total = (x / 1e9 for x in torch.cuda.mem_get_info())
    say(f"GPU {torch.cuda.get_device_name(0)}: {total:.0f} GB, {free:.0f} GB free")
    torch.zeros(8, device="cuda").add_(1).sum().item()      # a PyTorch that does not know this GPU fails here
    if free < 0.85 * total:
        bad.append(f"only {free:.0f} of {total:.0f} GB GPU memory is free")
    if not torch.cuda.is_bf16_supported():
        bad.append("this GPU has no bf16")
    a.work.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(a.work).free / 1e9
    say(f"CPU cores {os.cpu_count()}, RAM {ram_gb():.0f} GB, free disk {disk:.0f} GB, data workers {workers()}")
    if disk < 20 and not (a.work / "data/.ready_final").exists():
        bad.append(f"{disk:.0f} GB free disk, at least 20 GB is needed")
    if ram_gb() < 14:
        bad.append(f"{ram_gb():.0f} GB RAM, at least 16 GB is needed")
    if (os.cpu_count() or 1) < 6:
        say("WARNING: fewer than 6 CPU cores. The GPU will wait for the pages, so training is slower and costs more")
    for s, n in REAL.items():
        if count(ROOT / "real_data" / s / "layout.jsonl") < n:
            bad.append(f"real_data/{s} has fewer than {n} pages: nary-gpu.tgz is not complete")
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is not set: read -rs HF_TOKEN && export HF_TOKEN")
    api = HfApi()
    try:
        for s, f in tars(api.list_repo_files(DATA, repo_type="dataset")).items():
            if not f:
                bad.append(f"{DATA} has no {s}-000.tar: upload it from the Mac first")
    except Exception as e:
        bad.append(f"cannot read {DATA}: {type(e).__name__} (the token needs read access to it)")
    try:
        have = set(api.list_repo_files(CKPT))
        if "layout_small4/best.ckpt" not in have:
            bad.append(f"{CKPT} has no layout_small4/best.ckpt to start from")
        api.upload_file(path_or_fileobj=b"token check\n", path_in_repo="gpu_check.txt", repo_id=CKPT)
        say("the token can read the data and write to the checkpoint repo")
    except Exception as e:
        bad.append(f"cannot read or write {CKPT}: {type(e).__name__} (the token needs write access)")
    if bad:
        raise SystemExit("NOT READY:\n  - " + "\n  - ".join(bad))
    say("check passed")


def data(a) -> None:
    ready = a.work / "data/.ready_final"
    if ready.exists():
        return say("data is ready")
    from huggingface_hub import HfApi, hf_hub_download
    lay = a.work / "data/layout"
    out = lay / "rendered"
    out.mkdir(parents=True, exist_ok=True)
    for s, files in tars(HfApi().list_repo_files(DATA, repo_type="dataset")).items():
        if count(out / s / "layout.jsonl") < SETS[s] or not (out / s / ".done").exists():
            for f in files:
                with tarfile.open(hf_hub_download(DATA, f, repo_type="dataset")) as t:
                    t.extractall(out, filter="data")
            n, pics = count(out / s / "layout.jsonl"), sum(1 for _ in (out / s / "images").glob("*.jpg"))
            if n < SETS[s] or pics < n:
                raise SystemExit(f"{s}: {n} pages and {pics} pictures, expected {SETS[s]}. Upload that set again")
            (out / s / ".done").touch()
        say(f"{s}: {SETS[s]} pages")
    n, cut = flatten(out / "train3_hand")
    say(f"train3_hand: {cut} of {n} form_value boxes belong to a text line and are joined with it")
    shutil.rmtree(lay / "real", ignore_errors=True)
    shutil.copytree(ROOT / "real_data", lay / "real")
    say(f"real pages: {count(lay / 'real/train/layout.jsonl')} for training, {count(lay / 'real/val/layout.jsonl')} for validation")
    for tries in range(3):                  # every 15th group of pages: about 4,600, enough for its 5-9% share
        if not subprocess.run([sys.executable, "scripts/prepare_layout.py", "--split", "train", "--every", "15",
                               "--out", str(lay / "doclaynet")], cwd=ROOT).returncode:
            break
        say(f"DocLayNet stopped (try {tries + 1} of 3)")
        time.sleep(10)
    if count(lay / "doclaynet/train/layout.jsonl") < 3000:
        raise SystemExit("DocLayNet has fewer than 3,000 pages. Run `python scripts/gpu_final.py all` again")
    ready.touch()
    say("data is ready")


def command(a, run: str, out: Path, batch: int) -> list[str]:
    prev = out / BEFORE[run] / "best.ckpt"
    init = prev if prev.exists() else f"{CKPT}:{BEFORE[run]}/best.ckpt"
    if a.init and run == "layout_small5":
        init = a.init
    return [sys.executable, "-m", "nary.layoutdet.train", "--config-name", run, f"trainer={a.trainer}",
            f"data_root={a.work / 'data'}", f"data.workers={workers()}", f"data.batch_size={batch}", f"init_from={init}",
            f"checkpoint.dir={out}", f"log_dir={a.work / 'logs'}", f"hydra.run.dir={a.work / 'hydra'}"]


def smoke(a) -> None:
    """A few steps at the largest page size: finds problems and the batch size that fits before the long runs."""
    done = a.work / "batch.json"
    if done.exists():
        return say(f"smoke test passed earlier, batch size {json.loads(done.read_text())['batch']}")
    t, out = time.time(), a.work / "smoke"
    for batch in (16, 12, 8):
        shutil.rmtree(out, ignore_errors=True)
        cmd = command(a, "layout_small5", out, batch) + [
            "schedule.max_steps=30", "eval.every_n_steps=30", "data.long_side=[1152,1152]", "data.max_pages=60",
            "data.val_pages_per_source=6", "print_every_n_steps=10", "+resume=false"] + a.extra
        say(f"trying batch size {batch}")
        if not subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode:
            break
    else:
        raise SystemExit("the smoke test failed. Send Claude the last 30 lines above")
    sh([sys.executable, "-m", "nary.layoutdet.infer", "export", out / "layout_small5/best.ckpt", "--out", out / "onnx"])
    done.write_text(json.dumps({"batch": batch}))
    say(f"smoke test passed in {(time.time() - t) / 60:.1f} minutes with batch size {batch}")


def upload(run: str, best: Path, onnx: Path) -> None:
    from huggingface_hub import HfApi
    api = HfApi()
    for tries in range(5):
        try:
            api.upload_file(path_or_fileobj=str(best), path_in_repo=f"{run}/best.ckpt", repo_id=CKPT)
            api.upload_folder(folder_path=str(onnx), path_in_repo=f"{run}/onnx", repo_id=CKPT)
            return
        except Exception as e:
            say(f"upload failed ({type(e).__name__}), try {tries + 1} of 5")
            time.sleep(20)
    raise SystemExit(f"{run} is trained but not uploaded. Do NOT destroy the machine. Files: {best} and {onnx}")


def full(a, run: str) -> None:
    onnx, out = a.work / "onnx" / run, a.work / "checkpoints"
    if (onnx / ".uploaded").exists():
        return say(f"{run} is finished")
    t = time.time()
    f = a.work / "batch.json"
    batch = json.loads(f.read_text())["batch"] if f.exists() else 12
    sh(command(a, run, out, batch) + [f"checkpoint.hub_repo={'null' if a.no_upload else CKPT}"] + a.extra)
    best = out / run / "best.ckpt"
    if not best.exists():                   # went on from the Hub copy and never beat its old best
        shutil.copyfile(best.parent / "last.ckpt", best)
    sh([sys.executable, "-m", "nary.layoutdet.infer", "export", best, "--out", onnx])
    if not a.no_upload:
        upload(run, best, onnx)
    (onnx / ".uploaded").touch()
    say(f"{run}: trained and uploaded in {(time.time() - t) / 60:.0f} minutes")


def formula(a) -> None:
    """The formula reader: a short test first, then the training. It downloads im2latex-100k itself (337 MB, CC0)."""
    out = a.work / "formula"
    if (out / ".uploaded").exists():
        return say("formula is finished")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        sh([sys.executable, "-m", "pip", "install", "-q", "matplotlib"])
    cmd = [sys.executable, "-m", "nary.formula.train"]
    if not (out / ".tested").exists():
        test = a.work / "formula_test"
        shutil.rmtree(test, ignore_errors=True)
        sh(cmd + ["--out", test, "--steps", "40", "--eval-every", "40", "--val", "32", "--limit", "2000"])
        out.mkdir(parents=True, exist_ok=True)
        (out / ".tested").touch()
    t = time.time()
    sh(cmd + ["--out", out, "--steps", a.formula_steps] + ([] if a.no_upload else ["--hub", CKPT]))
    (out / ".uploaded").touch()
    say(f"formula: trained and uploaded in {(time.time() - t) / 60:.0f} minutes")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=(*STEPS, "all"))
    ap.add_argument("--work", type=Path, default=Path.home() / "nary_work")
    ap.add_argument("--trainer", default="l4", help="configs/trainer/<name>.yaml (l4: one GPU, bf16)")
    ap.add_argument("--init", default=None, help="run5: start from this checkpoint instead of layout_small4")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--formula-steps", type=int, default=40000)
    ap.add_argument("extra", nargs="*", help="more training settings, e.g. schedule.max_steps=8000")
    a = ap.parse_args()
    a.work = a.work.expanduser().resolve()
    os.environ.setdefault("HF_HOME", str(a.work / "hf"))
    os.environ["PYTHONPATH"] = str(ROOT / "src")
    t = time.time()
    for s in (STEPS if a.step == "all" else (a.step,)):
        if s in RUNS:
            full(a, RUNS[s])
        else:
            {"check": check, "data": data, "smoke": smoke, "formula": formula}[s](a)
    say(f"ALL DONE in {(time.time() - t) / 60:.0f} minutes" if a.step == "all" else f"{a.step} done")
    if a.step == "all":
        say("All models are on the Hub. Score them on the Mac, then DESTROY this machine on vast.ai (Stop still costs money)")


if __name__ == "__main__":
    main()
