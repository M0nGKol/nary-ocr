"""Training entry point (Hydra + Lightning).

    python -m nary.train experiment=overfit50 trainer=mac
    python -m nary.train experiment=phase1a trainer=a100 data_root=/content/data \
        checkpoint.hub_repo=Nary-ocr/nary-ocr-ckpt

Loss: CTC (computed in float32) alone in Phase 1a; 0.3 x CTC + 0.7 x decoder cross-entropy
(label smoothing 0.1) once `schedule.losses` includes decoder_ce. AdamW with no weight decay on
biases, norms and embeddings; linear warmup then cosine to 1% of the peak, per step; gradient
clipping at 20; EMA of the weights (0.999), used for validation and kept in the checkpoint.
Checkpoints every `checkpoint.every_minutes`; with `checkpoint.hub_repo` set, last.ckpt is also
uploaded to that private Hub repo and a new run resumes from it, so a lost Colab runtime costs
at most one interval.
"""
from __future__ import annotations

import math
import shutil
import threading
import time
from datetime import timedelta
from pathlib import Path

import hydra
import lightning as L
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import (
    Callback,
    LearningRateMonitor,
    ModelCheckpoint,
    TQDMProgressBar,
)
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig, OmegaConf, open_dict

from . import checkpoint as ckpt
from .data.augment import gpu_augment
from .data.shards import HEIGHT, make_loader
from .evaluate import cluster_error_rate, standard_cer
from .model.nary import NaryOCR, output_stride
from .vocab import BLANK, BOS, EOS, EXTRA_UNITS, PAD, SPECIALS, Vocab


def decoder_tensors(targets: list[list[int]], max_len: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """[BOS] + ids -> ids + [EOS], padded with PAD (ignored by the loss)."""
    seqs = [t[: max_len] for t in targets]
    L_ = max(len(s) for s in seqs) + 1
    dec_in = torch.full((len(seqs), L_), PAD, dtype=torch.long)
    dec_out = torch.full((len(seqs), L_), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        dec_in[i, : len(s) + 1] = torch.tensor([BOS] + s)
        dec_out[i, : len(s) + 1] = torch.tensor(s + [EOS])
    return dec_in.to(device), dec_out.to(device)


def lr_lambda(total: int, warmup_fraction: float, final_fraction: float):
    warm = max(1, int(total * warmup_fraction))

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        t = min(1.0, (step - warm) / max(1, total - warm))
        return final_fraction + (1 - final_fraction) * 0.5 * (1 + math.cos(math.pi * t))
    return f


def param_groups(model: torch.nn.Module, weight_decay: float):
    no_decay_ids = set()
    for m in model.modules():
        if isinstance(m, (torch.nn.Embedding, torch.nn.LayerNorm, torch.nn.BatchNorm2d)):
            no_decay_ids.update(id(p) for p in m.parameters(recurse=False))
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or id(p) in no_decay_ids or name.endswith((".parts", ".query")):
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


class NaryModule(L.LightningModule):
    def __init__(self, cfg: DictConfig, vocab: Vocab, steps_total: int = 1000):
        super().__init__()
        self.cfg, self.vocab, self.steps_total = cfg, vocab, steps_total
        self.model = NaryOCR.from_config(cfg.model, vocab)
        self.losses = set(cfg.schedule.get("losses", ["ctc"]))
        self.use_decoder = "decoder_ce" in self.losses and self.model.decoder is not None
        aug = cfg.data.get("augment", {}) or {}
        self.gpu_aug = aug.get("strength", "light") if aug.get("gpu", True) and not cfg.data.get("limit_lines") else None
        self.channels_last = bool(cfg.trainer.get("channels_last", False))
        self._val = []
        self._drops: dict[str, int] = {}
        self.__dict__["net"] = self.model
        if cfg.trainer.get("compile") and torch.cuda.is_available():
            self.__dict__["net"] = torch.compile(self.model, dynamic=True)

    def _images(self, batch, train: bool) -> torch.Tensor:
        x = batch["images"].float() / 255.0
        if train and self.gpu_aug:
            x = gpu_augment(x, self.gpu_aug)
        x = x * 2 - 1
        return x.contiguous(memory_format=torch.channels_last) if self.channels_last else x

    def _step(self, batch, train: bool):
        x = self._images(batch, train)
        dec_in = dec_out = None
        if self.use_decoder:
            dec_in, dec_out = decoder_tensors(batch["targets"], self.model.decoder.max_len, x.device)
        out = self.net(x, batch["modality"], batch["widths"], dec_in)
        logp = out["ctc_logits"].float().log_softmax(-1).transpose(0, 1)
        lc = self.cfg.loss.ctc
        dev = "cpu" if logp.device.type == "mps" else logp.device
        ctc = F.ctc_loss(logp.to(dev), batch["target_flat"].to(dev), out["ctc_lengths"].to(dev),
                         batch["target_lengths"].to(dev), blank=BLANK, reduction=lc.get("reduction", "mean"),
                         zero_infinity=lc.get("zero_infinity", True)).to(logp.device)
        logs = {"ctc": ctc}
        if self.use_decoder:
            ld = self.cfg.loss.decoder_ce
            ce = F.cross_entropy(out["dec_logits"].float().flatten(0, 1), dec_out.flatten(),
                                 ignore_index=PAD, label_smoothing=ld.get("label_smoothing", 0.1))
            loss = lc.weight * ctc + ld.weight * ce
            logs["decoder_ce"] = ce
        else:
            loss = ctc
        logs["loss"] = loss
        return loss, out, logs

    def training_step(self, batch, _):
        loss, _, logs = self._step(batch, True)
        n = len(batch["keys"])
        self.log_dict({f"train/{k}": v.detach() for k, v in logs.items()}, prog_bar=self.cfg.get("progress_bar", True),
                      batch_size=n)
        self.log("train/lines", float(n), reduce_fx="sum", batch_size=n)
        for k, v in (batch.get("drops") or {}).items():
            self._drops[k] = self._drops.get(k, 0) + v
        seen = sum(self._drops.values())
        if seen:
            kept = self._drops.get("kept", 0)
            self.log("data/kept_share", kept / seen, batch_size=n)
            for k, v in self._drops.items():
                if k.startswith("drop_"):
                    self.log(f"data/{k}", v / seen, batch_size=n)
        return loss

    def validation_step(self, batch, _):
        loss, out, logs = self._step(batch, False)
        ids = out["ctc_logits"].argmax(-1).tolist()
        preds = [self.vocab.ctc_decode(row[:k]) for row, k in zip(ids, out["ctc_lengths"].tolist())]
        dec = [None] * len(preds)
        if self.use_decoder:
            gen = self.model.decoder.generate(out["features"], out["mask"], BOS, EOS)
            dec = [self.vocab.decode(g) for g in gen]
        for key, p, d, t in zip(batch["keys"], preds, dec, batch["texts"]):
            self._val.append((key.rsplit("_", 2)[0], p, d, t))
        self.log_dict({f"val/{k}": v for k, v in logs.items()}, batch_size=len(preds))

    def on_validation_epoch_end(self):
        if not self._val:
            return
        rows, self._val = self._val, []
        preds, labels = [r[1] for r in rows], [r[3] for r in rows]
        self.log("val/cer", standard_cer(preds, labels), prog_bar=True)
        self.log("val/cluster_er", cluster_error_rate(preds, labels))
        self.log("val/line_acc", sum(p == t for p, t in zip(preds, labels)) / len(rows))
        if rows[0][2] is not None:
            self.log("val/decoder_cer", standard_cer([r[2] for r in rows], labels))
        for src in sorted({r[0] for r in rows}):
            sub = [r for r in rows if r[0] == src]
            self.log(f"val/cer_{src}", standard_cer([r[1] for r in sub], [r[3] for r in sub]))

    def on_save_checkpoint(self, checkpoint):
        checkpoint["nary_cfg"] = OmegaConf.to_container(self.cfg, resolve=True)

    def configure_optimizers(self):
        o = self.cfg.optim
        kw = {"fused": True} if self.cfg.trainer.get("fused_optimizer") and torch.cuda.is_available() else {}
        opt = torch.optim.AdamW(param_groups(self.model, o.weight_decay), lr=o.lr, betas=tuple(o.betas), **kw)
        s = self.cfg.schedule
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lr_lambda(self.steps_total, s.get("warmup_fraction", 0.075), s.get("final_lr_fraction", 0.01)))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


class Throughput(Callback):
    """Lines per second and the share of time spent waiting for data, logged under perf/ and printed
    as one short line every `every` steps (instead of a progress bar)."""

    def __init__(self, every: int = 200, total: int | None = None):
        self.every, self.total = every, total
        self._reset(None)

    def _reset(self, now):
        self.t0, self.prev_end, self.wait, self.lines, self.steps = now, now, 0.0, 0, 0

    @staticmethod
    def _sync(pl_module):
        if pl_module.device.type == "cuda":
            torch.cuda.synchronize(pl_module.device)

    def on_train_start(self, trainer, pl_module):
        self._reset(time.perf_counter())

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        now = time.perf_counter()
        if self.prev_end is not None:
            self.wait += now - self.prev_end
        self.lines += len(batch["keys"])

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.steps += 1
        if self.steps < self.every:
            self.prev_end = time.perf_counter()
            return
        self._sync(pl_module)
        now = time.perf_counter()
        span = max(now - self.t0, 1e-9)
        stats = {"perf/lines_per_s": self.lines / span, "perf/data_wait_share": self.wait / span,
                 "perf/step_ms": 1000 * span / self.steps}
        pl_module.log_dict(stats, batch_size=1)
        out = outputs.get("loss") if isinstance(outputs, dict) else outputs
        loss = out.item() if torch.is_tensor(out) else float("nan")
        step = trainer.global_step
        of = f"/{self.total}" if self.total else ""
        print(f"[step {step}{of}] loss {loss:.3f} | {stats['perf/lines_per_s']:.0f} lines/s | "
              f"{stats['perf/step_ms']:.0f} ms/step | waiting for data {stats['perf/data_wait_share']:.0%}", flush=True)
        self._reset(time.perf_counter())

    def on_validation_start(self, trainer, pl_module):
        self.prev_end = None

    def on_validation_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        cer = m.get("val/cer")
        if cer is not None:
            print(f"[val at step {trainer.global_step}] CER {float(cer):.4f}", flush=True)
        self._reset(time.perf_counter())


class EMA(Callback):
    """Exponential moving average of the parameters; validation runs on the averaged copy."""

    def __init__(self, decay: float = 0.999):
        self.decay, self.shadow, self.backup = decay, None, None

    def _params(self, pl_module):
        return {n: p for n, p in pl_module.model.named_parameters()}

    def on_fit_start(self, trainer, pl_module):
        if self.shadow is None:
            self.shadow = {n: p.detach().float().clone() for n, p in self._params(pl_module).items()}
        else:
            self.shadow = {n: t.to(pl_module.device) for n, t in self.shadow.items()}
        params = self._params(pl_module)
        self._pairs = ([self.shadow[n] for n in params], [p for p in params.values()])

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, *args):
        step = trainer.global_step
        d = min(self.decay, (1 + step) / (10 + step))
        shadow, params = self._pairs
        if all(p.dtype == torch.float32 for p in params):
            torch._foreach_lerp_(shadow, [p.detach() for p in params], 1 - d)
        else:
            for s, p in zip(shadow, params):
                s.lerp_(p.detach().float(), 1 - d)

    @torch.no_grad()
    def _swap(self, pl_module, to_ema: bool):
        params = self._params(pl_module)
        if to_ema:
            self.backup = {n: p.detach().clone() for n, p in params.items()}
            for n, p in params.items():
                p.copy_(self.shadow[n])
        elif self.backup is not None:
            for n, p in params.items():
                p.copy_(self.backup[n])
            self.backup = None

    def on_validation_start(self, trainer, pl_module):
        if self.shadow is not None:
            self._swap(pl_module, True)

    def on_validation_end(self, trainer, pl_module):
        self._swap(pl_module, False)

    def state_dict(self):
        return {"decay": self.decay, "shadow": {n: t.cpu() for n, t in (self.shadow or {}).items()}}

    def load_state_dict(self, state):
        self.decay, self.shadow = state["decay"], state["shadow"] or None


class HubCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that also uploads last.ckpt to a private Hub model repo, in the background."""

    def __init__(self, hub_repo: str | None = None, hub_path: str = "last.ckpt", **kw):
        super().__init__(**kw)
        self.hub_repo, self.hub_path, self._thread = hub_repo, hub_path, None

    def _save_checkpoint(self, trainer, filepath):
        super()._save_checkpoint(trainer, filepath)
        if self.hub_repo and trainer.is_global_zero and Path(filepath).name == "last.ckpt":
            if self._thread and self._thread.is_alive():
                return
            snap = str(Path(filepath).with_name("upload.ckpt"))
            shutil.copyfile(filepath, snap)
            self._thread = threading.Thread(target=upload, args=(self.hub_repo, snap, self.hub_path), daemon=True)
            self._thread.start()


def ensure_private_model_repo(repo: str):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    if not getattr(api.repo_info(repo), "private", False):
        raise SystemExit(f"{repo} is not private: refusing to upload checkpoints")
    return api


def upload(repo: str, path: str, path_in_repo: str = "last.ckpt") -> None:
    try:
        ensure_private_model_repo(repo).upload_file(path_or_fileobj=path, path_in_repo=path_in_repo,
                                                    repo_id=repo, commit_message=f"checkpoint {path_in_repo}")
        print(f"[nary.train] uploaded checkpoint to {repo}/{path_in_repo}", flush=True)
    except Exception as e:
        print(f"[nary.train] checkpoint upload failed: {e}", flush=True)


def run_id(cfg) -> str:
    return cfg.get("run_name") or cfg.model.name


def resume_path(cfg, ckpt_dir: Path) -> str | None:
    local = ckpt_dir / "last.ckpt"
    if cfg.get("resume", True) is False:
        return None
    if local.exists():
        return str(local)
    if cfg.checkpoint.get("hub_repo"):
        from huggingface_hub import hf_hub_download
        try:
            got = hf_hub_download(cfg.checkpoint.hub_repo, f"{run_id(cfg)}/last.ckpt", local_dir=ckpt_dir.parent)
            print(f"[nary.train] resuming from the Hub copy {cfg.checkpoint.hub_repo}/{run_id(cfg)}/last.ckpt")
            return got
        except Exception:
            return None
    return None


NEW_UNIT_BIAS = -2.0     # a new unit starts this much below the unit it copies, so old reads stay


def grow_vocab_rows(state: dict, model: NaryOCR, vocab: Vocab, extra: dict[str, str] = EXTRA_UNITS) -> list[str]:
    """Fit a checkpoint made with a smaller vocabulary (the first n units of `vocab`) to `model`.
    Every tensor with one row per unit (CTC head residual and bias, decoder embedding and output
    bias) and the CTC head's part embeddings get their new rows copied from the unit (or part) that
    `extra` names as most similar; biases start NEW_UNIT_BIAS lower. Returns the keys it changed."""
    from .model.heads import unit_parts
    target, changed = model.state_dict(), []
    names = None
    for key, t in list(state.items()):
        m = target.get(key)
        if m is None or m.shape == t.shape:
            continue
        if m.dim() != t.dim() or m.shape[1:] != t.shape[1:] or m.shape[0] < t.shape[0]:
            raise ValueError(f"{key}: checkpoint {tuple(t.shape)} does not fit model {tuple(m.shape)}")
        new = m.clone()
        new[: t.shape[0]] = t
        if key.endswith("parts"):                       # compositional CTC head: one row per part
            if names is None:
                names, _ = unit_parts(vocab.units, len(SPECIALS))
                index = {n: i for i, n in enumerate(names)}
            for i in range(t.shape[0], m.shape[0]):
                sim = extra.get(names[i])
                if sim is not None and index.get(sim, m.shape[0]) < t.shape[0]:
                    new[i] = t[index[sim]]
        else:                                           # one row per unit
            for i in range(t.shape[0], m.shape[0]):
                sim = vocab.index.get(extra.get(vocab.units[i], ""), -1)
                if 0 <= sim < t.shape[0]:
                    new[i] = t[sim] + (NEW_UNIT_BIAS if t.dim() == 1 else 0.0)
                elif t.dim() == 1:
                    new[i] = t.min()
        state[key] = new
        changed.append(key)
    return changed


def load_weights(model: NaryOCR, source: str | None, decoder_from: str | None = None,
                 vocab: Vocab | None = None) -> None:
    """init_from: a .ckpt path or "repo_id[:file]" on the Hub (EMA weights when present);
    init_decoder_from: a decoder language-model checkpoint, loaded into model.decoder only.
    A checkpoint with fewer units than `vocab` (Retrain D) is grown with grow_vocab_rows."""
    if source:
        state = ckpt.model_state(ckpt.read(source))
        if vocab is not None:
            grown = grow_vocab_rows(state, model, vocab)
            if grown:
                print(f"[nary.train] init_from {source}: grew {len(grown)} tensors to {len(vocab)} units: {grown}")
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[nary.train] init_from {source}: {len(missing)} missing, {len(unexpected)} unexpected keys")
    if decoder_from and model.decoder is not None:
        ck = ckpt.read(decoder_from)
        lm = (ck.get("nary_cfg") or {}).get("task") == "decoder_lm"
        state = ckpt.model_state(ck, prefix="model." if lm else "model.decoder.")
        missing, _ = model.decoder.load_state_dict(state, strict=False)
        print(f"[nary.train] decoder from {decoder_from}: {len(state)} tensors, missing {missing}")


def steps_per_epoch(cfg, train_loader) -> int:
    if cfg.schedule.get("steps_per_epoch"):
        return int(cfg.schedule.steps_per_epoch)
    if cfg.data.get("limit_lines"):
        return max(1, sum(1 for _ in train_loader))
    lines = train_loader.dataset.lines_per_epoch
    per_batch = cfg.data.batch_pixel_budget / (HEIGHT * cfg.schedule.get("mean_width", 512))
    return max(1, int(lines / per_batch))


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg, resolve=True))
    L.seed_everything(cfg.seed, workers=True)
    if torch.cuda.is_available() and cfg.trainer.get("tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if cfg.get("task", "ocr") == "decoder_lm":
        from .lm import fit
        return fit(cfg)
    vocab = Vocab.load(cfg.vocab_path)
    with open_dict(cfg):
        cfg.data.ctc_stride = output_stride(cfg.model)
    train_loader = make_loader(cfg.data, vocab, "train", seed=cfg.seed)
    limit = cfg.data.get("limit_lines")
    val_loader = (make_loader(cfg.data, vocab, "train", seed=cfg.seed) if limit
                  else make_loader(cfg.data, vocab, "val", seed=cfg.seed))
    spe = steps_per_epoch(cfg, train_loader)
    total = spe * cfg.schedule.epochs
    module = NaryModule(cfg, vocab, total)
    print(f"[nary.train] {module.model.parameter_counts()} | about {spe} steps per epoch, {total} in total")
    ckpt_dir = Path(cfg.checkpoint.dir) / run_id(cfg)
    resume = resume_path(cfg, ckpt_dir)
    if not resume and (cfg.get("init_from") or cfg.get("init_decoder_from")):
        load_weights(module.model, cfg.get("init_from"), cfg.get("init_decoder_from"), vocab)
    if cfg.checkpoint.get("hub_repo"):
        ensure_private_model_repo(cfg.checkpoint.hub_repo)
    saver = HubCheckpoint(hub_repo=cfg.checkpoint.get("hub_repo"), hub_path=f"{run_id(cfg)}/last.ckpt", dirpath=ckpt_dir,
                         filename="step{step}", auto_insert_metric_name=False, save_last=True,
                         save_top_k=cfg.checkpoint.get("keep_last", 3), monitor="step", mode="max",
                         train_time_interval=timedelta(minutes=cfg.checkpoint.get("every_minutes", 25)))
    tr = cfg.trainer
    trainer = L.Trainer(
        accelerator=tr.accelerator, devices=tr.devices, precision=tr.precision,
        max_epochs=cfg.schedule.epochs, max_steps=cfg.schedule.get("max_steps", -1),
        gradient_clip_val=cfg.optim.grad_clip_norm, val_check_interval=min(cfg.eval.every_n_steps, spe)
        if not limit else None, check_val_every_n_epoch=None if not limit else max(1, cfg.eval.every_n_steps // spe),
        limit_val_batches=cfg.eval.get("limit_val_batches", 1.0),
        callbacks=[EMA(cfg.optim.ema_decay), saver, LearningRateMonitor("step"),
                   Throughput(cfg.get("print_every_n_steps", 200), total)]
        + ([TQDMProgressBar(refresh_rate=cfg.get("progress_refresh", 20))] if cfg.get("progress_bar", True) else []),
        logger=CSVLogger(cfg.get("log_dir", "outputs/logs"), name=run_id(cfg)),
        log_every_n_steps=cfg.get("log_every_n_steps", 50), num_sanity_val_steps=0,
        enable_progress_bar=cfg.get("progress_bar", True))
    trainer.fit(module, train_loader, val_loader, ckpt_path=resume)
    trainer.validate(module, val_loader, verbose=False)
    final = ckpt_dir / "last.ckpt"
    trainer.save_checkpoint(final)
    print(f"[nary.train] final checkpoint: {final}")
    if cfg.checkpoint.get("hub_repo") and trainer.is_global_zero:
        if saver._thread is not None:
            saver._thread.join()
        upload(cfg.checkpoint.hub_repo, str(final), f"{run_id(cfg)}/last.ckpt")
        metrics = Path(trainer.logger.log_dir) / "metrics.csv"
        if metrics.exists():
            upload(cfg.checkpoint.hub_repo, str(metrics), f"{run_id(cfg)}/metrics.csv")


if __name__ == "__main__":
    main()
