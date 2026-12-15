"""Decoder language-model pretraining on plain Khmer text (data/decoder_text, from
scripts/prepare_decoder_text.py), so Phase 1b starts with a decoder that already knows Khmer.

    python -m nary.train experiment=decoder_lm trainer=l4 data_root=/content/data \
        checkpoint.hub_repo=Nary-ocr/nary-ocr-ckpt

The decoder is built exactly as inside NaryOCR (same vocabulary, sizes and memory width) and
trained with its cross-attention skipped; phase1b loads it with init_decoder_from. Segments are
encoded with the OCR vocabulary, cut to max_len ids, and batched by a token budget after sorting
a shuffled pool by length. The first `val_lines` segments of the last part file are held out.
"""
from __future__ import annotations

import gzip
import math
from datetime import timedelta
from pathlib import Path

import lightning as L
import numpy as np
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .model.decoder import Decoder
from .vocab import BOS, EOS, PAD, Vocab


def text_files(path) -> list[Path]:
    files = sorted(Path(path).glob("part-*.txt.gz"))
    if not files:
        raise FileNotFoundError(f"no part-*.txt.gz under {path}")
    return files


def lines(path: Path, start: int = 0, stop: int | None = None):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < start:
                continue
            if stop is not None and i >= stop:
                return
            line = line.strip()
            if line:
                yield line


def collate(seqs: list[list[int]]) -> dict:
    L_ = max(len(s) for s in seqs) + 1
    x = torch.full((len(seqs), L_), PAD, dtype=torch.long)
    y = torch.full((len(seqs), L_), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, : len(s) + 1] = torch.tensor([BOS] + s)
        y[i, : len(s) + 1] = torch.tensor(s + [EOS])
    return {"inputs": x, "targets": y}


class TextDataset(IterableDataset):
    def __init__(self, cfg_text, vocab: Vocab, max_len: int, split: str = "train", seed: int = 0):
        self.files = text_files(cfg_text.path)
        self.vocab, self.max_len, self.split, self.seed = vocab, max_len, split, seed
        self.budget = int(cfg_text.get("tokens_per_batch", 65536))
        self.val_lines = int(cfg_text.get("val_lines", 5000))
        self.pool = int(cfg_text.get("shuffle_buffer", 20000))
        self.lines_per_epoch = int(cfg_text.get("lines_per_epoch", 6_000_000))

    def encode(self, text: str) -> list[int] | None:
        ids = self.vocab.encode(text)[: self.max_len]
        return ids or None

    def _batches(self, seqs: list[list[int]], rng):
        seqs.sort(key=len)
        out, cur = [], []
        for s in seqs:
            if cur and (len(cur) + 1) * (max(len(cur[-1]), len(s)) + 1) > self.budget:
                out.append(cur)
                cur = []
            cur.append(s)
        if cur:
            out.append(cur)
        if rng is not None:
            rng.shuffle(out)
        return out

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        if self.split != "train":
            seqs = [s for s in map(self.encode, lines(self.files[-1], 0, self.val_lines)) if s]
            for b in self._batches(seqs[wid::nw], None):
                yield collate(b)
            return
        self._epoch = getattr(self, "_epoch", -1) + 1
        rng = np.random.default_rng([self.seed, wid, self._epoch, torch.initial_seed() % (1 << 31)])
        budget, made, pool = self.lines_per_epoch // nw, 0, []
        while made < budget:
            order = rng.permutation(len(self.files))
            for fi in order[wid::nw] if len(self.files) >= nw else order:
                f = self.files[fi]
                start = self.val_lines if f == self.files[-1] else 0
                for text in lines(f, start):
                    s = self.encode(text)
                    if not s:
                        continue
                    pool.append(s)
                    made += 1
                    if len(pool) >= self.pool or made >= budget:
                        for b in self._batches(pool, rng):
                            yield collate(b)
                        pool = []
                    if made >= budget:
                        return


class DecoderLM(L.LightningModule):
    def __init__(self, cfg, vocab: Vocab, steps_total: int):
        super().__init__()
        self.cfg, self.vocab, self.steps_total = cfg, vocab, steps_total
        d = cfg.model.decoder
        self.model = Decoder(len(vocab), layers=d.layers, d=d.d, heads=d.heads, ffn=d.ffn, max_len=d.max_len,
                             memory_dim=cfg.model.dims[-1], dropout=d.get("dropout", 0.1))
        self._val = [0.0, 0, 0]

    def _loss(self, batch):
        logits = self.model(batch["inputs"]).float()
        y = batch["targets"]
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=PAD,
                               label_smoothing=self.cfg.loss.get("decoder_lm", {}).get("label_smoothing", 0.0))
        return loss, logits, y

    def training_step(self, batch, _):
        loss, _, y = self._loss(batch)
        n = int((y != PAD).sum())
        self.log("train/lm_loss", loss.detach(), prog_bar=True, batch_size=n)
        return loss

    def validation_step(self, batch, _):
        loss, logits, y = self._loss(batch)
        mask = y != PAD
        n = int(mask.sum())
        self._val[0] += float(loss) * n
        self._val[1] += n
        self._val[2] += int(((logits.argmax(-1) == y) & mask).sum())

    def on_validation_epoch_end(self):
        total, n, right = self._val
        self._val = [0.0, 0, 0]
        if n:
            self.log("val/lm_loss", total / n, prog_bar=True)
            self.log("val/perplexity", math.exp(min(20.0, total / n)))
            self.log("val/token_acc", right / n)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["nary_cfg"] = OmegaConf.to_container(self.cfg, resolve=True)

    def configure_optimizers(self):
        from .train import lr_lambda, param_groups
        o, s = self.cfg.optim, self.cfg.schedule
        kw = {"fused": True} if self.cfg.trainer.get("fused_optimizer") and torch.cuda.is_available() else {}
        opt = torch.optim.AdamW(param_groups(self.model, o.weight_decay), lr=o.lr, betas=tuple(o.betas), **kw)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lr_lambda(self.steps_total, s.get("warmup_fraction", 0.02), s.get("final_lr_fraction", 0.01)))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


def loaders(cfg, vocab):
    from .data.shards import worker_count
    t = cfg.text
    nw = worker_count(t.get("num_workers", "auto"))
    max_len = cfg.model.decoder.max_len
    kw = {"persistent_workers": True, "prefetch_factor": 4} if nw else {}
    train = DataLoader(TextDataset(t, vocab, max_len, "train", cfg.seed), batch_size=None, num_workers=nw,
                       pin_memory=torch.cuda.is_available(), **kw)
    val = DataLoader(TextDataset(t, vocab, max_len, "val", cfg.seed), batch_size=None, num_workers=0)
    return train, val


def fit(cfg) -> None:
    from .train import EMA, HubCheckpoint, ensure_private_model_repo, resume_path, run_id, upload
    vocab = Vocab.load(cfg.vocab_path)
    train, val = loaders(cfg, vocab)
    t = cfg.text
    mean_len = float(t.get("mean_ids", 45))
    spe = cfg.schedule.get("steps_per_epoch") or max(1, int(t.lines_per_epoch * (mean_len + 1) / t.tokens_per_batch))
    total = int(spe * cfg.schedule.epochs)
    module = DecoderLM(cfg, vocab, total)
    n = sum(p.numel() for p in module.model.parameters())
    print(f"[nary.lm] decoder {n / 1e6:.2f}M parameters | about {spe} steps per epoch, {total} in total")
    ckpt_dir = Path(cfg.checkpoint.dir) / run_id(cfg)
    resume = resume_path(cfg, ckpt_dir)
    if cfg.checkpoint.get("hub_repo"):
        ensure_private_model_repo(cfg.checkpoint.hub_repo)
    saver = HubCheckpoint(hub_repo=cfg.checkpoint.get("hub_repo"), hub_path=f"{run_id(cfg)}/last.ckpt",
                          dirpath=ckpt_dir, filename="step{step}", auto_insert_metric_name=False, save_last=True,
                          save_top_k=cfg.checkpoint.get("keep_last", 3), monitor="step", mode="max",
                          train_time_interval=timedelta(minutes=cfg.checkpoint.get("every_minutes", 25)))
    tr = cfg.trainer
    trainer = L.Trainer(
        accelerator=tr.accelerator, devices=tr.devices, precision=tr.precision, max_epochs=cfg.schedule.epochs,
        max_steps=cfg.schedule.get("max_steps", -1), gradient_clip_val=cfg.optim.grad_clip_norm,
        val_check_interval=min(cfg.eval.every_n_steps, spe), check_val_every_n_epoch=None,
        callbacks=[EMA(cfg.optim.ema_decay), saver, LearningRateMonitor("step")],
        logger=CSVLogger(cfg.get("log_dir", "outputs/logs"), name=run_id(cfg)),
        log_every_n_steps=cfg.get("log_every_n_steps", 50), num_sanity_val_steps=0,
        enable_progress_bar=cfg.get("progress_bar", True))
    trainer.fit(module, train, val, ckpt_path=resume)
    trainer.validate(module, val, verbose=False)
    final = ckpt_dir / "last.ckpt"
    trainer.save_checkpoint(final)
    print(f"[nary.lm] final checkpoint: {final}")
    if cfg.checkpoint.get("hub_repo") and trainer.is_global_zero:
        if saver._thread is not None:
            saver._thread.join()
        upload(cfg.checkpoint.hub_repo, str(final), f"{run_id(cfg)}/last.ckpt")
