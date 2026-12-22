"""Detector training (Hydra + Lightning), Phase 1 step 4.

    python -m nary.detect.train trainer=mac data.max_pages=8 schedule.max_steps=200     # smoke test
    python -m nary.detect.train trainer=l4 data_root=/content/data checkpoint.hub_repo=Nary-ocr/nary-ocr-ckpt

Loss (DBNet): BCE on the probability map with 3:1 hard negative mining + Dice on the
differentiable binary map sigmoid(50 (P - T)) + 10 x L1 on the threshold map inside the border
band; all in float32. AdamW, linear warmup then cosine to 1% of the peak, EMA of the weights for
validation. Validation: line detection precision / recall / F1 at IoU 0.5 on the val pages
(nary.pages matching), long side `data.val_long_side`.
Checkpoints: as for the line reader (nary.train): last.ckpt every `checkpoint.every_minutes`,
uploaded to <hub_repo>/<run_name>/ when set (a new run resumes from it); best.ckpt (highest val F1)
after each validation, kept locally.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import hydra
import lightning as L
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig, OmegaConf

from ..pages import match
from ..train import EMA, HubCheckpoint, lr_lambda, param_groups, resume_path
from .data import load_folder
from .dataset import DetectDataset, collate_train, collate_val, weighted_sampler
from .model import LineDetector, normalize
from .postprocess import boxes


def db_loss(out: dict, batch: dict, neg_ratio: float = 3.0, k: float = 50.0) -> dict:
    logits = out["prob_logits"].float()
    gt, mask = batch["prob"].float(), batch["prob_mask"].float()
    bce = F.binary_cross_entropy_with_logits(logits, gt, reduction="none")
    pos = (gt * mask) > 0.5
    neg = ((1 - gt) * mask) > 0.5
    n_pos = int(pos.sum())
    n_neg = min(int(neg.sum()), int(max(n_pos, 1000) * neg_ratio))
    neg_loss = torch.topk(bce[neg], n_neg).values if n_neg else bce.new_zeros(0)
    l_prob = (bce[pos].sum() + neg_loss.sum()) / (n_pos + n_neg + 1e-6)

    prob = torch.sigmoid(logits)
    thresh = out["thresh"].float()
    tmask = batch["thresh_mask"].float()
    l_thresh = ((thresh - batch["thresh"].float()).abs() * tmask).sum() / (tmask.sum() + 1e-6)
    binary = torch.sigmoid(k * (prob - thresh))
    inter = (binary * gt * mask).sum()
    l_bin = 1 - 2 * inter / ((binary * mask).sum() + (gt * mask).sum() + 1e-6)
    total = l_prob + l_bin + 10 * l_thresh
    return {"loss": total, "prob": l_prob.detach(), "binary": l_bin.detach(), "thresh": l_thresh.detach()}


class DetectModule(L.LightningModule):
    def __init__(self, cfg: DictConfig, total_steps: int):
        super().__init__()
        self.cfg, self.total_steps = cfg, total_steps
        self.model = LineDetector(cfg.model.size)
        if cfg.trainer.get("channels_last"):
            self.model = self.model.to(memory_format=torch.channels_last)
        self._val = [0, 0, 0]

    def forward(self, images: torch.Tensor, with_thresh: bool = True) -> dict:
        x = normalize(images.float())
        if self.cfg.trainer.get("channels_last"):
            x = x.contiguous(memory_format=torch.channels_last)
        return self.model(x, with_thresh=with_thresh)

    def training_step(self, batch, batch_idx):
        losses = db_loss(self(batch["image"]), batch)
        self.log_dict({f"train/{k}": v for k, v in losses.items()}, prog_bar=False, batch_size=len(batch["keys"]))
        return losses["loss"]

    def on_validation_epoch_start(self):
        self._val = [0, 0, 0]

    def validation_step(self, batch, batch_idx):
        prob = torch.sigmoid(self(batch["image"], with_thresh=False)["prob_logits"].float()).cpu().numpy()
        p = self.cfg.post
        for i, gt in enumerate(batch["polygons"]):
            pred = [{"polygon": q} for q, _ in boxes(prob[i, 0], p.thresh, p.box_thresh, p.min_core)]
            gt_lines = [{"polygon": g} for g in gt]
            m = match(gt_lines, pred)
            extra = len(pred) - len(m)
            ign = batch.get("ignore", [[]] * len(batch["polygons"]))[i]
            if ign and extra:                    # boxes on untranscribed text are not false positives
                hit = {j for _, j, _ in m}
                rest = [pred[j] for j in range(len(pred)) if j not in hit]
                extra -= len(match([{"polygon": g} for g in ign], rest))
            if batch.get("partial", [False] * len(batch["polygons"]))[i]:
                extra = 0                        # partly labelled photo: unmatched boxes may be real text
            self._val[0] += len(m)
            self._val[1] += extra
            self._val[2] += len(gt_lines) - len(m)

    def on_validation_epoch_end(self):
        tp, fp, fn = self._val
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        self.log_dict({"val/precision": prec, "val/recall": rec, "val/f1": f1}, batch_size=1)
        if self.trainer.is_global_zero and not self.trainer.sanity_checking:
            print(f"[val at step {self.global_step}] precision {prec:.4f} recall {rec:.4f} F1 {f1:.4f}", flush=True)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["nary_cfg"] = OmegaConf.to_container(self.cfg, resolve=True)

    def configure_optimizers(self):
        o = self.cfg.optim
        opt = torch.optim.AdamW(param_groups(self.model, o.weight_decay), lr=o.lr, betas=tuple(o.betas))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lr_lambda(self.total_steps, self.cfg.schedule.warmup_fraction, self.cfg.schedule.final_lr_fraction))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


class PrintLoss(Callback):
    def __init__(self, every: int, total: int):
        self.every, self.total = every, total

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step % self.every == 0 and trainer.is_global_zero:
            m = trainer.callback_metrics
            parts = " ".join(f"{k.split('/')[1]} {float(m[k]):.3f}" for k in
                             ("train/loss", "train/prob", "train/binary", "train/thresh") if k in m)
            print(f"[step {trainer.global_step}/{self.total}] {parts}", flush=True)


def build_pages(cfg: DictConfig, split: str):
    pages = []
    for s in cfg.data.sources:
        if s.get("weight", 1.0) <= 0:
            continue
        folder = Path(s.path)
        if not folder.is_absolute():
            folder = Path(cfg.data_root) / folder
        got = load_folder(folder, split, source=s.name)
        if cfg.data.get("max_pages"):
            got = got[: cfg.data.max_pages]
        print(f"[nary.detect] {s.name} {split}: {len(got)} pages from {folder}")
        pages += got
    return pages


@hydra.main(version_base="1.3", config_path="../../../configs", config_name="detect")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg, resolve=True))
    L.seed_everything(cfg.seed, workers=True)
    if cfg.trainer.get("tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    d = cfg.data
    train_pages, val_pages = build_pages(cfg, "train"), build_pages(cfg, "val")
    val_pages = val_pages[: d.val_pages]
    total = int(cfg.schedule.max_steps)
    weights = {s.name: s.get("weight", 1.0) for s in d.sources}
    train_ds = DetectDataset(train_pages, True, d.crop, d.long_side, seed=cfg.seed, rot90=d.get("rot90", 0.0))
    train_dl = torch.utils.data.DataLoader(
        train_ds, batch_size=d.batch_size, num_workers=d.workers, collate_fn=collate_train,
        sampler=weighted_sampler(train_pages, weights, total * d.batch_size + d.batch_size, cfg.seed),
        persistent_workers=d.workers > 0, pin_memory=torch.cuda.is_available(), drop_last=True,
        prefetch_factor=4 if d.workers > 0 else None)
    val_dl = torch.utils.data.DataLoader(
        DetectDataset(val_pages, False, val_long_side=d.val_long_side), batch_size=d.val_batch_size,
        num_workers=min(d.workers, 4), collate_fn=collate_val)

    run = cfg.run_name
    ckpt_dir = Path(cfg.checkpoint.dir) / run
    module = DetectModule(cfg, total)
    resume = resume_path(cfg, ckpt_dir)
    if not resume and cfg.get("init_from"):            # fine-tune: start from another run's weights (EMA)
        from .. import checkpoint as ckpt
        missing, unexpected = module.model.load_state_dict(ckpt.model_state(ckpt.read(cfg.init_from)), strict=False)
        print(f"[nary.detect] init_from {cfg.init_from}: {len(missing)} missing, {len(unexpected)} unexpected keys")
    callbacks = [
        EMA(cfg.optim.ema_decay),
        HubCheckpoint(hub_repo=cfg.checkpoint.hub_repo, hub_path=f"{run}/last.ckpt", dirpath=str(ckpt_dir),
                      filename="step{step}", auto_insert_metric_name=False, save_last=True,
                      save_top_k=2, monitor="step", mode="max", train_time_interval=timedelta(minutes=cfg.checkpoint.every_minutes)),
        ModelCheckpoint(dirpath=str(ckpt_dir), filename="best", monitor="val/f1", mode="max", save_top_k=1,
                        save_on_train_epoch_end=False),
        LearningRateMonitor(logging_interval="step"),
        PrintLoss(cfg.print_every_n_steps, total),
    ]
    trainer = L.Trainer(
        accelerator=cfg.trainer.accelerator, devices=cfg.trainer.devices, precision=cfg.trainer.precision,
        max_steps=total, val_check_interval=min(cfg.eval.every_n_steps, total), check_val_every_n_epoch=None,
        num_sanity_val_steps=1, gradient_clip_val=cfg.optim.grad_clip_norm, callbacks=callbacks,
        logger=CSVLogger(cfg.log_dir, name=run), enable_progress_bar=False, log_every_n_steps=cfg.log_every_n_steps)
    trainer.fit(module, train_dl, val_dl, ckpt_path=resume)

if __name__ == "__main__":
    main()
