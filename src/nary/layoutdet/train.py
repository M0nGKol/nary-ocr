"""Layout detector training (Hydra + Lightning), v0.3.

    python -m nary.layoutdet.train trainer=cpu data.max_pages=8 schedule.max_steps=20 eval.every_n_steps=20   # smoke
    python -m nary.layoutdet.train trainer=l4 data_root=/content/data checkpoint.hub_repo=Nary-ocr/nary-ocr-ckpt

Loss: CenterNet focal loss on the heat maps (alpha 2, beta 4, divided by the number of regions),
L1 on log size and on offset at region centres (weights `loss.size`, `loss.offset`), float32.
AdamW, linear warmup then cosine to 1% of the peak, EMA of the weights for validation.
Validation: AP at IoU 0.5 per label and their mean (mAP@0.5), precision and recall at
`post.thresh`, on the val pages of every source (nary.layoutdet.metrics), long side
`data.val_long_side`. Checkpoints as nary.detect.train (last.ckpt to the Hub, best.ckpt by mAP).
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import hydra
import lightning as L
import torch
from lightning.pytorch.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig, OmegaConf

from ..layout import LABELS
from ..train import EMA, HubCheckpoint, lr_lambda, param_groups, resume_path
from .dataset import LayoutDataset, collate, load_pages, weighted_sampler
from .metrics import LayoutScore, table
from .model import LayoutDetector, normalize
from .targets import decode


def focal_loss(logits: torch.Tensor, heat: torch.Tensor, alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = heat.eq(1).float()
    pos_loss = -torch.log(p) * (1 - p) ** alpha * pos
    neg_loss = -torch.log(1 - p) * p ** alpha * (1 - heat) ** beta * (1 - pos)
    return (pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1)


def layout_loss(out: dict, batch: dict, w_size: float = 0.1, w_offset: float = 1.0) -> dict:
    l_heat = focal_loss(out["heat_logits"], batch["heat"].float())
    m = batch["mask"].float().unsqueeze(1)
    n = m.sum().clamp(min=1)
    l_size = ((out["size"].float() - batch["size"].float()).abs() * m).sum() / n
    l_off = ((out["offset"].float() - batch["offset"].float()).abs() * m).sum() / n
    total = l_heat + w_size * l_size + w_offset * l_off
    return {"loss": total, "heat": l_heat.detach(), "size": l_size.detach(), "offset": l_off.detach()}


class LayoutModule(L.LightningModule):
    def __init__(self, cfg: DictConfig, total_steps: int):
        super().__init__()
        self.cfg, self.total_steps = cfg, total_steps
        self.model = LayoutDetector(cfg.model.size)
        if cfg.trainer.get("channels_last"):
            self.model = self.model.to(memory_format=torch.channels_last)
        self._score = None

    def forward(self, images: torch.Tensor) -> dict:
        x = normalize(images.float())
        if self.cfg.trainer.get("channels_last"):
            x = x.contiguous(memory_format=torch.channels_last)
        return self.model(x)

    def training_step(self, batch, batch_idx):
        losses = layout_loss(self(batch["image"]), batch, self.cfg.loss.size, self.cfg.loss.offset)
        self.log_dict({f"train/{k}": v for k, v in losses.items()}, prog_bar=False, batch_size=len(batch["keys"]))
        return losses["loss"]

    def on_validation_epoch_start(self):
        self._score = LayoutScore(LABELS, thresh=self.cfg.post.thresh)

    def validation_step(self, batch, batch_idx):
        out = self(batch["image"])
        heat = torch.sigmoid(out["heat_logits"].float()).cpu().numpy()
        size, off = out["size"].float().cpu().numpy(), out["offset"].float().cpu().numpy()
        p = self.cfg.post
        for i in range(len(batch["keys"])):
            pred = decode(heat[i], size[i], off[i], thresh=p.min_score, nms_iou=p.nms_iou)
            self._score.add(pred, batch["boxes"][i], batch["ids"][i])

    def on_validation_epoch_end(self):
        s = self._score.summary()
        a = s["_all"]
        self.log_dict({"val/map50": a["map50"], "val/precision": a["precision"], "val/recall": a["recall"]}, batch_size=1)
        if self.trainer.is_global_zero and not self.trainer.sanity_checking:
            print(f"[val at step {self.global_step}] mAP@0.5 {a['map50']:.4f} precision {a['precision']:.4f} "
                  f"recall {a['recall']:.4f}\n{table(s)}", flush=True)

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
                             ("train/loss", "train/heat", "train/size", "train/offset") if k in m)
            print(f"[step {trainer.global_step}/{self.total}] {parts}", flush=True)


def build_pages(cfg: DictConfig, split: str) -> list[dict]:
    pages = []
    for s in cfg.data.sources:
        if s.get("weight", 1.0) <= 0 and split == "train":
            continue
        path = Path(s[split])
        if not path.is_absolute():
            path = Path(cfg.data_root) / path
        if not path.exists():
            print(f"[nary.layoutdet] {s.name} {split}: {path} missing, skipped")
            continue
        got = load_pages(path, s.name)
        if split == "train" and s.get("skip_layouts"):
            got = [p for p in got if p.get("layout") not in s.skip_layouts]
        if cfg.data.get("max_pages"):
            got = got[: cfg.data.max_pages]
        if split == "val":
            got = got[: cfg.data.val_pages_per_source]
        print(f"[nary.layoutdet] {s.name} {split}: {len(got)} pages from {path}")
        pages += got
    return pages


@hydra.main(version_base="1.3", config_path="../../../configs", config_name="layout")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg, resolve=True))
    L.seed_everything(cfg.seed, workers=True)
    if cfg.trainer.get("tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    d = cfg.data
    train_pages, val_pages = build_pages(cfg, "train"), build_pages(cfg, "val")
    total = int(cfg.schedule.max_steps)
    weights = {s.name: s.get("weight", 1.0) for s in d.sources}
    train_dl = torch.utils.data.DataLoader(
        LayoutDataset(train_pages, True, tuple(d.long_side), seed=cfg.seed, photo_share=d.get("photo"),
                      scan_share=d.get("scan", 0.0)), batch_size=d.batch_size,
        num_workers=d.workers, collate_fn=collate,
        sampler=weighted_sampler(train_pages, weights, total * d.batch_size + d.batch_size, cfg.seed),
        persistent_workers=d.workers > 0, pin_memory=torch.cuda.is_available(), drop_last=True,
        prefetch_factor=4 if d.workers > 0 else None)
    val_dl = torch.utils.data.DataLoader(
        LayoutDataset(val_pages, False, val_long_side=d.val_long_side), batch_size=d.val_batch_size,
        num_workers=min(d.workers, 4), collate_fn=collate)

    run = cfg.run_name
    ckpt_dir = Path(cfg.checkpoint.dir) / run
    module = LayoutModule(cfg, total)
    resume = resume_path(cfg, ckpt_dir)
    if not resume and cfg.get("init_from"):            # fine-tune: start from another run's weights (EMA)
        from .. import checkpoint as ckpt
        missing, unexpected = module.model.load_state_dict(ckpt.model_state(ckpt.read(cfg.init_from)), strict=False)
        print(f"[nary.layoutdet] init_from {cfg.init_from}: {len(missing)} missing, {len(unexpected)} unexpected keys")
    callbacks = [
        EMA(cfg.optim.ema_decay),
        HubCheckpoint(hub_repo=cfg.checkpoint.hub_repo, hub_path=f"{run}/last.ckpt", dirpath=str(ckpt_dir),
                      filename="step{step}", auto_insert_metric_name=False, save_last=True,
                      save_top_k=2, monitor="step", mode="max",
                      train_time_interval=timedelta(minutes=cfg.checkpoint.every_minutes)),
        ModelCheckpoint(dirpath=str(ckpt_dir), filename="best", monitor="val/map50", mode="max", save_top_k=1,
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
