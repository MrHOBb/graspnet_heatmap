from typing import Any, Dict

import torch

from utils import ensure_dir
from visualization import save_debug_grid


@torch.no_grad()
def compute_basic_metrics(logits: torch.Tensor, target: torch.Tensor, thr: float = 0.5) -> Dict[str, float]:
    pred = torch.sigmoid(logits)
    pred_bin = (pred >= thr).float()
    target_bin = (target >= thr).float()

    tp = (pred_bin * target_bin).sum().item()
    fp = (pred_bin * (1 - target_bin)).sum().item()
    fn = ((1 - pred_bin) * target_bin).sum().item()

    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pred_mean": float(pred.mean().item()),
        "pred_max": float(pred.max().item()),
    }


def move_batch_to_device(batch: Dict[str, Any], device: str) -> Dict[str, Any]:
    moved = {
        **batch,
        "image": batch["image"].to(device, non_blocking=True),
        "target": batch["target"].to(device, non_blocking=True),
    }
    if "depth" in batch:
        moved["depth"] = batch["depth"].to(device, non_blocking=True)
    return moved


def train_one_epoch(model, loader, optimizer, scaler, criterion, device: str, epoch: int, cfg):
    model.train()
    running = {
        k: 0.0
        for k in [
            "loss_total",
            "loss_focal",
            "loss_l1",
            "loss_dice",
            "precision",
            "recall",
            "f1",
            "pred_mean",
            "pred_max",
        ]
    }

    for step, batch in enumerate(loader):
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=(cfg.amp and device.startswith("cuda"))):
            logits = model(batch["image"])
            loss, loss_stats = criterion(logits, batch["target"])

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        metric_stats = compute_basic_metrics(logits.detach(), batch["target"])

        for k, v in loss_stats.items():
            running[k] += v
        for k, v in metric_stats.items():
            running[k] += v

        if step % cfg.vis_every_n_steps == 0:
            vis_path = f"{cfg.save_dir}/train_vis/epoch_{epoch:03d}_step_{step:05d}.png"
            ensure_dir(f"{cfg.save_dir}/train_vis")
            save_debug_grid(batch["image"][0], batch["target"][0], logits[0], vis_path)
            print(
                f"[train] epoch={epoch} step={step}/{len(loader)} "
                f"loss={loss_stats['loss_total']:.4f} "
                f"focal={loss_stats['loss_focal']:.4f} "
                f"l1={loss_stats['loss_l1']:.4f} "
                f"dice={loss_stats['loss_dice']:.4f} "
                f"f1={metric_stats['f1']:.4f} "
                f"pred_mean={metric_stats['pred_mean']:.4f} "
                f"pred_max={metric_stats['pred_max']:.4f}"
            )

    n = max(len(loader), 1)
    return {k: v / n for k, v in running.items()}


@torch.no_grad()
def evaluate(model, loader, criterion, device: str, cfg, split_name: str = "val"):
    model.eval()
    running = {
        k: 0.0
        for k in [
            "loss_total",
            "loss_focal",
            "loss_l1",
            "loss_dice",
            "precision",
            "recall",
            "f1",
            "pred_mean",
            "pred_max",
        ]
    }

    for step, batch in enumerate(loader):
        batch = move_batch_to_device(batch, device)
        logits = model(batch["image"])
        _, loss_stats = criterion(logits, batch["target"])
        metric_stats = compute_basic_metrics(logits, batch["target"])

        for k, v in loss_stats.items():
            running[k] += v
        for k, v in metric_stats.items():
            running[k] += v

        if step == 0:
            ensure_dir(f"{cfg.save_dir}/{split_name}_vis")
            vis_path = f"{cfg.save_dir}/{split_name}_vis/sample_epoch_preview.png"
            save_debug_grid(batch["image"][0], batch["target"][0], logits[0], vis_path)

    n = max(len(loader), 1)
    return {k: v / n for k, v in running.items()}