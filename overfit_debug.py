import torch

from checkpoints import save_checkpoint
from config import Config
from dataset import GraspHeatmapDataset
from engine import compute_basic_metrics
from losses import SparseHeatmapLoss
from model import GraspHeatmapNet
from preprocessing import TargetPreprocessor
from utils import ensure_dir, set_seed
from visualization import save_debug_grid


def main():
    cfg = Config()
    set_seed(cfg.seed)

    ensure_dir(cfg.save_dir)
    ensure_dir(f"{cfg.save_dir}/overfit_vis")

    preproc = TargetPreprocessor(
        threshold=cfg.target_threshold,
        peak_gamma=cfg.target_peak_gamma,
        normalize_target_to_unit=cfg.normalize_target_to_unit,
        blur_sigma=cfg.target_blur_sigma,
    )

    ds = GraspHeatmapDataset(
        root=cfg.data_root,
        split="train",
        image_size=cfg.image_size,
        train=False,
        target_preprocessor=preproc,
        use_target_npy=cfg.use_target_npy,
        depth_scale=cfg.depth_scale,
        return_depth=cfg.return_depth,
    )

    idx = min(cfg.overfit_index, len(ds) - 1)
    sample = ds[idx]
    image = sample["image"].unsqueeze(0).to(cfg.device)
    target = sample["target"].unsqueeze(0).to(cfg.device)

    model = GraspHeatmapNet(
        decoder_channels=cfg.decoder_channels,
        dropout=cfg.dropout,
        pretrained=True,
    ).to(cfg.device)

    criterion = SparseHeatmapLoss(
        alpha=cfg.focal_alpha,
        gamma=cfg.focal_gamma,
        focal_weight=cfg.focal_weight,
        dice_weight=cfg.dice_weight,
        l1_weight=cfg.l1_weight,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.overfit_lr, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.amp and cfg.device.startswith("cuda")))

    best_loss = float("inf")
    for step in range(cfg.overfit_steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=(cfg.amp and cfg.device.startswith("cuda"))):
            logits = model(image)
            loss, stats = criterion(logits, target)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        metrics = compute_basic_metrics(logits.detach(), target)

        if stats["loss_total"] < best_loss:
            best_loss = stats["loss_total"]
            save_checkpoint(
                f"{cfg.save_dir}/best_overfit.pt",
                model,
                optimizer,
                scaler,
                step,
                {**stats, **metrics},
            )

        if step % 25 == 0 or step == cfg.overfit_steps - 1:
            print(
                f"[overfit] step={step:04d}/{cfg.overfit_steps} "
                f"loss={stats['loss_total']:.4f} "
                f"focal={stats['loss_focal']:.4f} "
                f"l1={stats['loss_l1']:.4f} "
                f"dice={stats['loss_dice']:.4f} "
                f"f1={metrics['f1']:.4f} "
                f"pred_mean={metrics['pred_mean']:.4f} "
                f"pred_max={metrics['pred_max']:.4f}"
            )
            save_debug_grid(
                image[0],
                target[0],
                logits[0],
                f"{cfg.save_dir}/overfit_vis/step_{step:04d}.png",
            )

    print("Done. Inspect overfit_vis/. If this cannot fit one sample, do not start full training yet.")


if __name__ == "__main__":
    main()