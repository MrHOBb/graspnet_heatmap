import torch

from checkpoints import save_checkpoint
from config import Config
from data import build_loaders
from engine import evaluate, train_one_epoch
from losses import SparseHeatmapLoss
from model import GraspHeatmapNet
from utils import ensure_dir, set_seed


def main():
    cfg = Config()
    set_seed(cfg.seed)

    ensure_dir(cfg.save_dir)
    ensure_dir(f"{cfg.save_dir}/checkpoints")

    train_loader, val_loader = build_loaders(cfg)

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

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.amp and cfg.device.startswith("cuda")))

    best_val = float("inf")
    for epoch in range(cfg.epochs):
        train_stats = train_one_epoch(model, train_loader, optimizer, scaler, criterion, cfg.device, epoch, cfg)
        val_stats = evaluate(model, val_loader, criterion, cfg.device, cfg, split_name="val")
        scheduler.step()

        print(
            f"[epoch {epoch:03d}] "
            f"train_loss={train_stats['loss_total']:.4f} "
            f"train_f1={train_stats['f1']:.4f} "
            f"val_loss={val_stats['loss_total']:.4f} "
            f"val_f1={val_stats['f1']:.4f} "
            f"val_pred_mean={val_stats['pred_mean']:.4f} "
            f"val_pred_max={val_stats['pred_max']:.4f}"
        )

        save_checkpoint(
            f"{cfg.save_dir}/checkpoints/last.pt",
            model,
            optimizer,
            scaler,
            epoch,
            {"train": train_stats, "val": val_stats},
        )

        if val_stats["loss_total"] < best_val:
            best_val = val_stats["loss_total"]
            save_checkpoint(
                f"{cfg.save_dir}/checkpoints/best.pt",
                model,
                optimizer,
                scaler,
                epoch,
                {"train": train_stats, "val": val_stats},
            )

    print(f"Training finished. Best validation loss: {best_val:.4f}")


if __name__ == "__main__":
    main()