from torch.utils.data import DataLoader

from dataset import GraspHeatmapDataset
from preprocessing import TargetPreprocessor


def build_datasets(cfg):
    preproc = TargetPreprocessor(
        threshold=cfg.target_threshold,
        peak_gamma=cfg.target_peak_gamma,
        normalize_target_to_unit=cfg.normalize_target_to_unit,
        blur_sigma=cfg.target_blur_sigma,
    )

    train_ds = GraspHeatmapDataset(
        root=cfg.data_root,
        split="train",
        image_size=cfg.image_size,
        train=True,
        target_preprocessor=preproc,
        use_target_npy=cfg.use_target_npy,
        depth_scale=cfg.depth_scale,
        return_depth=cfg.return_depth,
    )

    val_ds = GraspHeatmapDataset(
        root=cfg.data_root,
        split="val",
        image_size=cfg.image_size,
        train=False,
        target_preprocessor=preproc,
        use_target_npy=cfg.use_target_npy,
        depth_scale=cfg.depth_scale,
        return_depth=cfg.return_depth,
    )
    return train_ds, val_ds


def build_loaders(cfg):
    train_ds, val_ds = build_datasets(cfg)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    return train_loader, val_loader
