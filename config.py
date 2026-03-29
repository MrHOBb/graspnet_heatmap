from dataclasses import dataclass
from typing import Tuple
import torch


@dataclass
class Config:
    data_root: str = "./dataset"
    image_size: Tuple[int, int] = (384, 640)  # (H, W)

    batch_size: int = 8
    num_workers: int = 0
    epochs: int = 40
    lr: float = 3e-4
    weight_decay: float = 1e-4

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42

    # model
    decoder_channels: Tuple[int, int, int, int] = (256, 128, 64, 32)
    dropout: float = 0.1

    # dataset layout
    use_target_npy: bool = False
    depth_scale: float = 1000.0
    return_depth: bool = True

    # target preprocessing
    target_threshold: float = 0.05
    target_peak_gamma: float = 0.8
    target_blur_sigma: float = 0.0
    normalize_target_to_unit: bool = True

    # loss
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    focal_weight: float = 1.0
    dice_weight: float = 0.25
    l1_weight: float = 0.5

    # training
    grad_clip_norm: float = 1.0
    amp: bool = True
    save_dir: str = "./runs/grasp_heatmap_v3"
    vis_every_n_steps: int = 100

    # overfit
    overfit_steps: int = 1200
    overfit_lr: float = 5e-4
    overfit_index: int = 0