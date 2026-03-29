import numpy as np
import torch
import matplotlib.pyplot as plt

from utils import denormalize_imagenet


def colorize_heatmap(hm: np.ndarray) -> np.ndarray:
    hm = np.clip(hm, 0.0, 1.0)
    cmap = plt.get_cmap("jet")
    rgba = cmap(hm)
    return (rgba[..., :3] * 255).astype(np.uint8)


def overlay_heatmap_on_rgb(rgb: np.ndarray, hm: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = colorize_heatmap(hm).astype(np.float32) / 255.0
    out = (1.0 - alpha) * rgb + alpha * heat
    return np.clip(out, 0.0, 1.0)


def save_debug_grid(image_tensor: torch.Tensor, target_tensor: torch.Tensor, logit_tensor: torch.Tensor, out_path: str, threshold: float = 0.5) -> None:
    image = denormalize_imagenet(image_tensor.detach().cpu()).permute(1, 2, 0).numpy()
    target = target_tensor.detach().cpu().squeeze(0).numpy()
    pred = torch.sigmoid(logit_tensor.detach().cpu()).squeeze(0).numpy()
    pred_bin = (pred >= threshold).astype(np.float32)

    overlay_t = overlay_heatmap_on_rgb(image, target)
    overlay_p = overlay_heatmap_on_rgb(image, pred)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes[0, 0].imshow(image); axes[0, 0].set_title("RGB")
    axes[0, 1].imshow(target, cmap="gray", vmin=0, vmax=1); axes[0, 1].set_title("Target heatmap")
    axes[0, 2].imshow(pred, cmap="gray", vmin=0, vmax=1); axes[0, 2].set_title("Pred heatmap")
    axes[1, 0].imshow(overlay_t); axes[1, 0].set_title("RGB + target")
    axes[1, 1].imshow(overlay_p); axes[1, 1].set_title("RGB + pred")
    axes[1, 2].imshow(pred_bin, cmap="gray", vmin=0, vmax=1); axes[1, 2].set_title(f"Pred > {threshold:.2f}")

    for ax in axes.ravel():
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
