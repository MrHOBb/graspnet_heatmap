# ==================== LINK =========================
# https://drive.google.com/drive/folders/1ZUEm6Yv0SlJq0dtkwRcV4S4dz1IDLk5w?usp=drive_link
# ==================== LINK =========================

import argparse
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image
import torch
import matplotlib.pyplot as plt
from torchvision.transforms import functional as TF


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def normalize_imagenet(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=x.dtype).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=x.dtype).view(3, 1, 1)
    return (x - mean) / std


def collect_images(input_path: Path) -> List[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in IMG_EXTS:
            raise RuntimeError(f"Unsupported image file: {input_path}")
        return [input_path]

    if input_path.is_dir():
        images = sorted([p for p in input_path.iterdir() if p.suffix.lower() in IMG_EXTS])
        if not images:
            raise RuntimeError(f"No images found in folder: {input_path}")
        return images

    raise RuntimeError(f"Input path does not exist: {input_path}")


def load_and_resize_rgb(image_path: Path, image_size: tuple[int, int]) -> Image.Image:
    h, w = image_size
    img = Image.open(image_path).convert("RGB")
    img = img.resize((w, h), resample=Image.BILINEAR)
    return img


def preprocess_image(image_path: Path, image_size: tuple[int, int], device: str) -> torch.Tensor:
    img = load_and_resize_rgb(image_path, image_size)
    x = TF.to_tensor(img)
    x = normalize_imagenet(x)
    x = x.unsqueeze(0).to(device)
    return x


def colorize_heatmap(hm: np.ndarray) -> np.ndarray:
    hm = np.clip(hm, 0.0, 1.0)
    cmap = plt.get_cmap("jet")
    rgba = cmap(hm)
    rgb = (rgba[..., :3] * 255).astype(np.uint8)
    return rgb


def overlay_heatmap_on_rgb(rgb: np.ndarray, hm: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """
    Same style as training:
    RGB blended with a JET-colored heatmap.
    """
    heat = colorize_heatmap(hm).astype(np.float32) / 255.0
    rgb = rgb.astype(np.float32) / 255.0
    out = (1.0 - alpha) * rgb + alpha * heat
    return np.clip(out, 0.0, 1.0)


@torch.no_grad()
def infer_one(
    model: torch.jit.ScriptModule,
    image_path: Path,
    image_size: tuple[int, int],
    device: str,
) -> np.ndarray:
    x = preprocess_image(image_path, image_size, device)
    logits = model(x)
    pred = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
    return pred


def save_outputs(
    pred: np.ndarray,
    image_path: Path,
    output_dir: Path,
    image_size: tuple[int, int],
    threshold: float | None,
    overlay_alpha: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = image_path.stem

    pred_gray = (np.clip(pred, 0.0, 1.0) * 255).astype(np.uint8)

    rgb_img = load_and_resize_rgb(image_path, image_size)
    rgb_np = np.asarray(rgb_img)
    pred_overlay = overlay_heatmap_on_rgb(rgb_np, pred, alpha=overlay_alpha)
    pred_overlay = (pred_overlay * 255).astype(np.uint8)

    gray_path = output_dir / f"{stem}_pred_gray.png"
    overlay_path = output_dir / f"{stem}_pred_overlay.png"

    Image.fromarray(pred_gray).save(gray_path)
    Image.fromarray(pred_overlay).save(overlay_path)

    print(f"Saved: {gray_path}")
    print(f"Saved: {overlay_path}")

    if threshold is not None:
        pred_bin = (pred >= threshold).astype(np.uint8) * 255
        bin_path = output_dir / f"{stem}_pred_thr_{threshold:.2f}.png"
        Image.fromarray(pred_bin).save(bin_path)
        print(f"Saved: {bin_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run inference with exported TorchScript model on one image or a folder."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to exported TorchScript model (.ts or .pt)",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to one image or a folder of images",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="inference_outputs",
        help="Directory where outputs will be saved",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=384,
        help="Model input height",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Model input width",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Inference device: cpu or cuda",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="Optional threshold in [0,1] for saving a binary output image",
    )
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.45,
        help="Overlay strength in [0,1], same style as training overlay",
    )

    args = parser.parse_args()

    if args.threshold is not None:
        if not (0.0 <= args.threshold <= 1.0):
            raise ValueError("--threshold must be between 0 and 1")

    if not (0.0 <= args.overlay_alpha <= 1.0):
        raise ValueError("--overlay-alpha must be between 0 and 1")

    model_path = Path(args.model)
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    if not model_path.exists():
        raise RuntimeError(f"Model file not found: {model_path}")

    model = torch.jit.load(str(model_path), map_location=args.device)
    model.eval()

    image_paths = collect_images(input_path)
    image_size = (args.height, args.width)

    print(f"Loaded model: {model_path}")
    print(f"Found {len(image_paths)} image(s)")
    print(f"Input size: {image_size}")
    print(f"Device: {args.device}")

    for image_path in image_paths:
        pred = infer_one(
            model=model,
            image_path=image_path,
            image_size=image_size,
            device=args.device,
        )
        save_outputs(
            pred=pred,
            image_path=image_path,
            output_dir=output_dir,
            image_size=image_size,
            threshold=args.threshold,
            overlay_alpha=args.overlay_alpha,
        )


if __name__ == "__main__":
    main()