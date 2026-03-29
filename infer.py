from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from config import Config
from model import GraspHeatmapNet
from utils import normalize_imagenet, pil_to_tensor_rgb
from visualization import colorize_heatmap


@torch.no_grad()
def infer_single_image(model, image_path: str, image_size, device: str):
    img = Image.open(image_path).convert("RGB")
    h, w = image_size
    img = img.resize((w, h), resample=Image.BILINEAR)
    x = normalize_imagenet(pil_to_tensor_rgb(img)).unsqueeze(0).to(device)
    logits = model(x)
    return torch.sigmoid(logits)[0, 0].cpu().numpy()


def main():
    if len(sys.argv) < 3:
        print("Usage: python infer.py <checkpoint_path> <image_path>")
        raise SystemExit(1)

    checkpoint_path = sys.argv[1]
    image_path = sys.argv[2]

    cfg = Config()
    model = GraspHeatmapNet(
        decoder_channels=cfg.decoder_channels,
        dropout=cfg.dropout,
        pretrained=False,
    ).to(cfg.device)

    ckpt = torch.load(checkpoint_path, map_location=cfg.device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    pred = infer_single_image(model, image_path, cfg.image_size, cfg.device)
    pred_u8 = (np.clip(pred, 0, 1) * 255).astype(np.uint8)
    pred_color = colorize_heatmap(pred)

    out_gray = Path(image_path).with_name(Path(image_path).stem + "_pred_gray.png")
    out_color = Path(image_path).with_name(Path(image_path).stem + "_pred_color.png")

    Image.fromarray(pred_u8).save(out_gray)
    Image.fromarray(pred_color).save(out_color)
    print(f"Saved: {out_gray}")
    print(f"Saved: {out_color}")


if __name__ == "__main__":
    main()
