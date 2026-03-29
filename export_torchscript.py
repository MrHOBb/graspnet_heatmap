import argparse
from pathlib import Path

import torch

from config import Config
from model import GraspHeatmapNet


def build_model(cfg: Config) -> torch.nn.Module:
    model = GraspHeatmapNet(
        decoder_channels=cfg.decoder_channels,
        dropout=cfg.dropout,
        pretrained=False,
    )
    return model


def load_checkpoint_model(checkpoint_path: str, device: str) -> torch.nn.Module:
    cfg = Config()
    model = build_model(cfg).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)

    if "model" not in ckpt:
        raise RuntimeError(
            f"Checkpoint {checkpoint_path} does not contain a 'model' key. "
            f"Available keys: {list(ckpt.keys())}"
        )

    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model


def export_torchscript(
    checkpoint_path: str,
    output_path: str,
    device: str,
    image_height: int,
    image_width: int,
) -> None:
    model = load_checkpoint_model(checkpoint_path, device)

    dummy = torch.randn(1, 3, image_height, image_width, device=device)

    with torch.no_grad():
        scripted = torch.jit.trace(model, dummy)
        scripted.save(output_path)

    print(f"Exported TorchScript model to: {output_path}")
    print(f"Dummy input shape used: (1, 3, {image_height}, {image_width})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained checkpoint to TorchScript.")
    parser.add_argument("--checkpoint", type=str, help="Path to trained checkpoint .pt")
    parser.add_argument(
        "--output",
        type=str,
        default="grasp_heatmap_model.pt",
        help="Output TorchScript file path",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Export device: cpu or cuda",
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
    args = parser.parse_args()

    output_path = str(Path(args.output))
    export_torchscript(
        checkpoint_path=args.checkpoint,
        output_path=output_path,
        device=args.device,
        image_height=args.height,
        image_width=args.width,
    )


if __name__ == "__main__":
    main()