import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from utils import normalize_imagenet, pil_to_tensor_rgb


class GraspHeatmapDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str,
        image_size: Tuple[int, int] = (384, 640),
        train: bool = True,
        target_preprocessor: Optional[object] = None,
        use_target_npy: bool = False,
        depth_scale: float = 1000.0,
        return_depth: bool = True,
    ):
        self.root = Path(root)
        self.split = split
        self.split_dir = self.root / split
        self.image_size = image_size
        self.train = train
        self.target_preprocessor = target_preprocessor
        self.use_target_npy = use_target_npy
        self.depth_scale = depth_scale
        self.return_depth = return_depth

        manifest_path = self.split_dir / f"{split}.txt"
        if not manifest_path.exists():
            raise RuntimeError(f"Missing split manifest: {manifest_path}")

        self.samples = self._read_manifest(manifest_path)
        if len(self.samples) == 0:
            raise RuntimeError(f"No samples found in manifest: {manifest_path}")

    def _read_manifest(self, manifest_path: Path) -> List[Tuple[Path, Path, Path]]:
        samples: List[Tuple[Path, Path, Path]] = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue

                parts = line.split()
                if len(parts) != 3:
                    raise RuntimeError(
                        f"Invalid manifest line {line_no} in {manifest_path}: expected 3 columns, got {len(parts)}"
                    )

                rgb_rel, depth_rel, target_rel = parts
                rgb_path = self.split_dir / rgb_rel
                depth_path = self.split_dir / depth_rel
                target_path = self.split_dir / target_rel

                if not rgb_path.exists():
                    raise FileNotFoundError(f"RGB file not found: {rgb_path}")
                if not depth_path.exists():
                    raise FileNotFoundError(f"Depth file not found: {depth_path}")
                if not target_path.exists():
                    raise FileNotFoundError(f"Target file not found: {target_path}")

                samples.append((rgb_path, depth_path, target_path))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _resize_tensor(self, x: torch.Tensor, size_hw: Tuple[int, int], mode: str) -> torch.Tensor:
        x = x.unsqueeze(0)
        if mode in ("bilinear", "bicubic"):
            x = F.interpolate(x, size=size_hw, mode=mode, align_corners=False)
        else:
            x = F.interpolate(x, size=size_hw, mode=mode)
        return x.squeeze(0)

    def _load_rgb_tensor(self, rgb_path: Path) -> torch.Tensor:
        rgb_img = Image.open(rgb_path).convert("RGB")
        rgb = pil_to_tensor_rgb(rgb_img)
        rgb = self._resize_tensor(rgb, self.image_size, mode="bilinear")
        return rgb

    def _load_depth_tensor(self, depth_path: Path) -> torch.Tensor:
        depth_img = Image.open(depth_path)
        depth_np = np.array(depth_img, dtype=np.uint16).astype(np.float32)

        if self.depth_scale is not None and self.depth_scale > 0:
            depth_np = depth_np / float(self.depth_scale)

        depth = torch.from_numpy(depth_np).unsqueeze(0)
        depth = self._resize_tensor(depth, self.image_size, mode="nearest")
        return depth

    def _load_target_tensor(self, target_path: Path) -> torch.Tensor:
        if self.use_target_npy:
            npy_path = target_path.parent.parent / "target_npy" / (target_path.stem + ".npy")
            if npy_path.exists():
                arr = np.load(npy_path).astype(np.float32)
                arr = np.clip(arr, 0.0, 1.0)
                target = torch.from_numpy(arr).unsqueeze(0)
                target = self._resize_tensor(target, self.image_size, mode="bilinear")
                return target

        target_img = Image.open(target_path)
        target_np = np.array(target_img, dtype=np.uint16).astype(np.float32) / 65535.0
        target_np = np.clip(target_np, 0.0, 1.0)

        target = torch.from_numpy(target_np).unsqueeze(0)
        target = self._resize_tensor(target, self.image_size, mode="bilinear")
        return target

    def _augment_triplet(self, rgb, depth, target):
        if not self.train:
            return rgb, depth, target

        if random.random() < 0.5:
            rgb = rgb.flip(-1)
            depth = depth.flip(-1)
            target = target.flip(-1)

        if random.random() < 0.15:
            rgb = rgb.flip(-2)
            depth = depth.flip(-2)
            target = target.flip(-2)

        if random.random() < 0.8:
            rgb = TF.adjust_brightness(rgb, 1.0 + random.uniform(-0.15, 0.15))
            rgb = TF.adjust_contrast(rgb, 1.0 + random.uniform(-0.15, 0.15))
            rgb = TF.adjust_saturation(rgb, 1.0 + random.uniform(-0.10, 0.10))
            rgb = rgb.clamp(0, 1)

        return rgb, depth, target

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rgb_path, depth_path, target_path = self.samples[idx]

        rgb = self._load_rgb_tensor(rgb_path)
        depth = self._load_depth_tensor(depth_path)
        target = self._load_target_tensor(target_path)

        if self.target_preprocessor is not None:
            target = self.target_preprocessor(target)

        rgb, depth, target = self._augment_triplet(rgb, depth, target)
        rgb = normalize_imagenet(rgb)

        out = {
            "image": rgb,
            "target": target.clamp(0, 1),
            "rgb_path": str(rgb_path),
            "depth_path": str(depth_path),
            "target_path": str(target_path),
        }

        if self.return_depth:
            out["depth"] = depth

        return out