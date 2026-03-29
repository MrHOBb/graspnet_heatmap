from pathlib import Path
import torch

from utils import ensure_dir


def save_checkpoint(path, model, optimizer, scaler, epoch, metrics):
    ensure_dir(str(Path(path).parent))
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )
