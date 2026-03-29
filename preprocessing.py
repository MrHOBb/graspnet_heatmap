import torch


class TargetPreprocessor:
    """
    Light-touch preprocessing for already-soft grasp heatmaps.

    Intended behavior:
    - preserve sparse structure
    - suppress very weak background haze
    - optionally sharpen bright peaks
    - avoid expanding support too much
    """

    def __init__(
        self,
        threshold: float = 0.1,          # suppress tiny background values
        peak_gamma: float = 0.8,          # <1 sharpens bright regions, 1 = unchanged
        normalize_target_to_unit: bool = True,
        blur_sigma: float = 0.0,          # keep 0 by default
    ):
        self.threshold = threshold
        self.peak_gamma = peak_gamma
        self.normalize_target_to_unit = normalize_target_to_unit
        self.blur_sigma = blur_sigma

    def _gaussian_blur_tensor(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        if sigma <= 0:
            return x

        import math
        import torch.nn.functional as F

        radius = max(1, int(math.ceil(3 * sigma)))
        kernel_size = 2 * radius + 1

        ax = torch.arange(kernel_size, device=x.device, dtype=x.dtype) - kernel_size // 2
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, 1, kernel_size, kernel_size)

        x = x.unsqueeze(0)  # [1,1,H,W]
        x = F.pad(x, (radius, radius, radius, radius), mode="reflect")
        x = F.conv2d(x, kernel)
        return x.squeeze(0)

    def __call__(self, target: torch.Tensor) -> torch.Tensor:
        # target: [1,H,W], assumed already in [0,1]
        t = target.clamp(0, 1)

        # remove faint haze / spill
        if self.threshold > 0:
            t = torch.where(t >= self.threshold, t, torch.zeros_like(t))

        # sharpen peaks slightly without binarizing
        if self.peak_gamma != 1.0:
            t = t.pow(self.peak_gamma)

        # only tiny smoothing if explicitly requested
        if self.blur_sigma > 0:
            t = self._gaussian_blur_tensor(t, self.blur_sigma)

        if self.normalize_target_to_unit:
            t = t / t.max().clamp_min(1e-6)

        return t