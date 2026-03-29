from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = ConvBNAct(in_ch + skip_ch, out_ch)
        self.conv2 = ConvBNAct(out_ch, out_ch)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.dropout(x)
        x = self.conv2(x)
        return x


class ResNet34Encoder(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        base = torchvision.models.resnet34(weights=weights)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu)
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.out_channels = [64, 64, 128, 256, 512]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x0 = self.stem(x)
        x1 = self.layer1(self.maxpool(x0))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return [x0, x1, x2, x3, x4]


class GraspHeatmapNet(nn.Module):
    def __init__(
        self,
        decoder_channels: Tuple[int, int, int, int] = (256, 128, 64, 32),
        dropout: float = 0.1,
        pretrained: bool = True,
    ):
        super().__init__()
        self.encoder = ResNet34Encoder(pretrained=pretrained)
        enc_ch = self.encoder.out_channels

        self.center = nn.Sequential(
            ConvBNAct(enc_ch[4], enc_ch[4]),
            ConvBNAct(enc_ch[4], decoder_channels[0]),
        )

        self.dec3 = DecoderBlock(decoder_channels[0], enc_ch[3], decoder_channels[1], dropout)
        self.dec2 = DecoderBlock(decoder_channels[1], enc_ch[2], decoder_channels[2], dropout)
        self.dec1 = DecoderBlock(decoder_channels[2], enc_ch[1], decoder_channels[3], dropout)
        self.dec0 = DecoderBlock(decoder_channels[3], enc_ch[0], decoder_channels[3], dropout)

        self.refine = nn.Sequential(
            ConvBNAct(decoder_channels[3], decoder_channels[3]),
            nn.Conv2d(decoder_channels[3], 1, kernel_size=1),
        )

        nn.init.constant_(self.refine[-1].bias, -1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0, x1, x2, x3, x4 = self.encoder(x)
        y = self.center(x4)
        y = self.dec3(y, x3)
        y = self.dec2(y, x2)
        y = self.dec1(y, x1)
        y = self.dec0(y, x0)
        logits = self.refine(y)
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
