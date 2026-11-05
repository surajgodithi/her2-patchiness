"""Encoders and the shared decoder that predict a 14 by 14 DAB map from an H&E image.

Provisional (2026-11-05, Tuhin; not yet approved by Suraj): ResNet-50 as the
default ResNet, and the decoder design below.

The decoder is U-Net style. Every encoder feature map it uses is first
projected to the same width by a 1 by 1 convolution, so the decoder's size
barely depends on the encoder; this keeps decoders "of the same design and
similar size" across arms (docs/project-brief.md, "Models"). From the deepest
map (stride 32, 14 by 14 at 448 px) it upsamples twice, joining the stride 16
and stride 8 maps as skips, predicts one value per pixel of the 56 by 56 grid,
and averages each 4 by 4 block to give the 14 by 14 output, matching how the
target averages DAB over each square. A ViT encoder (week 3) would feed the
same decoder a token grid resampled to these three sizes.
"""

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from her2patch.labels import GRID

RESNETS = ("resnet18", "resnet34", "resnet50")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ResNetEncoder(nn.Module):
    """ImageNet ResNet giving its stride 8, 16 and 32 feature maps.

    Takes images in [0, 1] and normalizes them with the ImageNet mean and SD.
    pretrained=False is for tests, which must not download weights.
    """

    def __init__(self, name="resnet50", pretrained=True):
        super().__init__()
        if name not in RESNETS:
            raise ValueError(f"encoder must be one of {RESNETS}, got {name!r}")
        weights = "DEFAULT" if pretrained else None
        net = getattr(torchvision.models, name)(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.stages = nn.ModuleList([net.layer2, net.layer3, net.layer4])
        widths = [stage[-1].conv3.out_channels if hasattr(stage[-1], "conv3") else stage[-1].conv2.out_channels
                  for stage in self.stages]
        self.channels = tuple(widths)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, image):
        x = self.stem((image - self.mean) / self.std)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class Decoder(nn.Module):
    """From feature maps at strides 8, 16 and 32 to a 14 by 14 map (see module doc)."""

    def __init__(self, channels, width=128):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(c, width, 1) for c in channels])
        self.top = conv_block(width, width)
        self.up = nn.ModuleList([conv_block(2 * width, width) for _ in channels[:-1]])
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, features):
        laterals = [conv(f) for conv, f in zip(self.lateral, features)]
        x = self.top(laterals[-1])
        for block, skip in zip(self.up, reversed(laterals[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        x = self.head(x)
        return F.adaptive_avg_pool2d(x, GRID).squeeze(1)


class StainMapModel(nn.Module):
    """Encoder plus decoder. With frozen, the encoder gets no gradients and stays in eval mode."""

    def __init__(self, encoder, frozen=False, width=128):
        super().__init__()
        self.encoder = encoder
        self.decoder = Decoder(encoder.channels, width)
        self.frozen = frozen
        if frozen:
            self.encoder.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            # Frozen means BatchNorm statistics stay as pretrained too.
            self.encoder.eval()
        return self

    def forward(self, image):
        if self.frozen:
            with torch.no_grad():
                features = self.encoder(image)
        else:
            features = self.encoder(image)
        return self.decoder(features)


def masked_mse(prediction, dab, tissue, weight):
    """Squared error averaged over each tile's tissue squares, then weighted mean over tiles."""
    tissue = tissue.to(prediction.dtype)
    per_tile = ((prediction - dab) ** 2 * tissue).sum(dim=(1, 2)) / tissue.sum(dim=(1, 2)).clamp(min=1)
    return (weight * per_tile).mean()
