import torch
import torch.nn as nn

from models.modules.layers import build_norm_layer


class ContextExtractorPlain(nn.Module):
    """arXiv-era GLCNet scene context (configs/model.py scene_context = 'glcnet_original_ungated'): three conv-BN-ReLU
    layers (C -> 256 -> 256 -> C) on a frame's feature map, then a global max pool -> (B, C, 1, 1); no attention gate."""

    def __init__(self, in_channels, kernel_size=3):
        super().__init__()
        k, p = kernel_size, kernel_size // 2   # 1 = configs/model.py scene_extractor_pointwise_convs
        # eps=1e-3 for bf16 (the arXiv-era code ran fp32 with eps 1e-5).
        self.convs = nn.Sequential(
            nn.Conv2d(in_channels, 256, k, 1, p),
            build_norm_layer(256, eps=1e-3),
            nn.ReLU(),
            nn.Conv2d(256, 256, k, 1, p),
            build_norm_layer(256, eps=1e-3),
            nn.ReLU(),
            nn.Conv2d(256, in_channels, k, 1, p),
            build_norm_layer(in_channels, eps=1e-3),
            nn.ReLU(),
        )
        self.maxpool = nn.AdaptiveMaxPool2d(1)

    def forward(self, x):
        return self.maxpool(self.convs(x))


def scene_context_rows(scene, boxes):
    """Each image's scene context (B, C, 1, 1) repeated for its boxes -> (total boxes, C, 1, 1)."""
    return torch.cat([scene[i:i + 1].expand(len(b), -1, -1, -1) for i, b in enumerate(boxes)], dim=0)
