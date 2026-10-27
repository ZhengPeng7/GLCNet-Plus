import torch.nn as nn


def build_norm_layer(dim, eps=1e-6):
    """2D normalization layer (BatchNorm) for channels-first (B, C, H, W) input."""
    return nn.BatchNorm2d(dim, eps=eps)


def build_norm_layer_1d(dim, eps=1e-3):
    """1D normalization layer (BatchNorm) for Linear outputs."""
    return nn.BatchNorm1d(dim, eps=eps)
