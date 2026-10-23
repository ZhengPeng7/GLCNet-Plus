import torch.nn as nn


class ToChannelsFirst(nn.Module):
    """Convert (B, H, W, C) to (B, C, H, W)."""
    def forward(self, x):
        return x.permute(0, 3, 1, 2)


class ToChannelsLast(nn.Module):
    """Convert (B, C, H, W) to (B, H, W, C)."""
    def forward(self, x):
        return x.permute(0, 2, 3, 1)


def build_norm_layer(dim, norm_layer, eps=1e-6, num_groups=32):
    """Build 2D normalization layer (BN/LN/GN/none) for channels-first (B, C, H, W) input."""
    if norm_layer == 'none':
        return nn.Identity()

    layers = []

    if norm_layer == 'BN':
        layers.append(nn.BatchNorm2d(dim, eps=eps))

    elif norm_layer == 'LN':
        if dim == 1:
            raise ValueError("LayerNorm is degenerate on a size-1 channel dim; use 'BN' or 'GN'.")
        layers.append(ToChannelsLast())
        layers.append(nn.LayerNorm(dim, eps=eps))
        layers.append(ToChannelsFirst())

    elif norm_layer == 'GN':
        num_groups = min(num_groups, dim)
        while dim % num_groups != 0:
            num_groups -= 1
        layers.append(nn.GroupNorm(num_groups, dim, eps=eps))

    else:
        raise NotImplementedError(f'build_norm_layer does not support {norm_layer}')

    return nn.Sequential(*layers) if len(layers) > 1 else layers[0]


def build_norm_layer_1d(dim, norm_layer, eps=1e-3, affine=True):
    """Build 1D normalization layer (BN/LN/none) for Linear outputs."""
    if norm_layer == 'none':
        return nn.Identity()
    if norm_layer == 'BN':
        return nn.BatchNorm1d(dim, eps=eps, affine=affine)
    elif norm_layer == 'LN':
        if dim == 1:
            raise ValueError("LayerNorm is degenerate on a size-1 feature dim; use 'BN'.")
        return nn.LayerNorm(dim, eps=eps, elementwise_affine=affine)
    else:
        raise NotImplementedError(f'build_norm_layer_1d does not support {norm_layer}')
