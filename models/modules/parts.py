from collections import OrderedDict
import torch
import torch.nn as nn
from torchvision.models import resnet, ResNet50_Weights

from configs import config
from models.backbones.dino_v3 import create_dino_v3_trunk


def build_resnet50_layer4(pretrained=True):
    layer4 = resnet.resnet50(weights=None).layer4
    if pretrained:
        full_state = ResNet50_Weights.DEFAULT.get_state_dict(progress=True)
        layer4.load_state_dict({k[len('layer4.'):]: v for k, v in full_state.items() if k.startswith('layer4.')})
    return layer4


class DinoBlockHead(nn.Module):
    """Pretrained DINOv3 blocks right after the backbone output block, run on the RoI tokens with RoI-grid RoPE.
    Prefix = the trunk's input-layer cls / register tokens (an approximate continuation of the trunk)."""

    def __init__(self, num_blocks):
        super(DinoBlockHead, self).__init__()
        assert 'dino_v3' in config.bb, f'dino_block heads need a DINOv3 backbone, got {config.bb}'
        trunk = create_dino_v3_trunk(config.bb, config.weights[config.bb])
        first = config.dino_v3_out_indices[0] + 1
        self.blocks = nn.ModuleList(trunk.blocks[first:first + num_blocks])
        assert len(self.blocks) == num_blocks, (first, num_blocks, len(trunk.blocks))
        self.rope = trunk.rope
        self.num_prefix_tokens = trunk.num_prefix_tokens
        self.cls_token = trunk.cls_token
        self.reg_token = trunk.reg_token

    def forward(self, x):
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        prefix = torch.cat([self.cls_token.expand(b, -1, -1), self.reg_token.expand(b, -1, -1)], dim=1)
        tokens = torch.cat([prefix.to(tokens.dtype), tokens], dim=1)
        rope = self.rope.get_embed(shape=[h, w])
        for block in self.blocks:
            tokens = block(tokens, rope=rope)
        return tokens[:, self.num_prefix_tokens:].transpose(1, 2).reshape(b, c, h, w)


def build_part_head():
    if config.mps_head == 'resnet_layer4':
        # (in_channels, out_channels) of resnet50 layer4 are (1024, 2048); it halves the spatial size.
        adapter = nn.Conv2d(config.bb_out_channels[0], 1024, 1, 1, 0) if config.bb_out_channels[0] != 1024 else nn.Identity()
        return nn.Sequential(adapter, build_resnet50_layer4())
    assert config.mps_head == 'dino_block', f'unknown mps_head {config.mps_head}'
    return DinoBlockHead(config.mps_dino_blocks)


class MultiPartSpliter(nn.Module):
    """One part head shared by all granularities on the RoI feature map, then per-granularity max pooling
    into horizontal stripes (MGN-style)."""

    def __init__(self):
        super(MultiPartSpliter, self).__init__()
        self.shared_head = build_part_head()
        for i, num_parts in enumerate(config.mps_parts_per_granularity, 1):
            setattr(self, f'block_granularity_{i}', nn.AdaptiveMaxPool2d((num_parts, 1)))

    def forward(self, x):
        # No inner checkpointing: the caller (glcnet.py) already wraps the whole MPS module
        # in a checkpoint when config.gradient_checkpointing is on.
        x = self.shared_head(x)
        names = iter(config.mps_feat_names)
        feat_lst = OrderedDict()
        for i in range(1, len(config.mps_parts_per_granularity) + 1):
            y = getattr(self, f'block_granularity_{i}')(x)
            # Split the horizontal stripes of each granularity
            for stripe in y.split(1, dim=2):
                feat_lst[next(names)] = stripe
        return feat_lst
