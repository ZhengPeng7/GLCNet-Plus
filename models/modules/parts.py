from collections import OrderedDict
import torch
import torch.nn as nn

from configs import config
from models.backbones.dino_v3 import create_dino_v3_trunk


class DinoBlockHead(nn.Module):
    """Pretrained DINOv3 blocks right after the backbone output block, run on the RoI tokens with RoI-grid RoPE.
    Prefix = the trunk's input-layer cls / register tokens (an approximate continuation of the trunk)."""

    def __init__(self, num_blocks, pretrained):
        super(DinoBlockHead, self).__init__()
        trunk = create_dino_v3_trunk(config.dino_v3_timm_name, config.weights[config.bb] if pretrained else None)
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


def build_part_head(pretrained):
    assert config.mps_head == 'dino_block', f'unknown mps_head {config.mps_head}'
    return DinoBlockHead(config.mps_dino_blocks, pretrained)


class MultiPartSpliter(nn.Module):
    """One part head shared by all granularities on the RoI feature map, then per-granularity max pooling
    into horizontal stripes (MGN-style)."""

    def __init__(self, pretrained):
        super(MultiPartSpliter, self).__init__()
        self.shared_head = build_part_head(pretrained)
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
