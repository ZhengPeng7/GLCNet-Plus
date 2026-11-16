from collections import OrderedDict
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import config
from models.modules.layers import build_norm_layer


class DinoBackbone(nn.Module):
    """Wrapper for DINOv3 backbone to match GLCNet's one-feature RPN interface."""
    def __init__(self, dino_model, out_channels):
        super().__init__()
        self.bb = dino_model
        self.out_channels = out_channels[0]
        self._out_channels_all = out_channels

    def forward(self, x):
        feats = self.bb(x)
        assert len(feats) == 1, f'backbone must expose exactly one feature stage, got {len(feats)}'
        return OrderedDict([["feat_res3", feats[0]]])


class DinoRes4Head(nn.Module):
    """DINOv3 head that fabricates feat_res4 from RoI-pooled feat_res3 with one stride-2 conv + BN + ReLU."""
    def __init__(self, backbone_ref):
        super().__init__()
        self.out_channels = backbone_ref._out_channels_all
        in_channels = self.out_channels[0]
        out_channels = self.out_channels[1]
        # Every DINOv3 entry has equal res3/res4 channels, so one conv suffices.
        k = config.s2_head_conv_k
        if k != 3:
            # Drawn on a forked RNG; the 3x3 conv below still draws and is dropped, so later modules start as with k = 3.
            with torch.random.fork_rng(devices=[]):
                conv = nn.Conv2d(in_channels, out_channels, kernel_size=k, stride=2, padding=k // 2, bias=False)
        conv3 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False)
        self.res4_conv = nn.Sequential(
            conv3 if k == 3 else conv,
            build_norm_layer(out_channels, eps=1e-3),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x_pooled = F.adaptive_max_pool2d(x, 1)
        feat_res4_pooled = F.adaptive_max_pool2d(self.res4_conv(x), 1)
        return OrderedDict([["feat_res3", x_pooled], ["feat_res4", feat_res4_pooled]])


class DinoBlockRoIHead(nn.Module):
    """RoI head continuing the frozen trunk with one pretrained, trainable DINOv3 block on the RoI tokens (DinoBlockHead,
    'input' prefix): feat_res3 = max-pooled input, feat_res4 = max-pooled block output."""
    def __init__(self):
        super().__init__()
        from models.modules.parts import DinoBlockHead  # parts imports models.backbones: circular at module level
        self.block = DinoBlockHead(num_blocks=1)

    def forward(self, x):
        x_pooled = F.adaptive_max_pool2d(x, 1)
        feat_res4_pooled = F.adaptive_max_pool2d(self.block(x), 1)
        return OrderedDict([["feat_res3", x_pooled], ["feat_res4", feat_res4_pooled]])


def build_roi_head(head_type, backbone):
    """One stage's RoI head on the RoI-pooled feat_res3 of a DINOv3 backbone (stage 1: config.roi_head_stage1; stage 2: res4_conv)."""
    if head_type == 'res4_conv':
        return DinoRes4Head(backbone)
    assert head_type == 'dino_block', f'unknown roi head {head_type}'
    return DinoBlockRoIHead()


_BB_LOAD_MIN_MATCH_FRAC = 0.5  # refuse to "load" a mostly-random backbone


def _filter_matching(source, model_dict):
    """Split source state_dict vs model_dict into matched (same shape) / mismatched / unexpected keys."""
    matched, mismatched, unexpected = {}, [], []
    for k, v in source.items():
        if k not in model_dict:
            unexpected.append(k)
        elif v.size() == model_dict[k].size():
            matched[k] = v
        else:
            mismatched.append(k)
    return matched, mismatched, unexpected


def load_weights(model, model_name):
    """Load pretrained weights for a model."""
    weights_path = config.weights[model_name]
    if not os.path.isfile(weights_path):
        # Same contract as the match-fraction guard below: never proceed silently with a
        # randomly initialized (and possibly frozen) backbone.
        raise FileNotFoundError(f'Pretrained weights for {model_name} not found: {weights_path}')
    save_model = torch.load(weights_path, map_location='cpu', weights_only=True)

    model_dict = model.state_dict()
    matched, mismatched, unexpected = _filter_matching(save_model, model_dict)
    match_frac = len(matched) / max(len(model_dict), 1)
    if match_frac < _BB_LOAD_MIN_MATCH_FRAC:
        raise RuntimeError(
            f'Refusing to load {model_name} from {weights_path}: only {len(matched)}/{len(model_dict)} '
            f'({match_frac:.1%}) weights matched ({len(mismatched)} shape-mismatched, '
            f'{len(unexpected)} unexpected) — the backbone would be mostly randomly initialized.'
        )

    model_dict.update(matched)
    model.load_state_dict(model_dict)
    print(f'Loaded {len(matched)}/{len(model_dict)} weights for {model_name} from {weights_path} '
          f'({len(mismatched)} shape-mismatched, {len(unexpected)} unexpected keys).')
    return model


def build_backbone(bb_name, pretrained=True):
    """
    Build backbone and head for GLCNet; config.freeze_bb freezes the whole backbone,
    after which config.trunk_lora_last_n_blocks > 0 adds trainable LoRA updates to the last blocks of the frozen DINOv3 trunk.

    Returns:
        tuple: (backbone, box_head) where:
            - backbone: has out_channels (int), forward returns OrderedDict with feat_res3
            - box_head: the stage-1 RoI head, forward returns OrderedDict with the features in config.roi_head_feats[1]
    """
    backbone, box_head = _build_backbone_and_head(bb_name, pretrained)
    if config.freeze_bb:
        for param in backbone.parameters():
            param.requires_grad = False
    if config.trunk_lora_last_n_blocks:
        from models.backbones.dino_v3 import add_trunk_lora
        add_trunk_lora(backbone.bb.model.blocks, config.trunk_lora_last_n_blocks, config.trunk_lora_rank, config.seed)
    return backbone, box_head


def _build_backbone_and_head(bb_name, pretrained):
    from models.backbones.dino_v3 import dino_v3_b, dino_v3_l
    dino_builders = {
        'dino_v3_b': dino_v3_b,
        'dino_v3_l': dino_v3_l,
    }
    if bb_name not in dino_builders:
        raise ValueError(f'Unknown backbone: {bb_name}')

    dino_model = dino_builders[bb_name](out_indices=config.dino_v3_out_indices)
    if pretrained:
        dino_model = load_weights(dino_model, bb_name)

    out_channels = config.bb_out_channels_collection[bb_name]
    backbone = DinoBackbone(dino_model, out_channels)
    box_head = build_roi_head(config.roi_head_stage1, backbone)
    return backbone, box_head
