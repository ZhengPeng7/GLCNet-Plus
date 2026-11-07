import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

DINO_V3_TIMM_NAMES = {'dino_v3_b': 'vit_base_patch16_dinov3.lvd1689m', 'dino_v3_l': 'vit_large_patch16_dinov3.lvd1689m'}


def _create_dino_v3(model_name, out_indices):
    # out_indices is required: configs/model.py is the single source of the stage layout.
    return timm.create_model(
        model_name=model_name,
        features_only=True,
        dynamic_img_size=True,
        out_indices=out_indices,
    )


def dino_v3_b(out_indices):
    return _create_dino_v3(DINO_V3_TIMM_NAMES['dino_v3_b'], out_indices=out_indices)

def dino_v3_l(out_indices):
    return _create_dino_v3(DINO_V3_TIMM_NAMES['dino_v3_l'], out_indices=out_indices)


def create_dino_v3_trunk(bb, weights_path):
    """The full pretrained trunk (all blocks, rope, cls / register tokens) for heads that continue it on RoI tokens."""
    trunk = timm.create_model(DINO_V3_TIMM_NAMES[bb], pretrained=False)
    state = torch.load(weights_path, map_location='cpu', weights_only=True)
    # The weight file was saved from the features_only wrapper: 'model.' prefix, no final norm.
    result = trunk.load_state_dict({k[len('model.'):]: v for k, v in state.items()}, strict=False)
    assert not result.unexpected_keys and set(result.missing_keys) <= {'norm.weight', 'norm.bias'}, result
    return trunk


class LoRALinear(nn.Module):
    """Frozen Linear plus a trainable low-rank update B @ A; B starts at zero, so the output starts unchanged."""
    def __init__(self, base, rank, generator):
        super().__init__()
        self.base = base
        # Orthonormal rows, scale 1 (no alpha / r): with B = 0, B's first update moves W like full fine-tuning projected onto A's rank-r row space.
        self.lora_A = nn.Parameter(torch.linalg.qr(torch.randn(base.in_features, rank, generator=generator))[0].T.contiguous())
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B)


def add_trunk_lora(blocks, last_n_blocks, rank, seed):
    """Wrap qkv / proj / fc1 / fc2 of the last last_n_blocks trunk blocks in LoRALinear; drawn on its own generator (global RNG untouched)."""
    assert 1 <= last_n_blocks <= len(blocks), f'trunk_lora_last_n_blocks {last_n_blocks} not in [1, {len(blocks)}]'
    generator = torch.Generator().manual_seed(seed + 200003)
    for block in list(blocks)[len(blocks) - last_n_blocks:]:
        for parent, name in ((block.attn, 'qkv'), (block.attn, 'proj'), (block.mlp, 'fc1'), (block.mlp, 'fc2')):
            setattr(parent, name, LoRALinear(getattr(parent, name), rank, generator))
