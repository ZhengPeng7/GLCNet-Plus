import timm
import torch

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
