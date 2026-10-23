import timm


def _create_dino_v3(model_name, out_indices):
    # out_indices is required: configs/model.py is the single source of the stage layout.
    return timm.create_model(
        model_name=model_name,
        features_only=True,
        dynamic_img_size=True,
        out_indices=out_indices,
    )


def dino_v3_b(out_indices):
    return _create_dino_v3('vit_base_patch16_dinov3.lvd1689m', out_indices=out_indices)

def dino_v3_l(out_indices):
    return _create_dino_v3('vit_large_patch16_dinov3.lvd1689m', out_indices=out_indices)
