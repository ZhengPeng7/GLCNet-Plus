from collections import OrderedDict
import torch.nn as nn
from torchvision.models import resnet, ResNet50_Weights

from configs import config

# The pretrained layer4 weights, loaded once: MultiPartSpliter needs three layer4 copies and
# would otherwise trigger three full ResNet-50 checkpoint downloads/loads.
_resnet50_layer4_state = None


def build_resnet50_layer4(pretrained=True):
    layer4 = resnet.resnet50(weights=None).layer4
    if pretrained:
        global _resnet50_layer4_state
        if _resnet50_layer4_state is None:
            full_state = ResNet50_Weights.DEFAULT.get_state_dict(progress=True)
            _resnet50_layer4_state = {k[len('layer4.'):]: v for k, v in full_state.items()
                                      if k.startswith('layer4.')}
        layer4.load_state_dict(_resnet50_layer4_state)
    return layer4


class MultiPartSpliter(nn.Module):
    def __init__(self):
        super(MultiPartSpliter, self).__init__()
        # resnet50_layer4 downscales hei and wid as 1/2
        block_1 = nn.Sequential(nn.Conv2d(config.bb_out_channels[0], 1024, 1, 1, 0) if config.bb_out_channels[0] != 1024 else nn.Identity(), build_resnet50_layer4())   # (in_channels, out_channels) of resnet50_layer4 are (1024, 2048).
        block_2 = nn.Sequential(nn.Conv2d(config.bb_out_channels[0], 1024, 1, 1, 0) if config.bb_out_channels[0] != 1024 else nn.Identity(), build_resnet50_layer4())
        block_3 = nn.Sequential(nn.Conv2d(config.bb_out_channels[0], 1024, 1, 1, 0) if config.bb_out_channels[0] != 1024 else nn.Identity(), build_resnet50_layer4())
        num_parts_per_granularity = [1, 2, 3]

        self.block_granularity_1 = nn.Sequential(
            block_1,
            nn.AdaptiveMaxPool2d((num_parts_per_granularity[0], 1)),
        )
        self.block_granularity_2 = nn.Sequential(
            block_2,
            nn.AdaptiveMaxPool2d((num_parts_per_granularity[1], 1)),
        )
        self.block_granularity_3 = nn.Sequential(
            block_3,
            nn.AdaptiveMaxPool2d((num_parts_per_granularity[2], 1)),
        )

    def forward(self, x):
        # No inner checkpointing: the caller (glcnet.py) already wraps the whole MPS module
        # in a checkpoint when config.gradient_checkpointing is on.
        feat_granularity_1 = self.block_granularity_1(x)
        feat_granularity_2 = self.block_granularity_2(x)
        feat_granularity_3 = self.block_granularity_3(x)
        # Split the horizontal stripes of each granularity
        feat_granularity_2_horizon_1, feat_granularity_2_horizon_2 = feat_granularity_2.split(1, dim=2)
        feat_granularity_3_horizon_1, feat_granularity_3_horizon_2, feat_granularity_3_horizon_3 = feat_granularity_3.split(1, dim=2)
        feat_lst = OrderedDict([
            ['feat_granularity_1', feat_granularity_1],
            ['feat_granularity_2_horizon_1', feat_granularity_2_horizon_1], ['feat_granularity_2_horizon_2', feat_granularity_2_horizon_2],
            ['feat_granularity_3_horizon_1', feat_granularity_3_horizon_1], ['feat_granularity_3_horizon_2', feat_granularity_3_horizon_2], ['feat_granularity_3_horizon_3', feat_granularity_3_horizon_3],
        ])
        return feat_lst
