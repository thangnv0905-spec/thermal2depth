
# resnet_mobilenet_encoder.py
# Thin wrapper around timm 'features_only' models to expose a 5-level pyramid.

from typing import List
import torch
import torch.nn as nn
import timm

class TimmPyramidEncoder(nn.Module):
    def __init__(self, model_name: str, pretrained: bool = True, in_chans: int = 1):
        super().__init__()
        # out_indices defaults to a sensible 5-level pyramid for most CNNs
        self.model = timm.create_model(model_name, features_only=True, pretrained=pretrained, in_chans=in_chans)
        self.num_ch_enc = [f['num_chs'] for f in self.model.feature_info]

        # Ensure 5 scales; if fewer are provided, upcast by repeating the last
        if len(self.num_ch_enc) < 5:
            last = self.num_ch_enc[-1]
            self.num_ch_enc = (self.num_ch_enc + [last] * 5)[:5]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats = self.model(x)  # list
        # Pad to 5 features if model yields fewer
        if len(feats) < 5:
            last = feats[-1]
            feats = (feats + [last] * 5)[:5]
        return feats
