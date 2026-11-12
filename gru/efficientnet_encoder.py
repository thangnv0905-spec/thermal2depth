# efficientnet_encoder.py
import timm
import torch.nn as nn

class EfficientNetEncoder(nn.Module):
    def __init__(self, variant="efficientnet_b0", pretrained=True, num_channel=1):
        super().__init__()
        self.model = timm.create_model(variant, features_only=True, pretrained=pretrained, in_chans=num_channel)
        self.num_ch_enc = [f['num_chs'] for f in self.model.feature_info]

    def forward(self, x):
        return self.model(x)
