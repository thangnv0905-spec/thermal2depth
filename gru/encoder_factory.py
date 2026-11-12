# encoder_factory.py
# Unifies backbone selection: EfficientNet, ResNet18, MobileNetV2/V3, and lightweight DroNet.
# Returns a module with a .forward(x)->List[Tensor] (5 scales) and .num_ch_enc list.

from typing import List
import torch.nn as nn
import torch

def _ensure_num_ch_enc(encoder, in_ch: int = 1, H: int = 256, W: int = 320):
    """If encoder.num_ch_enc mismatches actual outputs, fix it by probing."""
    x = torch.zeros(1, in_ch, H, W)
    encoder.eval()
    with torch.no_grad():
        feats = encoder(x)  # should be list of 5 tensors
    chs = [f.shape[1] for f in feats]
    if not hasattr(encoder, "num_ch_enc") or list(getattr(encoder, "num_ch_enc")) != chs:
        encoder.num_ch_enc = chs

# Prefer TIMM for standard CNNs
try:
    import timm
except Exception as e:
    timm = None

# Local encoders (drop these files next to this module)
from efficientnet_encoder import EfficientNetEncoder
from resnet_mobilenet_encoder import TimmPyramidEncoder
from dronet_encoder import DronetEncoder

def get_encoder(name: str = "efficientnet_b0", pretrained: bool = True, num_channel: int = 1) -> nn.Module:
    n = (name or "").lower()

    # 1) Our existing EfficientNet
    if n.startswith("efficientnet"):
        enc = EfficientNetEncoder(variant=n, pretrained=pretrained, num_channel=num_channel)

    # 2) ResNet18 family via timm
    elif n in ["resnet18", "resnet18d", "resnet26", "resnet34"]:
        enc = TimmPyramidEncoder(model_name=n, pretrained=pretrained, in_chans=num_channel)

    # 3) MobileNet (v2 / v3) via timm
    elif n in ["mobilenetv2_100", "mobilenetv2_120d", "mobilenetv3_small_100", "mobilenetv3_large_100"]:
        enc = TimmPyramidEncoder(model_name=n, pretrained=pretrained, in_chans=num_channel)

    # 4) DroNet (ultra-light)
    elif n in ["dronet", "dronet_v3", "resnet8_dronet"]:
        enc = DronetEncoder(in_ch=num_channel)

    # Fallback: try generic timm features_only model if available
    elif timm is not None:
        try:
            enc = TimmPyramidEncoder(model_name=n, pretrained=pretrained, in_chans=num_channel)
        except Exception:
            raise ValueError(f"Unknown encoder '{name}'. Supported: efficientnet_b*, resnet18/26/34, "
                             f"mobilenetv2_*, mobilenetv3_* and dronet.")
    else:
        raise ValueError(f"Unknown encoder '{name}'. Supported: efficientnet_b*, resnet18/26/34, "
                         f"mobilenetv2_*, mobilenetv3_* and dronet.")

    # make sure num_ch_enc matches actual forward() outputs
    _ensure_num_ch_enc(enc, num_channel)
    return enc
