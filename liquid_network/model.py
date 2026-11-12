# model.py
from DispNet import DispNet, DispNetSeq

def get_model(pretrained=False, num_channel=1, encoder_variant="efficientnet_b0",
              sequence: bool=False, temporal_ch: int=128,
              use_prenorm: bool=False,
              liquid_hidden: int = 64):
    if sequence:
        return DispNetSeq(pretrained=pretrained,
                          num_channel=num_channel,
                          encoder_variant=encoder_variant,
                          temporal_ch=temporal_ch,
                          use_prenorm=use_prenorm,
                          liquid_hidden=liquid_hidden)
    else:
        return DispNet(pretrained=pretrained,
                       num_channel=num_channel,
                       encoder_variant=encoder_variant,
                       use_prenorm=use_prenorm)
