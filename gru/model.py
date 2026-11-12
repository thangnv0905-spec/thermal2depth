
from DispNet import DispNet, DispNetSeq

def get_model(pretrained=False, num_channel=1, encoder_variant="efficientnet_b0",
              sequence: bool=False, gru_hidden: int=128, gru_layers: int=1, use_prenorm: bool=False):
    if sequence:
        return DispNetSeq(pretrained=pretrained,
                          num_channel=num_channel,
                          encoder_variant=encoder_variant,
                          gru_hidden=gru_hidden,
                          gru_layers=gru_layers,
                          use_prenorm=use_prenorm)
    else:
        return DispNet(pretrained=pretrained,
                       num_channel=num_channel,
                       encoder_variant=encoder_variant,
                       use_prenorm=use_prenorm)
