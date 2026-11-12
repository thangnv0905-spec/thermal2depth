
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from typing import Optional, Tuple, List

from encoder_factory import get_encoder
from temporal_liquid import TemporalAggregator

# --------------------- PreNormalize ---------------------
class PreNormalizeNet(nn.Module):
    def __init__(self, in_channels=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

# --------------------- Decoder ---------------------
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x): return self.relu(self.conv(x))

def upsample(x): return F.interpolate(x, scale_factor=2, mode="nearest")

class DepthDecoder(nn.Module):
    def __init__(self, num_ch_enc, scales=range(4), num_output_channels=1, use_skips=True):
        super().__init__()
        self.alpha, self.beta = 10, 0.01
        self.scales = scales
        self.use_skips = use_skips
        self.num_ch_enc = num_ch_enc
        self.num_ch_dec = [8, 16, 32, 64, 128]
        self.convs = OrderedDict()

        for i in range(4, -1, -1):
            ch_in = num_ch_enc[-1] if i == 4 else self.num_ch_dec[i + 1]
            self.convs[("upconv", i, 0)] = ConvBlock(ch_in, self.num_ch_dec[i])
            ch_in = self.num_ch_dec[i]
            if use_skips and i > 0:
                ch_in += num_ch_enc[i - 1]
            self.convs[("upconv", i, 1)] = ConvBlock(ch_in, self.num_ch_dec[i])

        for s in scales:
            self.convs[("dispconv", s)] = nn.Conv2d(self.num_ch_dec[s], num_output_channels, 3, padding=1)

        self.decoder = nn.ModuleList(self.convs.values())
        self.sigmoid = nn.Sigmoid()

    def forward(self, feats: List[torch.Tensor]):
        outs = []
        x = feats[-1]
        for i in range(4, -1, -1):
            x = self.convs[("upconv", i, 0)](x)
            x = upsample(x)
            if self.use_skips and i > 0:
                skip = feats[i - 1]
                if skip.shape[-2:] != x.shape[-2:]:
                    skip = F.interpolate(skip, x.shape[-2:], mode="nearest")
                x = torch.cat([x, skip], dim=1)
            x = self.convs[("upconv", i, 1)](x)
            if i in self.scales:
                disp = self.alpha * self.sigmoid(self.convs[("dispconv", i)](x)) + self.beta
                outs.append(disp)
        return outs[::-1]

# --------------------- Single-frame DispNet ---------------------
class DispNet(nn.Module):
    def __init__(self, pretrained=True, num_channel=1, encoder_variant="efficientnet_b0", use_prenorm: bool = False):
        super().__init__()
        self.use_prenorm = use_prenorm
        self.normalize = PreNormalizeNet(in_channels=num_channel) if use_prenorm else nn.Identity()
        self.encoder = get_encoder(name=encoder_variant, pretrained=pretrained, num_channel=num_channel)
        self.decoder = DepthDecoder(self.encoder.num_ch_enc)

    def forward(self, x):
        x_norm = self.normalize(x)
        feats = self.encoder(x_norm)
        depth = self.decoder(feats) if self.training else self.decoder(feats)[0]
        return depth, x_norm


class DispNetSeq(nn.Module):
    def __init__(self,
        pretrained=True, num_channel=1,
        encoder_variant="efficientnet_b0",
        temporal_ch: int = 128,
        use_prenorm: bool = False,
        liquid_hidden: int = 64,
        temporal_stride: int = 3
    ):
        super().__init__()
        self.use_prenorm = use_prenorm
        self.temporal_stride = int(max(1, temporal_stride))
        self.normalize = PreNormalizeNet(in_channels=num_channel) if use_prenorm else nn.Identity()
        self.encoder = get_encoder(name=encoder_variant, pretrained=pretrained, num_channel=num_channel)

        bottleneck_ch = self.encoder.num_ch_enc[-1]
        # projeksiyon (sabitleme)
        self.proj_in  = nn.Conv2d(bottleneck_ch, temporal_ch, kernel_size=1) if temporal_ch != bottleneck_ch else nn.Identity()
        self.proj_out = nn.Conv2d(temporal_ch,    bottleneck_ch, kernel_size=1) if temporal_ch != bottleneck_ch else nn.Identity()

        self.temporal = TemporalAggregator(in_channels=temporal_ch, liquid_hidden=liquid_hidden)
        self.decoder  = DepthDecoder(self.encoder.num_ch_enc)

    def forward(self, x: torch.Tensor, decode_all: bool = False):
        if x.dim() == 4:
            x_norm = self.normalize(x)
            feats = self.encoder(x_norm)
            bneck = feats[-1]
            y = self.temporal(self.proj_in(bneck).unsqueeze(1))  # [B,1,C,Hb,Wb]
            feats[-1] = self.proj_out(y.squeeze(1))
            depth = self.decoder(feats) if self.training else self.decoder(feats)[0]
            return depth, x_norm, None

        elif x.dim() == 5:
            B, T, C, H, W = x.shape
            x_norm = self.normalize(x.view(B*T, C, H, W))
            feats_bt = self.encoder(x_norm)

            bneck = feats_bt[-1]                       # [B*T,Cb,Hb,Wb]
            Cb, Hb, Wb = bneck.shape[1:]
            bneck_bt = bneck.view(B, T, Cb, Hb, Wb)
            h_in_bt  = self.proj_in(bneck_bt.reshape(B*T, Cb, Hb, Wb)).view(B, T, -1, Hb, Wb)

            if decode_all:
                y_seq = self.temporal(h_in_bt, return_sequence=True, time_stride=self.temporal_stride)  # [B,T',Ch,Hb,Wb]
                Tprime = y_seq.shape[1]
                sel_idx = [i*self.temporal_stride for i in range(Tprime)]

                pred_seq = []
                for i in range(Tprime):
                    bneck_i = self.proj_out(y_seq[:, i])  # [B,Cb,Hb,Wb]
                    feats_i = []
                    for f in feats_bt:
                        Ck, Hk, Wk = f.shape[1:]
                        fv = f.view(B, T, Ck, Hk, Wk)
                        feats_i.append(fv[:, -1])
                    feats_i[-1] = bneck_i
                    out_i = self.decoder(feats_i)
                    out_i = out_i[0] if isinstance(out_i, list) else out_i
                    pred_seq.append(out_i)

                bneck_last = self.proj_out(y_seq[:, -1])
                feats_last = []
                for f in feats_bt:
                    Ck, Hk, Wk = f.shape[1:]
                    fv = f.view(B, T, Ck, Hk, Wk)
                    feats_last.append(fv[:, -1])
                feats_last[-1] = bneck_last

                depth_list  = self.decoder(feats_last) if self.training else [self.decoder(feats_last)[0]]
                x_norm_last = x_norm.view(B, T, C, H, W)[:, -1]
                return depth_list, x_norm_last, {"sel_idx": sel_idx}, pred_seq

            # decode_all=False → sadece son
            y_last = self.temporal(h_in_bt)                    # [B,1,Ch,Hb,Wb]
            bneck_o = self.proj_out(y_last.squeeze(1))
            feats_last = []
            for f in feats_bt:
                Ck, Hk, Wk = f.shape[1:]
                fv = f.view(B, T, Ck, Hk, Wk)
                feats_last.append(fv[:, -1])
            feats_last[-1] = bneck_o

            depth_list  = self.decoder(feats_last) if self.training else [self.decoder(feats_last)[0]]
            x_norm_last = x_norm.view(B, T, C, H, W)[:, -1]
            return depth_list, x_norm_last, None, None

        else:
            raise ValueError("DispNetSeq expects 4D (B,C,H,W) or 5D (B,T,C,H,W) input.")