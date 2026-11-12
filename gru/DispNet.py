import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from typing import Optional, Tuple, List

from encoder_factory import get_encoder

# ==========================================================
# Pre-Normalization block
# Applies a small CNN to normalize/denoise thermal images
# before feeding them into the encoder.
# ==========================================================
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
            nn.Sigmoid()   # outputs in [0,1] range
        )

    def forward(self, x):
        return self.net(x)

# ==========================================================
# Decoder block: simple Conv + ReLU
# Used repeatedly during upsampling path
# ==========================================================
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.relu(self.conv(x))

# Upsampling helper (nearest-neighbor)
def upsample(x):
    return F.interpolate(x, scale_factor=2, mode="nearest")

# ==========================================================
# Depth Decoder
# U-Net style decoder that upsamples encoder features,
# fuses with skip connections, and predicts disparity/depth maps.
# ==========================================================
class DepthDecoder(nn.Module):
    def __init__(self, num_ch_enc, scales=range(4), num_output_channels=1, use_skips=True):
        super().__init__()
        self.alpha, self.beta = 10, 0.01  # disparity scaling
        self.scales = scales              # which scales to predict
        self.use_skips = use_skips
        self.num_ch_enc = num_ch_enc      # channels from encoder
        self.num_ch_dec = [8, 16, 32, 64, 128]  # decoder channels
        self.convs = OrderedDict()

        # Build upconvolution pyramid (from bottleneck to high-res)
        for i in range(4, -1, -1):
            ch_in = num_ch_enc[-1] if i == 4 else self.num_ch_dec[i + 1]
            self.convs[("upconv", i, 0)] = ConvBlock(ch_in, self.num_ch_dec[i])
            ch_in = self.num_ch_dec[i]
            if use_skips and i > 0:
                ch_in += num_ch_enc[i - 1]   # add skip features
            self.convs[("upconv", i, 1)] = ConvBlock(ch_in, self.num_ch_dec[i])

        # Output layers for disparity prediction at selected scales
        for s in scales:
            self.convs[("dispconv", s)] = nn.Conv2d(self.num_ch_dec[s], num_output_channels, 3, padding=1)

        self.decoder = nn.ModuleList(self.convs.values())
        self.sigmoid = nn.Sigmoid()

    def forward(self, feats: List[torch.Tensor]):
        outs = []
        x = feats[-1]  # start from bottleneck
        for i in range(4, -1, -1):
            x = self.convs[("upconv", i, 0)](x)
            x = upsample(x)
            # concatenate skip features
            if self.use_skips and i > 0:
                skip = feats[i - 1]
                if skip.shape[-2:] != x.shape[-2:]:
                    skip = F.interpolate(skip, x.shape[-2:], mode="nearest")
                x = torch.cat([x, skip], dim=1)
            x = self.convs[("upconv", i, 1)](x)
            if i in self.scales:
                disp = self.alpha * self.sigmoid(self.convs[("dispconv", i)](x)) + self.beta
                outs.append(disp)
        return outs[::-1]  # return predictions from low→high resolution

# ==========================================================
# Single-frame DispNet
# Standard encoder-decoder model for depth estimation
# ==========================================================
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

# ==========================================================
# ConvGRU Cell
# Gated recurrent unit operating on 2D feature maps (Conv layers)
# ==========================================================
class ConvGRUCell(nn.Module):
    def __init__(self, in_ch: int, hid_ch: int, k: int = 3, bias: bool = True):
        super().__init__()
        p = k // 2
        # z, r gates
        self.conv_zr = nn.Conv2d(in_ch + hid_ch, 2 * hid_ch, kernel_size=k, padding=p, bias=bias)
        # candidate hidden state
        self.conv_h  = nn.Conv2d(in_ch + hid_ch, hid_ch,     kernel_size=k, padding=p, bias=bias)

    def forward(self, x: torch.Tensor, h_prev: Optional[torch.Tensor]) -> torch.Tensor:
        if h_prev is None:
            B, _, H, W = x.shape
            # initialize hidden state to zeros
            h_prev = torch.zeros(B, self.conv_h.out_channels, H, W, device=x.device, dtype=x.dtype)
        joint = torch.cat([x, h_prev], dim=1)
        zr = self.conv_zr(joint)
        z, r = torch.split(zr, zr.shape[1] // 2, dim=1)
        z, r = torch.sigmoid(z), torch.sigmoid(r)
        h_tilde = torch.tanh(self.conv_h(torch.cat([x, r * h_prev], dim=1)))
        h = (1 - z) * h_prev + z * h_tilde
        return h

# ==========================================================
# Multi-layer ConvGRU wrapper
# Can stack multiple ConvGRU cells sequentially
# ==========================================================
class ConvGRU(nn.Module):
    def __init__(self, in_ch: int, hid_ch: int, num_layers: int = 1, k: int = 3):
        super().__init__()
        cells = []
        ch_in = in_ch
        for _ in range(num_layers):
            cells.append(ConvGRUCell(ch_in, hid_ch, k=k))
            ch_in = hid_ch
        self.cells = nn.ModuleList(cells)

    def forward(self, x: torch.Tensor, h0: Optional[Tuple[torch.Tensor, ...]] = None, return_sequence: bool = False):
        """
        x: (B,T,C,H,W) sequence or (B,C,H,W) single frame
        h0: optional tuple of initial hidden states
        return_sequence: if True, return hidden states for all timesteps
        """
        seq_mode = (x.dim() == 5)
        if not seq_mode:
            x = x.unsqueeze(1)  # treat single frame as sequence length=1
        B, T, C, H, W = x.shape
        hs = list(h0) if h0 is not None else [None] * len(self.cells)
        out_last = None
        outs = []
        for t in range(T):
            z = x[:, t]
            for i, cell in enumerate(self.cells):
                hs[i] = cell(z, hs[i])
                z = hs[i]
            out_last = z
            if return_sequence:
                outs.append(z)
        if return_sequence:
            return tuple(hs), out_last, outs
        return tuple(hs), out_last

# ==========================================================
# Sequence DispNet with ConvGRU
# Main recurrent model for thermal depth estimation
# - Supports both single-frame and sequence input
# - Integrates encoder features into ConvGRU
# - Decoder outputs depth/disparity maps
# ==========================================================
class DispNetSeq(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        num_channel: int = 1,
        encoder_variant: str = "efficientnet_b0",
        gru_hidden: int = 128,
        gru_layers: int = 1,
        use_prenorm: bool = False,
    ):
        super().__init__()
        self.use_prenorm = use_prenorm
        self.normalize = PreNormalizeNet(in_channels=num_channel) if use_prenorm else nn.Identity()
        self.encoder = get_encoder(name=encoder_variant, pretrained=pretrained, num_channel=num_channel)

        # Bottleneck projection (to match GRU hidden size)
        bottleneck_ch = self.encoder.num_ch_enc[-1]
        self.proj_in  = nn.Conv2d(bottleneck_ch, gru_hidden, kernel_size=1) if gru_hidden != bottleneck_ch else nn.Identity()
        self.proj_out = nn.Conv2d(gru_hidden,    bottleneck_ch, kernel_size=1) if gru_hidden != bottleneck_ch else nn.Identity()

        # ConvGRU module
        self.gru = ConvGRU(in_ch=gru_hidden, hid_ch=gru_hidden, num_layers=gru_layers, k=3)

        # Standard decoder
        self.decoder = DepthDecoder(self.encoder.num_ch_enc)

    def _encode(self, x_btchw: torch.Tensor) -> List[torch.Tensor]:
        """Forward input batch through encoder and return feature pyramid."""
        return self.encoder(x_btchw)

    def forward(
        self,
        x: torch.Tensor,
        prev_state: Optional[Tuple[torch.Tensor, ...]] = None,
        decode_all: bool = False
    ):
        # ----------------------------------------------------------
        # Case 1: Single-frame input (B,C,H,W)
        # ----------------------------------------------------------
        if x.dim() == 4:
            x_norm = self.normalize(x)
            feats = self._encode(x_norm)
            bottleneck = feats[-1]

            # Apply ConvGRU to bottleneck
            h_in = self.proj_in(bottleneck)
            new_state, h_last = self.gru(h_in, prev_state)

            # Replace bottleneck with recurrent hidden output
            feats[-1] = self.proj_out(h_last)

            # Decode depth
            depth = self.decoder(feats) if self.training else self.decoder(feats)[0]
            return depth, x_norm, new_state, None

        # ----------------------------------------------------------
        # Case 2: Sequence input (B,T,C,H,W)
        # ----------------------------------------------------------
        elif x.dim() == 5:
            B, T, C, H, W = x.shape

            # Flatten temporal dimension for encoder
            x_reshaped = x.view(B*T, C, H, W)
            x_norm = self.normalize(x_reshaped)
            feats_bt = self._encode(x_norm)

            # Bottleneck features (reshape back to B,T)
            bottleneck = feats_bt[-1]
            Cb, Hb, Wb = bottleneck.shape[1:]
            bottleneck_bt = bottleneck.view(B, T, Cb, Hb, Wb)

            # Project bottleneck to GRU space
            h_in = self.proj_in(bottleneck_bt.reshape(B*T, Cb, Hb, Wb)).view(B, T, -1, Hb, Wb)

            # Recurrent forward pass
            if decode_all:
                new_state, h_last, h_seq = self.gru(h_in, prev_state, return_sequence=True)
            else:
                new_state, h_last = self.gru(h_in, prev_state, return_sequence=False)
                h_seq = None

            bottleneck_out = self.proj_out(h_last)

            # Build last-frame feature pyramid
            feats_last = []
            per_t_feats = []
            for f in feats_bt:
                Ck, Hk, Wk = f.shape[1:]
                fv = f.view(B, T, Ck, Hk, Wk)
                feats_last.append(fv[:, -1])  # take last timestep
                per_t_feats.append(fv)
            feats_last[-1] = bottleneck_out  # replace bottleneck

            # Decode depth using last frame features
            depth_list = self.decoder(feats_last) if self.training else [self.decoder(feats_last)[0]]

            # Optionally decode all steps (for visualization / temporal loss)
            pred_seq = None
            if decode_all and h_seq is not None:
                preds = []
                for t in range(T):
                    feats_t = [per_t_feats[i][:, t] for i in range(len(per_t_feats))]
                    feats_t[-1] = self.proj_out(h_seq[t])
                    preds.append(self.decoder(feats_t)[0])
                pred_seq = torch.stack(preds, dim=1)  # (B,T,H,W)

            # Return last normalized input for logging
            x_norm_last = x_norm.view(B, T, C, H, W)[:, -1]
            return depth_list, x_norm_last, new_state, pred_seq

        else:
            raise ValueError("DispNetSeq expects 4D (B,C,H,W) or 5D (B,T,C,H,W) input.")
