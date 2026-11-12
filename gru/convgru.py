# Write convgru.py
import torch
import torch.nn as nn
from typing import Optional, Tuple

class ConvGRUCell(nn.Module):
    def __init__(self, in_ch: int, hid_ch: int, k: int = 5, bias: bool = True):
        super().__init__()
        p = k // 2
        self.conv_zr = nn.Conv2d(in_ch + hid_ch, 2 * hid_ch, kernel_size=k, padding=p, bias=bias)
        self.conv_h  = nn.Conv2d(in_ch + hid_ch, hid_ch,     kernel_size=k, padding=p, bias=bias)

    def forward(self, x: torch.Tensor, h_prev: Optional[torch.Tensor]) -> torch.Tensor:
        # x: (B,C,H,W), h_prev: (B,Hid,H,W) or None
        if h_prev is None:
            B, _, H, W = x.shape
            h_prev = torch.zeros(B, self.conv_h.out_channels, H, W, device=x.device, dtype=x.dtype)
        joint = torch.cat([x, h_prev], dim=1)
        zr = self.conv_zr(joint)
        z, r = torch.split(zr, zr.shape[1] // 2, dim=1)
        z, r = torch.sigmoid(z), torch.sigmoid(r)
        h_tilde = torch.tanh(self.conv_h(torch.cat([x, r * h_prev], dim=1)))
        h = (1 - z) * h_prev + z * h_tilde
        return h

class ConvGRU(nn.Module):
    def __init__(self, in_ch: int, hid_ch: int, num_layers: int = 1, k: int = 3):
        super().__init__()
        cells = []
        ch_in = in_ch
        for _ in range(num_layers):
            cells.append(ConvGRUCell(ch_in, hid_ch, k=k))
            ch_in = hid_ch
        self.cells = nn.ModuleList(cells)
        self.h: Optional[Tuple[torch.Tensor, ...]] = None  # for stateful online use

    def forward(self, x: torch.Tensor, h0: Optional[Tuple[torch.Tensor, ...]] = None):
        """
        x can be:
          - (B,T,C,H,W): process a sequence, return final h
          - (B,C,H,W):   process a single step, return new h
        h0: optional tuple of hidden states per layer (for online/continuation)
        Returns: h (tuple of hidden states per layer), last_output (the last layer's hidden)
        """
        seq_mode = (x.dim() == 5)
        if not seq_mode:
            x = x.unsqueeze(1)  # (B,1,C,H,W)
        B, T, C, H, W = x.shape

        hs = list(h0) if h0 is not None else [None] * len(self.cells)

        out_last = None
        for t in range(T):
            z = x[:, t]
            for i, cell in enumerate(self.cells):
                hs[i] = cell(z, hs[i])
                z = hs[i]
            out_last = z  # last layer hidden at time t

        return tuple(hs), out_last
