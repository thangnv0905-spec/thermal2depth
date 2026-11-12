
# dronet_encoder.py
# A lightweight DroNet-style encoder that mimics the PULP-DroNet stem/blocks
# and returns a 5-level feature pyramid compatible with our decoder.

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

class _Add(nn.Module):
    def forward(self, a, b):
        return a + b

class _ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=2, bypass=True):
        super().__init__()
        self.use_bypass = bypass
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.act   = nn.ReLU6(inplace=True)

        if bypass:
            self.bypass = nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
            self.bn_b   = nn.BatchNorm2d(out_ch)
            self.add    = _Add()

    def forward(self, x):
        identity = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.act(self.bn2(self.conv2(out)))
        if self.use_bypass:
            skip = self.act(self.bn_b(self.bypass(identity)))
            out = self.add(out, skip)
        return out

class _DWSeparable(nn.Module):
    def __init__(self, in_ch, out_ch, stride=2, bypass=True):
        super().__init__()
        self.use_bypass = bypass
        self.dw1 = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.pw1 = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.dw2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, groups=out_ch, bias=False)
        self.pw2 = nn.Conv2d(out_ch, out_ch, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.bn3 = nn.BatchNorm2d(out_ch)
        self.bn4 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True)

        if bypass:
            self.bypass = nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
            self.bn_b   = nn.BatchNorm2d(out_ch)
            self.add    = _Add()

    def forward(self, x):
        id = x
        x = self.act(self.bn1(self.dw1(x)))
        x = self.act(self.bn2(self.pw1(x)))
        x = self.act(self.bn3(self.dw2(x)))
        x = self.act(self.bn4(self.pw2(x)))
        if self.use_bypass:
            skip = self.act(self.bn_b(self.bypass(id)))
            x = self.add(x, skip)
        return x

class _ILB(nn.Module):
    def __init__(self, in_ch, out_ch, expand=4, stride=2, bypass=True):
        super().__init__()
        mid = in_ch * expand
        self.use_bypass = bypass
        self.conv1 = nn.Conv2d(in_ch, mid, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(mid)
        self.dw    = nn.Conv2d(mid, mid, 3, stride=stride, padding=1, groups=mid, bias=False)
        self.bn2   = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, out_ch, 1, bias=False)
        self.bn3   = nn.BatchNorm2d(out_ch)
        self.act   = nn.ReLU6(inplace=True)
        if bypass:
            self.bypass = nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
            self.bn_b   = nn.BatchNorm2d(out_ch)
            self.add    = _Add()

    def forward(self, x):
        id = x
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.dw(x)))
        x = self.act(self.bn3(self.conv2(x)))
        if self.use_bypass:
            skip = self.act(self.bn_b(self.bypass(id)))
            x = self.add(x, skip)
        return x

class DronetEncoder(nn.Module):
    def __init__(self, in_ch: int = 1, depth_mult: float = 1.0, block: str = "res"):
        super().__init__()
        ch1 = int(32 * depth_mult)
        # Stem: 5x5 /2 + BN + ReLU, then 2x2 MaxPool /2
        self.conv1 = nn.Conv2d(in_ch, ch1, 5, stride=2, padding=2, bias=False)
        self.bn1   = nn.BatchNorm2d(ch1)
        self.act   = nn.ReLU6(inplace=True)
        self.pool  = nn.MaxPool2d(2,2)

        # Choose the main block type
        Block = {"res": _ResBlock, "dw": _DWSeparable, "ilb": _ILB}.get(block, _ResBlock)

        # Three stages that downsample by 2 each
        self.block1 = Block(ch1,      ch1,      stride=2, bypass=True)   # /8
        self.block2 = Block(ch1,      ch1*2,    stride=2, bypass=True)   # /16
        self.block3 = Block(ch1*2,    ch1*4,    stride=2, bypass=True)   # /32

        # Channel spec for decoder (5 levels)
        self.num_ch_enc = [ch1//2 if ch1>=16 else ch1,   # stage0 (approx. /2)
                           ch1,                          # stage1 ( /4)
                           ch1,                          # stage2 ( /8)
                           ch1*2,                        # stage3 ( /16)
                           ch1*4]                        # stage4 ( /32)

    def forward(self, x) -> List[torch.Tensor]:
        # stem
        x = self.act(self.bn1(self.conv1(x)))   # /2
        f1 = x
        x = self.pool(x)                        # /4
        f2 = x
        # blocks
        x = self.block1(x)                      # /8
        f3 = x
        x = self.block2(x)                      # /16
        f4 = x
        x = self.block3(x)                      # /32
        f5 = x
        return [f1, f2, f3, f4, f5]
