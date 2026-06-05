

from __future__ import annotations

import torch
import torch.nn as nn

from mtl.config import N_BINS, N_COMPLEXITY
from mtl.chord_vocab import NUM_CLASSES


class ConvBlock(nn.Module):
    """Conv -> BN -> ReLU -> Dropout2d, then max-pool over frequency only."""

    def __init__(self, in_ch, out_ch, drop=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(drop)
        self.pool = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))

    def forward(self, x):
        return self.pool(self.drop(self.act(self.bn(self.conv(x)))))


class MultiTaskChordNet(nn.Module):
    def __init__(self, n_classes: int = NUM_CLASSES,
                 n_complexity: int = N_COMPLEXITY, base: int = 32):
        super().__init__()

      
        self.backbone = nn.Sequential(
            ConvBlock(1, base, drop=0.05),         # freq: N_BINS  -> N_BINS/2
            ConvBlock(base, base * 2, drop=0.1),   # freq: /2      -> /4
            ConvBlock(base * 2, base * 4, drop=0.15)  # freq: /4   -> /8
        )
        feat_freq = N_BINS // 8          # remaining frequency bins
        feat_ch = base * 4               # channels out of backbone
        self.feat_dim = feat_ch * feat_freq

        self.chord_head = nn.Sequential(
            nn.Conv1d(self.feat_dim, 256, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, n_classes, kernel_size=1),
        )

       
        self.cplx_head = nn.Sequential(
            nn.Linear(self.feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, n_complexity),
            nn.Sigmoid(),  # targets live in ~[0, 1]
        )

    def forward(self, x):
        # x: [B, 1, N_BINS, T]
        f = self.backbone(x)                 # [B, C, F', T]
        B, Ch, Fr, T = f.shape
        
        f_time = f.permute(0, 3, 1, 2).reshape(B, T, Ch * Fr)  # [B, T, feat]

        
        chord_logits = self.chord_head(f_time.transpose(1, 2))  # [B, 25, T]
        chord_logits = chord_logits.transpose(1, 2)             # [B, T, 25]

        
        global_feat = f_time.mean(dim=1)                        # [B, feat]
        cplx = self.cplx_head(global_feat)                      # [B, 3]

        return chord_logits, cplx


if __name__ == "__main__":
    from mtl.config import PATCH_FRAMES
    net = MultiTaskChordNet()
    n_params = sum(p.numel() for p in net.parameters())
    dummy = torch.randn(4, 1, N_BINS, PATCH_FRAMES)
    cl, cx = net(dummy)
    print(f"params: {n_params:,}")
    print(f"chord_logits {tuple(cl.shape)}   cplx {tuple(cx.shape)}")
