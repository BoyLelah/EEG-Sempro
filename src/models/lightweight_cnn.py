"""
Lightweight CNN — Model Utama (citra topomap 2D multi-frekuensi).

CNN kustom ringan: 4 blok Conv-BN-ReLU (+MaxPool), Global Average Pooling,
Dropout, lalu klasifikasi. Total parameter < 100 ribu — ringan untuk
di-deploy di aplikasi web demo (Streamlit).

Input : (batch, n_bands, H, W)  mis. (batch, 5, 64, 64)
Output: (batch, n_classes)
"""

import torch.nn as nn


class _Block(nn.Module):
    def __init__(self, cin, cout, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class LightweightCNN(nn.Module):
    def __init__(self, in_channels=5, n_classes=2, dropout=0.4,
                 widths=(16, 32, 64, 64)):
        super().__init__()
        w = list(widths)
        self.blocks = nn.Sequential(
            _Block(in_channels, w[0], pool=True),    # 64->32
            _Block(w[0], w[1], pool=True),           # 32->16
            _Block(w[1], w[2], pool=True),           # 16->8
            _Block(w[2], w[3], pool=True),           # 8->4
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(w[3], n_classes),
        )
        # simpan referensi layer conv terakhir untuk Grad-CAM
        self.last_conv = self.blocks[-1].net[0]

    def forward(self, x):
        x = self.blocks(x)
        x = self.pool(x)
        return self.head(x)

    def features(self, x):
        """Output sebelum head (untuk Grad-CAM)."""
        return self.pool(self.blocks(x))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
