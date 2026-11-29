"""
EEGNet — Baseline 2 (sinyal 1D mentah, tanpa citra).

Implementasi mengikuti arsitektur EEGNet (Lawhern et al., 2018):
    Temporal Conv -> Depthwise Spatial Conv -> Separable Conv -> Classifier

Input : (batch, 1, n_channels, n_times)  [sinyal mentah per epoch]
Output: (batch, n_classes)
"""

import torch
import torch.nn as nn


class EEGNet(nn.Module):
    def __init__(self, n_channels=64, n_times=512, n_classes=2,
                 F1=8, D=2, F2=16, dropout=0.3, kernel_length=64):
        super().__init__()
        F2 = F1 * D

        self.temporal = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2),
                      bias=False),
            nn.BatchNorm2d(F1),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D,
                      bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        # hitung ukuran fitur setelah pooling untuk lapisan klasifikasi
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            x = self.separable(self.spatial(self.temporal(dummy)))
            feat = x.numel()
        # NOTE: kembalikan LOGIT mentah (tanpa Softmax) agar cocok dengan
        # CrossEntropyLoss. Softmax diterapkan saat inferensi (predict_dl).
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat, n_classes),
        )

    def forward(self, x):
        # x: (batch, n_channels, n_times) -> (batch, 1, n_channels, n_times)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.separable(x)
        return self.classifier(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
