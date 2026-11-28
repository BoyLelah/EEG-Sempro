"""
Fitur tabular untuk Baseline 1 (model klasik SVM / LightGBM).

Fitur = bandpower absolut (log) + bandpower relatif, diratakan per kanal:
    (n_epochs, n_ch, n_bands) -> (n_epochs, n_ch * n_bands * 2)
Untuk 64 kanal x 5 pita -> 640 fitur.
"""

import numpy as np


def tabular_features(log_bandpower, rel_bandpower):
    """Gabungkan bandpower absolut & relatif menjadi matriks fitur (N, F)."""
    n = log_bandpower.shape[0]
    abs_flat = log_bandpower.reshape(n, -1)
    rel_flat = rel_bandpower.reshape(n, -1)
    return np.concatenate([abs_flat, rel_flat], axis=1).astype(np.float32)
