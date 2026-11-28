"""
Preprocessing sinyal EEG: bandpass filter + ekstraksi bandpower (Welch).

Alur: sinyal mentah (epoch, kanal, waktu)
      -> bandpass 0.5-45 Hz
      -> PSD Welch
      -> bandpower per pita frekuensi (log10)
"""

import numpy as np
from scipy import signal


def bandpass_filter(X, sfreq, low=0.5, high=45.0, order=4):
    """Filter bandpass Butterworth (zero-phase) pada sumbu waktu terakhir."""
    nyq = sfreq / 2.0
    high = min(high, nyq * 0.95)
    sos = signal.butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    return signal.sosfiltfilt(sos, X, axis=-1)


def welch_psd(X, sfreq, nperseg=None):
    """PSD Welch. X: (..., n_times) -> (freqs, psd (..., n_freqs))."""
    n_times = X.shape[-1]
    nperseg = nperseg or min(256, n_times)
    freqs, psd = signal.welch(X, fs=sfreq, nperseg=nperseg, axis=-1)
    return freqs, psd


def bandpower(X, sfreq, bands, eps=1e-12):
    """Bandpower absolut (log10) per pita frekuensi.

    X     : (n_epochs, n_channels, n_times) — sudah difilter
    bands : list[(low, high), ...]
    Return: (n_epochs, n_channels, n_bands) log10 bandpower
    """
    freqs, psd = welch_psd(X, sfreq)
    out = []
    for low, high in bands:
        idx = (freqs >= low) & (freqs < high)
        bp = psd[..., idx].mean(axis=-1)  # rata-rata PSD dalam pita
        out.append(np.log10(bp + eps))
    return np.stack(out, axis=-1)


def relative_bandpower(X, sfreq, bands, eps=1e-12):
    """Bandpower relatif (proporsi terhadap total 0.5-45 Hz) per pita.

    Return: (n_epochs, n_channels, n_bands), nilai 0..1
    """
    freqs, psd = welch_psd(X, sfreq)
    total_idx = (freqs >= 0.5) & (freqs < 45.0)
    total = psd[..., total_idx].mean(axis=-1, keepdims=True) + eps
    out = []
    for low, high in bands:
        idx = (freqs >= low) & (freqs < high)
        bp = psd[..., idx].mean(axis=-1, keepdims=True)
        out.append(bp / total)
    return np.concatenate(out, axis=-1)


def preprocess(X, sfreq, cfg):
    """Pipeline lengkap: filter -> bandpower absolut + relatif.

    Return: (log_bandpower, rel_bandpower), masing-masing
            (n_epochs, n_channels, n_bands)
    """
    from .config import band_ranges

    Xf = bandpass_filter(X, sfreq, cfg["filter_low"], cfg["filter_high"])
    bands = band_ranges(cfg)
    log_bp = bandpower(Xf, sfreq, bands)
    rel_bp = relative_bandpower(Xf, sfreq, bands)
    return log_bp, rel_bp
