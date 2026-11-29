"""
Generator data DEMO (sintetis) — BUKAN data EEG asli!

Membuat dataset .npz dengan format yang sama seperti data asli, agar seluruh
pipeline bisa dijalankan end-to-end tanpa dataset nyata. Pola sinyalnya
dibuat berbeda antar kelas (mis. ASD: theta & low-gamma frontal lebih tinggi,
alpha oksipital lebih rendah) supaya model bisa belajar sesuatu.

Gunakan hanya untuk uji coba kode. Untuk skripsi, pakai data EEG asli
(lihat data/README.md).

    python -m data.make_synthetic            # -> data/eeg_dataset.npz
    python -m data.make_synthetic --out data/eeg_dataset.npz --subjects 20
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.channels import CHANNELS_64  # noqa: E402

BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]  # delta..low_gamma
SFREQ = 128
EPOCH_SEC = 4
NOISE_SCALE = 0.25   # noise sensor relative to unit-std band signals


def _region(ch):
    if ch.startswith(("Fp", "AF", "F")):
        return "frontal"
    if ch.startswith(("O", "PO")):
        return "occipital"
    if ch.startswith(("P",)):
        return "parietal"
    return "central"


def _band_gains(label, region, rng, effect=1.0):
    """Gain per pita frekuensi — pola kelas ASD vs TD per region.

    effect (0..1): kekuatan efek kelas pada epoch ini — bervariasi agar
    tidak semua epoch terpisah sempurna (lebih realistis).
    """
    base = np.array([1.0, 0.9, 1.1, 0.8, 0.6])  # delta, theta, alpha, beta, gamma
    if label == 1:  # ASD
        if region == "frontal":
            mod = np.array([1.0, 1.35, 0.95, 1.05, 1.3])
        elif region == "occipital":
            mod = np.array([1.0, 1.05, 0.75, 1.0, 1.1])
        elif region == "parietal":
            mod = np.array([1.0, 1.15, 0.9, 1.0, 1.05])
        else:  # central
            mod = np.array([1.0, 1.1, 0.95, 1.0, 1.05])
        base *= 1.0 + (mod - 1.0) * effect
    # variasi antar-subjek & antar-kanal (cukup besar agar tidak terlalu mudah)
    base *= rng.uniform(0.7, 1.3, size=5)
    return base


MOD_FREQS = [0.7, 1.3, 2.1, 3.7, 5.9]  # frekuensi modulasi amplitudo per pita (Hz)

# Isyarat temporal untuk EEGNet: puncak alpha bergeser antar kelas.
# CATATAN: ini rekayasa data DEMO saja. Pada EEG asli, perbedaan alpha
# ASD vs TD jauh lebih kecil dan tidak konsisten — lihat README.
ALPHA_PEAK_TD = 10.2
ALPHA_PEAK_SHIFT = 0.9


def _synthesize_epoch(label, rng, n_ch=64, n_times=512, sfreq=SFREQ):
    """Satu epoch: tiap pita disintesis terpisah + modulasi amplitudo temporal.

    Modulasi amplitudo memberi struktur temporal (burst/spindle) yang bisa
    dipelajari EEGNet dari sinyal 1D — seperti EEG asli yang non-stasioner.
    """
    freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
    t = np.arange(n_times) / sfreq
    effect = rng.uniform(0.2, 1.0)  # kekuatan efek kelas epoch ini
    signal = np.zeros((n_ch, n_times), dtype=np.float32)
    for ch_idx, ch in enumerate(CHANNELS_64):
        gains = _band_gains(label, _region(ch), rng, effect)
        # kedalaman modulasi per pita — ASD: theta & gamma lebih "burst-y"
        depth = np.array([0.15, 0.2, 0.35, 0.25, 0.2])
        if label == 1:
            depth *= np.array([1.0, 3.0, 0.7, 1.0, 2.5])
        for b, ((lo, hi), g) in enumerate(zip(BANDS, gains)):
            white = rng.standard_normal(len(freqs)) + 1j * rng.standard_normal(len(freqs))
            mask = ((freqs >= lo) & (freqs < hi)).astype(float)
            if b == 2:  # alpha: puncak frekuensi bergeser per kelas (isyarat temporal)
                peak = ALPHA_PEAK_TD + (ALPHA_PEAK_SHIFT if label == 1 else 0.0)
                mask *= np.exp(-0.5 * ((freqs - peak) / 1.6) ** 2)
            band_sig = np.fft.irfft(white * mask, n=n_times)
            band_sig = band_sig / (band_sig.std() + 1e-8)  # std=1 per pita
            phase = rng.uniform(0, 2 * np.pi)
            env = 1.0 + depth[b] * effect * np.sin(2 * np.pi * MOD_FREQS[b] * t + phase)
            signal[ch_idx] += g * band_sig * env
    # noise sensor (cukup besar agar kelas tidak terpisah sempurna)
    signal += NOISE_SCALE * rng.standard_normal(signal.shape)
    return signal.astype(np.float32)


def generate(out_path, n_subjects=20, epochs_per_subject=25, seed=42,
             noise_scale=None, alpha_shift=None):
    global NOISE_SCALE, ALPHA_PEAK_SHIFT
    if noise_scale is not None:
        NOISE_SCALE = float(noise_scale)
    if alpha_shift is not None:
        ALPHA_PEAK_SHIFT = float(alpha_shift)
    rng = np.random.default_rng(seed)
    n_times = int(SFREQ * EPOCH_SEC)
    X_list, y_list, subj_list = [], [], []
    for s in range(n_subjects):
        label = 1 if s >= n_subjects // 2 else 0  # separuh ASD, separuh TD
        for _ in range(epochs_per_subject):
            X_list.append(_synthesize_epoch(label, rng, n_times=n_times))
            y_list.append(label)
            subj_list.append(f"sub-{s:02d}")
    X = np.stack(X_list)
    y = np.array(y_list)
    subject_id = np.array(subj_list)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, X=X, y=y, subject_id=subject_id,
                        sfreq=SFREQ, ch_names=np.array(CHANNELS_64))
    print(f"Data sintetis disimpan: {out_path}")
    print(f"  X={X.shape} | subjek={n_subjects} | ASD={(y == 1).sum()} epoch, "
          f"TD={(y == 0).sum()} epoch")
    print("  (Ini data DEMO sintetis — bukan EEG asli!)")
    return out_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/eeg_dataset.npz")
    p.add_argument("--subjects", type=int, default=20)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise-scale", type=float, default=None)
    p.add_argument("--alpha-shift", type=float, default=None)
    a = p.parse_args()
    generate(a.out, a.subjects, a.epochs, a.seed,
             noise_scale=a.noise_scale, alpha_shift=a.alpha_shift)
