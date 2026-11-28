"""
Montase 64 kanal EEG beserta koordinat 2D (proyeksi kepala).

Koordinat (x, y) berada pada ruang [-1, 1]:
    x : kiri (-)  -> kanan (+)
    y : belakang (-) -> depan (+)

Koordinat ini adalah APPROXIMASI untuk keperluan interpolasi topomap.
Jika dataset aslimu memakai montase yang berbeda (mis. BioSemi 64),
ganti daftar CHANNELS_64 dengan koordinat dari montase tersebut —
cukup pastikan jumlahnya 64 dan urutannya SAMA dengan urutan kanal di data.
"""

import numpy as np

# Nama kanal standar 64 (urutan umum, mis. Neuroscan / standar 10-20 yang diperluas)
CHANNELS_64 = [
    "Fp1", "Fp2", "Fpz",
    "AF3", "AF4", "AF7", "AF8",
    "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "Fz",
    "FC1", "FC2", "FC3", "FC4", "FC5", "FC6", "FC7", "FC8", "FCz",
    "C1", "C2", "C3", "C4", "C5", "C6", "Cz",
    "CP1", "CP2", "CP3", "CP4", "CP5", "CP6", "CPz",
    "TP7", "TP8", "TP9", "TP10", "T7", "T8",
    "FT7", "FT8",
    "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "Pz",
    "PO3", "PO4", "PO7", "PO8", "POz",
    "O1", "O2", "Oz",
]

# Koordinat (x, y) per kanal — aproksimasi posisi pada kepala
COORDS_64 = {
    "Fp1": (-0.30, 0.95), "Fp2": (0.30, 0.95), "Fpz": (0.00, 1.00),
    "AF3": (-0.50, 0.85), "AF4": (0.50, 0.85),
    "AF7": (-0.75, 0.70), "AF8": (0.75, 0.70),
    "F1": (-0.35, 0.75), "F2": (0.35, 0.75),
    "F3": (-0.55, 0.65), "F4": (0.55, 0.65),
    "F5": (-0.75, 0.50), "F6": (0.75, 0.50),
    "F7": (-0.90, 0.35), "F8": (0.90, 0.35),
    "Fz": (0.00, 0.80),
    "FC1": (-0.30, 0.50), "FC2": (0.30, 0.50),
    "FC3": (-0.50, 0.40), "FC4": (0.50, 0.40),
    "FC5": (-0.70, 0.30), "FC6": (0.70, 0.30),
    "FC7": (-0.85, 0.35), "FC8": (0.85, 0.35),
    "FCz": (0.00, 0.55),
    "C1": (-0.30, 0.25), "C2": (0.30, 0.25),
    "C3": (-0.50, 0.15), "C4": (0.50, 0.15),
    "C5": (-0.70, 0.05), "C6": (0.70, 0.05),
    "Cz": (0.00, 0.30),
    "CP1": (-0.30, 0.00), "CP2": (0.30, 0.00),
    "CP3": (-0.50, -0.10), "CP4": (0.50, -0.10),
    "CP5": (-0.70, -0.20), "CP6": (0.70, -0.20),
    "CPz": (0.00, 0.05),
    "TP7": (-0.90, -0.15), "TP8": (0.90, -0.15),
    "TP9": (-0.95, -0.35), "TP10": (0.95, -0.35),
    "T7": (-0.95, 0.00), "T8": (0.95, 0.00),
    "FT7": (-0.90, 0.15), "FT8": (0.90, 0.15),
    "P1": (-0.30, -0.30), "P2": (0.30, -0.30),
    "P3": (-0.50, -0.40), "P4": (0.50, -0.40),
    "P5": (-0.70, -0.50), "P6": (0.70, -0.50),
    "P7": (-0.90, -0.45), "P8": (0.90, -0.45),
    "Pz": (0.00, -0.35),
    "PO3": (-0.35, -0.65), "PO4": (0.35, -0.65),
    "PO7": (-0.60, -0.70), "PO8": (0.60, -0.70),
    "POz": (0.00, -0.70),
    "O1": (-0.25, -0.90), "O2": (0.25, -0.90), "Oz": (0.00, -0.95),
}

assert len(CHANNELS_64) == 64, f"Harus 64 kanal, dapat {len(CHANNELS_64)}"
assert set(CHANNELS_64) == set(COORDS_64), "Nama kanal dan koordinat tidak cocok"


def get_coords(ch_names=None):
    """Kembalikan array koordinat (n_ch, 2) sesuai urutan ch_names.

    Jika ch_names None -> pakai urutan CHANNELS_64.
    Jika ada kanal yang tidak dikenal, koordinatnya (0, 0) dan akan
    menimbulkan peringatan (sebaiknya sesuaikan montase dengan datamu).
    """
    names = list(ch_names) if ch_names is not None else CHANNELS_64
    coords = []
    for name in names:
        if name in COORDS_64:
            coords.append(COORDS_64[name])
        else:
            print(f"[peringatan] Kanal '{name}' tidak ada di montase 64 — "
                  f"koordinat diset (0,0). Sesuaikan src/channels.py!")
            coords.append((0.0, 0.0))
    return np.asarray(coords, dtype=np.float64)
