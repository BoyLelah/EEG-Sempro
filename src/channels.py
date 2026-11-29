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
    "Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7",
    "FC5", "FC3", "FC1", "C1", "C3", "C5", "T7", "TP7",
    "CP5", "CP3", "CP1", "P1", "P3", "P5", "P7", "P9",
    "PO7", "PO3", "O1", "Iz", "Oz", "POz", "Pz", "CPz",
    "Fpz", "Fp2", "AF8", "AF4", "AFz", "Fz", "F2", "F4",
    "F6", "F8", "FT8", "FC6", "FC4", "FC2", "FCz", "Cz",
    "C2", "C4", "C6", "T8", "TP8", "CP6", "CP4", "CP2",
    "P2", "P4", "P6", "P8", "P10", "PO8", "PO4", "O2",
]

# Koordinat (x, y) per kanal — aproksimasi posisi pada kepala
COORDS_64 = {
    # HASIL PROYEKSI montase BioSemi64 (MNE-Python) - 64 kanal asli.
    "Fp1": (-0.247, +0.761),
    "AF7": (-0.470, +0.647),
    "AF3": (-0.272, +0.583),
    "F1": (-0.163, +0.403),
    "F3": (-0.328, +0.405),
    "F5": (-0.492, +0.428),
    "F7": (-0.647, +0.470),
    "FT7": (-0.761, +0.247),
    "FC5": (-0.585, +0.224),
    "FC3": (-0.384, +0.204),
    "FC1": (-0.197, +0.197),
    "C1": (-0.200, -0.000),
    "C3": (-0.400, -0.000),
    "C5": (-0.600, -0.000),
    "T7": (-0.800, -0.000),
    "TP7": (-0.761, -0.247),
    "CP5": (-0.585, -0.224),
    "CP3": (-0.384, -0.204),
    "CP1": (-0.197, -0.197),
    "P1": (-0.163, -0.403),
    "P3": (-0.328, -0.405),
    "P5": (-0.492, -0.428),
    "P7": (-0.647, -0.470),
    "P9": (-0.809, -0.588),
    "PO7": (-0.470, -0.647),
    "PO3": (-0.272, -0.583),
    "O1": (-0.247, -0.761),
    "Iz": (+0.000, -1.000),
    "Oz": (+0.000, -0.800),
    "POz": (+0.000, -0.600),
    "Pz": (+0.000, -0.400),
    "CPz": (+0.000, -0.200),
    "Fpz": (+0.000, +0.800),
    "Fp2": (+0.247, +0.761),
    "AF8": (+0.470, +0.647),
    "AF4": (+0.272, +0.583),
    "AFz": (+0.000, +0.600),
    "Fz": (+0.000, +0.400),
    "F2": (+0.163, +0.403),
    "F4": (+0.328, +0.405),
    "F6": (+0.492, +0.428),
    "F8": (+0.647, +0.470),
    "FT8": (+0.761, +0.247),
    "FC6": (+0.585, +0.224),
    "FC4": (+0.384, +0.204),
    "FC2": (+0.197, +0.197),
    "FCz": (+0.000, +0.200),
    "Cz": (+0.000, +0.000),
    "C2": (+0.200, +0.000),
    "C4": (+0.400, +0.000),
    "C6": (+0.600, +0.000),
    "T8": (+0.800, +0.000),
    "TP8": (+0.761, -0.247),
    "CP6": (+0.585, -0.224),
    "CP4": (+0.384, -0.204),
    "CP2": (+0.197, -0.197),
    "P2": (+0.163, -0.403),
    "P4": (+0.328, -0.405),
    "P6": (+0.492, -0.428),
    "P8": (+0.647, -0.470),
    "P10": (+0.809, -0.588),
    "PO8": (+0.470, -0.647),
    "PO4": (+0.272, -0.583),
    "O2": (+0.247, -0.761),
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
