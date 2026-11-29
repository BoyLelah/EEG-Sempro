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
    # Koordinat 2D HASIL PROYEKSI dari montase BioSemi64 (MNE-Python),
    # proyeksi azimuthal equidistant dari Cz. Skala: Cz=0, tepi kepala=1,
    # +y = hidung (depan), +x = kanan.
    # Regenerasi: python -m scripts.make_montage
    # FC7/FC8: titik tengah F7/FC5 dan F8/FC6 (tidak ada di BioSemi64).
    # TP9/TP10: dari montase standard_1020 (posisi mastoid), disimetriskan.
    "Fp1": (-0.247, +0.761),
    "Fp2": (+0.247, +0.761),
    "Fpz": (+0.000, +0.800),
    "AF3": (-0.272, +0.583),
    "AF4": (+0.272, +0.583),
    "AF7": (-0.470, +0.647),
    "AF8": (+0.470, +0.647),
    "F1": (-0.163, +0.403),
    "F2": (+0.163, +0.403),
    "F3": (-0.328, +0.405),
    "F4": (+0.328, +0.405),
    "F5": (-0.492, +0.428),
    "F6": (+0.492, +0.428),
    "F7": (-0.647, +0.470),
    "F8": (+0.647, +0.470),
    "Fz": (+0.000, +0.400),
    "FC1": (-0.197, +0.197),
    "FC2": (+0.197, +0.197),
    "FC3": (-0.384, +0.204),
    "FC4": (+0.384, +0.204),
    "FC5": (-0.585, +0.224),
    "FC6": (+0.585, +0.224),
    "FC7": (-0.616, +0.347),
    "FC8": (+0.616, +0.347),
    "FCz": (+0.000, +0.200),
    "C1": (-0.200, -0.000),
    "C2": (+0.200, +0.000),
    "C3": (-0.400, -0.000),
    "C4": (+0.400, +0.000),
    "C5": (-0.600, -0.000),
    "C6": (+0.600, +0.000),
    "Cz": (+0.000, +0.000),
    "CP1": (-0.197, -0.197),
    "CP2": (+0.197, -0.197),
    "CP3": (-0.384, -0.204),
    "CP4": (+0.384, -0.204),
    "CP5": (-0.585, -0.224),
    "CP6": (+0.585, -0.224),
    "CPz": (+0.000, -0.200),
    "TP7": (-0.761, -0.247),
    "TP8": (+0.761, -0.247),
    "TP9": (-0.879, -0.479),
    "TP10": (+0.879, -0.479),
    "T7": (-0.800, -0.000),
    "T8": (+0.800, +0.000),
    "FT7": (-0.761, +0.247),
    "FT8": (+0.761, +0.247),
    "P1": (-0.163, -0.403),
    "P2": (+0.163, -0.403),
    "P3": (-0.328, -0.405),
    "P4": (+0.328, -0.405),
    "P5": (-0.492, -0.428),
    "P6": (+0.492, -0.428),
    "P7": (-0.647, -0.470),
    "P8": (+0.647, -0.470),
    "Pz": (+0.000, -0.400),
    "PO3": (-0.272, -0.583),
    "PO4": (+0.272, -0.583),
    "PO7": (-0.470, -0.647),
    "PO8": (+0.470, -0.647),
    "POz": (+0.000, -0.600),
    "O1": (-0.247, -0.761),
    "O2": (+0.247, -0.761),
    "Oz": (+0.000, -0.800),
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
