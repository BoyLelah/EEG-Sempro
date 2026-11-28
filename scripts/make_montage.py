"""Regenerasi koordinat kanal dari montase BioSemi64 (MNE-Python).

Tujuan: koordinat topomap tidak lagi aproksimasi manual, melainkan hasil
proyeksi posisi elektroda standar.

    python -m scripts.make_montage            # cetak tabel koordinat
    python -m scripts.make_montage --check    # bandingkan dengan src/channels.py

Proyeksi: azimuthal equidistant dari Cz.
    Cz = (0, 0) · tepi kepala = radius 1 · +y = depan (hidung) · +x = kanan

Kanal yang tidak ada di BioSemi64:
    FC7/FC8  -> titik tengah F7–FC5 dan F8–FC6
    TP9/TP10 -> montase standard_1020 (posisi mastoid), disimetriskan
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.channels import CHANNELS_64, COORDS_64  # noqa: E402


def _proj(p, tmax):
    """Proyeksi azimuthal equidistant dari Cz (+z)."""
    p = np.asarray(p, dtype=float)
    u = p / np.linalg.norm(p)
    d = np.hypot(u[0], u[1])
    if d < 1e-9:
        return (0.0, 0.0)
    r = np.arccos(np.clip(u[2], -1.0, 1.0)) / tmax
    return (float(u[0] / d * r), float(u[1] / d * r))


def build_coords():
    import mne

    mont = mne.channels.make_standard_montage("biosemi64")
    pos = mont.get_positions()["ch_pos"]
    tmax = max(np.arccos(np.clip((np.asarray(p, float) /
                                  np.linalg.norm(p))[2], -1, 1))
               for p in pos.values())

    out = {ch: _proj(p, tmax) for ch, p in pos.items()}

    # FC7/FC8 tidak ada di BioSemi64 -> titik tengah dua tetangga terdekat
    out["FC7"] = tuple(np.mean([out["F7"], out["FC5"]], axis=0))
    out["FC8"] = tuple(np.mean([out["F8"], out["FC6"]], axis=0))

    # TP9/TP10 -> mastoid, dari montase standard_1020 (deprecated -> colin27)
    try:
        m2 = mne.channels.make_standard_montage("colin27_1020")
    except (ValueError, KeyError):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            m2 = mne.channels.make_standard_montage("standard_1020")
    p2 = m2.get_positions()["ch_pos"]
    a = _proj(p2["TP9"], tmax)
    b = _proj(p2["TP10"], tmax)
    out["TP9"] = (-abs((a[0] - b[0]) / 2), (a[1] + b[1]) / 2)
    out["TP10"] = (abs((a[0] - b[0]) / 2), (a[1] + b[1]) / 2)

    return {ch: out[ch] for ch in CHANNELS_64}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true",
                   help="bandingkan hasil dengan src/channels.py")
    p.add_argument("--tol", type=float, default=1e-3,
                   help="toleransi perbedaan (default 1e-3)")
    a = p.parse_args()

    coords = build_coords()
    if not a.check:
        for ch in CHANNELS_64:
            x, y = coords[ch]
            print(f'    "{ch}": ({x:+.3f}, {y:+.3f}),')
        return 0

    print(f"Memeriksa {len(CHANNELS_64)} kanal (toleransi {a.tol})...")
    beda = []
    for ch in CHANNELS_64:
        baru = np.asarray(coords[ch])
        lama = np.asarray(COORDS_64[ch])
        d = float(np.abs(baru - lama).max())
        if d > a.tol:
            beda.append((ch, lama, baru, d))

    if beda:
        print(f"ADA {len(beda)} kanal berbeda:")
        for ch, lama, baru, d in beda[:12]:
            print(f"  {ch:6s} lama={np.round(lama,3)} baru={np.round(baru,3)} "
                  f"selisih={d:.3f}")
        return 1
    print("COCOK — koordinat di src/channels.py sesuai montase BioSemi64.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
