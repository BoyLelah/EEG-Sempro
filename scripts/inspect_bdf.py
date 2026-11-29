"""Periksa berkas BDF yang sudah diunduh (Langkah 0 — gerbang kelayakan).

Menjawab: apakah berkas ini benar-benar bisa dibaca, dan apakah isinya sesuai
yang dibutuhkan pipeline?

    python -m scripts.inspect_bdf
    python -m scripts.inspect_bdf --path data/raw/ds006780
    python -m scripts.inspect_bdf --all        # periksa semua berkas BDF

Dibuat sebagai skrip (bukan heredoc) supaya bisa dijalankan di Windows,
PowerShell, maupun Linux tanpa masalah tanda kutip.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

CHANNELS_WAJIB_64 = 64


def main():
    ap = argparse.ArgumentParser(
        description="Periksa berkas EEG (.bdf) hasil unduhan OpenNeuro")
    ap.add_argument("--path", default="data/raw/ds006780",
                    help="folder dataset BIDS (default: data/raw/ds006780)")
    ap.add_argument("--all", action="store_true",
                    help="periksa semua berkas BDF, bukan hanya yang pertama")
    a = ap.parse_args()

    akar = Path(a.path)
    if not akar.exists():
        sys.exit(f"[gagal] folder tidak ada: {akar.resolve()}\n"
                 f"        Unduh dulu: python -m scripts.download_dataset --subset test")

    EKSTENSI = {".bdf", ".edf", ".set", ".fif", ".vhdr"}
    berkas = sorted(p for p in akar.rglob("*")
                    if p.is_file() and p.suffix.lower() in EKSTENSI)
    # utamakan yang memuat kata Restingstate, lalu berkas dengan _eeg
    berkas.sort(key=lambda p: ("Restingstate" not in p.name,
                               "_eeg" not in p.name, str(p)))
    if not berkas:
        sys.exit(f"[gagal] tidak ada berkas EEG di {akar.resolve()}\n"
                 f"        Dicari: {', '.join(sorted(EKSTENSI))}\n"
                 f"        Periksa apakah unduhan benar-benar selesai.")

    if not a.all:
        berkas = berkas[:1]

    try:
        import mne
    except ImportError:
        sys.exit("[gagal] paket 'mne' belum terpasang.\n"
                 f"        Jalankan: \"{sys.executable}\" -m pip install mne")

    mne.set_log_level("ERROR")

    print("=" * 68)
    print(f"MEMERIKSA {len(berkas)} BERKAS EEG")
    print("=" * 68)

    masalah, lulus = [], 0

    for i, f in enumerate(berkas, 1):
        print(f"\n[{i}/{len(berkas)}] {f.name}")
        try:
            ext = f.suffix.lower()
            if ext == ".bdf":
                raw = mne.io.read_raw_bdf(f, preload=False, verbose="ERROR")
            elif ext == ".edf":
                raw = mne.io.read_raw_edf(f, preload=False, verbose="ERROR")
            elif ext == ".set":
                raw = mne.io.read_raw_eeglab(f, preload=False, verbose="ERROR")
            elif ext == ".vhdr":
                raw = mne.io.read_raw_brainvision(f, preload=False, verbose="ERROR")
            else:
                raw = mne.io.read_raw(f, preload=False, verbose="ERROR")
        except Exception as e:  # noqa: BLE001
            print(f"  [GAGAL] tidak bisa dibaca: {type(e).__name__}: {e}")
            masalah.append(f"{f.name}: tidak terbaca")
            continue

        sfreq = float(raw.info["sfreq"])
        durasi = raw.n_times / sfreq
        n_total = len(raw.ch_names)
        eeg_names = [c for c in raw.ch_names
                     if not c.upper().startswith(("EXG", "STATUS", "TRIG", "ECG", "EOG"))]
        n_eeg = len(eeg_names)

        print(f"  kanal total : {n_total}")
        print(f"  kanal EEG   : {n_eeg}")
        print(f"  sfreq       : {sfreq:g} Hz")
        print(f"  durasi      : {durasi:.1f} detik")

        # --- pemeriksaan ---------------------------------------------
        if n_eeg == CHANNELS_WAJIB_64:
            print(f"  [OK   ] 64 kanal EEG (sesuai kebutuhan pipeline)")
        else:
            print(f"  [GAGAL] kanal EEG {n_eeg}, seharusnya {CHANNELS_WAJIB_64}")
            masalah.append(f"{f.name}: {n_eeg} kanal EEG")

        if durasi < 20:
            print(f"  [AWAS ] durasi pendek ({durasi:.0f} s) — mungkin terpotong")
        else:
            print(f"  [OK   ] durasi memadai untuk epoching 4 detik")

        # --- amplitudo (muat sebagian saja agar cepat) ---------------
        raw.crop(tmax=min(30.0, durasi))
        data = raw.copy().pick(eeg_names).get_data()
        std_per_ch = data.std(axis=1) * 1e6      # BDF dalam volt
        med = float(np.median(std_per_ch))
        print(f"  amplitudo   : median std {med:.1f} µV "
              f"(min {std_per_ch.min():.1f}, maks {std_per_ch.max():.1f})")

        if not np.all(np.isfinite(data)):
            print("  [GAGAL] ada nilai NaN/inf")
            masalah.append(f"{f.name}: NaN/inf")
        elif med < 1:
            print("  [GAGAL] amplitudo hampir nol — mungkin kanal mati/satuan salah")
            masalah.append(f"{f.name}: amplitudo ~0")
        elif med > 5000:
            print(f"  [AWAS ] amplitudo sangat besar ({med:.0f} µV) — periksa satuan")
        else:
            print("  [OK   ] amplitudo wajar untuk EEG")
            lulus += 1

        # --- contoh nama kanal ---------------------------------------
        print(f"  contoh kanal: {eeg_names[:6]} ... {eeg_names[-3:]}")

        del raw, data

    # ------------------------------------------------------------ ringkas --
    print("\n" + "=" * 68)
    if masalah:
        print(f"HASIL: {len(masalah)} masalah ditemukan")
        for m in masalah:
            print(f"  - {m}")
        print("=" * 68)
        return 1

    print(f"HASIL: LULUS — {lulus} berkas siap dipakai")
    print("\nLangkah berikutnya:")
    p = sys.executable
    if " " in p:
        p = f'"{p}"'
    print(f'  {p} -m scripts.build_dataset --bids-dir {a.path} '
          f'--limit 4 --out data/eeg_sample.npz')
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
