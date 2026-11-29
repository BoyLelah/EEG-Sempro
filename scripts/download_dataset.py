"""Unduh dataset ds006780 dari OpenNeuro dengan pola yang sudah benar.

Dibuat karena sintaks `openneuro download --include` mudah salah: polanya
memakai glob (`**`, `*`) dan bila tidak cocok, unduhan bisa "berhasil" tetapi
tidak mengambil berkas yang dimaksud.

Pakai:

    # 1. UJI DULU: satu subjek, satu run (paling cepat, ± 10 MB)
    python -m scripts.download_dataset --subset test

    # 2. Semua data resting-state ASD & TD (yang benar-benar dipakai analisis)
    python -m scripts.download_dataset --subset rest

    # 3. Cetak perintahnya saja, tanpa mengunduh (untuk dijalankan manual)
    python -m scripts.download_dataset --subset test --dry-run

Hasil masuk ke `data/raw/ds006780/` (atau `--target-dir`).

Catatan: butuh paket `openneuro-py`. Bila belum ada:
    pip install openneuro-py
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DATASET = "ds006780"

# Pola glob untuk tiap keperluan.
#   test : satu subjek (sub-1501) satu run resting-state -> untuk Langkah 0
#   rest : SEMUA subjek, hanya task-Restingstate -> untuk analisis sebenarnya
#   full : seluruh dataset (7 paradigma) -> TIDAK disarankan, puluhan GB
POLA = {
    "test": ["sub-1501/**/*Restingstate*"],
    "rest": ["sub-*/eeg/*task-Restingstate*"],
    "full": [],
}


def cek_openneuro() -> str:
    """Pastikan openneuro-py bisa dipanggil. Kembalikan perintah dasarnya."""
    try:
        import openneuro  # noqa: F401
    except ImportError:
        # Karena skrip ini SEDANG berjalan, berart venv sudah benar.
        # Jadi perintah paling andal adalah memakai Python yang sama (sys.executable),
        # yang jalan di Windows, macOS, maupun Linux tanpa soal garis miring.
        py = sys.executable
        if " " in py:
            py = f'"{py}"'
        sys.exit(
            "[gagal] paket 'openneuro-py' belum terpasang.\n"
            "\n"
            "  Jalankan perintah ini (paling andal -- memakai Python yang\n"
            "  sedang menjalankan skrip ini, jadi tidak mungkin salah path):\n"
            "\n"
            f"      {py} -m pip install openneuro-py\n"
            "\n"
            "  Lalu ulangi perintah tadi.\n"
        )
    return f"{sys.executable} -m openneuro"


def hitung_ukuran(target: Path) -> tuple[int, int]:
    """Kembalikan (jumlah berkas, total byte) di folder target."""
    if not target.exists():
        return 0, 0
    n, total = 0, 0
    for p in target.rglob("*"):
        if p.is_file() and not p.is_symlink():
            n += 1
            total += p.stat().st_size
    return n, total


def main():
    ap = argparse.ArgumentParser(
        description=f"Unduh OpenNeuro {DATASET} (SFARI_EEG) dengan pola yang benar")
    ap.add_argument("--subset", choices=sorted(POLA), default="test",
                    help="test=satu subjek/run (uji), rest=semua resting-state (analisis)")
    ap.add_argument("--target-dir", default=f"data/raw/{DATASET}")
    ap.add_argument("--dataset", default=DATASET,
                    help=f"ID dataset OpenNeuro (default {DATASET})")
    ap.add_argument("--dry-run", action="store_true",
                    help="cetak perintah tanpa menjalankannya")
    ap.add_argument("--no-verify", action="store_true",
                    help="lewati pemeriksaan hash (lebih cepat, kurang aman)")
    args = ap.parse_args()

    dasar = cek_openneuro()
    target = Path(args.target_dir)
    pola = POLA[args.subset] if args.dataset == DATASET else POLA["rest"]

    cmd = [*dasar.split(), "download", "--dataset", args.dataset,
           "--target-dir", str(target)]
    for p in pola:
        cmd += ["--include", p]
    if args.no_verify:
        cmd += ["--no-verify-hash"]

    print("=" * 66)
    print(f"UNDUH OpenNeuro {args.dataset}  (subset: {args.subset})")
    print("=" * 66)
    print(f"  folder tujuan : {target.resolve()}")
    print(f"  pola include  : {pola or '(seluruh dataset)'}")
    print()
    print("  perintah:")
    print("   ", " ".join(cmd))
    print()

    if args.subset == "test":
        print("  Perkiraan ukuran: ± 10 MB (satu subjek, satu run + metadata)")
    elif args.subset == "rest":
        print("  Perkiraan ukuran: ± 1-3 GB (100+ subjek x hingga 6 run)")
        print("  Perkiraan waktu : 10-40 menit, tergantung koneksi")
    print()

    if args.dry_run:
        print("(--dry-run: tidak ada yang diunduh)")
        return

    # ---------------------------------------------------------------- unduh --
    hasil = subprocess.run(cmd, check=False)
    if hasil.returncode != 0:
        print()
        print("=" * 66)
        print("UNDUHAN GAGAL")
        print("=" * 66)
        print("Kemungkinan penyebab, dari yang paling sering:")
        print("  1. Tidak ada koneksi internet, atau openneuro.org diblokir")
        print("     (jaringan kampus/hotel sering memblokir; coba hotspot HP).")
        print("  2. Timeout saat mengambil metadata (server OpenNeuro lambat).")
        print("     Coba lagi sekali; bila tetap gagal, lihat Langkah 0 di")
        print("     docs/RENCANA_DATA_ASLI.md untuk cara unduh lewat browser.")
        print("  3. Pola --include tidak cocok -> periksa ejaan nama subjek/run.")
        sys.exit(1)

    # -------------------------------------------------------------- periksa --
    n, total = hitung_ukuran(target)
    print()
    print("=" * 66)
    print("SELESAI")
    print("=" * 66)
    print(f"  berkas terunduh : {n}")
    print(f"  total ukuran    : {total / 1e6:.1f} MB")
    print(f"  folder          : {target.resolve()}")

    berkas_eeg = sorted(p.name for p in target.rglob("*_eeg.bdf"))
    if berkas_eeg:
        print(f"  berkas EEG (BDF): {len(berkas_eeg)}")
        for nm in berkas_eeg[:6]:
            print(f"     - {nm}")
        if len(berkas_eeg) > 6:
            print(f"     ... dan {len(berkas_eeg) - 6} lagi")
    else:
        print("  [awas] tidak ada berkas *_eeg.bdf yang terunduh.")
        print("         Periksa pola --include atau coba langkah manual di dokumen.")

    print()
    win = sys.platform.startswith("win")
    py = sys.executable
    if " " in py:
        py = f'"{py}"'

    if args.subset == "test":
        print("Langkah berikutnya — periksa berkas yang baru diunduh.")
        print("Jalankan perintah ini (sudah disesuaikan dengan OS Anda):")
        print()
        print(f'  {py} -m scripts.inspect_bdf')
        print()
        print("(Bila scripts/inspect_bdf.py belum ada, perbarui repo Anda.)")
    else:
        print("Langkah berikutnya — bangun dataset .npz (uji 4 subjek dulu):")
        print()
        print(f'  {py} -m scripts.build_dataset --bids-dir {target} --limit 4 '
              f'--out data/eeg_sample.npz')
        print(f'  {py} -m scripts.check_dataset --path data/eeg_sample.npz')


if __name__ == "__main__":
    main()
