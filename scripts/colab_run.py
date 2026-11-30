"""Jalankan SELURUH alur di Google Colab dengan satu perintah.

Dirancang untuk kondisi: laptop penuh, tidak ada ruang untuk data 5 GB.
Semua dikerjakan di komputer Google; laptop Anda hanya membuka browser.

Pakai di Colab (satu sel):

    !python -m scripts.colab_run --subset rest2

Yang dilakukan, berurutan:
  1. Unduh dataset dari OpenNeuro ke disk Colab (~1,9 GB untuk rest2)
  2. Bangun data/eeg_dataset_asli.npz (64 kanal x 512 sampel)
  3. Periksa kebocoran subjek antar lipatan
  4. Latih 4 model (SVM, LightGBM, EEGNet, CNN Topomap)
  5. Bandingkan performa + efisiensi, uji signifikansi
  6. Bungkus hasil jadi hasil_eeg.zip untuk diunduh

Pilihan penting:
    --subset rest1   paling kecil,  ~0,95 GB (run-01 saja)
    --subset rest2   disarankan,    ~1,85 GB (run-01 & run-02)
    --subset rest    semua run,     ~4,91 GB (disk Colab tidak cukup
                     bila dijalankan bersamaan; pakai Drive)
    --limit N        hanya N subjek, untuk uji cepat
    --lewati-latih   hanya unduh + bangun dataset, tanpa latih
    --drive          simpan data & hasil ke Google Drive (perlu mount)

Contoh uji cepat (5 menit):
    !python -m scripts.colab_run --subset rest1 --limit 6 --lewati-latih
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _cek_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def _banner(teks: str) -> None:
    print()
    print("=" * 70)
    print(f"  {teks}")
    print("=" * 70)
    print(flush=True)


def _jalankan(cmd: list[str], galat_fatal: bool = True) -> int:
    """Jalankan perintah sebagai subprocess, tampilkan keluarannya."""
    print(f">>> {' '.join(cmd)}")
    print(flush=True)
    hasil = subprocess.run(cmd, cwd=ROOT, check=False)
    if hasil.returncode != 0 and galat_fatal:
        _banner("BERHENTI: langkah di atas gagal")
        print("  Salin pesan galat di atas bila butuh bantuan.")
        sys.exit(hasil.returncode)
    return hasil.returncode


def _ruang_bebas() -> float:
    return shutil.disk_usage(ROOT).free / 1e9


def _pasang_paket(kurang: list[str]) -> None:
    """Pasang paket yang belum ada. Di Colab, torch sudah tersedia."""
    if not kurang:
        return
    _banner(f"Memasang paket: {', '.join(kurang)}")
    _jalankan([sys.executable, "-m", "pip", "install", "-q", *kurang])


def _paket_hilang() -> list[str]:
    """Paket yang belum terpasang tetapi dibutuhkan."""
    perlu = {
        "numpy": "numpy", "scipy": "scipy", "sklearn": "scikit-learn",
        "matplotlib": "matplotlib", "pandas": "pandas", "yaml": "pyyaml",
        "mne": "mne", "openneuro": "openneuro-py",
        "lightgbm": "lightgbm", "torch": "torch",
    }
    import importlib.util
    kurang = []
    for mod, paket in perlu.items():
        if importlib.util.find_spec(mod) is None:
            kurang.append(paket)
    return kurang


def _zip_hasil(tujuan: Path, sertakan_dataset: bool = False) -> None:
    """Bungkus hasil (results/, metadata, config) jadi satu ZIP.

    Dataset .npz (bisa 90 MB - 1 GB) TIDAK disertakan secara default:
    di Colab ia tinggal di sesi itu, dan mengunduhnya memakan kuota.
    """
    kalau_ada = []
    for pola in ("results/*", "data/*_meta.csv", "config.yaml"):
        kalau_ada.extend(ROOT.glob(pola))
    if sertakan_dataset:
        kalau_ada.extend(ROOT.glob("data/*.npz"))
    kalau_ada = [p for p in kalau_ada if p.is_file()]

    if not kalau_ada:
        print("[info] tidak ada berkas hasil untuk dibungkus.")
        return

    with zipfile.ZipFile(tujuan, "w", zipfile.ZIP_DEFLATED) as z:
        for p in kalau_ada:
            z.write(p, p.relative_to(ROOT))

    mb = tujuan.stat().st_size / 1e6
    _banner("SELESAI")
    print(f"  Berkas hasil : {tujuan}")
    print(f"  Ukuran       : {mb:.1f} MB")
    print(f"  Isi          : {len(kalau_ada)} berkas")
    print()
    print("  Di Colab, unduh dengan salah satu cara:")
    print("     from google.colab import files")
    print("     files.download('hasil_eeg.zip')")
    print()
    print("  Atau buka panel folder (ikon 📁 di kiri) lalu klik kanan")
    print("  hasil_eeg.zip -> Download.")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Unduh + bangun + latih di Colab dengan satu perintah")
    ap.add_argument("--multimodal", action="store_true",
                    help="unduh data perilaku wajah (~37 MB) dan jalankan "
                         "perbandingan multimodal EEG+wajah+mata")
    ap.add_argument("--subset", default="rest2",
                    choices=["test", "rest1", "rest2", "rest3", "rest"])
    ap.add_argument("--target-dir", default="data/raw/ds006780")
    ap.add_argument("--limit", type=int, default=0,
                    help="hanya N subjek pertama (uji cepat)")
    ap.add_argument("--lewati-latih", action="store_true",
                    help="berhenti setelah dataset .npz terbentuk")
    ap.add_argument("--lewati-unduh", action="store_true",
                    help="data mentah sudah ada (mis. dari Drive)")
    ap.add_argument("--max-epoch-per-subjek", type=int, default=0,
                    help="batasi epoch/subjek agar latih lebih cepat")
    ap.add_argument("--drive", action="store_true",
                    help="pakai Google Drive: hasil & dataset disimpan di "
                         "sana, sehingga sesi Colab berikutnya tidak perlu "
                         "mengunduh ulang dari OpenNeuro")
    ap.add_argument("--drive-dir", default="/content/drive/MyDrive/EEG-Sempro")
    args = ap.parse_args()

    waktu_mulai = time.time()
    di_colab = _cek_colab()

    _banner("EEG ASD vs TD — alur lengkap")
    print(f"  Lingkungan    : {'Google Colab' if di_colab else 'komputer lokal'}")
    print(f"  Folder kerja  : {ROOT}")
    print(f"  Subset        : {args.subset}")
    print(f"  Ruang bebas   : {_ruang_bebas():.1f} GB")
    print(flush=True)

    drive = Path(args.drive_dir) if args.drive else None
    if args.drive:
        _banner("Menyiapkan Google Drive")
        try:
            from google.colab import drive as _gd  # noqa: PLC0415
            _gd.mount("/content/drive")
        except Exception as e:  # noqa: BLE001
            print(f"  [gagal] tidak bisa mount Drive: {e}")
            print("  Jalankan tanpa --drive, atau izinkan akses Drive saat "
                  "diminta.")
            sys.exit(1)
        drive.mkdir(parents=True, exist_ok=True)
        print(f"  Folder Drive : {drive}")
        # bila dataset sudah ada di Drive, pakai itu (tidak perlu unduh ulang)
        npz_drive = drive / "eeg_dataset_asli.npz"
        if npz_drive.exists() and not args.lewati_unduh:
            print(f"  [info] ditemukan {npz_drive.name} di Drive "
                  f"({npz_drive.stat().st_size / 1e6:.0f} MB)")
            print("         -> melewati unduh & bangun dataset")
            args.lewati_unduh = True

    if _ruang_bebas() < 1.0:
        _banner("RUANG DISK HAMPIR HABIS")
        print("  Di Colab: Runtime -> Restart session untuk mengosongkan.")
        print("  Lalu jalankan ulang perintah ini.")
        sys.exit(1)

    # --- 1. paket -------------------------------------------------------
    kurang = _paket_hilang()
    if kurang:
        _pasang_paket(kurang)
        # muat ulang supaya paket baru terdeteksi
        import importlib
        importlib.invalidate_caches()

    # --- 2. unduh -------------------------------------------------------
    if args.lewati_unduh:
        _banner("LEWATI UNDUH (--lewati-unduh)")
        print(f"  Memakai data yang sudah ada di {args.target_dir}")
    else:
        _banner(f"1/4  Mengunduh dataset (subset: {args.subset})")
        cmd = [sys.executable, "-m", "scripts.download_dataset",
               "--subset", args.subset, "--target-dir", args.target_dir]
        _jalankan(cmd)

    # --- 3. bangun dataset ----------------------------------------------
    npz = "data/eeg_dataset_asli.npz"
    npz_drive = (drive / "eeg_dataset_asli.npz") if drive else None
    if npz_drive is not None and npz_drive.exists():
        _banner("2/4  Memakai dataset yang sudah ada di Drive")
        shutil.copy2(npz_drive, ROOT / npz)
        print(f"  Disalin: {npz_drive.name} -> {npz} "
              f"({(ROOT / npz).stat().st_size / 1e6:.0f} MB)")
        print("  (tidak membangun ulang -- data mentah tidak diperlukan)")
    else:
        _banner("2/4  Membangun dataset .npz")
        cmd = [sys.executable, "-m", "scripts.build_dataset",
               "--bids-dir", args.target_dir, "--out", npz]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if args.max_epoch_per_subjek:
            cmd += ["--max-epoch-per-subjek", str(args.max_epoch_per_subjek)]
        _jalankan(cmd)
        if drive is not None:
            shutil.copy2(ROOT / npz, npz_drive)
            print(f"  [drive] dataset disimpan ke {npz_drive}")
            print("          Sesi Colab berikutnya tidak perlu unduh ulang.")

    _banner("3/4  Memeriksa dataset")
    _jalankan([sys.executable, "-m", "scripts.check_dataset", "--path", npz],
              galat_fatal=False)

    if args.lewati_latih:
        _zip_hasil(ROOT / "hasil_eeg.zip")
        print(f"\n  Waktu total: {(time.time() - waktu_mulai) / 60:.1f} menit")
        return

    # --- 3b. multimodal (opsional) ---------------------------------------
    mm_dir = ROOT / "data" / "multimodal"
    arg_mm = []
    if args.multimodal:
        _banner("3b/4  Data perilaku wajah (multimodal)")
        _jalankan([sys.executable, "-m", "scripts.download_multimodal",
                   "--ke", str(mm_dir), "--ya"], galat_fatal=False)
        if mm_dir.exists():
            arg_mm = ["--multimodal-dir", str(mm_dir)]

    # --- 4. latih -------------------------------------------------------
    _banner("4/4  Melatih 4 model (30-60 menit di Colab GPU)")
    _jalankan([sys.executable, "run_all.py", "--data", npz] + arg_mm)

    if args.multimodal and arg_mm:
        _banner("4b/4  Uji signifikansi penambahan modalitas")
        _jalankan([sys.executable, "-m", "scripts.signifikansi_modalitas",
                   "--data", npz, "--multimodal-dir", str(mm_dir)],
                  galat_fatal=False)

    if drive is not None:
        for p in (ROOT / "results").glob("*"):
            if p.is_file():
                shutil.copy2(p, drive / p.name)
        print(f"\n  [drive] hasil disalin ke {drive}")
    # Dataset TIDAK pernah ikut di ZIP: bisa 90 MB - 1 GB dan memakan kuota
    # unduh Colab. Yang dibutuhkan untuk Bab 4 hanya results/.
    _zip_hasil(ROOT / "hasil_eeg.zip", sertakan_dataset=False)
    print(f"  Waktu total: {(time.time() - waktu_mulai) / 60:.1f} menit")


if __name__ == "__main__":
    main()
