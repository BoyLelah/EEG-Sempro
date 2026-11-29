"""Diagnosa lingkungan: memastikan yang dipakai benar-benar .venv proyek.

Menjawab pertanyaan yang sering menimbulkan kebingungan:

1. Python mana yang sedang menjalankan perintah saya? (.venv atau Python global?)
2. Apakah `python` di PATH mengarah ke .venv, atau ke instalasi lain
   (mis. Laragon, Anaconda, Python toko Windows)?
3. Paket apa yang terpasang, dan di mana lokasinya?
4. Apakah versi Python cukup?

Jalankan:
    python -m scripts.doctor
    .venv\\Scripts\\python -m scripts.doctor      (Windows, tanpa activate)

Keluar dengan kode non-nol bila ada masalah serius.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

MASALAH: list[str] = []
PERINGATAN: list[str] = []


def ok(pesan: str) -> None:
    print(f"  [OK    ] {pesan}")


def gagal(pesan: str, saran: str = "") -> None:
    print(f"  [GAGAL ] {pesan}")
    if saran:
        print(f"           -> {saran}")
    MASALAH.append(pesan)


def warn(pesan: str, saran: str = "") -> None:
    print(f"  [AWAS  ] {pesan}")
    if saran:
        print(f"           -> {saran}")
    PERINGATAN.append(pesan)


def paket_terpasang(nama_modul: str) -> tuple[bool, str]:
    """Kembalikan (terpasang?, versi) tanpa mengimpor modul berat."""
    import importlib.metadata as md

    nama_paket = {"sklearn": "scikit-learn"}.get(nama_modul, nama_modul)
    try:
        return True, md.version(nama_paket)
    except md.PackageNotFoundError:
        pass
    try:
        __import__(nama_modul)
        return True, "?"
    except Exception:  # noqa: BLE001
        return False, "-"


def main():
    akar = Path(__file__).resolve().parent.parent
    venv_dir = akar / ".venv"
    win = sys.platform.startswith("win")
    venv_py = (venv_dir / "Scripts" / "python.exe") if win else (venv_dir / "bin" / "python")

    print("=" * 68)
    print("DIAGNOSA LINGKUNGAN — EEG-Sempro")
    print("=" * 68)

    # --------------------------------------------------- 1. python aktif --
    print("\n1. Python yang sedang berjalan")
    exe = Path(sys.executable).resolve()
    print(f"         executable : {exe}")
    print(f"         versi      : {sys.version.split()[0]}")
    print(f"         awalan     : {sys.prefix}")

    di_dalam_venv = Path(sys.prefix).resolve() == venv_dir.resolve()
    if di_dalam_venv:
        ok("berjalan DI DALAM .venv proyek ini")
    else:
        # Mungkin venv lain, atau python global
        if ".venv" in str(exe).lower() or "virtualenv" in str(sys.prefix).lower():
            warn(f"berjalan di lingkungan virtual LAIN, bukan {venv_dir}",
                 "Anda mungkin mengaktifkan venv dari proyek/folder lain.")
        else:
            gagal("berjalan pada Python GLOBAL (bukan .venv proyek)",
                  "Ini penyebab 'paket tidak ditemukan' padahal sudah dipasang.")
        print(f"         .venv ada? : {'ya' if venv_dir.exists() else 'TIDAK'} -> {venv_dir}")
        if venv_py.exists():
            print(f"\n         Jalankan perintah Anda seperti ini agar pasti benar:")
            print(f"             {venv_py.name if win else venv_py} -m ...   ")
            print(f"         atau jalur lengkap:")
            print(f"             \"{venv_py}\" -m ...")
            print(f"\n         Untuk memeriksa: \"{venv_py}\" -m scripts.doctor")

    # -------------------------------------- 2. ke mana `python` menunjuk --
    print("\n2. Ke mana perintah `python` menunjuk (di PATH)")
    mana = shutil.which("python")
    if mana is None:
        warn("`python` tidak ditemukan di PATH")
    else:
        print(f"         `python` -> {mana}")
        # `python` dianggap benar bila:
        #   - menunjuk tepat ke .venv proyek, ATAU
        #   - sedang berada di dalam venv (sys.prefix == .venv), karena pada
        #     Linux/macOS file .venv/bin/python adalah symlink ke python sistem
        #     sehingga resolve() akan menunjuk ke /usr/bin/python.
        sama = Path(mana).resolve() == venv_py.resolve() if venv_py.exists() else False
        if sama or di_dalam_venv:
            ok("`python` memakai .venv proyek (benar)")
            if not sama and venv_py.exists():
                print(f"         (file {venv_py.name} adalah symlink ke {mana}; "
                      f"sys.prefix sudah .venv -> aman)")
        else:
            if venv_py.exists():
                warn("`python` menunjuk KE TEMPAT LAIN, bukan .venv proyek",
                     "Jalankan: .venv\\Scripts\\activate   (Windows) atau "
                     "source .venv/bin/activate")
                print(f"         seharusnya -> {venv_py}")

    # ------------------------------------------- 3. versi python cukup --
    print("\n3. Versi Python")
    v = sys.version_info
    if v >= (3, 9):
        ok(f"Python {v.major}.{v.minor}.{v.micro} (>= 3.9, memadai)")
    else:
        gagal(f"Python {v.major}.{v.minor} terlalu tua (butuh >= 3.9)",
              "Pasang Python 3.11 dari python.org")

    # ------------------------------------------------ 4. paket penting ---
    print("\n4. Paket yang dibutuhkan")
    wajib = ["numpy", "scipy", "sklearn", "matplotlib", "pandas", "yaml",
             "torch", "lightgbm", "mne", "openneuro", "streamlit", "reportlab"]
    for mod in wajib:
        ada, ver = paket_terpasang(mod)
        if ada:
            ok(f"{mod:14s} {ver}")
        else:
            gagal(f"{mod:14s} TIDAK terpasang", f"pip install {mod}")

    # ------------------------------------ 5. lokasi paket (penting!) ----
    print("\n5. Lokasi pemasangan paket")
    try:
        import mne  # paket ringan untuk contoh
        lokasi = Path(mne.__file__).resolve().parent
        print(f"         mne terpasang di: {lokasi}")
        if venv_dir.exists() and venv_dir.resolve() not in lokasi.parents \
                and lokasi.parent != venv_dir.resolve():
            gagal("paket terpasang DI LUAR .venv proyek",
                  "Artinya `pip install` Anda tidak masuk ke .venv, sehingga "
                  "paket tidak terlihat saat memakai .venv.")
            print(f"         seharusnya di dalam: {venv_dir}")
    except ImportError:
        pass

    # ------------------------------------------------------- ringkasan ---
    print("\n" + "=" * 68)
    if MASALAH:
        print(f"HASIL: {len(MASALAH)} MASALAH, {len(PERINGATAN)} peringatan")
        print("Perbaiki masalah di atas sebelum melanjutkan.")
        print("=" * 68)
        return 1
    print(f"HASIL: LINGKUNGAN SEHAT"
          f"{f' ({len(PERINGATAN)} peringatan)' if PERINGATAN else ''}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
