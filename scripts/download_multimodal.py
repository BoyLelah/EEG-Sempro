"""
Unduh HANYA data modalitas tambahan (wajah) dari ds006780.

Dua cara, dipilih otomatis:

  1. `git clone --depth 1` repositori dataset  -> ~99 MB, SATU proses
     (disarankan; jauh lebih cepat daripada ribuan panggilan API)
  2. Panggilan API GitHub per berkas           -> cadangan bila git gagal

Berkas BDF berukuran besar TIDAK diunduh karena di repositori hanya berupa
symlink git-annex (208 byte). Berkas yang benar-benar diambil:

    participants.tsv                  ~20 KB
    sub-*/**/*_events.tsv             ~37 KB per subjek
    sub-*/**/*_channels.tsv           ~5 KB per subjek

Contoh:
    python -m scripts.download_multimodal --ke data/multimodal
    python -m scripts.download_multimodal --ke data/multimodal --cara clone
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from typing import List, Optional

REPO = "OpenNeuroDatasets/ds006780"
API = f"https://api.github.com/repos/{REPO}"
URL_GIT = f"https://github.com/{REPO}.git"

# Berkas yang dianggap "ringan" dan relevan untuk modalitas perilaku
AKHIRAN_PERILAKU = ("_events.tsv", "_channels.tsv")
NAMA_TAMBAHAN = ("participants.tsv", "participants.json")


# ---------------------------------------------------------------------------
# Cara 1: clone (cepat)
# ---------------------------------------------------------------------------

def _punya_git() -> bool:
    return shutil.which("git") is not None


def unduh_clone(tujuan: str, kedalaman: int = 1) -> bool:
    """Clone dataset (tanpa annex) lalu salin hanya berkas ringan.

    Mengembalikan True bila berhasil.
    """
    if not _punya_git():
        print("  git tidak ditemukan — beralih ke cara API.")
        return False

    sementara = os.path.join(tujuan, ".clone_sementara")
    if os.path.isdir(sementara):
        shutil.rmtree(sementara, ignore_errors=True)

    print(f"  meng-clone {URL_GIT} (depth {kedalaman}) — sekitar 99 MB ...")
    try:
        hasil = subprocess.run(
            ["git", "clone", f"--depth={kedalaman}", "--quiet", URL_GIT, sementara],
            capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        print("  [gagal] clone melebihi batas waktu.")
        shutil.rmtree(sementara, ignore_errors=True)
        return False

    if hasil.returncode != 0:
        print(f"  [gagal] clone: {(hasil.stderr or '').strip()[:300]}")
        shutil.rmtree(sementara, ignore_errors=True)
        return False

    # Salin hanya berkas ringan
    n = 0
    for akar, _, berkas in os.walk(sementara):
        if ".git" in akar.split(os.sep):
            continue
        for nama in berkas:
            if not (nama.endswith(AKHIRAN_PERILAKU) or nama in NAMA_TAMBAHAN):
                continue
            asal = os.path.join(akar, nama)
            # buang symlink annex (BDF) bila ada
            if os.path.islink(asal):
                continue
            rel = os.path.relpath(asal, sementara)
            tuj = os.path.join(tujuan, rel)
            os.makedirs(os.path.dirname(tuj) or ".", exist_ok=True)
            shutil.copy2(asal, tuj)
            n += 1

    shutil.rmtree(sementara, ignore_errors=True)
    print(f"  clone selesai: {n} berkas ringan disalin.")
    return n > 0


# ---------------------------------------------------------------------------
# Cara 2: API (cadangan)
# ---------------------------------------------------------------------------

def _ambil(url: str, biner: bool = False):
    req = urllib.request.Request(url, headers={
        "User-Agent": "EEG-Sempro/1.0",
        "Accept": "application/vnd.github.raw",
    })
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        return data if biner else data.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} untuk {url}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Tidak dapat menghubungi GitHub ({e.reason}).\n"
            f"Periksa koneksi internet, lalu jalankan ulang.") from e


def _daftar_berkas() -> List[dict]:
    import json
    return json.loads(_ambil(f"{API}/git/trees/main?recursive=1")).get("tree", [])


def pilih_berkas(pohon: List[dict]) -> List[str]:
    """Pilih hanya berkas ringan yang dibutuhkan."""
    pilih = []
    for t in pohon:
        if t.get("type") != "blob":
            continue
        p = t["path"]
        if p in NAMA_TAMBAHAN or p.endswith(AKHIRAN_PERILAKU):
            pilih.append(p)
    return pilih


def unduh_api(tujuan: str, limit: int = 0, ya: bool = True) -> int:
    print("  membaca daftar berkas dataset ...")
    berkas = pilih_berkas(_daftar_berkas())

    if limit:
        sub = []
        for p in berkas:
            if p.startswith("sub-") and p.split("/")[0] not in sub:
                sub.append(p.split("/")[0])
        boleh = set(sub[:limit])
        berkas = [p for p in berkas if not p.startswith("sub-")
                  or p.split("/")[0] in boleh]

    print(f"  berkas terpilih: {len(berkas)}")
    if not ya:
        if input("  lanjutkan unduh? [y/N] ").strip().lower() != "y":
            print("  dibatalkan.")
            return 0

    gagal = 0
    for i, p in enumerate(berkas, 1):
        keluar = os.path.join(tujuan, p)
        if os.path.exists(keluar) and os.path.getsize(keluar) > 0:
            continue
        os.makedirs(os.path.dirname(keluar) or ".", exist_ok=True)
        try:
            isi = _ambil(f"{API}/contents/{p}", biner=True)
            with open(keluar, "wb") as f:
                f.write(isi)
            if i % 25 == 0 or i == len(berkas):
                print(f"  [{i}/{len(berkas)}] {p}")
        except RuntimeError as e:
            print(f"  [{i}/{len(berkas)}] GAGAL {p}: {e}")
            gagal += 1

    if gagal:
        print(f"\n  {gagal} berkas gagal. Jalankan ulang — yang sudah ada dilewati.")
    return len(berkas) - gagal


# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Unduh data modalitas tambahan (wajah) saja — ~10 MB, "
                    "tanpa berkas BDF.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh:
  python -m scripts.download_multimodal --ke data/multimodal
  python -m scripts.download_multimodal --ke data/multimodal --cara clone
  python -m scripts.download_multimodal --ke data/multimodal --limit 5
""")
    ap.add_argument("--ke", "--target-dir", dest="tujuan", default="data/multimodal",
                    help="folder tujuan (default: data/multimodal)")
    ap.add_argument("--cara", choices=["auto", "clone", "api"], default="auto",
                    help="clone = satu clone cepat (~99 MB); api = per berkas; "
                         "auto = clone lalu api bila gagal (default: auto)")
    ap.add_argument("--limit", type=int, default=0,
                    help="batasi jumlah subjek (0 = semua); hanya untuk cara api")
    ap.add_argument("--ya", action="store_true", help="jangan minta konfirmasi")
    args = ap.parse_args(argv)

    print("=" * 62)
    print("  UNDUH DATA MODALITAS TAMBAHAN (wajah)")
    print("=" * 62)

    os.makedirs(args.tujuan, exist_ok=True)
    berhasil = False

    if args.cara in ("auto", "clone") and not args.limit:
        berhasil = unduh_clone(args.tujuan)
        if not berhasil and args.cara == "clone":
            print("  [gagal] cara clone tidak berhasil.")
            return 1

    if not berhasil:
        if args.cara == "clone" and args.limit:
            print("  [info] --limit hanya berlaku untuk cara api.")
        try:
            n = unduh_api(args.tujuan, limit=args.limit, ya=args.ya)
            berhasil = n > 0
        except RuntimeError as e:
            print(f"\n  GAGAL: {e}")
            return 1

    if not berhasil:
        print("  [gagal] tidak ada berkas yang berhasil diunduh.")
        return 1

    jumlah = sum(len(f) for _, _, f in os.walk(args.tujuan))
    ukuran = sum(os.path.getsize(os.path.join(a, f))
                 for a, _, fs in os.walk(args.tujuan) for f in fs)
    print(f"\n  selesai: {jumlah} berkas, {ukuran/1024/1024:.1f} MB di {args.tujuan}")
    print("  berkas BDF TIDAK diunduh — hemat ~13 GB.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
