"""
Unduh HANYA data modalitas tambahan (wajah + mata) dari ds006780.

Ini jauh lebih ringan daripada mengunduh berkas BDF:

    Berkas yang dibutuhkan           Ukuran
    ------------------------------------------------
    participants.tsv                  ~20 KB
    sub-*/**/*task-FAST*_events.tsv   ~37 KB per subjek
    sub-*/**/*_channels.tsv           ~5 KB per subjek
    ------------------------------------------------
    Total untuk 131 subjek            ~10 MB

Bandingkan dengan satu berkas BDF FAST saja: 98 MB.
Dengan jalur ini, modalitas wajah dapat dipakai tanpa mengunduh EEG
berukuran besar sama sekali.

Contoh:
    python -m scripts.download_multimodal --ke data/multimodal
    python -m scripts.download_multimodal --ke data/multimodal --limit 5
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request
from typing import List

API = "https://api.github.com/repos/OpenNeuroDatasets/ds006780"


def _ambil(url: str, biner: bool = False):
    """Ambil isi URL dengan penanganan galat yang jelas."""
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
    """Ambil pohon berkas dataset."""
    import json
    teks = _ambil(f"{API}/git/trees/main?recursive=1")
    return json.loads(teks).get("tree", [])


def pilih_berkas(pohon: List[dict]) -> List[str]:
    """Pilih hanya berkas ringan yang dibutuhkan modalitas wajah & mata."""
    pilih = []
    for t in pohon:
        if t.get("type") != "blob":
            continue
        p = t["path"]
        if p == "participants.tsv":
            pilih.append(p)
        elif p.endswith("_channels.tsv"):
            pilih.append(p)
        elif "task-FAST" in p and p.endswith("_events.tsv"):
            pilih.append(p)
    return pilih


def unduh(tujuan: str, limit: int = 0, ya: bool = True) -> int:
    """Unduh berkas terpilih ke `tujuan`. Mengembalikan jumlah berkas."""
    print("  membaca daftar berkas dataset ...")
    pohon = _daftar_berkas()
    berkas = pilih_berkas(pohon)

    if limit:
        # batasi per subjek, bukan per berkas, agar tetap lengkap
        sub = []
        for p in berkas:
            if p.startswith("sub-") and p.split("/")[0] not in sub:
                sub.append(p.split("/")[0])
        boleh = set(sub[:limit])
        berkas = [p for p in berkas if not p.startswith("sub-")
                  or p.split("/")[0] in boleh]

    print(f"  berkas terpilih: {len(berkas)}")
    if not ya:
        jawab = input("  lanjutkan unduh? [y/N] ").strip().lower()
        if jawab != "y":
            print("  dibatalkan.")
            return 0

    gagal = 0
    for i, p in enumerate(berkas, 1):
        keluar = os.path.join(tujuan, p)
        if os.path.exists(keluar) and os.path.getsize(keluar) > 0:
            print(f"  [{i}/{len(berkas)}] sudah ada: {p}")
            continue
        os.makedirs(os.path.dirname(keluar) or ".", exist_ok=True)
        try:
            isi = _ambil(f"{API}/contents/{p}", biner=True)
            with open(keluar, "wb") as f:
                f.write(isi)
            print(f"  [{i}/{len(berkas)}] {p} ({len(isi)} B)")
        except RuntimeError as e:
            print(f"  [{i}/{len(berkas)}] GAGAL {p}: {e}")
            gagal += 1

    if gagal:
        print(f"\n  {gagal} berkas gagal diunduh. Jalankan ulang — "
              f"berkas yang sudah ada akan dilewati.")
    return len(berkas) - gagal


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Unduh data modalitas tambahan (wajah + mata) saja — ~10 MB, "
                    "tanpa berkas BDF.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh:
  python -m scripts.download_multimodal --ke data/multimodal
  python -m scripts.download_multimodal --ke data/multimodal --limit 5
""")
    ap.add_argument("--ke", "--target-dir", dest="tujuan", default="data/multimodal",
                    help="folder tujuan (default: data/multimodal)")
    ap.add_argument("--limit", type=int, default=0,
                    help="batasi jumlah subjek (0 = semua)")
    ap.add_argument("--ya", action="store_true",
                    help="jangan minta konfirmasi")
    args = ap.parse_args(argv)

    print("=" * 62)
    print("  UNDUH DATA MODALITAS TAMBAHAN (wajah + mata)")
    print("=" * 62)
    try:
        n = unduh(args.tujuan, limit=args.limit, ya=args.ya)
    except RuntimeError as e:
        print(f"\n  GAGAL: {e}")
        return 1
    print(f"\n  selesai: {n} berkas di {args.tujuan}")
    print("  berkas BDF TIDAK diunduh — hemat ~13 GB.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
