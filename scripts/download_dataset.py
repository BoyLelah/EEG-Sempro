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
#
# UKURAN TERUKUR (dari metadata penyimpanan dataset, 686 berkas BDF
# resting-state, rata-rata 7,08 MB/berkas):
#   1 run/subjek  -> 129 subjek,  ~0,93 GB
#   2 run/subjek  -> 130 subjek,  ~1,83 GB
#   3 run/subjek  -> 130 subjek,  ~2,68 GB
#   semua run     -> 131 subjek,  ~4,91 GB
# Angka 1-3 GB pada versi sebelumnya SALAH dan menyebabkan disk penuh.
POLA = {
    "test": ["sub-1501/**/*Restingstate*"],
    "rest1": ["sub-*/eeg/*task-Restingstate_run-01_*"],
    "rest2": ["sub-*/eeg/*task-Restingstate_run-0[12]_*"],
    "rest3": ["sub-*/eeg/*task-Restingstate_run-0[123]_*"],
    "rest": ["sub-*/eeg/*task-Restingstate*"],
    "full": [],
}

# Perkiraan ukuran (GB) per subset, untuk cek ruang disk.
PERKIRAAN_GB = {
    "test": 0.02,
    "rest1": 0.95,
    "rest2": 1.85,
    "rest3": 2.70,
    "rest": 4.95,
    "full": None,   # tidak dihitung: puluhan GB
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


def lapor_status(target: Path) -> None:
    """Laporkan berapa subjek/run yang sudah ada di folder target."""
    import collections
    import re

    print("=" * 66)
    print("STATUS UNDUHAN")
    print("=" * 66)
    print(f"  folder : {target.resolve()}")

    if not target.exists():
        print("\n  [kosong] folder belum ada. Belum ada yang terunduh.")
        return

    bdf = sorted(target.rglob("*_task-Restingstate_run-*_eeg.bdf"))
    semua_bdf = sorted(target.rglob("*_eeg.bdf"))
    total = sum(p.stat().st_size for p in target.rglob("*")
                if p.is_file() and not p.is_symlink())
    n_file = sum(1 for p in target.rglob("*")
                 if p.is_file() and not p.is_symlink())

    print(f"  berkas : {n_file}")
    print(f"  ukuran : {total / 1e9:.2f} GB")
    print()

    if not bdf:
        print("  [kosong] belum ada BDF resting-state.")
        print("           Jalankan: --subset rest1  (paling kecil, ~0,95 GB)")
        return

    per = collections.defaultdict(set)
    for p in bdf:
        sub = p.parent.parent.name
        m = re.search(r"run-(\d+)", p.name)
        if m:
            per[sub].add(int(m.group(1)))

    # kelompok ASD/TD bila participants.tsv sudah ada
    kel = {}
    parts = target / "participants.tsv"
    if parts.exists():
        import csv as _csv
        try:
            with open(parts, encoding="utf-8-sig", newline="") as fh:
                for row in _csv.DictReader(fh, delimiter="\t"):
                    pid = (row.get("participant_id") or "").strip()
                    if pid:
                        kel[pid] = (row.get("group") or "").strip()
        except OSError:
            kel = {}

    print(f"  subjek dengan resting-state : {len(per)}")
    if kel:
        pakai = {s: g for s, g in kel.items() if s in per and g in ("ASD", "TD")}
        n_asd = sum(1 for g in pakai.values() if g == "ASD")
        n_td = sum(1 for g in pakai.values() if g == "TD")
        lain = len(per) - len(pakai)
        print(f"  dipakai analisis           : {len(pakai)} "
              f"(ASD {n_asd} | TD {n_td})")
        if lain:
            print(f"  dibuang                    : {lain} "
                  f"(saudara ASD / tanpa grup)")
    print(f"  BDF resting-state          : {len(bdf)}")
    tot_run = sum(len(v) for v in per.values())
    print(f"  rata-rata run/subjek       : {tot_run / len(per):.1f}")
    print()

    for k in (1, 2, 3):
        c = sum(1 for v in per.values() if k in v)
        print(f"    punya run-{k:02d} : {c} subjek")

    n2 = sum(1 for v in per.values() if len(v) >= 2)
    # jumlah yang benar-benar dipakai (ASD/TD saja) bila participants.tsv ada
    if kel:
        pakai = [s for s, g in kel.items() if s in per and g in ("ASD", "TD")]
        n_pakai = len(pakai)
        n_pakai2 = sum(1 for s in pakai if len(per[s]) >= 2)
    else:
        n_pakai, n_pakai2 = len(per), n2

    print()
    print("  Ambang yang dipakai pipeline:")
    print("    minimal 40 subjek, masing-masing >= 2 run")
    print()
    if n_pakai2 >= 40:
        print(f"  -> CUKUP: {n_pakai2} subjek (ASD/TD) punya >= 2 run.")
        print(f"     Total {n_pakai} subjek bisa dianalisis.")
        print("     Lanjut ke Langkah 3 (uji 4 subjek dulu):")
        print("       .venv\\Scripts\\python -m scripts.build_dataset "
              "--bids-dir data\\raw\\ds006780 --limit 4 --out data\\eeg_sample.npz")
    elif n_pakai >= 60:
        print(f"  -> CUKUP (versi 1 run): {n_pakai} subjek, tetapi hanya "
              f"{n_pakai2} yang punya >= 2 run.")
        print("     Bisa dilanjutkan, dan unduhan boleh diteruskan nanti.")
    else:
        print(f"  -> BELUM CUKUP: {n_pakai} subjek (ASD/TD), "
              f"{n_pakai2} di antaranya >= 2 run.")
        print("     Selesaikan unduhan. Berkas yang sudah ada akan dilewati,")
        print("     jadi perintah yang sama aman diulang.")
    del semua_bdf


def hapus_run(target: Path, batas: int, benar_benar: bool) -> None:
    """Hapus run bernomor > batas. Hemat disk tanpa unduh ulang."""
    import re

    print("=" * 66)
    print(f"HAPUS RUN > {batas}  (sisakan run-01 s/d run-0{batas})")
    print("=" * 66)
    if not target.exists():
        sys.exit(f"[gagal] folder tidak ada: {target.resolve()}")

    calon = []
    for p in target.rglob("*"):
        if not p.is_file():
            continue
        m = re.search(r"_run-(\d+)_", p.name)
        if m and int(m.group(1)) > batas:
            calon.append(p)

    if not calon:
        print(f"  Tidak ada berkas run > {batas}. Tidak ada yang dihapus.")
        return

    ukuran = sum(p.stat().st_size for p in calon)
    print(f"  berkas akan dihapus : {len(calon)}")
    print(f"  ruang yang kembali  : {ukuran / 1e9:.2f} GB")
    print()
    for p in calon[:10]:
        print(f"    - {p.relative_to(target)}")
    if len(calon) > 10:
        print(f"    ... dan {len(calon) - 10} berkas lain")
    print()

    if not benar_benar:
        print("  BELUM ADA YANG DIHAPUS (mode pratinjau).")
        print("  Bila daftar di atas benar, ulangi dengan tambahan --ya:")
        print(f"     python -m scripts.download_dataset --hapus-run-diatas {batas} --ya")
        return

    gagal = 0
    for p in calon:
        try:
            p.unlink()
        except OSError:
            gagal += 1
    # bersihkan folder subjek yang jadi kosong
    for d in sorted({p.parent for p in calon}, key=lambda x: -len(x.parts)):
        try:
            d.rmdir()
        except OSError:
            pass
    print(f"  SELESAI: {len(calon) - gagal} berkas dihapus"
          f"{f', {gagal} gagal' if gagal else ''}.")
    print(f"  Ruang bertambah sekitar {ukuran / 1e9:.2f} GB.")
    print()
    print("  Periksa hasilnya dengan:")
    print("     python -m scripts.download_dataset --status")


def cek_ruang(target: Path, butuh_gb: float | None) -> bool:
    """Periksa ruang disk. False = TIDAK cukup, jangan mulai unduh."""
    if butuh_gb is None:
        return True
    # cari folder terdekat yang sudah ada (target mungkin belum dibuat)
    probe = target
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        bebas = shutil.disk_usage(probe).free / 1e9
    except OSError:
        return True
    perlu = butuh_gb * 1.10        # beri kelonggaran 10%
    print(f"  ruang disk      : {bebas:.1f} GB bebas di {probe}")
    print(f"  perkiraan butuh : {butuh_gb:.1f} GB")
    if bebas < perlu:
        print()
        print("=" * 66)
        print("RUANG DISK TIDAK CUKUP -- unduhan dibatalkan sebelum mulai")
        print("=" * 66)
        print(f"  Perlu sekitar {perlu:.1f} GB, tersedia {bebas:.1f} GB.")
        print()
        print("  Pilihan:")
        print("    1. Kosongkan disk, lalu ulangi perintah yang sama")
        print("       (berkas yang sudah ada akan dilewati, tidak diunduh ulang)")
        print("    2. Unduh lebih sedikit run per subjek:")
        print("         --subset rest2   (~1,9 GB, 130 subjek)")
        print("         --subset rest1   (~0,9 GB, 129 subjek)")
        print("    3. Pindahkan folder data ke disk lain:")
        print("         --target-dir E:\\EEG-data\\ds006780")
        print()
        return False
    print(f"  sisa setelah    : {bebas - butuh_gb:.1f} GB")
    return True


def main():
    ap = argparse.ArgumentParser(
        description=f"Unduh OpenNeuro {DATASET} (SFARI_EEG) dengan pola yang benar")
    ap.add_argument("--subset", choices=sorted(POLA), default="test",
                    help="test=1 subjek/run (~0,02 GB) | rest1=run-01 saja "
                         "(~0,95 GB) | rest2=run-01&02 (~1,85 GB) | "
                         "rest3=run-01..03 (~2,70 GB) | rest=semua run "
                         "(~4,91 GB)")
    ap.add_argument("--target-dir", default=f"data/raw/{DATASET}")
    ap.add_argument("--dataset", default=DATASET,
                    help=f"ID dataset OpenNeuro (default {DATASET})")
    ap.add_argument("--dry-run", action="store_true",
                    help="cetak perintah tanpa menjalankannya")
    ap.add_argument("--hapus-run-diatas", type=int, default=0, metavar="N",
                    help="HAPUS run bernomor > N di folder target agar hemat "
                         "disk (contoh: 2 = sisakan run-01 & run-02). "
                         "Menampilkan daftar dulu; tambahkan --ya untuk "
                         "benar-benar menghapus.")
    ap.add_argument("--ya", action="store_true",
                    help="konfirmasi untuk --hapus-run-diatas (tanpa ini "
                         "hanya menampilkan apa yang akan dihapus)")
    ap.add_argument("--status", action="store_true",
                    help="hanya laporkan apa yang sudah terunduh, tanpa "
                         "mengunduh apa pun")
    ap.add_argument("--no-verify", action="store_true",
                    help="lewati pemeriksaan hash (lebih cepat, kurang aman)")
    args = ap.parse_args()

    tgt = Path(args.target_dir)
    if args.hapus_run_diatas:
        hapus_run(tgt, args.hapus_run_diatas, args.ya)
        return
    if args.status:
        lapor_status(tgt)
        return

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

    if not cek_ruang(target, PERKIRAAN_GB.get(args.subset)):
        sys.exit(1)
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
        print("Penyebab paling sering:")
        print()
        print("  A. DISK PENUH (pesan: 'No space left on device', Errno 28)")
        print("     Ini yang terjadi bila unduhan berhenti di tengah.")
        print("     Berkas yang sudah terunduh TIDAK hilang. Kosongkan disk,")
        print("     lalu jalankan perintah yang sama -- yang sudah ada dilewati.")
        print()
        print("  B. Koneksi tidak stabil (pesan: 'Could not connect')")
        print("     Jalankan perintah yang sama lagi. openneuro-py melanjutkan.")
        print()
        print("  C. Pola --include tidak cocok -> periksa nama subjek/run.")
        print()
        print("Cek sisa ruang disk Anda dengan perintah ini di Command Prompt:")
        print("     wmic logicaldisk get deviceid,freespace,size")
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
