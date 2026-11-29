"""Periksa kesehatan dataset .npz sebelum dipakai melatih.

Menjawab pertanyaan yang akan menggagalkan seluruh eksperimen bila salah:

1. Bentuk & tipe data sesuai harapan (X, y, subject_id, sfreq, ch_names)
2. Label biner dan **setiap subjek hanya punya satu kelas** (syarat validasi)
3. Jumlah kanal = 64 dan urutannya sama dengan CHANNELS_64
4. Sinyal tidak rusak: tidak ada NaN/inf, amplitudo wajar, tidak ada kanal mati
5. Komposisi kelas seimbang dan epoch per subjek tidak terlalu timpang
6. Pembagian lipatan menghasilkan setiap lipatan punya ASD dan TD

Jalankan:
    python -m scripts.check_dataset
    python -m scripts.check_dataset --path data/eeg_dataset_asli.npz
    python -m scripts.check_dataset --path ... --splits 5

Keluar dengan kode non-nol bila ada masalah serius.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.channels import CHANNELS_64

MASALAH: list[str] = []
PERINGATAN: list[str] = []


def ok(pesan: str) -> None:
    print(f"  [OK    ] {pesan}")


def gagal(pesan: str) -> None:
    print(f"  [GAGAL ] {pesan}")
    MASALAH.append(pesan)


def warn(pesan: str) -> None:
    print(f"  [AWAS  ] {pesan}")
    PERINGATAN.append(pesan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=None,
                    help="berkas .npz (default: dari config.yaml)")
    ap.add_argument("--splits", type=int, default=5,
                    help="jumlah lipatan yang akan dipakai (default 5)")
    ap.add_argument("--expect-channels", type=int, default=64)
    args = ap.parse_args()

    if args.path:
        path = args.path
    else:
        from src.config import load_config
        path = load_config()["data_path"]

    print("=" * 62)
    print(f"PEMERIKSAAN DATASET: {path}")
    print("=" * 62)

    if not Path(path).exists():
        sys.exit(f"[gagal] berkas tidak ada: {path}")

    d = np.load(path, allow_pickle=True)
    print(f"  kunci: {d.files}\n")

    # ---------------------------------------------------------- 1. struktur --
    print("1. Struktur")
    for k in ("X", "y", "subject_id"):
        if k not in d.files:
            gagal(f"kunci '{k}' tidak ada")
    if MASALAH:
        sys.exit(1)

    X = np.asarray(d["X"])
    y = np.asarray(d["y"]).astype(int).ravel()
    sid = np.asarray(d["subject_id"]).ravel()
    sfreq = float(d["sfreq"]) if "sfreq" in d.files else None
    ch = list(d["ch_names"]) if "ch_names" in d.files else None

    ok(f"X {X.shape} tipe {X.dtype}")
    if X.dtype not in (np.float32, np.float64):
        warn(f"tipe X bukan float ({X.dtype}) — konversi ke float32 akan menghemat ruang")
    if not (len(X) == len(y) == len(sid)):
        gagal(f"panjang tidak sama: X={len(X)}, y={len(y)}, subject_id={len(sid)}")
    else:
        ok(f"panjang konsisten: {len(X)} epoch")

    # ------------------------------------------------------------- 2. label --
    print("\n2. Label & subjek")
    uniq_y = set(np.unique(y).tolist())
    if not uniq_y <= {0, 1}:
        gagal(f"label harus 0/1, ditemukan {sorted(uniq_y)}")
    else:
        ok(f"label biner: {sorted(uniq_y)}")

    subs = np.unique(sid)
    multi = [s for s in subs if len(np.unique(y[sid == s])) > 1]
    if multi:
        gagal(f"{len(multi)} subjek punya lebih dari satu label — "
              f"validasi subject-independent tidak bermakna: {multi[:5]}")
    else:
        ok(f"{len(subs)} subjek, semuanya satu kelas (syarat validasi terpenuhi)")

    n_asd = len(np.unique(sid[y == 1]))
    n_td = len(np.unique(sid[y == 0]))
    ok(f"subjek ASD {n_asd} | TD {n_td}")
    if min(n_asd, n_td) < 8:
        gagal(f"kelas terkecil hanya {min(n_asd, n_td)} subjek — "
              f"DeLong/uji statistik butuh minimal 8")
    elif max(n_asd, n_td) / max(1, min(n_asd, n_td)) > 2.0:
        warn(f"rasio kelas {max(n_asd, n_td)}:{min(n_asd, n_td)} timpang (>2:1) — "
             f"laporkan sensitivitas & spesifisitas terpisah")

    print(f"         epoch: ASD {(y == 1).sum()} | TD {(y == 0).sum()}")

    # ------------------------------------------------------------ 3. kanal --
    print("\n3. Kanal")
    n_ch = X.shape[1]
    if n_ch != args.expect_channels:
        gagal(f"jumlah kanal {n_ch}, diharapkan {args.expect_channels}")
    else:
        ok(f"jumlah kanal {n_ch}")
    if ch is None:
        warn("'ch_names' tidak ada — urutan kanal tidak bisa diverifikasi")
    elif len(ch) != n_ch:
        gagal(f"ch_names berisi {len(ch)} nama, X punya {n_ch} kanal")
    else:
        if list(ch) == list(CHANNELS_64):
            ok("urutan ch_names identik dengan CHANNELS_64 (aman untuk topomap)")
        else:
            sama = set(ch) == set(CHANNELS_64)
            beda = [c for c in ch if c not in CHANNELS_64][:5]
            if sama:
                gagal("isi kanal sama tetapi URUTAN berbeda — topomap akan salah "
                      "tanpa error. Susun ulang dengan raw.reorder_channels()")
            else:
                gagal(f"kanal berbeda dari montase kode; contoh tidak dikenal: {beda}. "
                      f"Perbaiki src/channels.py lebih dulu")

    if sfreq is not None:
        n_times = X.shape[2]
        durasi = n_times / sfreq
        ok(f"sfreq {sfreq:g} Hz, {n_times} sampel = {durasi:.2f} detik/epoch")
        if abs(durasi - 4.0) > 0.05:
            warn(f"epoch {durasi:.2f} detik (config.yaml memakai epoch_seconds 4.0 "
                 f"untuk EEGNet — pastikan ini disengaja)")

    # ----------------------------------------------------------- 4. sinyal --
    print("\n4. Kualitas sinyal")
    if not np.all(np.isfinite(X)):
        gagal(f"ada {int((~np.isfinite(X)).sum())} nilai NaN/inf")
    else:
        ok("tidak ada NaN/inf")

    std_ch = X.std(axis=(0, 2))
    std_uv = std_ch * 1e6 if np.abs(X).max() < 1.0 else std_ch
    satuan = "µV" if np.abs(X).max() < 1.0 else "satuan data"
    ok(f"amplitudo: median std {np.median(std_uv):.1f} {satuan}, "
       f"maks {std_uv.max():.1f} {satuan}")

    mati = np.where(std_ch < np.median(std_ch) * 1e-3)[0]
    if len(mati) > 0:
        nama_mati = [ch[i] if ch and i < len(ch) else f"idx{i}" for i in mati[:8]]
        gagal(f"{len(mati)} kanal praktis mati: {nama_mati}")
    else:
        ok("tidak ada kanal mati")

    if np.median(std_uv) > 5000:
        warn(f"amplitudo sangat besar ({np.median(std_uv):.0f} {satuan}) — "
             f"kemungkinan satuan salah atau artefak belum dibuang")

    # -------------------------------------------------- 5. epoch per subjek --
    print("\n5. Sebaran epoch antar subjek")
    per = np.array([int((sid == s).sum()) for s in subs])
    ok(f"min {per.min()} | median {int(np.median(per))} | maks {per.max()}")
    if per.max() / max(1, per.min()) > 4:
        warn(f"epoch per subjek timpang (maks/min = {per.max()/max(1,per.min()):.1f}×) — "
             f"pertimbangkan --max-epoch-per-subjek agar seimbang")

    # --------------------------------------------------------- 6. lipatan ----
    print(f"\n6. Pembagian {args.splits} lipatan")
    if len(subs) < args.splits * 2:
        warn(f"hanya {len(subs)} subjek — tidak cukup untuk {args.splits} lipatan "
             f"bermakna (butuh >= {args.splits * 2}). Bagian 6 dilewati.")
        print("\n" + "=" * 62)
        print(f"HASIL: {len(MASALAH)} masalah, {len(PERINGATAN)} peringatan")
        print("Dataset terlalu kecil untuk validasi silang, tetapi strukturnya bisa dicek.")
        print("=" * 62)
        sys.exit(1 if MASALAH else 0)

    try:
        from sklearn.model_selection import StratifiedGroupKFold
        splitter = StratifiedGroupKFold(n_splits=args.splits, shuffle=True,
                                        random_state=42)
    except (ImportError, TypeError):
        from sklearn.model_selection import GroupKFold
        warn("StratifiedGroupKFold tidak tersedia — memakai GroupKFold "
             "(RISIKO lipatan timpang)")
        splitter = GroupKFold(n_splits=args.splits)

    # label per subjek untuk stratifikasi
    sub_label = np.array([int(y[sid == s][0]) for s in subs])
    dummy = np.zeros((len(subs), 1))
    buruk = 0
    for i, (tr, te) in enumerate(splitter.split(dummy, sub_label, groups=subs), 1):
        sub_uji = subs[te]
        lab = sub_label[te]
        a, t = int((lab == 1).sum()), int((lab == 0).sum())
        mask = np.isin(sid, sub_uji)
        ep_a = int(((y == 1) & mask).sum())
        ep_t = int(((y == 0) & mask).sum())
        status = "OK" if a > 0 and t > 0 else "TIMPANG"
        if status != "OK":
            buruk += 1
        print(f"  lipatan {i}: uji {len(sub_uji)} subjek "
              f"(ASD {a} | TD {t}) | {mask.sum()} epoch "
              f"(A {ep_a} | T {ep_t})  [{status}]")
    if buruk:
        gagal(f"{buruk} lipatan tidak memuat kedua kelas")
    else:
        ok(f"semua {args.splits} lipatan memuat ASD dan TD")

    # ------------------------------------------------------------- ringkas --
    print("\n" + "=" * 62)
    if MASALAH:
        print(f"HASIL: {len(MASALAH)} MASALAH, {len(PERINGATAN)} peringatan")
        print("Jangan melatih sebelum masalah di atas diperbaiki.")
        print("=" * 62)
        sys.exit(1)
    print(f"HASIL: LAYAK DIPAKAI"
          f"{f' ({len(PERINGATAN)} peringatan, bukan penghalang)' if PERINGATAN else ''}")
    print("=" * 62)


if __name__ == "__main__":
    main()
