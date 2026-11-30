"""
Jalankan eksperimen multimodal lengkap dalam satu perintah.

Ini pembungkus yang memastikan SELURUH eksperimen berjalan lancar dan
melaporkan dengan jujur apa yang berhasil dan apa yang tidak:

  Tahap 1. Unduh data perilaku (wajah)       -> hanya bila belum ada
  Tahap 2. Ekstrak fitur wajah semua subjek
  Tahap 3. Ekstrak fitur mata dari EEG (bila .npz tersedia)
  Tahap 4. Bandingkan 4 kondisi modalitas    -> results/multimodal_*
  Tahap 5. Daya pisah tiap fitur (AUC)       -> results/multimodal_features
  Tahap 6. Tulis ringkasan                   -> results/MULTIMODAL_RINGKASAN.md

Setiap tahap dibungkus penanganan galat: bila satu tahap gagal, tahap
berikutnya tetap berjalan dan kegagalan dicatat — bukan membuat seluruh
eksperimen berhenti.

Contoh:
    python -m scripts.run_multimodal
    python -m scripts.run_multimodal --data data/eeg_dataset_asli.npz
    python -m scripts.run_multimodal --multimodal-dir data/multimodal
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from typing import Dict, List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Utilitas
# ---------------------------------------------------------------------------

def _judul(teks: str) -> None:
    print("\n" + "=" * 66)
    print(f"  {teks}")
    print("=" * 66)


def _auc(pos, neg) -> float:
    """AUC lewat perbandingan berpasangan (tanpa scipy)."""
    pos = [p for p in pos if np.isfinite(p)]
    neg = [q for q in neg if np.isfinite(q)]
    if not pos or not neg:
        return float("nan")
    n = menang = 0
    for p in pos:
        for q in neg:
            n += 1
            if p > q:
                menang += 1
            elif p == q:
                menang += 0.5
    return menang / n


# ---------------------------------------------------------------------------
# Tahap 1: data perilaku
# ---------------------------------------------------------------------------

def tahap_unduh(multimodal_dir: str, limit: int = 0) -> bool:
    """Pastikan folder data perilaku tersedia."""
    _judul("TAHAP 1 — Data perilaku (wajah)")
    ada_events = False
    for akar, _, berkas in os.walk(multimodal_dir):
        if any("task-FAST" in b and b.endswith("_events.tsv") for b in berkas):
            ada_events = True
            break

    if ada_events:
        print(f"  sudah tersedia di {multimodal_dir} — unduh dilewati.")
        return True

    print(f"  belum ada — mengunduh ke {multimodal_dir} ...")
    try:
        from scripts import download_multimodal
        kode = download_multimodal.main(
            ["--ke", multimodal_dir, "--ya"] + (["--limit", str(limit)] if limit else []))
        return kode == 0
    except Exception as e:
        print(f"  [gagal] unduh: {e}")
        return False


# ---------------------------------------------------------------------------
# Tahap 2: fitur wajah
# ---------------------------------------------------------------------------

def tahap_fitur_wajah(multimodal_dir: str) -> Dict[str, Dict[str, float]]:
    _judul("TAHAP 2 — Ekstrak fitur perilaku wajah")
    from src.multimodal import kumpulkan_fitur_wajah
    fw = kumpulkan_fitur_wajah(multimodal_dir)
    print(f"  subjek dengan fitur wajah: {len(fw)}")
    if not fw:
        print("  [peringatan] tidak ada berkas FAST yang dapat dibaca.")
    return fw


# ---------------------------------------------------------------------------
# Tahap 3: fitur mata
# ---------------------------------------------------------------------------

def tahap_fitur_mata(data: Optional[dict]) -> Dict[str, Dict[str, float]]:
    _judul("TAHAP 3 — Ekstrak fitur mata dari kanal frontal EEG")
    if data is None:
        print("  [lewat] tidak ada data EEG (.npz).")
        return {}
    from src.multimodal import ekstrak_fitur_mata
    fm = {}
    for sub in dict.fromkeys(data["subject_id"].tolist()):
        m = data["subject_id"] == sub
        Xs = data.get("X_bandpower")
        Xs = Xs[m] if Xs is not None else data["X"][m]
        try:
            f = ekstrak_fitur_mata(Xs, float(data["sfreq"]), data["ch_names"])
        except Exception as e:
            print(f"  [lewati] subjek {sub}: {e}")
            continue
        if f:
            fm[str(sub)] = f
    print(f"  subjek dengan fitur mata: {len(fm)}")
    return fm


# ---------------------------------------------------------------------------
# Tahap 5: daya pisah per fitur
# ---------------------------------------------------------------------------

def tahap_daya_pisah(
    y_sub: np.ndarray,
    subs: np.ndarray,
    f_wajah: np.ndarray,
    f_mata: np.ndarray,
    nama_wajah: List[str],
    nama_mata: List[str],
    out_dir: str,
) -> List[dict]:
    """Hitung AUC tiap fitur tunggal (ASD vs TD) — tanpa model."""
    _judul("TAHAP 5 — Daya pisah tiap fitur (AUC tunggal)")
    baris = []

    def _proses(nama_fitur, nilai):
        pos = [v for v, yy in zip(nilai, y_sub) if yy == 1]
        neg = [v for v, yy in zip(nilai, y_sub) if yy == 0]
        a = _auc(pos, neg)
        if not np.isfinite(a):
            return
        # selisih rerata terstandar (Cohen's d)
        p = np.array([v for v in pos if np.isfinite(v)])
        n = np.array([v for v in neg if np.isfinite(v)])
        if len(p) < 3 or len(n) < 3:
            return
        sd = np.sqrt(((len(p) - 1) * p.var(ddof=1) + (len(n) - 1) * n.var(ddof=1))
                     / max(len(p) + len(n) - 2, 1))
        d = float((p.mean() - n.mean()) / sd) if sd > 1e-12 else 0.0
        baris.append({
            "fitur": nama_fitur,
            "auc": round(float(a), 4),
            "auc_terarah": round(float(max(a, 1 - a)), 4),
            "cohens_d": round(d, 3),
            "rerata_asd": round(float(p.mean()), 3),
            "rerata_td": round(float(n.mean()), 3),
            "n_asd": int(len(p)),
            "n_td": int(len(n)),
        })

    for i, nm in enumerate(nama_wajah):
        _proses(f"wajah:{nm}", f_wajah[:, i])
    for i, nm in enumerate(nama_mata):
        _proses(f"mata:{nm}", f_mata[:, i])

    baris.sort(key=lambda r: -r["auc_terarah"])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "multimodal_features.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(baris[0].keys()))
        w.writeheader()
        w.writerows(baris)

    print(f"  {'fitur':28s} {'AUC':>6s} {'d':>7s}  {'ASD':>9s} {'TD':>9s}")
    for r in baris:
        print(f"  {r['fitur']:28s} {r['auc_terarah']:6.3f} {r['cohens_d']:7.2f}"
              f"  {r['rerata_asd']:9.3f} {r['rerata_td']:9.3f}")
    print(f"\n  tersimpan: {path}")
    return baris


# ---------------------------------------------------------------------------
# Tahap 4: perbandingan kondisi
# ---------------------------------------------------------------------------

def tahap_bandingkan(cfg, data, fw, fm) -> dict:
    _judul("TAHAP 4 — Bandingkan 4 kondisi modalitas")
    from src import multimodal_fusion
    hasil = multimodal_fusion.jalankan(cfg, data, fw, fm)
    out = cfg.get("results_dir", "results")
    multimodal_fusion.simpan(hasil, out)
    return hasil


# ---------------------------------------------------------------------------
# Tahap 6: ringkasan
# ---------------------------------------------------------------------------

def tahap_ringkasan(
    out_dir: str,
    ada_data: bool,
    n_wajah: int,
    n_mata: int,
    hasil_kondisi: dict,
    baris_fitur: List[dict],
    galat: List[str],
) -> None:
    _judul("TAHAP 6 — Ringkasan")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "MULTIMODAL_RINGKASAN.md")

    L = ["# Ringkasan Eksperimen Multimodal", ""]
    L.append("Dibuat otomatis oleh `python -m scripts.run_multimodal`.")
    L.append("")
    L.append("## Ketersediaan data")
    L.append("")
    L.append(f"- Data EEG (.npz): {'ada' if ada_data else 'TIDAK ADA'}")
    L.append(f"- Subjek dengan fitur wajah: {n_wajah}")
    L.append(f"- Subjek dengan fitur mata: {n_mata}")
    L.append("")

    if hasil_kondisi:
        L.append("## Perbandingan kondisi (GroupKFold, subject-independent)")
        L.append("")
        L.append("| Kondisi | Balanced Accuracy | AUC | Jumlah fitur |")
        L.append("|---|---|---|---|")
        for nama, v in hasil_kondisi.items():
            L.append(f"| {nama} | {v['balanced_accuracy']:.3f} ± "
                     f"{v['ba_sd']:.3f} | {v['auc']:.3f} | {v['n_fitur']} |")
        L.append("")

    if baris_fitur:
        L.append("## Fitur tunggal paling informatif")
        L.append("")
        L.append("| Fitur | AUC | Cohen's d | Rerata ASD | Rerata TD |")
        L.append("|---|---|---|---|---|")
        for r in baris_fitur[:8]:
            L.append(f"| {r['fitur']} | {r['auc_terarah']:.3f} | "
                     f"{r['cohens_d']:+.2f} | {r['rerata_asd']} | {r['rerata_td']} |")
        L.append("")

    if galat:
        L.append("## Tahap yang gagal")
        L.append("")
        for g in galat:
            L.append(f"- {g}")
        L.append("")
    else:
        L.append("## Status")
        L.append("")
        L.append("Semua tahap berhasil tanpa galat.")
        L.append("")

    L.append("## Catatan kejujuran")
    L.append("")
    L.append("- Angka di atas hanya sah bila data asli (bukan sintetis).")
    L.append("- Bila `Data EEG (.npz): TIDAK ADA`, perbandingan kondisi tidak "
             "dijalankan karena fusi membutuhkan fitur EEG.")
    L.append("- AUC tunggal dihitung tanpa model, jadi tidak bisa dipakai "
             "membandingkan model — hanya menunjukkan fitur mana yang layak.")
    L.append("")

    with open(path, "w") as f:
        f.write("\n".join(L))
    print(f"  tersimpan: {path}")


# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Eksperimen multimodal lengkap: wajah + mata + EEG.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh:
  python -m scripts.run_multimodal
  python -m scripts.run_multimodal --data data/eeg_dataset_asli.npz
""")
    ap.add_argument("--data", default=None,
                    help="berkas .npz EEG (default: data_path di config.yaml)")
    ap.add_argument("--multimodal-dir", default="data/multimodal",
                    help="folder data perilaku (default: data/multimodal)")
    ap.add_argument("--limit", type=int, default=0,
                    help="batasi subjek saat mengunduh (0 = semua)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--lewati-unduh", action="store_true",
                    help="jangan unduh walau data perilaku belum ada")
    args = ap.parse_args(argv)

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.config import load_config

    cfg = load_config(args.config)
    if args.data:
        cfg["data_path"] = args.data
    out_dir = cfg.get("results_dir", "results")
    galat: List[str] = []

    print("=" * 66)
    print("  EKSPERIMEN MULTIMODAL: EEG + WAJAH + MATA")
    print("=" * 66)

    # --- Tahap 1 -----------------------------------------------------------
    if args.lewati_unduh:
        print("\n[Tahap 1] dilewati (--lewati-unduh)")
    else:
        try:
            tahap_unduh(args.multimodal_dir, args.limit)
        except Exception:
            galat.append("Tahap 1 (unduh) gagal:\n" + traceback.format_exc(limit=2))

    # --- Data EEG ----------------------------------------------------------
    data = None
    path_data = str(cfg["data_path"])
    if os.path.exists(path_data):
        try:
            from src.data_loader import load_dataset
            data = load_dataset(path_data)
            print(f"\n[data] EEG dimuat: {path_data}")
        except Exception as e:
            galat.append(f"Gagal memuat EEG {path_data}: {e}")
    else:
        print(f"\n[data] berkas EEG tidak ada: {path_data}")
        print("       Fusi kondisi tidak akan dijalankan.")
        galat.append(f"Berkas EEG tidak ditemukan: {path_data}")

    # --- Tahap 2 -----------------------------------------------------------
    fw = {}
    try:
        fw = tahap_fitur_wajah(args.multimodal_dir)
    except Exception:
        galat.append("Tahap 2 (fitur wajah) gagal:\n" + traceback.format_exc(limit=2))

    # --- Tahap 3 -----------------------------------------------------------
    fm = {}
    try:
        fm = tahap_fitur_mata(data)
    except Exception:
        galat.append("Tahap 3 (fitur mata) gagal:\n" + traceback.format_exc(limit=2))

    # --- Tahap 4 & 5 -------------------------------------------------------
    hasil_kondisi, baris_fitur = {}, []
    if data is not None:
        try:
            hasil_kondisi = tahap_bandingkan(cfg, data, fw, fm)
        except Exception:
            galat.append("Tahap 4 (perbandingan) gagal:\n" + traceback.format_exc(limit=3))

        try:
            # Kumpulkan matriks fitur per subjek untuk AUC tunggal
            from src.multimodal_fusion import _fitur_per_subjek
            from src.multimodal import (URUTAN_FITUR_MATA, URUTAN_FITUR_WAJAH)
            from src.preprocessing import preprocess
            from src.features import tabular_features

            Xs = data.get("X_bandpower")
            Xs = Xs if Xs is not None else data["X"]
            lb, rb = preprocess(Xs, float(data["sfreq"]), cfg)
            Xbp = tabular_features(lb, rb)
            subs, y_sub, _fe, fl = _fitur_per_subjek(
                data["y"], data["subject_id"], Xbp, fw, fm, "")
            n_w = len(URUTAN_FITUR_WAJAH)
            baris_fitur = tahap_daya_pisah(
                y_sub, subs, fl[:, :n_w], fl[:, n_w:],
                URUTAN_FITUR_WAJAH, URUTAN_FITUR_MATA, out_dir)
        except Exception:
            galat.append("Tahap 5 (daya pisah) gagal:\n" + traceback.format_exc(limit=3))

    # --- Tahap 6 -----------------------------------------------------------
    try:
        tahap_ringkasan(out_dir, data is not None, len(fw), len(fm),
                        hasil_kondisi, baris_fitur, galat)
    except Exception:
        print("[gagal] tahap 6: " + traceback.format_exc(limit=2))

    if galat:
        print("\n" + "!" * 66)
        print("  ADA TAHAP YANG GAGAL:")
        for g in galat:
            print("   - " + g.splitlines()[0])
        print("!" * 66)
        return 1

    print("\n  Semua tahap selesai tanpa galat.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
