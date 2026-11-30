"""
Fusi multimodal: EEG + perilaku wajah + sinyal mata.

Membandingkan empat kondisi secara adil dengan validasi GroupKFold yang
sama (subject-independent), sehingga perbedaan hasil benar-benar berasal
dari tambahan modalitas, bukan dari pembagian data yang berbeda:

    A. EEG saja
    B. EEG + wajah
    C. EEG + mata
    D. EEG + wajah + mata   (multimodal penuh)

Keluaran: results/multimodal_comparison.csv/.md/.png dan
          results/multimodal_metrics.json
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import config as cfg_mod
from .multimodal import (URUTAN_FITUR_MATA, URUTAN_FITUR_WAJAH,
                         ekstrak_fitur_mata, kumpulkan_fitur_wajah, vektor)
from .data_loader import load_dataset
from .train_baseline import build_models


def _imputasi_median(X_tr: np.ndarray, X_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Isi NaN dengan median dari data latih saja (mencegah kebocoran)."""
    X_tr = X_tr.copy()
    X_te = X_te.copy()
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    for X in (X_tr, X_te):
        idx = np.where(~np.isfinite(X))
        X[idx] = np.take(med, idx[1])
    return X_tr, X_te


def _standar(X_tr: np.ndarray, X_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Z-score memakai statistik latih saja."""
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    return (X_tr - mu) / sd, (X_te - mu) / sd


def _fitur_per_subjek(
    y: np.ndarray,
    subject_id: np.ndarray,
    X_bandpower: np.ndarray,
    fitur_wajah: Dict[str, Dict[str, float]],
    fitur_mata: Dict[str, Dict[str, float]],
    data_dir: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ratakan fitur EEG per subjek, lalu lampirkan fitur modalitas lain.

    Penggabungan dilakukan di tingkat SUBJEK, bukan epoch. Alasannya:
    perilaku wajah dan sinyal mata adalah sifat subjek (satu nilai per
    subjek), sehingga menggabungkannya per epoch akan menduplikasi
    informasi dan membuat hasil tampak lebih baik daripada kenyataan.
    """
    subs = list(dict.fromkeys(subject_id.tolist()))
    idx_sub = {s: i for i, s in enumerate(subs)}

    n_sub = len(subs)
    f_eeg = np.full((n_sub, X_bandpower.shape[1]), np.nan, dtype=np.float32)
    y_sub = np.zeros(n_sub, dtype=int)
    for s in subs:
        m = subject_id == s
        f_eeg[idx_sub[s]] = X_bandpower[m].mean(axis=0)
        vals = np.unique(y[m])
        y_sub[idx_sub[s]] = int(vals[0])

    # nama subjek pada tingkat data (mis. 'sub-1501' atau '1501')
    def _cari(sub_key: str, tabel: Dict[str, Dict[str, float]]):
        if sub_key in tabel:
            return tabel[sub_key]
        # cocokkan berdasarkan angka saja
        angka = "".join(ch for ch in sub_key if ch.isdigit())
        for k, v in tabel.items():
            if "".join(ch for ch in k if ch.isdigit()) == angka:
                return v
        return None

    f_wajah = np.full((n_sub, len(URUTAN_FITUR_WAJAH)), np.nan, dtype=np.float32)
    f_mata = np.full((n_sub, len(URUTAN_FITUR_MATA)), np.nan, dtype=np.float32)
    ada_wajah = np.zeros(n_sub, dtype=bool)
    ada_mata = np.zeros(n_sub, dtype=bool)

    tabel_wajah_ada = bool(fitur_wajah)
    tabel_mata_ada = bool(fitur_mata)

    for s in subs:
        i = idx_sub[s]
        key = str(s)
        w = _cari(key, fitur_wajah)
        if w:
            f_wajah[i] = vektor(w, URUTAN_FITUR_WAJAH)
            ada_wajah[i] = np.isfinite(f_wajah[i]).any()
        mt = _cari(key, fitur_mata)
        if mt:
            f_mata[i] = vektor(mt, URUTAN_FITUR_MATA)
            ada_mata[i] = np.isfinite(f_mata[i]).any()

    print(f"  subjek: {n_sub} | punya fitur wajah: {ada_wajah.sum()} | "
          f"punya fitur mata: {ada_mata.sum()}")

    # Peringatan keras bila tidak ada satu pun subjek yang cocok. Tanpa ini,
    # fusi tetap "jalan" tetapi fitur wajah/mata berisi nol semua sehingga
    # hasilnya menyesatkan (terlihat seolah modalitas tidak berguna).
    if tabel_wajah_ada and ada_wajah.sum() == 0:
        contoh_data = ", ".join(str(x) for x in list(subs)[:3])
        contoh_tabel = ", ".join(list(fitur_wajah)[:3])
        print(f"  [PERINGATAN] 0 subjek cocok untuk fitur wajah!")
        print(f"    id di data : {contoh_data}")
        print(f"    id di tabel: {contoh_tabel}")
        print(f"    Fusi wajah akan diabaikan — hasilnya TIDAK sah untuk "
              f"dibandingkan. Pastikan data EEG berasal dari ds006780 asli.")
    if tabel_mata_ada and ada_mata.sum() == 0:
        print("  [PERINGATAN] 0 subjek cocok untuk fitur mata — "
              "fusi mata diabaikan.")
    return (np.asarray(subs), y_sub, f_eeg,
            np.hstack([f_wajah, f_mata]))


def jalankan(
    cfg: Optional[dict] = None,
    data=None,
    fitur_wajah: Optional[Dict[str, Dict[str, float]]] = None,
    fitur_mata: Optional[Dict[str, Dict[str, float]]] = None,
) -> dict:
    """Bandingkan empat kondisi modalitas. Mengembalikan ringkasan hasil.

    `data` boleh berupa dict hasil `load_dataset` (dipakai run_all.py agar
    tidak memuat ulang berkas) atau path string ke berkas .npz.
    """
    cfg = cfg or cfg_mod.load_config()
    from sklearn.model_selection import GroupKFold
    from sklearn.base import clone
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    if isinstance(data, dict):
        d = data
    else:
        d = load_dataset(data or cfg["data_path"])

    # `X_bandpower` berisi SINYAL broadband (bukan fitur) — dipakai agar pita
    # delta tetap utuh saat dihitung bandpower-nya. Hitung fitur dari situ;
    # bila tidak ada, pakai X apa adanya.
    # PENTING: kunci 'X_bandpower' bisa ada tetapi bernilai None (mis. dataset
    # sintetis). Karena itu cek nilai, bukan hanya keberadaan kunci.
    _xbp = d.get("X_bandpower")
    X_sinyal = _xbp if _xbp is not None else d["X"]
    if _xbp is not None:
        print("  memakai sinyal broadband X_bandpower untuk fitur bandpower")
    # preprocess() sudah menangani format bands dari config (dict -> list)
    from .preprocessing import preprocess as _pre
    from .features import tabular_features
    log_bp, rel_bp = _pre(X_sinyal, float(d["sfreq"]), cfg)
    X_bp = tabular_features(log_bp, rel_bp)

    fitur_wajah = fitur_wajah or {}
    fitur_mata = fitur_mata or {}

    print("\n=== Fusi multimodal: EEG + wajah + mata ===")
    subs, y_sub, f_eeg, f_lain = _fitur_per_subjek(
        d["y"], d["subject_id"], X_bp, fitur_wajah, fitur_mata,
        os.path.dirname(str(data or cfg["data_path"])))

    n_w = len(URUTAN_FITUR_WAJAH)
    kondisi = [
        ("EEG saja", f_eeg),
        ("EEG + wajah", np.hstack([f_eeg, f_lain[:, :n_w]])),
        ("EEG + mata", np.hstack([f_eeg, f_lain[:, n_w:]])),
        ("EEG + wajah + mata", np.hstack([f_eeg, f_lain])),
    ]

    # PENTING: kunci model bernama "SVM (RBF)", bukan "SVM". Memakai .get("SVM")
    # akan diam-diam jatuh ke model pertama (LightGBM) tanpa peringatan.
    daftar_model = build_models(cfg["random_state"])
    kandidat = list(cfg.get("model_multimodal") or [])
    if kandidat:
        dipakai = {k: v for k, v in daftar_model.items()
                   if any(k.startswith(p) for p in kandidat)}
        if not dipakai:
            dipakai = daftar_model
    else:
        # baku: SVM saja (cepat) tetapi tetap bisa dibandingkan
        dipakai = {k: v for k, v in daftar_model.items() if k.startswith("SVM")}
        if not dipakai:
            dipakai = dict(list(daftar_model.items())[:1])
    print(f"  model: {', '.join(dipakai)}")

    # BUG YANG PERNAH TERJADI: n_splits dibatasi oleh jumlah KELAS, bukan
    # jumlah subjek, sehingga fold bisa berisi satu kelas saja dan balanced
    # accuracy menjadi tidak bermakna (0.0/1.0). Batasi oleh jumlah SUBJEK
    # per kelas, supaya setiap fold pasti memuat kedua kelas.
    n_per_kelas = min(int((y_sub == k).sum()) for k in np.unique(y_sub))
    n_splits = max(2, min(int(cfg["n_splits"]), n_per_kelas))
    gkf = GroupKFold(n_splits=n_splits)
    print(f"  GroupKFold: {n_splits} fold (>=2 subjek per kelas di tiap fold)")
    hasil: Dict[str, dict] = {}

    for nama_model, model_proto in dipakai.items():
        for nama, F in kondisi:
            ba_list, auc_list = [], []
            for tr, te in gkf.split(F, y_sub, groups=subs):
                F_tr, F_te = _imputasi_median(F[tr], F[te])
                F_tr, F_te = _standar(F_tr, F_te)
                m = clone(model_proto)
                m.fit(F_tr, y_sub[tr])
                pred = m.predict(F_te)
                ba_list.append(balanced_accuracy_score(y_sub[te], pred))
                if hasattr(m, "predict_proba"):
                    prob = m.predict_proba(F_te)[:, 1]
                    if len(np.unique(y_sub[te])) > 1:
                        auc_list.append(roc_auc_score(y_sub[te], prob))
            kunci = nama if len(dipakai) == 1 else f"{nama} [{nama_model}]"
            hasil[kunci] = {
                "balanced_accuracy": float(np.mean(ba_list)),
                "ba_sd": float(np.std(ba_list)),
                "auc": float(np.mean(auc_list)) if auc_list else float("nan"),
                "n_fitur": int(F.shape[1]),
                "n_subjek": int(len(subs)),
                "model": nama_model,
                "kondisi": nama,
            }
            print(f"  {kunci:34s} BA = {hasil[kunci]['balanced_accuracy']:.3f} "
                  f"± {hasil[kunci]['ba_sd']:.3f} | AUC = {hasil[kunci]['auc']:.3f} "
                  f"| {F.shape[1]} fitur")

    return hasil


def simpan(hasil: dict, out_dir: str = "results") -> None:
    """Tulis hasil ke CSV, Markdown, dan grafik batang."""
    if not hasil:
        return
    os.makedirs(out_dir, exist_ok=True)

    import csv as _csv
    path_csv = os.path.join(out_dir, "multimodal_comparison.csv")
    with open(path_csv, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["kondisi", "balanced_accuracy", "ba_sd", "auc",
                    "n_fitur", "n_subjek"])
        for nama, v in hasil.items():
            w.writerow([nama, f"{v['balanced_accuracy']:.4f}",
                        f"{v['ba_sd']:.4f}", f"{v['auc']:.4f}",
                        v["n_fitur"], v["n_subjek"]])

    with open(os.path.join(out_dir, "multimodal_metrics.json"), "w") as f:
        json.dump(hasil, f, indent=2, ensure_ascii=False)

    # Markdown
    baris = ["# Perbandingan Modalitas", "",
             "| Kondisi | Balanced Accuracy | AUC | Jumlah fitur |",
             "|---|---|---|---|"]
    for nama, v in hasil.items():
        baris.append(f"| {nama} | {v['balanced_accuracy']:.3f} ± "
                     f"{v['ba_sd']:.3f} | {v['auc']:.3f} | {v['n_fitur']} |")
    with open(os.path.join(out_dir, "multimodal_comparison.md"), "w") as f:
        f.write("\n".join(baris) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        nama = list(hasil)
        ba = [hasil[n]["balanced_accuracy"] for n in nama]
        sd = [hasil[n]["ba_sd"] for n in nama]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(range(len(nama)), ba, yerr=sd, capsize=4,
               color=["#8c8c8c", "#4c9be8", "#e8a33d", "#2e8b57"])
        ax.axhline(0.5, ls="--", c="red", lw=1, label="tebak acak (0,5)")
        ax.set_xticks(range(len(nama)))
        ax.set_xticklabels(nama, rotation=15, ha="right")
        ax.set_ylabel("Balanced accuracy")
        ax.set_ylim(0, 1)
        ax.set_title("Perbandingan modalitas (GroupKFold, subject-independent)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "multimodal_comparison.png"), dpi=150)
        plt.close(fig)
    except Exception as e:  # pragma: no cover
        print(f"  [peringatan] grafik gagal: {e}")

    print(f"  tersimpan: {path_csv}")
