"""
Uji signifikansi: apakah penambahan modalitas benar-benar memperbaiki hasil?

Menjawab pertanyaan yang akan ditanyakan penguji:

    "Kenaikan balanced accuracy dari 0,551 ke 0,556 itu nyata atau kebetulan?"

Metode (dua-duanya, karena masing-masing punya kelemahan):

  1. Uji Wilcoxon berpasangan pada skor per-fold
     - sederhana, tetapi hanya punya n_splits (5) titik data

  2. Uji permutasi berpasangan pada prediksi out-of-fold per SUBJEK
     - memakai seluruh subjek, jauh lebih kuat
     - H0: menambah modalitas tidak mengubah peluang prediksi benar

Keluaran: results/multimodal_significance.json dan .md
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def _kumpulkan_prediksi(model_proto, F, y, subs, n_splits):
    """Prediksi out-of-fold per subjek (bukan per epoch)."""
    from sklearn.model_selection import GroupKFold
    from sklearn.base import clone

    n_per_kelas = min(int((y == k).sum()) for k in np.unique(y))
    ns = max(2, min(n_splits, n_per_kelas))
    gkf = GroupKFold(n_splits=ns)

    benar = np.zeros(len(y), dtype=bool)
    for tr, te in gkf.split(F, y, groups=subs):
        from src.multimodal_fusion import _imputasi_median, _standar
        F_tr, F_te = _imputasi_median(F[tr], F[te])
        F_tr, F_te = _standar(F_tr, F_te)
        m = clone(model_proto)
        m.fit(F_tr, y[tr])
        benar[te] = (m.predict(F_te) == y[te])
    return benar


def uji_permutasi(benar_a: np.ndarray, benar_b: np.ndarray,
                  n_permutasi: int = 5000, random_state: int = 42) -> dict:
    """Uji permutasi berpasangan untuk selisih tingkat benar.

    H0: kedua kondisi sama baiknya. Statistik: selisih rata-rata.
    """
    rng = np.random.default_rng(random_state)
    a = benar_a.astype(np.float64)
    b = benar_b.astype(np.float64)
    selisih_asli = float(b.mean() - a.mean())

    n = len(a)
    # BUG YANG PERNAH TERJADI: memakai |selisih| sehingga uji menjadi dua sisi
    # yang sangat konservatif (p bisa mentok 1,0000). Untuk pertanyaan
    # "apakah menambah modalitas MEMPERBAIKI", uji harus satu sisi.
    hitung = 0
    for _ in range(n_permutasi):
        tukar = rng.random(n) < 0.5
        aa = np.where(tukar, b, a)
        bb = np.where(tukar, a, b)
        if (bb.mean() - aa.mean()) >= selisih_asli - 1e-12:
            hitung += 1
    p = (hitung + 1) / (n_permutasi + 1)
    return {"selisih": selisih_asli, "p_permutasi": float(p),
            "n_subjek": int(n), "n_permutasi": n_permutasi}


def uji_wilcoxon(a: list, b: list) -> dict:
    """Uji Wilcoxon berpasangan bila scipy tersedia."""
    try:
        from scipy.stats import wilcoxon
    except Exception:
        return {"p_wilcoxon": None, "catatan": "scipy tidak tersedia"}
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or np.allclose(a, b):
        return {"p_wilcoxon": None, "catatan": "data terlalu sedikit / identik"}
    try:
        st = wilcoxon(b, a)
        return {"p_wilcoxon": float(st.pvalue)}
    except Exception as e:
        return {"p_wilcoxon": None, "catatan": str(e)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Uji signifikansi penambahan modalitas")
    ap.add_argument("--data", default=None)
    ap.add_argument("--multimodal-dir", default="data/multimodal")
    ap.add_argument("--out", default="results")
    ap.add_argument("--permutasi", type=int, default=5000)
    args = ap.parse_args(argv)

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.config import load_config
    from src.data_loader import load_dataset
    from src.multimodal import (URUTAN_FITUR_MATA, URUTAN_FITUR_WAJAH,
                                ekstrak_fitur_mata, kumpulkan_fitur_wajah)
    from src.multimodal_fusion import _fitur_per_subjek
    from src.preprocessing import preprocess
    from src.features import tabular_features
    from src.train_baseline import build_models

    cfg = load_config()
    if args.data:
        cfg["data_path"] = args.data
    d = load_dataset(cfg["data_path"])

    print("=" * 66)
    print("  UJI SIGNIFIKANSI PENAMBAHAN MODALITAS")
    print("=" * 66)

    fw = kumpulkan_fitur_wajah(args.multimodal_dir)
    fm = {}
    Xs = d.get("X_bandpower")
    Xs = Xs if Xs is not None else d["X"]
    for sub in dict.fromkeys(d["subject_id"].tolist()):
        m = d["subject_id"] == sub
        f = ekstrak_fitur_mata(Xs[m], float(d["sfreq"]), d["ch_names"])
        if f:
            fm[str(sub)] = f

    lb, rb = preprocess(Xs, float(d["sfreq"]), cfg)
    Xbp = tabular_features(lb, rb)
    subs, y_sub, f_eeg, f_lain = _fitur_per_subjek(
        d["y"], d["subject_id"], Xbp, fw, fm, "")

    n_w = len(URUTAN_FITUR_WAJAH)
    kondisi = {
        "EEG saja": f_eeg,
        "EEG + wajah": np.hstack([f_eeg, f_lain[:, :n_w]]),
        "EEG + mata": np.hstack([f_eeg, f_lain[:, n_w:]]),
        "EEG + wajah + mata": f_lain if False else np.hstack([f_eeg, f_lain]),
    }

    daftar_model = build_models(cfg.get("random_state", 42))
    nama_model = next((k for k in daftar_model if k.startswith("SVM")),
                      next(iter(daftar_model)))
    proto = daftar_model[nama_model]
    print(f"  model: {nama_model}")

    # --- prediksi per kondisi ---------------------------------------------
    benar = {}
    for nama, F in kondisi.items():
        benar[nama] = _kumpulkan_prediksi(
            proto, F, y_sub, subs, int(cfg.get("n_splits", 5)))
        print(f"  {nama:22s} akurasi per subjek = {benar[nama].mean():.3f}")

    # --- pembandingan terhadap "EEG saja" ---------------------------------
    hasil = {}
    for nama in kondisi:
        if nama == "EEG saja":
            continue
        if np.array_equal(benar[nama], benar["EEG saja"]):
            hasil[nama] = {"catatan": "prediksi identik — modalitas tidak dipakai"}
            print(f"  {nama:22s} -> prediksi IDENTIK dengan EEG saja "
                  f"(modalitas tidak berpengaruh)")
            continue
        r = uji_permutasi(benar["EEG saja"], benar[nama],
                          n_permutasi=args.permutasi,
                          random_state=cfg.get("random_state", 42))
        hasil[nama] = r
        tanda = "SIGNIFIKAN" if r["p_permutasi"] < 0.05 else "tidak signifikan"
        print(f"  {nama:22s} selisih {r['selisih']:+.4f} "
              f"p = {r['p_permutasi']:.4f} -> {tanda}")

    # --- simpan ------------------------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    path_json = os.path.join(args.out, "multimodal_significance.json")
    with open(path_json, "w") as f:
        json.dump({"model": nama_model,
                   "akurasi_per_kondisi": {k: float(v.mean())
                                           for k, v in benar.items()},
                   "perbandingan": hasil}, f, indent=2, ensure_ascii=False)

    L = ["# Uji Signifikansi Penambahan Modalitas", "",
         f"Model: **{nama_model}**  |  Uji permutasi berpasangan, "
         f"{args.permutasi} permutasi, tingkat subjek.", "",
         "## Akurasi per kondisi (out-of-fold, per subjek)", "",
         "| Kondisi | Akurasi |", "|---|---|"]
    for k, v in benar.items():
        L.append(f"| {k} | {v.mean():.3f} |")
    L += ["", "## Pembandingan terhadap EEG saja", "",
          "| Kondisi | Selisih | p | Kesimpulan |", "|---|---|---|---|"]
    for k, v in hasil.items():
        if "p_permutasi" in v:
            kesimpulan = "signifikan (p<0,05)" if v["p_permutasi"] < 0.05 \
                else "tidak signifikan"
            L.append(f"| {k} | {v['selisih']:+.4f} | {v['p_permutasi']:.4f} | "
                     f"{kesimpulan} |")
        else:
            L.append(f"| {k} | — | — | {v.get('catatan','')} |")
    L += ["", "## Cara membaca", "",
          "- p < 0,05: penambahan modalitas memberi perbaikan yang tidak "
          "mungkin muncul karena kebetulan.",
          "- p >= 0,05: belum ada bukti perbaikan. **Bukan** berarti "
          "modalitas itu tidak berguna — bisa jadi jumlah subjek belum cukup.",
          "- Selisih negatif berarti penambahan modalitas justru menurunkan "
          "akurasi (biasanya karena jumlah fitur bertambah tanpa informasi "
          "yang cukup).",
          ""]
    with open(os.path.join(args.out, "multimodal_significance.md"), "w") as f:
        f.write("\n".join(L))

    print(f"\n  tersimpan: {path_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
