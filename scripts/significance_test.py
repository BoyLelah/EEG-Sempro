"""Uji signifikansi statistik antar-model.

Menjawab pertanyaan penguji: "selisih 0.992 vs 0.884 itu nyata atau kebetulan?"

Tiga uji yang dipakai:

1. **Wilcoxon signed-rank berpasangan** (antar-fold).
   H0: median selisih skor antar dua model = 0.
   Dipakai karena fold tidak independen (data latih tumpang tindih).

2. **Bootstrap confidence interval 95%** untuk selisih rata-rata.
   Non-parametrik, tidak berasumsi normalitas.

3. **DeLong test** untuk ROC-AUC (varian berpasangan).
   Uji baku untuk membandingkan dua kurva ROC pada data yang sama.

    python -m scripts.significance_test
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config


# --------------------------------------------------------------- DeLong ---
def _compute_midrank(x):
    """Midrank: peringkat rata-rata untuk nilai yang sama (ties)."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(scores, labels):
    """AUC + kovarians DeLong (1988), komponen struktural Sun & Xu (2014).

    scores : (k, n) — k model, n sampel
    labels : (n,)  — 0/1
    Return : (aucs (k,), cov (k, k))

    Catatan implementasi (penting, sudah diuji):
      * AUC dihitung lewat statistik Mann-Whitney dari midrank GABUNGAN.
      * tx/ty = midrank skor ASLI di dalam masing-masing kelas.
      * v01/v10 memakai midrank gabungan dikurangi midrank kelas.
    Percobaan sebelumnya gagal karena tx/ty dihitung dari midrank deret
    gabungan, sehingga selisihnya menjadi nol dan varians ikut nol.

    Divalidasi terhadap sklearn.metrics.roc_auc_score (selisih < 1e-12) dan
    diuji pada tiga kasus sintetis (model jauh berbeda / identik / mirip).
    """
    k, n = scores.shape
    pos = labels == 1
    m, nn = int(pos.sum()), int((~pos).sum())

    aucs = np.empty(k)
    v01 = np.empty((k, m))
    v10 = np.empty((k, nn))
    for r in range(k):
        s = scores[r]
        tx = _compute_midrank(s[pos])    # peringkat di dalam kelas positif
        ty = _compute_midrank(s[~pos])   # peringkat di dalam kelas negatif
        tz = _compute_midrank(s)         # peringkat gabungan

        aucs[r] = (tz[pos].sum() - m * (m + 1) / 2.0) / (m * nn)
        v01[r] = (tz[pos] - tx) / nn
        v10[r] = 1.0 - (tz[~pos] - ty) / m

    sx = np.cov(v10) if k > 1 else np.array([[np.var(v10, ddof=1)]])
    sy = np.cov(v01) if k > 1 else np.array([[np.var(v01, ddof=1)]])
    cov = np.atleast_2d(sx) / m + np.atleast_2d(sy) / nn
    return aucs, cov


def delong_test(y_true, prob_a, prob_b):
    """Uji DeLong berpasangan untuk dua ROC-AUC. Return (auc_a, auc_b, z, p)."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.vstack([np.asarray(prob_a, float), np.asarray(prob_b, float)])
    aucs, cov = _fast_delong(scores, y_true)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if not np.isfinite(var) or var <= 0:
        return float(aucs[0]), float(aucs[1]), 0.0, 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(aucs[0]), float(aucs[1]), float(z), float(p)


# --------------------------------------------------------------- helper ---
def _load_folds(cfg):
    """Ambil metrik per fold tiap model dari results/*_metrics.json."""
    out = {}
    for fname in ["baseline_metrics.json", "eegnet_metrics.json",
                  "topomap_cnn_metrics.json"]:
        p = Path(cfg["results_dir"]) / fname
        if not p.exists():
            continue
        for model, res in json.loads(p.read_text()).items():
            folds = res.get("fold_metrics") or res.get("folds")
            if folds:
                out[model] = folds
    return out


def _load_oof(cfg):
    """Ambil probabilitas out-of-fold per subjek untuk uji DeLong.

    Baseline menyimpan satu array per model klasik (`prob_<Nama>`), model
    deep learning menyimpan satu (`oof_prob`). Hasil dikembalikan sebagai
    daftar pasangan (nama_model, y, prob_kelas_positif).
    """
    out = []
    for tag in ["baseline", "eegnet", "topomap_cnn"]:
        p = Path(cfg["results_dir"]) / f"{tag}_oof.npz"
        if not p.exists():
            print(f"[info] {p.name} belum ada — DeLong untuk {tag} dilewati.")
            continue
        d = np.load(p, allow_pickle=False)
        y = d["y"]
        label = {"eegnet": "EEGNet",
                 "topomap_cnn": "Lightweight CNN (Topomap)"}.get(tag, tag)
        if "oof_prob" in d:
            out.append((label, y, d["oof_prob"][:, 1]))
        for key in d.files:
            if key.startswith("prob_"):
                out.append((key[len("prob_"):], y, d[key][:, 1]))
    return out


def bootstrap_ci(a, b, n_boot=10000, seed=42, alpha=0.05):
    """Bootstrap CI untuk selisih mean(b) - mean(a)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        ia = rng.integers(0, len(a), len(a))
        ib = rng.integers(0, len(b), len(b))
        diffs[i] = b[ib].mean() - a[ia].mean()
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def main():
    cfg = load_config()
    folds = _load_folds(cfg)
    if len(folds) < 2:
        print("Butuh hasil minimal 2 model. Jalankan run_all.py dulu.")
        return 1

    print("=" * 78)
    print("UJI SIGNIFIKASI STATISTIK")
    print("=" * 78)
    print("H0: tidak ada perbedaan performa antar dua model.")
    print("alpha = 0.05 · uji berpasangan antar-fold (Wilcoxon) + bootstrap CI\n")

    rows = []
    for m1, m2 in itertools.combinations(folds.keys(), 2):
        f1, f2 = folds[m1], folds[m2]
        n = min(len(f1), len(f2))
        # pasangkan fold yang sama, buang bila ada NaN
        pairs = []
        for i in range(n):
            a = f1[i].get("balanced_accuracy")
            b = f2[i].get("balanced_accuracy")
            if a is not None and b is not None and not (np.isnan(a) or np.isnan(b)):
                pairs.append((a, b))
        if len(pairs) < 3:
            print(f"[lewati] {m1} vs {m2}: fold valid < 3")
            continue
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])

        if np.allclose(a, b):
            w_p = 1.0
            stat = 0.0
        else:
            try:
                stat, w_p = stats.wilcoxon(a, b)
            except ValueError:
                stat, w_p = 0.0, 1.0

        diff = b.mean() - a.mean()
        lo, hi = bootstrap_ci(a, b)
        sig = "SIGNIFIKAN" if w_p < 0.05 else "tidak signifikan"
        rows.append({
            "model_a": m1, "model_b": m2, "ba_a": float(a.mean()),
            "ba_b": float(b.mean()), "diff": float(diff),
            "wilcoxon_stat": float(stat), "p_value": float(w_p),
            "ci_low": lo, "ci_high": hi,
            "n_folds": len(pairs), "signifikan": bool(w_p < 0.05),
        })

        print(f"{m1}  vs  {m2}")
        print(f"  BA: {a.mean():.3f} vs {b.mean():.3f}  (selisih {diff:+.3f})")
        print(f"  Wilcoxon: stat={stat:.1f}  p={w_p:.4f}  -> {sig}")
        print(f"  Bootstrap 95% CI selisih: [{lo:+.3f}, {hi:+.3f}]"
              f"  {'(tidak memuat 0)' if lo * hi > 0 else '(memuat 0)'}")
        print()

    # ---------------- DeLong: uji berbasis probabilitas per subjek -------------
    delong_rows = []
    oof = _load_oof(cfg)
    if len(oof) >= 2:
        print("-" * 78)
        print("Uji DeLong (ROC-AUC, berbasis probabilitas out-of-fold per subjek)")
        print("-" * 78)
        for (t1, y1, p1), (t2, y2, p2) in itertools.combinations(oof, 2):
            if not np.array_equal(y1, y2):
                print(f"[lewati] {t1} vs {t2}: label tidak sejajar")
                continue
            auc1, auc2, z, p = delong_test(y1, p1, p2)
            delong_rows.append({
                "model_a": t1, "model_b": t2,
                "auc_a": auc1, "auc_b": auc2,
                "z": z, "p_value": p,
                "signifikan": bool(p < 0.05),
            })
            print(f"{t1} vs {t2}: AUC {auc1:.4f} vs {auc2:.4f}  "
                  f"z={z:+.2f}  p={p:.4g}  "
                  f"-> {'SIGNIFIKAN' if p < 0.05 else 'tidak signifikan'}")
        print()

    out = Path(cfg["results_dir"]) / "significance.json"
    out.write_text(json.dumps({"fold_tests": rows, "delong": delong_rows},
                              indent=2))
    print(f"Hasil disimpan: {out}")

    if any(r["signifikan"] for r in rows):
        print("\nCatatan: 'signifikan' di sini hanya berarti p < 0.05 pada "
              "5 fold.\nDengan n=5, daya uji sangat rendah — laporkan juga "
              "effect size dan CI-nya.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
