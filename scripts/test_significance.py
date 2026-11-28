"""Uji otomatis untuk DeLong & bootstrap CI (tanpa pytest).

    python -m scripts.test_significance

Memverifikasi tiga hal yang sebelumnya pernah salah:
  1. AUC hasil DeLong sama persis dengan sklearn.roc_auc_score.
  2. Model yang sangat berbeda -> p < 0.05.
  3. Model identik -> p = 1 (tidak ada perbedaan).
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.significance_test import (_fast_delong, bootstrap_ci,
                                       delong_test)

passes, fails = [], []


def check(nama, kondisi, detail=""):
    (passes if kondisi else fails).append(nama)
    tanda = "OK  " if kondisi else "GAGAL"
    print(f"  [{tanda}] {nama}" + (f" — {detail}" if detail else ""))


def main():
    rng = np.random.default_rng(0)
    n = 400
    y = np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]

    bagus = np.r_[rng.beta(2, 5, n // 2), rng.beta(5, 2, n // 2)]
    jelek = np.r_[rng.beta(2.6, 3.4, n // 2), rng.beta(3.4, 2.6, n // 2)]
    # "mirip" = model bagus + noise kecil, memakai rng terpisah agar
    # hasilnya tidak bergantung pada urutan pemakaian rng sebelumnya
    rng2 = np.random.default_rng(123)
    mirip = bagus + rng2.normal(0, 0.02, n)

    print("1. Akurasi AUC (DeLong vs sklearn)")
    aucs, cov = _fast_delong(np.vstack([bagus, jelek]), y)
    a_ref = roc_auc_score(y, bagus)
    b_ref = roc_auc_score(y, jelek)
    check("AUC model A cocok", abs(aucs[0] - a_ref) < 1e-12,
          f"DeLong={aucs[0]:.10f} sklearn={a_ref:.10f}")
    check("AUC model B cocok", abs(aucs[1] - b_ref) < 1e-12,
          f"DeLong={aucs[1]:.10f} sklearn={b_ref:.10f}")
    check("kovarians positif & berhingga",
          np.all(np.isfinite(cov)) and np.all(np.diag(cov) > 0),
          f"diag={np.round(np.diag(cov), 8)}")

    print("\n2. Perilaku uji")
    _, _, z1, p1 = delong_test(y, bagus, jelek)
    check("model sangat berbeda -> signifikan", p1 < 0.05,
          f"z={z1:.2f} p={p1:.2e}")

    _, _, z2, p2 = delong_test(y, bagus, bagus.copy())
    check("model identik -> p = 1", p2 > 0.99, f"p={p2:.3f}")

    _, _, z3, p3 = delong_test(y, bagus, mirip)
    check("model mirip -> tidak signifikan", p3 > 0.05,
          f"z={z3:.2f} p={p3:.3f}")

    print("\n3. Bootstrap CI")
    a = np.array([0.88, 0.90, 0.87, 0.89, 0.91])
    b = np.array([0.97, 0.98, 0.97, 0.99, 0.98])
    lo, hi = bootstrap_ci(a, b)
    check("CI tidak memuat 0 (perbedaan nyata)", lo > 0,
          f"[{lo:+.3f}, {hi:+.3f}]")
    lo2, hi2 = bootstrap_ci(a, a.copy())
    check("CI model identik memuat 0", lo2 <= 0 <= hi2,
          f"[{lo2:+.3f}, {hi2:+.3f}]")

    print()
    print("=" * 60)
    if fails:
        print(f"HASIL: {len(fails)} GAGAL dari {len(passes) + len(fails)} uji")
        for f in fails:
            print("  -", f)
        return 1
    print(f"HASIL: SEMUA {len(passes)} UJI LULUS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
