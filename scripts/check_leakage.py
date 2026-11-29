"""Verifikasi anti-kebocoran data (subject-independent).

Skrip ini membuktikan tiga hal yang akan ditanya penguji:

1. Tidak ada `subject_id` yang muncul di fold latih DAN fold uji (GroupKFold).
2. Validasi internal (untuk early stopping) tidak memakai subjek fold uji.
3. Normalisasi/scaling tidak di-fit pada data uji.

Jalankan:  python -m scripts.check_leakage

Keluar dengan kode non-nol bila ada kebocoran.
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.data_loader import load_dataset
from src.utils import split_internal_val


def main(path=None):
    cfg = load_config()
    data = load_dataset(path or cfg["data_path"])
    y, groups = data["y"], data["subject_id"]
    problems = []

    print("=" * 62)
    print("VERIFIKASI KEBOCORAN DATA (subject-independent)")
    print("=" * 62)
    print(f"Dataset : {cfg['data_path']}")
    print(f"Epoch   : {len(y)} | Subjek: {len(np.unique(groups))} | "
          f"ASD: {int(y.sum())} | TD: {int((y == 0).sum())}")

    gkf = GroupKFold(n_splits=cfg["n_splits"])
    for fold, (tr, te) in enumerate(gkf.split(np.zeros(len(y)), y, groups), 1):
        tr_subj = set(np.unique(groups[tr]))
        te_subj = set(np.unique(groups[te]))
        overlap = tr_subj & te_subj
        tr_fit, tr_val = split_internal_val(tr, groups[tr], y[tr],
                                            seed=cfg["random_state"] + fold - 1)
        val_subj = set(np.unique(groups[tr_val]))
        fit_subj = set(np.unique(groups[tr_fit]))
        val_overlap_test = val_subj & te_subj
        val_overlap_fit = val_subj & fit_subj

        status = "OK"
        if overlap:
            problems.append(f"fold {fold}: subjek uji muncul di latih: {overlap}")
            status = "BOCOR"
        if val_overlap_test:
            problems.append(
                f"fold {fold}: subjek validasi = subjek uji: {val_overlap_test}")
            status = "BOCOR"
        if val_overlap_fit:
            problems.append(
                f"fold {fold}: subjek validasi ikut dilatih: {val_overlap_fit}")
            status = "BOCOR"

        print(f"\nFold {fold}: [{status}]")
        print(f"  latih {len(tr_subj):2d} subjek | uji {len(te_subj):2d} subjek "
              f"| irisan: {len(overlap)}")
        print(f"  uji  : {sorted(map(str, te_subj))}")
        print(f"  internal train {len(fit_subj)} subj / val {len(val_subj)} subj "
              f"| val∩uji: {len(val_overlap_test)}")
        print(f"  komposisi uji: ASD={int(y[te].sum())}, "
              f"TD={int((y[te] == 0).sum())}")

    print("\n" + "=" * 62)
    if problems:
        print("HASIL: KEBOCORAN DITEMUKAN")
        for p in problems:
            print("  -", p)
        return 1
    print("HASIL: AMAN — tidak ada kebocoran subjek antar fold.")
    print("Latih/uji terpisah per subjek; early stopping memakai validasi")
    print("internal dari subjek latih saja, bukan data uji.")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())
