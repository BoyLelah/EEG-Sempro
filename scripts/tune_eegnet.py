"""Uji cepat hyperparameter EEGNet pada data sintetis (2 fold pertama).

Bukan bagian pipeline utama — hanya alat bantu tuning.
    python -m scripts.tune_eegnet
"""

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.model_selection import GroupKFold

from src.config import load_config
from src.data_loader import load_dataset
from src.models.eegnet import EEGNet
from src.train_eegnet import prepare_signal
from src.utils import (compute_metrics, get_device, predict_dl,
                       split_internal_val, train_dl_model)


def main():
    cfg = load_config()
    data = load_dataset(cfg["data_path"])
    sfreq = data["sfreq"] or cfg["sfreq"]
    y, groups = data["y"], data["subject_id"]
    X = prepare_signal(data["X"], sfreq, cfg)
    device = get_device(cfg)

    splits = list(GroupKFold(n_splits=cfg["n_splits"]).split(X, y, groups))[:2]
    results = []
    grid = list(itertools.product([64, 128], [8, 16]))
    for kernel, F1 in grid:
        scores = []
        for fold, (tr, te) in enumerate(splits):
            tr_fit, tr_val = split_internal_val(
                tr, groups[tr], y[tr], seed=cfg["random_state"] + fold)
            model = EEGNet(n_channels=X.shape[1], n_times=X.shape[2],
                           kernel_length=kernel, F1=F1)
            model, _ = train_dl_model(model, X[tr_fit], y[tr_fit],
                                      X[tr_val], y[tr_val], cfg, device)
            m = compute_metrics(y[te], predict_dl(model, X[te], device))
            scores.append(m["balanced_accuracy"])
            print(f"kernel={kernel} F1={F1} fold{fold + 1} "
                  f"BA={m['balanced_accuracy']:.3f}", flush=True)
        results.append((kernel, F1, float(np.mean(scores))))
        print(f"--> kernel={kernel} F1={F1} mean BA={np.mean(scores):.3f}",
              flush=True)
    print("\nRingkasan:")
    for r in sorted(results, key=lambda t: -t[2]):
        print(f"  kernel={r[0]:3d} F1={r[1]:2d}  BA={r[2]:.3f}")


if __name__ == "__main__":
    main()
