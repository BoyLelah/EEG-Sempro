"""
Baseline 2 — EEGNet di atas sinyal 1D mentah (tanpa citra).

Validasi: GroupKFold berdasarkan subject_id (subject-independent).
Output: results/eegnet_metrics.json + model terbaik (results/models/eegnet_best.pt)
"""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from .config import load_config
from .data_loader import load_dataset
from .models.eegnet import EEGNet, count_parameters
from .preprocessing import bandpass_filter
from .utils import (augment_signal_batch, compute_metrics, get_device,
                    inference_time_per_subject, model_size_mb, predict_dl,
                    split_internal_val, summarize_folds, train_dl_model)


def prepare_signal(X_raw, sfreq, cfg):
    """Filter bandpass + potong/pad ke panjang epoch_seconds * sfreq."""
    Xf = bandpass_filter(X_raw, sfreq, cfg["filter_low"], cfg["filter_high"])
    n_target = int(cfg["epoch_seconds"] * sfreq)
    if Xf.shape[-1] > n_target:
        Xf = Xf[..., :n_target]
    elif Xf.shape[-1] < n_target:
        pad = n_target - Xf.shape[-1]
        Xf = np.pad(Xf, [(0, 0), (0, 0), (0, pad)])
    # standardisasi per epoch (satu mean/std untuk semua kanal) — pola
    # amplitudo ANTAR-kanal dipertahankan karena itu informasi penting.
    mean = Xf.mean(axis=(1, 2), keepdims=True)
    std = Xf.std(axis=(1, 2), keepdims=True) + 1e-6
    return ((Xf - mean) / std).astype(np.float32)


def run(cfg=None, data=None):
    cfg = cfg or load_config()
    data = data or load_dataset(cfg["data_path"])
    sfreq = data["sfreq"] or cfg["sfreq"]
    y, groups = data["y"], data["subject_id"]
    device = get_device(cfg)
    print(f"Device: {device}")

    print("\n=== Baseline 2: EEGNet (sinyal 1D mentah) ===")
    X_sig = prepare_signal(data["X"], sfreq, cfg)
    n_ch, n_times = X_sig.shape[1], X_sig.shape[2]
    print(f"Sinyal siap: {X_sig.shape}")

    gkf = GroupKFold(n_splits=cfg["n_splits"])
    fold_metrics, oof_prob = [], np.zeros((len(y), 2))
    best_model, best_ba = None, -1.0

    for fold, (tr, te) in enumerate(gkf.split(X_sig, y, groups)):
        print(f"--- fold {fold + 1} ---")
        # validasi internal dari subjek yang tidak ikut latih (anti-leak)
        tr_fit, tr_val = split_internal_val(tr, groups[tr], y[tr],
                                            seed=cfg["random_state"] + fold)
        # Seed model baru per fold -> inisialisasi bobot deterministik.
        torch.manual_seed(cfg["random_state"] + fold)
        model = EEGNet(n_channels=n_ch, n_times=n_times,
                       dropout=cfg["eegnet_dropout"])
        model, _ = train_dl_model(model, X_sig[tr_fit], y[tr_fit],
                                  X_sig[tr_val], y[tr_val], cfg, device,
                                  augment=augment_signal_batch,
                                  seed=cfg["random_state"] + fold)
        prob = predict_dl(model, X_sig[te], device)
        oof_prob[te] = prob
        m = compute_metrics(y[te], prob)
        fold_metrics.append(m)
        print(f"  fold {fold + 1}: BA={m['balanced_accuracy']:.3f} "
              f"AUC={m['roc_auc']:.3f} F1={m['f1']:.3f}")
        if m["balanced_accuracy"] > best_ba:
            best_ba = m["balanced_accuracy"]
            best_model = model

    summary = summarize_folds(fold_metrics)
    # efisiensi diukur pada model terbaik
    model_path = Path(cfg["models_dir"]) / "eegnet_best.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_model.state_dict(), model_path)
    ms = inference_time_per_subject(
        lambda xb: predict_dl(best_model, xb, device), X_sig, groups)
    results = {
        "EEGNet": {
            "summary": summary,
            "fold_metrics": fold_metrics,
            "oof_metrics": compute_metrics(y, oof_prob),
            "n_parameters": count_parameters(best_model),
            "model_size_mb": model_size_mb(str(model_path)),
            "inference_ms_per_subject": float(ms),
            "model_path": str(model_path),
        }
    }
    # simpan probabilitas out-of-fold per subjek (dibutuhkan uji DeLong)
    np.savez(Path(cfg["results_dir"]) / "eegnet_oof.npz",
             y=y, oof_prob=oof_prob, groups=groups)

    out_path = Path(cfg["results_dir"]) / "eegnet_metrics.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Metrik EEGNet disimpan: {out_path}")
    return results


if __name__ == "__main__":
    run()
