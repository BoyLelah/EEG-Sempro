"""
Model Utama — Lightweight CNN di atas citra topomap multi-frekuensi (2D).

Alur: sinyal 64 kanal -> bandpower 5 pita -> topomap (5, 64, 64) -> CNN ringan.
Validasi: GroupKFold berdasarkan subject_id (subject-independent).
Output: results/topomap_cnn_metrics.json + model (results/models/topomap_cnn_best.pt)
        + contoh figure topomap & Grad-CAM (results/figures/)
"""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from .channels import get_coords
from .config import band_names, load_config
from .data_loader import load_dataset
from .gradcam import GradCAM
from .models.lightweight_cnn import LightweightCNN, count_parameters
from .preprocessing import preprocess
from .topomap import plot_topomap, plot_topomap_with_cam, topomap_dataset
from .utils import (compute_metrics, get_device, inference_time_per_subject,
                    model_size_mb, predict_dl, split_internal_val,
                    summarize_folds, train_dl_model)


def build_topomaps(data, cfg):
    """Sinyal mentah -> dataset topomap (N, n_bands, H, W)."""
    sfreq = data["sfreq"] or cfg["sfreq"]
    coords = get_coords(data["ch_names"])
    X_bp = data.get("X_bandpower")
    log_bp, _ = preprocess(X_bp if X_bp is not None else data["X"], sfreq, cfg)
    X_topo = topomap_dataset(log_bp, coords, size=cfg["topomap_size"],
                             method=cfg["topomap_method"])
    return X_topo


def run(cfg=None, data=None):
    cfg = cfg or load_config()
    data = data or load_dataset(cfg["data_path"])
    y, groups = data["y"], data["subject_id"]
    device = get_device(cfg)
    print(f"Device: {device}")

    print("\n=== Model Utama: Lightweight CNN + topomap multi-frekuensi ===")
    X_topo = build_topomaps(data, cfg)
    print(f"Topomap siap: {X_topo.shape}")
    n_bands = X_topo.shape[1]

    gkf = GroupKFold(n_splits=cfg["n_splits"])
    fold_metrics, oof_prob = [], np.zeros((len(y), 2))
    best_model, best_ba = None, -1.0

    for fold, (tr, te) in enumerate(gkf.split(X_topo, y, groups)):
        print(f"--- fold {fold + 1} ---")
        # validasi internal dari subjek yang tidak ikut latih (anti-leak)
        tr_fit, tr_val = split_internal_val(tr, groups[tr], y[tr],
                                            seed=cfg["random_state"] + fold)
        # Seed model baru per fold -> inisialisasi bobot deterministik.
        torch.manual_seed(cfg["random_state"] + fold)
        model = LightweightCNN(in_channels=n_bands)
        model, _ = train_dl_model(model, X_topo[tr_fit], y[tr_fit],
                                  X_topo[tr_val], y[tr_val], cfg, device,
                                  seed=cfg["random_state"] + fold)
        prob = predict_dl(model, X_topo[te], device)
        oof_prob[te] = prob
        m = compute_metrics(y[te], prob)
        fold_metrics.append(m)
        print(f"  fold {fold + 1}: BA={m['balanced_accuracy']:.3f} "
              f"AUC={m['roc_auc']:.3f} F1={m['f1']:.3f}")
        if m["balanced_accuracy"] > best_ba:
            best_ba = m["balanced_accuracy"]
            best_model = model

    summary = summarize_folds(fold_metrics)
    model_path = Path(cfg["models_dir"]) / "topomap_cnn_best.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_model.state_dict(), model_path)
    ms = inference_time_per_subject(
        lambda xb: predict_dl(best_model, xb, device), X_topo, groups)
    results = {
        "Lightweight CNN (Topomap)": {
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
    np.savez(Path(cfg["results_dir"]) / "topomap_cnn_oof.npz",
             y=y, oof_prob=oof_prob, groups=groups)

    out_path = Path(cfg["results_dir"]) / "topomap_cnn_metrics.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Metrik Topomap CNN disimpan: {out_path}")

    # ---- figure contoh: topomap + Grad-CAM (1 ASD, 1 TD) ----
    _save_example_figures(best_model, X_topo, y, cfg, device)
    return results


def _save_example_figures(model, X_topo, y, cfg, device):
    fig_dir = Path(cfg["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    names = band_names(cfg)
    cam = GradCAM(model.to(device), model.last_conv)
    for label, tag in [(1, "ASD"), (0, "TD")]:
        idx = int(np.where(y == label)[0][0])
        plot_topomap(X_topo[idx], names,
                     title=f"Topomap multi-frekuensi — contoh {tag}",
                     save_path=str(fig_dir / f"topomap_contoh_{tag}.png"))
        x = torch.as_tensor(X_topo[idx:idx + 1]).to(device)
        cam_map = cam(x)
        # Peta Grad-CAM menyorot area spasial; overlay hanya di area panas
        # supaya topomap asli tetap terbaca. Band paling relevan ditandai ★.
        plot_topomap_with_cam(
            X_topo[idx], cam_map, names,
            title=f"Topomap + Grad-CAM — contoh {tag}",
            save_path=str(fig_dir / f"gradcam_contoh_{tag}.png"))
    print(f"Figure contoh disimpan di {fig_dir}")


if __name__ == "__main__":
    run()
