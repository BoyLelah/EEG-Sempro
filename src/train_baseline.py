"""
Baseline 1 — Model klasik (SVM / LightGBM) di atas fitur bandpower tabular.

Validasi: GroupKFold berdasarkan subject_id (subject-independent).
Output: results/baseline_metrics.json + model demo (results/models/baseline.pkl)
"""

import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import load_config
from .data_loader import load_dataset
from .features import tabular_features
from .preprocessing import preprocess
from .utils import compute_metrics, inference_time_per_subject, summarize_folds


def _make_svm(random_state=42):
    """SVM RBF + kalibrasi probabilitas.

    `SVC(probability=True)` deprecated di scikit-learn 1.9. Cara yang
    direkomendasikan: CalibratedClassifierCV(SVC(), ensemble=False).
    Kalibrasi di-fit DI DALAM fold latih (bagian dari pipeline), jadi tidak
    ada kebocoran ke fold uji.
    """
    return make_pipeline(
        StandardScaler(),
        CalibratedClassifierCV(
            SVC(C=1.0, kernel="rbf", random_state=random_state),
            ensemble=False, cv=3),
    )


def build_models(random_state=42):
    """Daftar model klasik yang dibandingkan."""
    models = {
        "SVM (RBF)": _make_svm(random_state),
    }
    try:
        import lightgbm as lgb
        models["LightGBM"] = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            random_state=random_state, verbose=-1,
        )
    except ImportError:
        print("[info] LightGBM tidak terpasang — hanya SVM yang dijalankan. "
              "Install: pip install lightgbm")
    return models


def run(cfg=None, data=None):
    cfg = cfg or load_config()
    data = data or load_dataset(cfg["data_path"])
    sfreq = data["sfreq"] or cfg["sfreq"]
    X_raw = data.get("X_bandpower")
    if X_raw is None:
        X_raw = data["X"]
    else:
        print("[info] memakai X_bandpower (broadband) untuk fitur bandpower")
    y, groups = data["y"], data["subject_id"]

    print("\n=== Baseline 1: fitur bandpower + model klasik ===")
    log_bp, rel_bp = preprocess(X_raw, sfreq, cfg)
    X_feat = tabular_features(log_bp, rel_bp)
    print(f"Matriks fitur: {X_feat.shape}")

    gkf = GroupKFold(n_splits=cfg["n_splits"])
    results = {}
    oof_store = {}
    for name, model_proto in build_models(cfg["random_state"]).items():
        fold_metrics, oof_prob = [], np.zeros((len(y), 2))
        for fold, (tr, te) in enumerate(gkf.split(X_feat, y, groups)):
            model = clone(model_proto)
            model.fit(X_feat[tr], y[tr])
            prob = model.predict_proba(X_feat[te])
            oof_prob[te] = prob
            m = compute_metrics(y[te], prob)
            fold_metrics.append(m)
            print(f"  [{name}] fold {fold + 1}: "
                  f"BA={m['balanced_accuracy']:.3f} AUC={m['roc_auc']:.3f} "
                  f"F1={m['f1']:.3f}")
        summary = summarize_folds(fold_metrics)
        # latih model final di seluruh data untuk demo aplikasi
        final_model = clone(model_proto).fit(X_feat, y)
        ms = inference_time_per_subject(
            lambda xb: final_model.predict_proba(xb), X_feat, groups)
        oof_store[name] = oof_prob
        results[name] = {
            "summary": summary,
            "fold_metrics": fold_metrics,
            "oof_metrics": compute_metrics(y, oof_prob),
            "inference_ms_per_subject": float(ms),
            "n_features": int(X_feat.shape[1]),
        }
        # simpan model demo (hanya model pertama agar hemat ruang)
        if name == list(results.keys())[0]:
            out = Path(cfg["models_dir"]) / "baseline.pkl"
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "wb") as f:
                pickle.dump(final_model, f)
            results[name]["model_path"] = str(out)

    # simpan probabilitas out-of-fold per subjek (dibutuhkan uji DeLong)
    np.savez(Path(cfg["results_dir"]) / "baseline_oof.npz",
             y=y, groups=groups,
             **{f"prob_{k}": v for k, v in oof_store.items()})

    out_path = Path(cfg["results_dir"]) / "baseline_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Metrik baseline disimpan: {out_path}")
    return results


if __name__ == "__main__":
    run()
