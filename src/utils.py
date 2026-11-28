"""
Utilitas bersama: metrik, efisiensi model, dan loop pelatihan deep learning.
"""

import os
import time
import warnings

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)


# ---------------------------------------------------------------- metrik ---
def compute_metrics(y_true, y_prob):
    """Metrik utama: Balanced Accuracy, ROC-AUC, F1 + confusion matrix."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    y_score = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
    y_pred = (y_score >= 0.5).astype(int)
    # Fold uji bisa hanya berisi satu kelas (GroupKFold memisah per subjek).
    # ROC-AUC/F1 tidak terdefinisi di kasus itu -> catat NaN, jangan crash.
    both_classes = len(np.unique(y_true)) == 2
    if both_classes:
        ba = balanced_accuracy_score(y_true, y_pred)
    else:  # semua label sama: BA terdefinisi sebagai akurasi biner
        ba = float((y_pred == y_true[0]).mean())
    metrics = {
        "balanced_accuracy": float(ba),
        "roc_auc": float(roc_auc_score(y_true, y_score)) if both_classes
        else float("nan"),
        "f1": float(f1_score(y_true, y_pred, zero_division=0))
        if both_classes else float("nan"),
        "confusion_matrix": _confusion_matrix(y_true, y_pred),
        "n_samples": int(len(y_true)),
        "classes_in_test": int(len(np.unique(y_true))),
    }
    return metrics


def _confusion_matrix(y_true, y_pred):
    """Confusion matrix 2x2 yang aman untuk fold satu-kelas."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()


def summarize_folds(fold_metrics):
    """Rata-rata ± std dari daftar metrik per fold."""
    keys = ["balanced_accuracy", "roc_auc", "f1"]
    summary = {}
    for k in keys:
        vals = np.array([m[k] for m in fold_metrics], dtype=float)
        vals = vals[~np.isnan(vals)]  # abaikan fold satu-kelas
        if len(vals) == 0:
            summary[k] = {"mean": float("nan"), "std": float("nan"),
                          "n_folds": 0}
        else:
            summary[k] = {"mean": float(np.mean(vals)),
                          "std": float(np.std(vals)),
                          "n_folds": int(len(vals))}
    return summary


# -------------------------------------------------------------- efisiensi ---
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model_or_path):
    """Ukuran file model dalam MB (state_dict bila berupa model torch)."""
    if isinstance(model_or_path, str):
        return os.path.getsize(model_or_path) / (1024 * 1024)
    import io
    import torch
    buf = io.BytesIO()
    torch.save(model_or_path.state_dict(), buf)
    return len(buf.getvalue()) / (1024 * 1024)


def inference_time_per_subject(predict_fn, X, subject_id, batch_size=64):
    """Rata-rata waktu inferensi per subjek (ms).

    predict_fn: fungsi yang menerima batch numpy dan mengembalikan proba.
    """
    subjects = np.unique(subject_id)
    total_time = 0.0
    for subj in subjects:
        idx = np.where(subject_id == subj)[0]
        Xs = X[idx]
        t0 = time.perf_counter()
        for i in range(0, len(Xs), batch_size):
            predict_fn(Xs[i:i + batch_size])
        total_time += time.perf_counter() - t0
    return (total_time / len(subjects)) * 1000.0  # ms per subjek


# --------------------------------------------------------- deep learning ---
def get_device(cfg):
    import torch
    pref = cfg.get("device", "auto")
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_tensor(X):
    import torch
    return torch.as_tensor(np.asarray(X), dtype=torch.float32)


def split_internal_val(idx_train, groups_train, y_train=None,
                       val_fraction=0.2, seed=42):
    """Bagi indeks fold latih menjadi (sub-latih, validasi internal).

    Validasi internal dipilih **per subjek** (bukan per epoch) supaya sinyal
    dari subjek yang sama tidak muncul di dua sisi sekaligus. Fold uji
    GroupKFold tidak pernah disentuh di sini, jadi early stopping tetap
    subject-independent dan bebas kebocoran.

    Bila y_train diberikan, subjek dipilih berimbang kelas (satu subjek ASD
    + satu subjek TD lebih dulu) supaya balanced accuracy di validasi tidak
    menyesatkan. Fallback ke pemilihan acak bila label tidak lengkap.
    """
    idx_train = np.asarray(idx_train)
    groups_train = np.asarray(groups_train)
    uniq = np.unique(groups_train)
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(len(uniq) * val_fraction)))
    val_subjects = None

    if y_train is not None:
        y_train = np.asarray(y_train)
        # label dominan tiap subjek
        subj_label = {s: int(np.round(y_train[groups_train == s].mean()))
                      for s in uniq}
        for cls in (0, 1):
            cand = [s for s in uniq if subj_label[s] == cls]
            if cand and len(val_subjects or []) < n_val:
                pick = rng.choice(cand, size=1, replace=False)[0]
                val_subjects = list(val_subjects or []) + [pick]
        # sisanya acak dari subjek yang belum terpilih
        rest = [s for s in uniq if s not in (val_subjects or [])]
        while len(val_subjects or []) < n_val and rest:
            pick = rng.choice(rest, size=1, replace=False)[0]
            rest.remove(pick)
            val_subjects = list(val_subjects or []) + [pick]
        if not val_subjects:
            val_subjects = list(rng.choice(uniq, size=min(n_val, len(uniq)),
                                           replace=False))
    else:
        val_subjects = list(rng.choice(uniq, size=min(n_val, len(uniq)),
                                       replace=False))

    is_val = np.isin(groups_train, val_subjects)
    return idx_train[~is_val], idx_train[is_val]


def augment_signal_batch(x, rng):
    """Augmentasi ringan sinyal EEG (numpy (N, C, T)) saat latihan.

    - circular time shift (maks 1/8 durasi)  : invarian terhadap onset
    - skala amplitudo acak per epoch          : invarian terhadap gain
    - channel dropout 10%                     : tahan kanal bermasalah

    Semester: hanya dipakai pada data latih, TIDAK pada validasi/uji.
    """
    n, _, _ = x.shape
    max_shift = max(1, x.shape[-1] // 8)
    shifts = rng.integers(-max_shift, max_shift + 1, size=n)
    out = np.empty_like(x)
    for i in range(n):
        out[i] = np.roll(x[i], int(shifts[i]), axis=-1)
    out *= rng.uniform(0.85, 1.15, size=(n, 1, 1)).astype(x.dtype)
    keep = (rng.random((n, x.shape[1], 1)) > 0.10).astype(x.dtype)
    return out * keep


def train_dl_model(model, X_train, y_train, X_val, y_val, cfg, device,
                   input_unsqueeze=False, augment=None, seed=None):
    """Latih model torch dengan early stopping. Return (best_model, history).

    X_train/X_val : numpy (N, ...) — model menerima tensor float32.
    X_val harus berasal dari subjek yang TIDAK ada di X_train (lihat
    split_internal_val) agar early stopping tidak bocor ke data uji.
    input_unsqueeze: True bila model butuh dimensi kanal eksplisit
                     (dipakai EEGNet: (N, ch, t) -> (N, 1, ch, t) di forward).
    augment: callable(x, rng) -> x'; None = tanpa augmentasi.
    """
    import torch
    import random

    seed = cfg["random_state"] if seed is None else int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["dl_lr"],
                           weight_decay=cfg["dl_weight_decay"])
    criterion = torch.nn.CrossEntropyLoss(
        label_smoothing=cfg.get("dl_label_smoothing", 0.0))
    rng = np.random.default_rng(seed)

    val_ds = torch.utils.data.TensorDataset(
        _to_tensor(X_val), _to_tensor(y_val).long())
    val_dl = torch.utils.data.DataLoader(val_ds,
                                         batch_size=cfg["dl_batch_size"])

    # Model terbaik dipilih dari BALANCED ACCURACY validasi (metrik yang
    # dilaporkan), bukan val_loss: pada EEG, cross-entropy bisa tetap ~ln(2)
    # lama setelah akurasi naik, sehingga checkpoint loss terbaik justru
    # menyimpan model yang belum belajar.
    best_val_ba, best_val_loss, best_state, patience = -1.0, float("inf"), None, 0
    history = {"train_loss": [], "val_loss": [], "val_balanced_accuracy": []}

    X_np = np.asarray(X_train, dtype=np.float32)
    y_np = np.asarray(y_train).astype(np.int64)

    for epoch in range(cfg["dl_epochs"]):
        model.train()
        epoch_loss = 0.0
        perm = rng.permutation(len(X_np))
        bs = cfg["dl_batch_size"]
        for start in range(0, len(X_np), bs):
            idx = perm[start:start + bs]
            xb_np = X_np[idx]
            if augment is not None:
                xb_np = augment(xb_np.copy(), rng)
            xb = _to_tensor(xb_np).to(device)
            yb = torch.as_tensor(y_np[idx], dtype=torch.long, device=device)
            opt.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(idx)
        history["train_loss"].append(epoch_loss / len(X_np))

        # validasi
        model.eval()
        val_loss, preds, trues = 0.0, [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                val_loss += criterion(out, yb).item() * len(xb)
                preds.extend(out.argmax(dim=1).cpu().numpy())
                trues.extend(yb.cpu().numpy())
        val_loss /= len(val_ds)
        ba = balanced_accuracy_score(trues, preds)
        history["val_loss"].append(val_loss)
        history["val_balanced_accuracy"].append(float(ba))

        improved = ba > best_val_ba + 1e-4
        if improved:
            best_val_ba = ba
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            # EEGNet butuh puluhan epoch sebelum mulai membaik; tanpa warm-up
            # early stopping sering berhenti saat model masih "hangat".
            min_epochs = cfg.get("dl_min_epochs", 0)
            if patience >= cfg["dl_early_stopping"] and (epoch + 1) >= min_epochs:
                print(f"  early stopping di epoch {epoch + 1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_val_balanced_accuracy"] = float(best_val_ba)
    history["best_val_loss"] = float(best_val_loss)
    return model, history


def predict_dl(model, X, device, batch_size=64):
    """Prediksi proba kelas untuk array numpy. Return (N, n_classes)."""
    import torch
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = _to_tensor(X[i:i + batch_size]).to(device)
            out = model(xb)
            probs.append(torch.softmax(out, dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)
