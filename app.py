"""
Aplikasi demo sidang (Streamlit) — Bonus Demo.

Menampilkan:
  1. Citra topomap multi-frekuensi dari sinyal EEG
  2. Hasil prediksi ASD vs TD (Baseline klasik, EEGNet, Topomap CNN)
  3. Peta penjelasan Grad-CAM

Jalankan:  streamlit run app.py
Model dimuat dari results/models/ (jalankan `python run_all.py` dulu).
Jika model belum ada, aplikasi tetap bisa menampilkan topomap.
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from src.channels import get_coords  # noqa: E402
from src.config import band_names, load_config  # noqa: E402
from src.preprocessing import bandpass_filter, bandpower  # noqa: E402
from src.topomap import plot_topomap, topomap_dataset  # noqa: E402

st.set_page_config(page_title="EEG ASD vs TD — Demo", layout="wide")
cfg = load_config()
st.title("🧠 Klasifikasi EEG ASD vs TD — Demo Sidang")
st.caption("Topomap multi-frekuensi + Lightweight CNN vs baseline klasik & EEGNet")

# ---------------------------------------------------------------- sidebar ---
st.sidebar.header("Input data")
mode = st.sidebar.radio("Sumber data", ["Data demo sintetis", "Upload file .npz"])
uploaded = None
if mode == "Upload file .npz":
    uploaded = st.sidebar.file_uploader("File .npz (X, y, subject_id, ...)",
                                        type=["npz"])
else:
    st.sidebar.info("Data sintetis dibuat otomatis untuk demo.")

# ------------------------------------------------------------------ data ---
def get_demo_data():
    """Ambil data demo kecil; pakai cache di data/ lalu data utama."""
    out = "data/demo_streamlit.npz"
    if Path(out).exists():
        d = np.load(out, allow_pickle=True)
        return d["X"], d["y"], list(d["ch_names"]) if "ch_names" in d else None
    if Path(cfg["data_path"]).exists():
        d = np.load(cfg["data_path"], allow_pickle=True)
        X, y = d["X"], d["y"]
        ch = list(d["ch_names"]) if "ch_names" in d else None
        return X[:40], y[:40], ch
    from data.make_synthetic import generate
    generate(out, n_subjects=6, epochs_per_subject=5)
    d = np.load(out, allow_pickle=True)
    return d["X"], d["y"], list(d["ch_names"]) if "ch_names" in d else None


if mode == "Upload file .npz" and uploaded is not None:
    d = np.load(uploaded, allow_pickle=True)
    X, y_true = d["X"], d["y"]
    ch_names = list(d["ch_names"]) if "ch_names" in d else None
elif mode == "Data demo sintetis":
    X, y_true, ch_names = get_demo_data()
else:
    st.info("Pilih sumber data di sidebar untuk mulai demo.")
    st.stop()

sfreq = cfg["sfreq"]
coords = get_coords(ch_names)
names = band_names(cfg)

# ------------------------------------------------------------- topomap -----
st.header("1. Citra Topomap Multi-Frekuensi")
epoch_idx = st.slider("Pilih epoch untuk ditampilkan", 0, len(X) - 1, 0)
Xf = bandpass_filter(X[epoch_idx:epoch_idx + 1], sfreq,
                     cfg["filter_low"], cfg["filter_high"])
from src.config import band_ranges
log_bp = bandpower(Xf, sfreq, band_ranges(cfg))
topo = topomap_dataset(log_bp, coords, size=cfg["topomap_size"],
                       method=cfg["topomap_method"])[0]
fig = plot_topomap(topo, names,
                   title=f"Epoch #{epoch_idx} — label asli: "
                         f"{'ASD' if y_true[epoch_idx] == 1 else 'TD'}")
st.pyplot(fig)

# ------------------------------------------------------------ prediksi -----
st.header("2. Hasil Prediksi")
models_dir = Path(cfg["models_dir"])
pred_rows = []

# Baseline klasik
baseline_path = models_dir / "baseline.pkl"
if baseline_path.exists():
    from src.features import tabular_features
    from src.preprocessing import relative_bandpower
    with open(baseline_path, "rb") as f:
        clf = pickle.load(f)
    Xf_all = bandpass_filter(X, sfreq, cfg["filter_low"], cfg["filter_high"])
    lbp = bandpower(Xf_all, sfreq, band_ranges(cfg))
    rbp = relative_bandpower(Xf_all, sfreq, band_ranges(cfg))
    feats = tabular_features(lbp, rbp)
    proba = clf.predict_proba(feats[epoch_idx:epoch_idx + 1])[0]
    pred_rows.append(("Baseline Klasik (SVM)", proba))

# Model deep learning
try:
    import torch
    from src.models.eegnet import EEGNet
    from src.models.lightweight_cnn import LightweightCNN
    from src.train_eegnet import prepare_signal
    from src.utils import get_device, predict_dl
    device = get_device(cfg)

    eegnet_path = models_dir / "eegnet_best.pt"
    if eegnet_path.exists():
        sig = prepare_signal(X[epoch_idx:epoch_idx + 1], sfreq, cfg)
        m = EEGNet(n_channels=sig.shape[1], n_times=sig.shape[2]).to(device)
        m.load_state_dict(torch.load(eegnet_path, map_location=device))
        proba = predict_dl(m, sig, device)[0]
        pred_rows.append(("EEGNet (1D)", proba))

    cnn_path = models_dir / "topomap_cnn_best.pt"
    if cnn_path.exists():
        m = LightweightCNN(in_channels=len(names)).to(device)
        m.load_state_dict(torch.load(cnn_path, map_location=device))
        proba = predict_dl(m, topo[None], device)[0]
        pred_rows.append(("Lightweight CNN (Topomap)", proba))
except Exception as e:
    st.warning(f"Model DL belum bisa dimuat: {e}")

if pred_rows:
    for name, proba in pred_rows:
        label = "ASD" if proba[1] >= 0.5 else "TD"
        st.metric(name, f"{label}  (P(ASD)={proba[1]:.2%})")
else:
    st.warning("Belum ada model terlatih. Jalankan `python run_all.py` dulu, "
               "lalu muat ulang halaman ini.")

# ------------------------------------------------- penilaian cepat (subset) ---
st.header("3. Penilaian Cepat pada Subset Data")
st.caption("Menghitung akurasi ketiga model pada epoch yang tampil di demo "
           "(bukan validasi skripsi — data ini hanya contoh).")
if st.button("Hitung akurasi pada subset ini") and pred_rows:
    import torch
    from src.features import tabular_features as _tab_feat
    from src.preprocessing import relative_bandpower as _rel_bp
    from src.utils import predict_dl as _pred
    n_eval = len(X)
    out = {}
    if baseline_path.exists():
        with open(baseline_path, "rb") as f:
            clf = pickle.load(f)
        _lbp = bandpower(bandpass_filter(X, sfreq, cfg["filter_low"],
                                         cfg["filter_high"]),
                         sfreq, band_ranges(cfg))
        _rbp = _rel_bp(bandpass_filter(X, sfreq, cfg["filter_low"],
                                       cfg["filter_high"]),
                       sfreq, band_ranges(cfg))
        _feats = _tab_feat(_lbp, _rbp)
        out["Baseline Klasik (SVM)"] = (clf.predict(_feats) == y_true).mean()
    if eegnet_path.exists():
        import torch as _t
        _sig = prepare_signal(X, sfreq, cfg)
        _m = EEGNet(n_channels=_sig.shape[1], n_times=_sig.shape[2]).to(device)
        _m.load_state_dict(_t.load(eegnet_path, map_location=device))
        out["EEGNet (1D)"] = (_pred(_m, _sig, device).argmax(1) == y_true).mean()
    if cnn_path.exists():
        import torch as _t
        _Xe = topomap_dataset(
            bandpower(bandpass_filter(X, sfreq, cfg["filter_low"],
                                      cfg["filter_high"]),
                      sfreq, band_ranges(cfg)),
            coords, size=cfg["topomap_size"], method=cfg["topomap_method"])
        _m = LightweightCNN(in_channels=len(names)).to(device)
        _m.load_state_dict(_t.load(cnn_path, map_location=device))
        out["Lightweight CNN (Topomap)"] = (
            _pred(_m, _Xe, device).argmax(1) == y_true).mean()
    for k, v in out.items():
        st.write(f"**{k}**: akurasi {v:.1%} pada {n_eval} epoch demo")
    st.info("Angka ini bukan hasil skripsi. Hasil sebenarnya ada di "
            "`results/comparison.md` dengan GroupKFold subject-independent.")

# -------------------------------------------------------------- Grad-CAM ---
st.header("4. Penjelasan Visual (Grad-CAM)")
cnn_path = models_dir / "topomap_cnn_best.pt"
if cnn_path.exists():
    try:
        import torch
        from src.gradcam import GradCAM
        from src.models.lightweight_cnn import LightweightCNN
        from src.utils import get_device
        device = get_device(cfg)
        m = LightweightCNN(in_channels=len(names)).to(device)
        m.load_state_dict(torch.load(cnn_path, map_location=device))
        cam = GradCAM(m, m.last_conv)
        x = torch.as_tensor(topo[None]).to(device)
        cam_map = cam(x)
        # Grad-CAM pada CNN topomap menyorot area spasial; peta yang sama
        # di-overlay ke setiap band agar terlihat band mana yang topomap-nya
        # paling relevan terhadap keputusan model.
        band_score = [float((topo[b] * cam_map).sum()) for b in range(len(names))]
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(names), figsize=(3 * len(names), 3.2))
        for ax, b, name in zip(axes, range(len(names)), names):
            ax.imshow(topo[b], cmap="viridis", vmin=0, vmax=1, origin="lower")
            ax.imshow(cam_map, cmap="jet", alpha=0.55, origin="lower")
            if b == int(np.argmax(band_score)):
                ax.set_title(f"{name} ★", fontsize=10, fontweight="bold")
            else:
                ax.set_title(name, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
        pred_label = "ASD" if m(x).argmax(dim=1).item() == 1 else "TD"
        fig.suptitle(f"Grad-CAM overlay (prediksi: {pred_label})")
        fig.tight_layout()
        st.pyplot(fig)
        st.caption("Area berwarna merah/kuning = area topomap yang paling "
                   "berpengaruh terhadap keputusan model. ★ = band dengan "
                   "skor tumpang-tindih Grad-CAM tertinggi.")
    except Exception as e:
        st.warning(f"Grad-CAM gagal dibuat: {e}")
else:
    st.info("Latih dulu Topomap CNN (`python run_all.py`) untuk melihat Grad-CAM.")
