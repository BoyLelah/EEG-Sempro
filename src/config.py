"""Loader konfigurasi dari config.yaml (dengan default aman bila file absen)."""

from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

DEFAULTS = {
    "data_path": "data/eeg_dataset.npz",
    "results_dir": "results",
    "models_dir": "results/models",
    "figures_dir": "results/figures",
    "sfreq": 128,
    "filter_low": 0.5,
    "filter_high": 45.0,
    "epoch_seconds": 4.0,
    "bands": {
        "delta": [0.5, 4.0],
        "theta": [4.0, 8.0],
        "alpha": [8.0, 13.0],
        "beta": [13.0, 30.0],
        "low_gamma": [30.0, 45.0],
    },
    "topomap_size": 64,
    "topomap_method": "thin_plate_spline",
    "n_splits": 5,
    "random_state": 42,
    "dl_epochs": 60,
    "dl_batch_size": 32,
    "dl_lr": 0.001,
    "dl_weight_decay": 0.001,
    "dl_early_stopping": 15,
    "dl_min_epochs": 35,
    "dl_label_smoothing": 0.05,
    "eegnet_dropout": 0.3,
    "device": "auto",
}


def load_config(path=None):
    cfg = dict(DEFAULTS)
    root = Path(__file__).resolve().parent.parent
    p = Path(path) if path else root / "config.yaml"
    if yaml is None:
        print("[Peringatan] PyYAML tidak terpasang — config.yaml DIABAIKAN, "
              "memakai nilai default. Install: pip install pyyaml")
    elif not p.exists():
        print(f"[Peringatan] {p} tidak ditemukan — memakai nilai default.")
    else:
        with open(p) as f:
            user = yaml.safe_load(f) or {}
        cfg.update(user)
    # Path absolut agar aman dijalankan dari folder mana pun
    for key in ("data_path", "results_dir", "models_dir", "figures_dir"):
        cfg[key] = str(root / cfg[key]) if not Path(cfg[key]).is_absolute() else cfg[key]
    return cfg


def band_names(cfg):
    return list(cfg["bands"].keys())


def band_ranges(cfg):
    return [tuple(cfg["bands"][b]) for b in band_names(cfg)]
