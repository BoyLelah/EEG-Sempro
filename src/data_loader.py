"""
Loader dataset EEG.

Format file yang diharapkan: .npz dengan isi:
    X          : array (n_epochs, n_channels, n_times), float
    y          : array (n_epochs,), label 0 = TD (tipikal), 1 = ASD
    subject_id : array (n_epochs,), id subjek (string/int) — WAJIB untuk
                 validasi subject-independent
    sfreq      : (opsional) sampling rate dalam Hz
    ch_names   : (opsional) daftar nama kanal

Lihat data/README.md untuk cara menyiapkan file ini dari data mentahmu.
"""

import numpy as np


def load_dataset(path):
    """Muat dataset .npz. Mengembalikan dict berisi X, y, subject_id, sfreq, ch_names."""
    data = np.load(path, allow_pickle=True)
    if "X" not in data or "y" not in data:
        raise ValueError(
            f"File {path} harus berisi kunci 'X' dan 'y'. "
            f"Kunci yang ada: {list(data.keys())}"
        )
    X = np.asarray(data["X"], dtype=np.float32)
    y = np.asarray(data["y"]).astype(int).ravel()
    n_epochs = X.shape[0]

    if "subject_id" in data:
        subject_id = np.asarray(data["subject_id"]).ravel()
    else:
        # Tanpa subject_id, validasi subject-independent TIDAK mungkin.
        # Fallback: anggap tiap epoch subjek berbeda (TIDAK disarankan!).
        print("[peringatan] 'subject_id' tidak ada di file — semua epoch "
              "dianggap subjek berbeda. Tambahkan subject_id agar validasi "
              "subject-independent benar!")
        subject_id = np.arange(n_epochs)

    sfreq = float(data["sfreq"]) if "sfreq" in data else None
    ch_names = list(data["ch_names"]) if "ch_names" in data else None

    assert X.shape[0] == y.shape[0] == subject_id.shape[0], \
        "Panjang X, y, dan subject_id tidak sama"
    assert set(np.unique(y)) <= {0, 1}, \
        f"Label harus biner 0/1, dapat {np.unique(y)}"

    print(f"Dataset dimuat dari {path}")
    print(f"  X: {X.shape} (epoch, kanal, waktu) | "
          f"subjek unik: {len(np.unique(subject_id))} | "
          f"ASD: {(y == 1).sum()} epoch, TD: {(y == 0).sum()} epoch")
    return {
        "X": X, "y": y, "subject_id": subject_id,
        "sfreq": sfreq, "ch_names": ch_names,
    }
