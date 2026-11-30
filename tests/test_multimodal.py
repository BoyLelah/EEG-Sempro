"""
Uji regresi untuk jalur multimodal.

Jalankan:
    python -m pytest tests/test_multimodal.py -q
atau tanpa pytest:
    python tests/test_multimodal.py

Setiap uji mengunci satu bug yang pernah terjadi, sehingga tidak muncul lagi.
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.channels import CHANNELS_64
from src.multimodal import (URUTAN_FITUR_MATA, URUTAN_FITUR_WAJAH,
                            ekstrak_fitur_mata, ekstrak_fitur_wajah, vektor)


# ---------------------------------------------------------------------------
# Pembuat data uji
# ---------------------------------------------------------------------------

def _tulis_events(isi: list) -> str:
    """Tulis berkas events.tsv sementara. isi = [(onset, trial_type)]."""
    f = tempfile.NamedTemporaryFile("w", suffix="_events.tsv",
                                    delete=False, encoding="utf-8")
    f.write("onset\tduration\ttrial_type\tvalue\tsample\n")
    for onset, tt in isi:
        f.write(f"{onset}\t0.0\t{tt}\t1\t0\n")
    f.close()
    return f.name


def _events_fast_realistis() -> list:
    """Tiru struktur FAST: stimulus + respons hanya pada shadow."""
    ev, t = [], 0.5
    for i in range(40):
        shadow = i % 3 == 0
        kategori = "Face" if i % 2 == 0 else "Object"
        tegak = i % 4 < 2
        nama = f"{kategori}_{'upright' if tegak else 'inverted'}"
        if shadow:
            nama += "_shadow"
        ev.append((t, nama))
        if shadow:
            ev.append((t + 0.45, "Response_button"))
        t += 1.5
    return ev


# ---------------------------------------------------------------------------
# Uji: fitur wajah
# ---------------------------------------------------------------------------

def test_fitur_wajah_terisi_tidak_nan():
    """BUG: dulu efek_inversi/efek_kategori selalu NaN karena respons
    dipasangkan ke stimulus non-shadow."""
    path = _tulis_events(_events_fast_realistis())
    try:
        d = ekstrak_fitur_wajah(path)
    finally:
        os.unlink(path)
    assert d is not None, "fitur wajah tidak terbentuk"
    for k in URUTAN_FITUR_WAJAH:
        assert k in d, f"fitur {k} hilang"
    # efek_inversi & efek_kategori harus berupa angka
    assert np.isfinite(d["efek_inversi_ms"]), "efek_inversi masih NaN"
    assert np.isfinite(d["efek_kategori_ms"]), "efek_kategori masih NaN"
    assert 0.0 <= d["akurasi"] <= 1.0


def test_fitur_wajah_akurasi_masuk_akal():
    path = _tulis_events(_events_fast_realistis())
    try:
        d = ekstrak_fitur_wajah(path)
    finally:
        os.unlink(path)
    # semua target direspons -> akurasi 1,0
    assert d["akurasi"] > 0.9
    assert d["rt_median_ms"] > 100, "RT tidak masuk akal"


def test_fitur_wajah_tanpa_target_mengembalikan_none():
    """Berkas tanpa stimulus shadow -> tidak bisa dihitung."""
    path = _tulis_events([(1.0, "Face_upright"), (2.0, "Object_upright")])
    try:
        d = ekstrak_fitur_wajah(path)
    finally:
        os.unlink(path)
    assert d is None


# ---------------------------------------------------------------------------
# Uji: fitur mata
# ---------------------------------------------------------------------------

def _sinyal_dengan_kedipan(amp: float = 200.0, latar: float = 20.0,
                           n_epoch: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, latar, (n_epoch, 64, 512)).astype(np.float32)
    fp1, fp2 = CHANNELS_64.index("Fp1"), CHANNELS_64.index("Fp2")
    for ep in range(n_epoch):
        pos = rng.integers(40, 440)
        X[ep, fp1, pos:pos + 20] += amp
        X[ep, fp2, pos:pos + 20] += amp
    return X


def test_kedipan_terdeteksi():
    f = ekstrak_fitur_mata(_sinyal_dengan_kedipan(), 512.0, CHANNELS_64)
    assert f is not None
    assert f["kedip_per_menit"] > 5, "kedipan nyata tidak terdeteksi"


def test_tanpa_kedipan_nol():
    rng = np.random.default_rng(3)
    X = rng.normal(0, 20, (10, 64, 512)).astype(np.float32)
    f = ekstrak_fitur_mata(X, 512.0, CHANNELS_64)
    assert f["kedip_per_menit"] == 0.0


def test_kedipan_tidak_dihitung_berlebihan():
    """BUG: detektor ambang sederhana menghitung 620 kedip/menit pada latar
    beramplitudo tinggi. Laju fisiologis wajar < 150/menit."""
    for latar, amp in ((20, 150), (40, 250), (60, 400), (80, 500)):
        f = ekstrak_fitur_mata(_sinyal_dengan_kedipan(amp, latar),
                               512.0, CHANNELS_64)
        assert f["kedip_per_menit"] < 150, (
            f"latar {latar} uV menghasilkan {f['kedip_per_menit']:.0f} "
            f"kedip/menit — mustahil secara fisiologis")


def test_semua_fitur_mata_ada():
    f = ekstrak_fitur_mata(_sinyal_dengan_kedipan(), 512.0, CHANNELS_64)
    for k in URUTAN_FITUR_MATA:
        assert k in f, f"fitur {k} hilang"


def test_vektor_nan_untuk_yang_hilang():
    v = vektor({"akurasi": 0.9}, URUTAN_FITUR_WAJAH)
    assert v.shape == (len(URUTAN_FITUR_WAJAH),)
    assert np.isnan(v).sum() == len(URUTAN_FITUR_WAJAH) - 1


# ---------------------------------------------------------------------------
# Uji: fusi
# ---------------------------------------------------------------------------

def test_fusi_tidak_bocor_pada_data_acak():
    """BUG: n_splits dibatasi jumlah kelas -> fold satu kelas -> BA 0,025.
    Dengan perbaikan, data acak harus mendekati 0.5."""
    from src.multimodal_fusion import jalankan

    rng = np.random.default_rng(11)
    n_sub = 40
    subs = [f"sub-{5000 + i}" for i in range(n_sub)]
    y_sub = np.array([i % 2 for i in range(n_sub)])
    X = rng.normal(0, 5, (n_sub * 10, 64, 512)).astype(np.float32)
    data = {
        "X": X, "y": np.repeat(y_sub, 10),
        "subject_id": np.repeat(subs, 10),
        "sfreq": 128.0, "ch_names": CHANNELS_64, "X_bandpower": None,
    }
    fw = {s: {k: float(rng.normal()) for k in URUTAN_FITUR_WAJAH} for s in subs}
    fm = {s: {k: float(rng.normal()) for k in URUTAN_FITUR_MATA} for s in subs}

    cfg = {
        "n_splits": 5, "random_state": 42, "data_path": "x",
        "results_dir": tempfile.mkdtemp(),
        "bands": {"delta": [0.5, 4], "theta": [4, 8], "alpha": [8, 13],
                  "beta": [13, 30], "low_gamma": [30, 45]},
        "filter_low": 0.5, "filter_high": 45.0,
        "model_multimodal": ["SVM"],
    }
    hasil = jalankan(cfg, data, fw, fm)
    for nama, v in hasil.items():
        ba = v["balanced_accuracy"]
        assert 0.15 < ba < 0.90, (
            f"{nama}: BA = {ba:.3f} pada data acak — di luar rentang wajar "
            f"(0,15-0,90), tanda ada kebocoran atau bug fold")


def test_id_tidak_cocok_diberi_peringatan():
    """BUG: bila ID data tidak cocok dengan tabel fitur, fusi tetap jalan
    dengan nilai nol dan hasilnya menyesatkan tanpa peringatan."""
    import io
    import contextlib

    from src.multimodal_fusion import _fitur_per_subjek

    subs = np.array(["sub-00", "sub-01", "sub-02"] * 5)
    y = np.repeat([0, 1, 0], 5)
    Xbp = np.random.default_rng(0).normal(size=(15, 640)).astype(np.float32)
    tabel = {"sub-10003": {k: 1.0 for k in URUTAN_FITUR_WAJAH}}

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _fitur_per_subjek(y, subs, Xbp, tabel, {}, "")
    keluaran = buf.getvalue()
    assert "PERINGATAN" in keluaran, "tidak ada peringatan saat ID tidak cocok"
    assert "0 subjek cocok" in keluaran


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    gagal = 0
    total = 0
    for nama, fn in sorted(globals().items()):
        if not nama.startswith("test_") or not callable(fn):
            continue
        total += 1
        try:
            fn()
            print(f"  LULUS  {nama}")
        except AssertionError as e:
            gagal += 1
            print(f"  GAGAL  {nama}: {e}")
        except Exception as e:
            gagal += 1
            print(f"  GALAT  {nama}: {type(e).__name__}: {e}")
    print(f"\n{total - gagal}/{total} uji lulus")
    sys.exit(1 if gagal else 0)
