"""
Ekstraksi fitur multimodal dari dataset SFARI_EEG (ds006780).

Dataset ini hanya EEG pada sisi perekaman, TETAPI menyimpan tiga sumber
informasi yang berbeda jenis dan dapat difusikan:

  1. EEG resting state  -> fitur spektral (bandpower) per kanal
  2. EEG wajah (FAST)   -> fitur respons terhadap wajah vs objek
  3. Sinyal mata        -> fitur okular diturunkan dari kanal frontal EEG

Poin penting: sumber 2 dan 3 TIDAK memerlukan unduh berkas BDF berukuran
besar. Cukup berkas `_events.tsv` (37 KB) dan `_channels.tsv`. Untuk 134
berkas, totalnya hanya ~29 MB.

Modul ini menyediakan:
    ekstrak_fitur_wajah(path_events)   -> dict fitur perilaku wajah
    ekstrak_fitur_mata(X, sfreq, ...)  -> dict fitur okular dari EEG frontal
    gabung_fitur(...)                  -> vektor gabungan untuk klasifikasi
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# 1. Fitur perilaku dari paradigma wajah (FAST)
# ---------------------------------------------------------------------------

# Kategori stimulus pada FAST (lihat README dataset):
#   21 Face_upright, 22 Face_inverted, 121 Face_upright_shadow,
#   122 Face_inverted_shadow, 31 Object_upright, 32 Object_inverted,
#   131 Object_upright_shadow, 132 Object_inverted_shadow, 1 Response_button
_STIM_WAJAH = ("Face_upright", "Face_inverted")
_STIM_OBJEK = ("Object_upright", "Object_inverted")
_TARGET = ("shadow",)  # stimulus sasaran (peserta menekan tombol)


def _baca_events(path: str) -> List[dict]:
    """Baca events.tsv menjadi list dict (BOM-safe)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def ekstrak_fitur_wajah(path_events: str) -> Optional[Dict[str, float]]:
    """Ambil fitur perilaku dari satu berkas `_task-FAST_*_events.tsv`.

    Fitur yang dihasilkan (semuanya angka, siap masuk model):

    rt_median_ms      : median waktu reaksi terhadap target (ms)
    rt_mean_ms        : rerata waktu reaksi (ms)
    rt_sd_ms          : simpangan baku waktu reaksi
    akurasi           : proporsi target yang direspons
    salah_tekan       : respons tanpa target sebelumnya (0..1)
    efek_inversi_ms   : RT(wajah terbalik) - RT(wajah tegak)
                        positif = lebih lambat pada wajah terbalik, yaitu
                        tanda pemrosesan wajah yang khas (efek inversi wajah)
    efek_kategori_ms  : RT(objek) - RT(wajah)
                        positif = wajah diproses lebih cepat daripada objek,
                        yaitu tanda atensi sosial
    n_target          : jumlah target (untuk kendali mutu)

    Mengembalikan None bila berkas tidak berisi cukup target.
    """
    rows = _baca_events(path_events)
    if not rows:
        return None

    # Bangun daftar (jenis_stimulus, onset, is_target)
    stim = []
    for r in rows:
        tt = (r.get("trial_type") or "").strip()
        if not tt or tt == "Response_button":
            continue
        try:
            onset = float(r["onset"])
        except (KeyError, ValueError):
            continue
        stim.append((tt, onset, "shadow" in tt))

    respons = [float(r["onset"]) for r in rows
               if (r.get("trial_type") or "").strip() == "Response_button"]

    # Pasangkan tiap respons dengan stimulus TERAKHIR sebelum respons.
    # Jendela 2 detik cukup: ISI pada FAST 900-1100 ms, sehingga respons
    # yang sah selalu jatuh dalam jendela ini.
    def _pasangkan() -> List[tuple]:
        hasil = []
        for t_resp in respons:
            kandidat = None
            for tt, onset, is_tgt in stim:
                if onset <= t_resp and (t_resp - onset) <= 2.0:
                    if kandidat is None or onset > kandidat[1]:
                        kandidat = (tt, onset, is_tgt)
            if kandidat is not None:
                hasil.append((kandidat[0], t_resp - kandidat[1], kandidat[2]))
        return hasil

    pasangan = _pasangkan()
    target_ada = [s for s in stim if s[2]]
    if not target_ada:
        return None

    # PENTING: pada FAST peserta HANYA menekan tombol untuk stimulus shadow
    # (tugas deteksi). Jadi seluruh perbandingan RT harus memakai stimulus
    # shadow; respons pada stimulus non-shadow dihitung sebagai salah tekan.
    rt_wajah_tegak, rt_wajah_terbalik, rt_objek = [], [], []
    for tt, dt, is_tgt in pasangan:
        if not is_tgt:
            continue
        if tt == "Face_upright_shadow":
            rt_wajah_tegak.append(dt)
        elif tt == "Face_inverted_shadow":
            rt_wajah_terbalik.append(dt)
        elif tt in ("Object_upright_shadow", "Object_inverted_shadow"):
            rt_objek.append(dt)

    semua_rt = [dt for _, dt, is_tgt in pasangan if is_tgt]
    if not semua_rt:
        return None

    # Akurasi: target yang benar-benar direspons
    target_direspons = sum(1 for _, _, is_tgt in pasangan if is_tgt)
    akurasi = target_direspons / len(target_ada)

    # Salah tekan: respons yang tidak didahului target
    salah = sum(1 for _, _, is_tgt in pasangan if not is_tgt)
    salah_tekan = salah / max(len(pasangan), 1)

    def _selisih(a: List[float], b: List[float]) -> float:
        if len(a) < 3 or len(b) < 3:
            return float("nan")
        return (float(np.median(a)) - float(np.median(b))) * 1000.0

    return {
        "rt_median_ms": float(np.median(semua_rt)) * 1000.0,
        "rt_mean_ms": float(np.mean(semua_rt)) * 1000.0,
        "rt_sd_ms": float(np.std(semua_rt)) * 1000.0,
        "akurasi": akurasi,
        "salah_tekan": salah_tekan,
        # Efek inversi wajah: positif = wajah terbalik lebih lambat dideteksi.
        "efek_inversi_ms": _selisih(rt_wajah_terbalik, rt_wajah_tegak),
        # Efek kategori: positif = wajah lebih cepat dideteksi daripada objek
        # (penanda atensi sosial).
        "efek_kategori_ms": _selisih(rt_objek, rt_wajah_tegak),
        "n_target": float(len(target_ada)),
    }


# ---------------------------------------------------------------------------
# 2. Fitur okular (mata) dari kanal frontal EEG
# ---------------------------------------------------------------------------
#
# Dataset TIDAK menyediakan kanal EOG khusus (EOGChannelCount = 0). Namun
# gerakan mata dan kedipan tetap terekam di elektroda frontal:
#   Fp1, Fp2, AF7, AF3, AFz, AF4, AF8, F7, F8
# dengan amplitudo jauh lebih besar daripada aktivitas kortikal.
#
# Ini pendekatan yang lazim dan sah, tetapi harus ditulis apa adanya di
# Bab 3: "fitur okular diturunkan dari kanal frontal EEG, bukan dari
# elektroda EOG khusus".

KANAL_FRONTAL = ("Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F8")


def _indeks_kanal(ch_names, kandidat=KANAL_FRONTAL) -> List[int]:
    """Indeks kanal frontal yang tersedia, dicocokkan tanpa peka huruf besar."""
    peta = {str(c).strip().lower(): i for i, c in enumerate(ch_names)}
    return [peta[c.lower()] for c in kandidat if c.lower() in peta]


def ekstrak_fitur_mata(
    X: np.ndarray,
    sfreq: float = 128.0,
    ch_names: Optional[List[str]] = None,
    ambang_kedip_uv: float = 100.0,
) -> Optional[Dict[str, float]]:
    """Ambil fitur okular dari sinyal EEG frontal.

    Parameter
    ---------
    X : array (n_epochs, n_channels, n_times) atau (n_channels, n_times)
        Sinyal EEG yang sudah difilter (satuan µV).
    sfreq : frekuensi sampling (Hz)
    ch_names : nama kanal; bila None dipakai 64 kanal BioSemi baku
    ambang_kedip_uv : ambang amplitudo untuk menghitung kedipan (µV)

    Fitur yang dihasilkan:
        kedip_per_menit  : laju kedipan (penanda kewaspadaan/arousal)
        kedip_median_uv  : amplitudo median puncak kedipan
        std_frontal_uv   : simpangan baku rata-rata kanal frontal
        asimetri_mata    : (Fp2-Fp1)/(|Fp2|+|Fp1|) rerata
                           penanda lateralisasi mata
        rasio_frontal    : energi frontal / energi seluruh kanal
                           penanda dominasi artefak mata
    """
    if ch_names is None:
        from .channels import CHANNELS_64  # impor lambat, hindari siklus
        ch_names = CHANNELS_64

    X = np.asarray(X, dtype=np.float64)
    dua_dimensi = X.ndim == 2
    if dua_dimensi:
        X = X[None, ...]
    if X.ndim != 3:
        return None

    idx = _indeks_kanal(ch_names)
    if len(idx) < 2:
        return None
    frontal = X[:, idx, :]                       # (n_ep, n_frontal, n_t)

    # --- kedipan: puncak yang melewati ambang -------------------------------
    # Rata-ratakan Fp1 & Fp2 lebih dulu agar keputusan kedipan lebih stabil
    peta = {str(c).strip().lower(): i for i, c in enumerate(ch_names)}
    pasangan_fp = [peta[c] for c in ("fp1", "fp2") if c in peta]
    if pasangan_fp:
        sinyal_mata = X[:, pasangan_fp, :].mean(axis=1)   # (n_ep, n_t)
    else:
        sinyal_mata = frontal.mean(axis=1)

    # Kedipan dideteksi sebagai PUNCAK LOKAL yang menonjol, bukan sekadar
    # sampel di atas ambang. Pendekatan ambang sederhana gagal pada latar
    # beramplitudo tinggi: sinyal berayun melewati ambang berkali-kali dan
    # terhitung sebagai ratusan "kedipan" palsu (terukur 620/menit).
    #
    # Syarat sebuah puncak dianggap kedipan:
    #   1. |amplitudo| > ambang_kedip_uv
    #   2. merupakan maksimum lokal dalam jendela +-200 ms
    #   3. berjarak >= 250 ms dari kedipan sebelumnya (fisiologis)
    jarak_min = max(1, int(round(0.25 * sfreq)))
    jendela = max(1, int(round(0.20 * sfreq)))

    n_kedip = 0
    puncak = []
    for ep in sinyal_mata:
        a = np.abs(ep)
        if a.max() <= ambang_kedip_uv:
            continue
        # kandidat: maksimum lokal dalam jendela
        kandidat = []
        for t in range(jendela, len(a) - jendela):
            if a[t] <= ambang_kedip_uv:
                continue
            if a[t] == a[t - jendela:t + jendela + 1].max():
                kandidat.append(t)
        if not kandidat:
            continue
        kandidat = np.asarray(kandidat)
        # satukan kandidat yang berdekatan
        dipakai = [int(kandidat[0])]
        for t in kandidat[1:]:
            if t - dipakai[-1] >= jarak_min:
                dipakai.append(int(t))
        n_kedip += len(dipakai)
        puncak.extend(float(a[t]) for t in dipakai)

    durasi_menit = (X.shape[0] * X.shape[2]) / max(sfreq, 1e-9) / 60.0
    laju = n_kedip / durasi_menit if durasi_menit > 0 else float("nan")
    med_puncak = float(np.median(puncak)) if puncak else 0.0

    # --- statistik frontal --------------------------------------------------
    std_frontal = float(np.mean(np.std(frontal, axis=(0, 2))))

    if len(pasangan_fp) == 2:
        fp1 = X[:, pasangan_fp[0], :]
        fp2 = X[:, pasangan_fp[1], :]
        num = np.mean(np.abs(fp2)) - np.mean(np.abs(fp1))
        den = np.mean(np.abs(fp2)) + np.mean(np.abs(fp1)) + 1e-12
        asimetri = float(num / den)
    else:
        asimetri = float("nan")

    energi_frontal = float(np.mean(frontal ** 2))
    energi_semua = float(np.mean(X ** 2)) + 1e-12
    rasio = energi_frontal / energi_semua

    return {
        "kedip_per_menit": float(laju),
        "kedip_median_uv": med_puncak,
        "std_frontal_uv": std_frontal,
        "asimetri_mata": asimetri,
        "rasio_frontal": float(rasio),
    }


# ---------------------------------------------------------------------------
# 3. Penggabungan fitur antar-modalitas
# ---------------------------------------------------------------------------

URUTAN_FITUR_WAJAH = ["rt_median_ms", "rt_mean_ms", "rt_sd_ms", "akurasi",
                      "salah_tekan", "efek_inversi_ms", "efek_kategori_ms"]
URUTAN_FITUR_MATA = ["kedip_per_menit", "kedip_median_uv", "std_frontal_uv",
                     "asimetri_mata", "rasio_frontal"]


def vektor(d: Optional[Dict[str, float]], urutan: List[str]) -> np.ndarray:
    """Ubah dict fitur menjadi vektor sesuai urutan tetap.

    Nilai yang hilang diisi NaN; pemanggil yang menentukan cara
    menanganinya (imputasi median), bukan disamarkan menjadi nol.
    """
    if not d:
        return np.full(len(urutan), np.nan, dtype=np.float32)
    return np.array([d.get(k, np.nan) for k in urutan], dtype=np.float32)


def gabung_fitur(
    fitur_eeg: np.ndarray,
    fitur_wajah: Optional[Dict[str, float]] = None,
    fitur_mata: Optional[Dict[str, float]] = None,
    bobot: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Gabungkan fitur EEG (2D: n_subjek x n_fitur) dengan fitur lain.

    Fitur non-EEG di-standarkan (z-score) lebih dulu agar skalanya tidak
    kalah/unggul hanya karena satuan berbeda (ms vs µV vs pangkat).
    """
    bobot = bobot or {}
    bagian = [np.asarray(fitur_eeg, dtype=np.float32)]
    for d, urutan, kunci in (
        (fitur_wajah, URUTAN_FITUR_WAJAH, "wajah"),
        (fitur_mata, URUTAN_FITUR_MATA, "mata"),
    ):
        if d is None:
            continue
        v = vektor(d, urutan)
        v = np.nan_to_num(v, nan=0.0)
        sd = float(np.nanstd(v))
        if sd > 1e-9:
            v = (v - float(np.nanmean(v))) / sd
        bagian.append(v * float(bobot.get(kunci, 1.0)))
    return np.concatenate(bagian).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Pengumpulan massal dari folder BIDS
# ---------------------------------------------------------------------------

def kumpulkan_fitur_wajah(bids_dir: str) -> Dict[str, Dict[str, float]]:
    """Kumpulkan fitur wajah untuk semua subjek dari `_task-FAST_*_events.tsv`.

    Hasil: {participant_id: {nama_fitur: nilai}} — dirata-ratakan bila
    subjek punya beberapa run.
    """
    per_subjek: Dict[str, List[Dict[str, float]]] = {}
    for akar, _, berkas in os.walk(bids_dir):
        for nama in berkas:
            if "task-FAST" not in nama or not nama.endswith("_events.tsv"):
                continue
            sub = nama.split("_")[0]
            fitur = ekstrak_fitur_wajah(os.path.join(akar, nama))
            if fitur:
                per_subjek.setdefault(sub, []).append(fitur)

    hasil: Dict[str, Dict[str, float]] = {}
    for sub, daftar in per_subjek.items():
        gab = {}
        for k in daftar[0]:
            nilai = [d[k] for d in daftar if k in d and np.isfinite(d[k])]
            gab[k] = float(np.mean(nilai)) if nilai else float("nan")
        hasil[sub] = gab
    return hasil
