# MASTER PROMPT — Proyek EEG-ASD (Klasifikasi ASD vs TD)

> **Cara pakai dokumen ini.** Tempelkan seluruh isi dokumen ini sebagai pesan
> pertama ke agen AI mana pun (Claude, ChatGPT, Gemini, Cursor, Copilot,
> maupun agen di Arena). Setelah itu Anda bisa langsung memberi perintah
> singkat seperti "lanjutkan", "perbaiki X", atau "buatkan Bab 4", dan agen
> sudah punya seluruh konteks yang dibutuhkan.
>
> **Aturan untuk agen:** baca bagian 16 lebih dulu (larangan keras) sebelum
> mengubah apa pun. Jangan pernah mengarang angka. Jangan pernah menulis
> metrik sintetis sebagai temuan ilmiah.

---

## 1. Identitas proyek

| Item | Nilai |
|---|---|
| Nama | **EEG-Sempro** |
| Repositori | `github.com/BoyLelah/EEG-Sempro` |
| Branch kerja | `main` |
| Tujuan | Skripsi S1: klasifikasi **Autism Spectrum Disorder (ASD)** vs **Typically Developing (TD)** dari sinyal EEG |
| Pendekatan | Bandpower + model klasik **dan** deep learning (EEGNet, Lightweight CNN topomap), dengan **perbandingan performa DAN efisiensi** |
| Validasi | **GroupKFold berbasis `subject_id`** — subjek uji tidak boleh muncul di data latih |
| Dataset target | **SFARI_EEG `ds006780`** di OpenNeuro (CC0) |
| Jumlah berkas repo | 62 berkas, ± 11.345 baris |
| Ukuran repo tanpa data | ± 5 MB |

---

## 2. Kondisi saat ini (status jujur)

### 2.1 Yang SUDAH selesai dan teruji

| Komponen | Status |
|---|---|
| Pipeline sintetis end-to-end | ✅ `run_all.py` selesai tanpa galat |
| Baseline bandpower + SVM/LightGBM | ✅ jalan, 5/5 fold valid |
| EEGNet (sinyal mentah 1D) | ✅ jalan |
| Lightweight CNN (topomap multi-frekuensi) | ✅ jalan |
| Grad-CAM pada topomap | ✅ jalan |
| Evaluasi anti-leakage | ✅ `check_leakage` → AMAN |
| Aplikasi demo Streamlit | ✅ `app.py` |
| Laporan HTML + PDF otomatis | ✅ `report.html`, `report.pdf` |
| Unduh dataset ds006780 | ✅ dengan subset & cek ruang |
| Jalur Google Colab satu perintah | ✅ `colab_run.py` + notebook 20 sel |
| Fusi multimodal (wajah + mata) | ✅ 10/10 uji regresi lulus |
| Dokumen Bab 3 & Bab 4 | ✅ `docs/BAB3_METODOLOGI.md`, `docs/BAB4_HASIL.md` |

### 2.2 Yang BELUM selesai

| Kekurangan | Dampak |
|---|---|
| **Data EEG asli belum masuk repo** | `data/eeg_dataset.npz` masih **sintetis** (500 epoch, 20 subjek) |
| **Bab 1, 2, 5 belum ada** | Baru Bab 3 & 4 |
| **Metrik Bab 4 masih sintetis** | Harus diganti setelah data asli dilatih |
| Verifikasi pada BDF asli | Diblokir dari sandbox pengembangan; **bisa** dijalankan di Colab |

### 2.3 Metrik yang ADA SAAT INI — **SINTETIS, JANGAN DIPAKAI**

Diambil dari `results/comparison.csv` pada data sintetis:

| Model | Balanced Accuracy | ROC-AUC | Parameter | Ukuran | Inferensi |
|---|---|---|---|---|---|
| SVM (RBF) | 0,966 ± 0,014 | 0,998 | — | — | 4,8 ms |
| LightGBM | 0,932 ± 0,019 | 0,984 | — | — | 1,2 ms |
| EEGNet | 0,667 ± 0,170 | 0,568 | 2.642 | 0,02 MB | 98,9 ms |
| Lightweight CNN (Topomap) | 0,547 ± 0,403 | 0,381 | 61.106 | 0,24 MB | 31,7 ms |

> **Peringatan keras.** Angka di atas berasal dari data sintetis yang dibuat
> agar mudah dipisahkan. **Tidak boleh** masuk Bab 4 sebagai temuan. Setelah
> data asli dilatih, tabel ini harus diganti seluruhnya.

---

## 3. Dataset: apa yang nyata dan apa yang tidak

### 3.1 Fakta dataset `ds006780`

| Aspek | Nilai |
|---|---|
| Nama | SFARI_EEG multi-paradigm dataset (Raw) |
| DOI | `10.18112/openneuro.ds006780.v1.0.0` |
| Lisensi | **CC0** (boleh dipakai bebas) |
| Perangkat | BioSemi ActiveTwo, **64 kanal** |
| Sampling | 512 Hz |
| Jaringan | 60 Hz (Amerika Utara) → notch 60 Hz |
| Format | BIDS 1.10.1, **raw tanpa praproses** |
| Peserta | 136 baris: **TD 41, ASD 66, SIBLING 28, NAN 1** |
| Usia | 8–13 tahun |

### 3.2 Susunan kanal per berkas (73 kanal)

| Jenis | Jumlah | Nama |
|---|---|---|
| EEG | **64** | Fp1 … O2 (BioSemi64) |
| EXG (EMG) | **8** | `EXG1`–`EXG8` |
| Trigger | **1** | `Status` |

> **Jebakan yang pernah menggigit.** BDF menandai `EXG1`–`EXG8` sebagai
> `eeg`, sehingga `pick("eeg")` menghasilkan **72** kanal, bukan 64.
> Amplitudonya ± 768 µV sehingga **menolak semua epoch**. Selalu saring
> berdasarkan awalan nama kanal, jangan berdasarkan tipe.

### 3.3 Tujuh paradigma (modalitas perekaman hanya EEG)

| Paradigma | Subjek | Yang diukur | Format |
|---|---|---|---|
| `Restingstate` | **131** | osilasi spontan, mata terbuka | BDF |
| `FAST` | 131 | atensi sosial: wajah vs objek | BDF |
| `IC` | 127 | kontur ilusi Kanizsa | BDF |
| `motor` | 124 | berjalan/berdiri treadmill | **BrainVision** |
| `ASSR` | 123 | auditory steady-state 27/40 Hz | BDF |
| `AVSRT` | 121 | waktu reaksi audio–visual | BDF |
| `Beepflash` | 119 | peralihan atensi antar-modalitas | BDF |

**82 dari 103** subjek punya ketujuh paradigma.

> **Ketidaksesuaian README resmi.** README menulis "7 paradigma" tetapi
> daftar rinciannya mencantumkan `Beepflash` **dua kali**. Sebut 7 paradigma
> dan rujuk nama task-nya; jangan salin daftar rincian README mentah.

### 3.4 Ukuran unduhan terukur (BUKAN perkiraan)

| Subset | Isi | Ukuran | Subjek terpakai |
|---|---|---|---|
| `rest1` | run-01 | 0,95 GB | 103 |
| `rest2` | run-01 & 02 | 1,85 GB | 103 |
| `rest3` | run-01–03 | 2,70 GB | 103 |
| `rest` | semua run | 4,91 GB | 103 (+26 saudara) |

686 berkas BDF × 7,08 MB = 4,86 GB. Satu run = 63 detik = **15 epoch**.
Dua run = 30 epoch/subjek.

**Subjek terpakai: 103 (ASD 63 | TD 40)**. Sibling 26 + 1 NaN dikecualikan.

### 3.5 Modalitas tambahan (untuk fusi)

Dataset **hanya merekam EEG**. Tidak ada MRI, fNIRS, PET, maupun
eye-tracker. `EOGChannelCount = 0`.

| # | Modalitas | Sumber | Ukuran |
|---|---|---|---|
| 1 | EEG (bandpower) | `task-Restingstate` BDF | 1,9 GB |
| 2 | **Perilaku wajah** | `task-FAST_*_events.tsv` | **37 MB total** |
| 3 | **Sinyal okular** | 9 kanal frontal EEG | sudah termasuk |

> **Temuan operasional.** `events.tsv` disimpan **langsung di git**, bukan
> annex. Seluruh data perilaku bisa diambil dengan **satu**
> `git clone --depth 1`: 5.172 berkas, 37,4 MB, **3,5 detik**.

Jadi "multimodal" = **fusi tiga sumber informasi**, bukan tiga perangkat.
Jangan pernah menulis "EEG + MRI".

---

## 4. Peta berkas lengkap (62 berkas)

### 4.1 Akar repositori

| Berkas | Isi & fungsi |
|---|---|
| `README.md` | 289 baris. Pintu masuk: urutan baca dokumen, tautan Colab, ringkasan pipeline |
| `run_all.py` | Orkestrator utama: `--synthetic`, `--skip-dl`, `--data`, `--multimodal-dir`, `--lewati-multimodal`, `--config` |
| `config.yaml` | Seluruh konfigurasi: path, filter, pita frekuensi, topomap, `model_multimodal`, `n_splits`, hyperparameter DL |
| `requirements.txt` | numpy, scipy, scikit-learn, matplotlib, pandas, pyyaml, torch, lightgbm, mne, openneuro-py, streamlit, reportlab, pillow |
| `app.py` | Aplikasi demo Streamlit untuk sidang |
| `setup_env.bat` | Membuat `.venv` + memasang dependensi (Windows) |
| `setup_env.sh` | Sama, untuk Linux/macOS |
| `run.bat` | Menjalankan `run_all.py` di Windows |
| `update.bat` | Pembaru satu klik: `git pull` + pasang dependensi baru |
| `EEG_Sempro_Colab.ipynb` | Notebook 20 sel (11 markdown, 9 kode), badge "Open in Colab", metadata GPU T4 |
| `.gitignore` | Mengecualikan `.venv/`, `results/*`, `data/*.npz`, `data/raw/`, `data/multimodal/`, `__pycache__/` |
| `.gitattributes` | Atribut git |
| `.streamlit/config.toml` | Konfigurasi Streamlit (tema) |

### 4.2 `src/` — pustaka inti (17 berkas)

| Berkas | Baris | Isi & fungsi |
|---|---|---|
| `channels.py` | 117 | `CHANNELS_64` (urutan 64 kanal BioSemi64), `COORDS_64` (koordinat 2D hasil proyeksi MNE), `get_coords(ch_names)`. Ada `assert` jumlah 64 & kecocokan nama–koordinat |
| `config.py` | 66 | `load_config(path)`, `band_names(cfg)`, `band_ranges(cfg)` |
| `data_loader.py` | 70 | `load_dataset(path)` → dict `X, y, subject_id, sfreq, ch_names, X_bandpower`. Memvalidasi bentuk & label ∈ {0,1}. Memperingatkan bila `subject_id` tidak ada |
| `preprocessing.py` | 74 | `bandpass_filter`, `welch_psd`, `bandpower` (log10), `relative_bandpower`, `preprocess(X, sfreq, cfg)` |
| `features.py` | 17 | `tabular_features(log_bp, rel_bp)` → gabungan absolut + relatif, 64×5×2 = **640 fitur** |
| `topomap.py` | 164 | `interpolate_band`, `make_topomap`, `topomap_dataset`, `plot_topomap`, `plot_topomap_with_cam` (interpolasi thin-plate-spline ke grid 64×64) |
| `gradcam.py` | 69 | `class GradCAM` (hook forward/backward), `overlay_cam` |
| `utils.py` | 288 | `compute_metrics`, `summarize_folds`, `count_parameters`, `model_size_mb`, `inference_time_per_subject`, `get_device`, `split_internal_val`, `augment_signal_batch` |
| `evaluate.py` | 148 | `collect_results` → `comparison.csv/.md/.png`, `_plot_efficiency` → `efficiency.png` |
| `train_baseline.py` | 126 | `build_models(random_state)` → `{"SVM (RBF)": Pipeline, "LightGBM": LGBMClassifier}`, `run(cfg, data)` dengan GroupKFold |
| `train_eegnet.py` | 110 | `prepare_signal`, `run` — EEGNet pada sinyal mentah |
| `train_topomap_cnn.py` | 130 | `build_topomaps`, `run`, `_save_example_figures` |
| `multimodal.py` | 366 | `ekstrak_fitur_wajah`, `ekstrak_fitur_mata`, `vektor`, `gabung_fitur`, `kumpulkan_fitur_wajah`, `KANAL_FRONTAL` (9 kanal), `URUTAN_FITUR_WAJAH` (7), `URUTAN_FITUR_MATA` (5) |
| `multimodal_fusion.py` | 294 | `_imputasi_median`, `_standar`, `_fitur_per_subjek`, `jalankan` (4 kondisi × N model), `simpan` |
| `models/eegnet.py` | 65 | `class EEGNet(nn.Module)` — depthwise + separable conv |
| `models/lightweight_cnn.py` | 62 | `class LightweightCNN`, `_Block` — 61.106 parameter |
| `__init__.py` | 0 | Penanda paket Python (kosong) |
| `models/__init__.py` | 0 | Penanda sub-paket Python (kosong) |

> **Nama kunci model penting.** Kuncinya adalah **`"SVM (RBF)"`**, bukan
> `"SVM"`. Memakai `.get("SVM")` akan diam-diam jatuh ke LightGBM.

### 4.3 `scripts/` — alat perintah (17 berkas)

| Berkas | Fungsi & argumen penting |
|---|---|
| `build_dataset.py` | **756 baris, terbesar.** BIDS → `.npz`. 18 argumen: `--bids-dir`, `--single`, `--all`, `--out`, `--meta-out`, `--task` (default `Restingstate`), `--epoch-seconds`, `--target-sfreq`, `--filter-low` (0,5 — **jangan dinaikkan**), `--filter-high`, `--notch` (60), `--reject-uv` (0=mati; untuk EEG anak coba 250–400), `--hp-epoch` (3,0), `--denoise {none,standard,agresif}`, `--audit`, `--max-epoch-per-subjek`, `--limit`, `--seed`, `--verbose`. Dua tahap: epoch dengan high-pass 3 Hz, bandpower dari sinyal broadband 0,5 Hz |
| `download_dataset.py` | **429 baris.** `--subset {test,rest1,rest2,rest3,rest}`, `--target-dir`, `--dataset`, `--dry-run`, `--no-verify`, `--status`, `--hapus-run-diatas N`, `--ya`. `--status` & `--hapus-run` dijalankan **sebelum** cek openneuro sehingga tetap bekerja walau openneuro-py belum terpasang |
| `download_multimodal.py` | **238 baris.** `--ke`, `--cara {auto,clone,api}`, `--limit`, `--ya`. `clone` = 3,5 detik; `api` = cadangan |
| `colab_run.py` | **278 baris.** `--subset`, `--multimodal`, `--target-dir`, `--limit`, `--lewati-unduh`, `--lewati-latih`, `--max-epoch-per-subjek`, `--drive`, `--drive-dir`. Auto-pasang paket yang kurang. ZIP hasil **tanpa** dataset |
| `run_multimodal.py` | **402 baris.** 6 tahap tahan gagal: unduh → fitur wajah → fitur mata → 4 kondisi × 2 model → AUC per fitur → ringkasan |
| `signifikansi_modalitas.py` | Uji permutasi berpasangan 5.000× tingkat subjek. `--data`, `--multimodal-dir`, `--out`, `--permutasi` |
| `significance_test.py` | **252 baris.** DeLong, bootstrap CI, Wilcoxon antar-model |
| `check_dataset.py` | **245 baris.** `--path`, `--splits`, `--expect-channels`. Keluaran: LAYAK / TIDAK LAYAK |
| `check_leakage.py` | `main(path=None)` — verifikasi tidak ada subjek lintas fold |
| `doctor.py` | Diagnosa lingkungan: memastikan memakai `.venv` proyek |
| `inspect_bdf.py` | `--path`, `--all` — periksa BDF hasil unduhan (gerbang kelayakan) |
| `make_montage.py` | Regenerasi `COORDS_64` dari montase MNE BioSemi64 |
| `make_report.py` | Laporan HTML mandiri (gambar ter-embed) |
| `make_pdf.py` | **292 baris.** PDF dari hasil pipeline (reportlab) |
| `tune_eegnet.py` | Uji cepat hyperparameter EEGNet pada 2 fold |
| `test_significance.py` | Uji otomatis DeLong & bootstrap |

### 4.4 `tests/`

| Berkas | Isi |
|---|---|
| `test_multimodal.py` | **231 baris, 10 uji regresi.** Tiap uji mengunci satu bug yang pernah terjadi. Hasil terakhir: **10/10 lulus** |

### 4.5 `docs/` — 11 dokumen

| Berkas | Isi |
|---|---|
| `BAB3_METODOLOGI.md` | **554 baris.** Bab 3 lengkap: dataset, praproses, arsitektur, validasi, tabel modalitas |
| `BAB4_HASIL.md` | **418 baris.** Bab 4: hasil, tabel, pembahasan, batasan (**metrik masih sintetis**) |
| `RENCANA_DATA_ASLI.md` | **479 baris.** Peta jalan 10 langkah mengganti data sintetis |
| `PANDUAN_UNDUH_DATA.md` | **366 baris.** Panduan unduh: tabel ukuran terukur, `--status`, pemulihan Errno 28 |
| `PANDUAN_SETUP_PYTHON.md` | 280 baris. Setup Python dari nol |
| `MULTIMODAL.md` | **252 baris.** Fusi multimodal: fitur, AUC nyata, bug, kalimat siap pakai Bab 3 |
| `MODALITAS_DATASET.md` | Rujukan modalitas & 7 paradigma |
| `KERJAKAN_DI_COLAB.md` | Kerja online tanpa menyimpan data di laptop |
| `DISK_PENUH_SAAT_UNDUH.md` | Pemulihan satu halaman saat disk penuh |
| `CARA_PAKAI_AGEN_DI_LAPTOP.md` | Memakai agen AI di laptop; pemulihan ZIP→git |
| `PANDUAN_SIDANG.md` | Persiapan sidang |

### 4.6 `data/`

| Berkas | Isi |
|---|---|
| `data/README.md` | Format `.npz` yang diharapkan + contoh membuatnya |
| `data/make_synthetic.py` | Pembuat data sintetis |
| `data/eeg_dataset.npz` | **SINTETIS** (500, 64, 512), 20 subjek — **tidak masuk git** |
| `data/raw/ds006780/` | Dataset BIDS — **tidak masuk git** |
| `data/multimodal/` | Data perilaku 37 MB — **tidak masuk git** |

---

## 5. Format dataset `.npz`

| Kunci | Bentuk | Wajib | Keterangan |
|---|---|---|---|
| `X` | `(n_epoch, 64, n_waktu)` | **ya** | Sinyal EEG per epoch, float32, µV |
| `y` | `(n_epoch,)` | **ya** | `0` = TD, `1` = ASD |
| `subject_id` | `(n_epoch,)` | **ya** | ID subjek — tanpa ini validasi subject-independent mustahil |
| `sfreq` | skalar | tidak | Default dari `config.yaml` (128) |
| `ch_names` | list 64 | tidak | Default `CHANNELS_64` |
| `X_bandpower` | `(n_epoch, 64, n_waktu)` | tidak | **SINYAL broadband 0,5 Hz**, bukan fitur. Dipakai agar pita delta utuh |

> **Jebakan.** Kunci `X_bandpower` bisa **ada tetapi bernilai `None`**.
> Selalu cek nilainya, bukan hanya keberadaan kuncinya.

---

## 6. Perintah-perintah penting

### 6.1 Alur utama

```bat
REM 0. siapkan lingkungan (sekali saja)
setup_env.bat

REM 1. cek lingkungan
python -m scripts.doctor

REM 2. uji cepat dengan data sintetis
python run_all.py --synthetic

REM 3. unduh data asli (bertahap, aman untuk disk kecil)
python -m scripts.download_dataset --subset rest1 --status
python -m scripts.download_dataset --subset rest1
python -m scripts.download_dataset --status

REM 4. bangun dataset
python -m scripts.build_dataset --bids-dir data\raw\ds006780

REM 5. periksa kelayakan
python -m scripts.check_dataset --path data\eeg_dataset_asli.npz
python -m scripts.check_leakage data\eeg_dataset_asli.npz

REM 6. latih seluruh model
python run_all.py --data data\eeg_dataset_asli.npz

REM 7. multimodal
python -m scripts.download_multimodal --ke data\multimodal
python -m scripts.run_multimodal --data data\eeg_dataset_asli.npz
python -m scripts.signifikansi_modalitas --data data\eeg_dataset_asli.npz

REM 8. uji regresi
python tests\test_multimodal.py

REM 9. laporan
python -m scripts.make_report
python -m scripts.make_pdf
```

### 6.2 Di Colab (satu perintah)

```python
!python -m scripts.colab_run --subset rest2 --multimodal
```

Waktu: unduh 5–15 menit, bangun 10–25 menit, latih 20–40 menit.
Sesi terputus → jalankan ulang; berkas yang ada dilewati.

---

## 7. Arsitektur model

### 7.1 Baseline 1 — Bandpower + klasik

- Fitur: `tabular_features` = log bandpower absolut + relatif → **640 fitur**
- Model: **SVM (RBF)** dan **LightGBM**
- Validasi: GroupKFold

### 7.2 Baseline 2 — EEGNet (sinyal mentah)

- Input: `(batch, 1, 64, 512)`
- Struktur: depthwise conv → separable conv → klasifikasi
- Parameter: **2.642** | Ukuran: 0,02 MB

### 7.3 Baseline 3 — Lightweight CNN (topomap)

- Input: topomap 5 pita × 64×64
- Struktur: 3 blok konvolusi + dropout 0,4
- Parameter: **61.106** | Ukuran: 0,24 MB
- Dilengkapi **Grad-CAM** untuk interpretabilitas

---

## 8. Rincian `config.yaml`

| Kunci | Nilai | Arti |
|---|---|---|
| `data_path` | `data/eeg_dataset.npz` | Berkas dataset aktif |
| `results_dir` | `results` | Folder keluaran |
| `models_dir` | `results/models` | Model tersimpan |
| `figures_dir` | `results/figures` | Gambar |
| `sfreq` | `128` | Ditimpa dari `.npz` bila ada |
| `filter_low` | **`0.5`** | **JANGAN dinaikkan** — pita delta 0,5–4 Hz dipakai |
| `filter_high` | `45.0` | Batas atas |
| `epoch_seconds` | `4.0` | 512 sampel pada 128 Hz |
| `bands` | delta 0,5–4 · theta 4–8 · alpha 8–13 · beta 13–30 · low_gamma 30–45 | 5 pita |
| `topomap_size` | `64` | Grid citra 64×64 |
| `topomap_method` | `thin_plate_spline` | `linear` / `cubic` juga tersedia |
| `model_multimodal` | `["SVM", "LightGBM"]` | Kosongkan → SVM saja |
| `n_splits` | `5` | GroupKFold |
| `random_state` | `42` | Reproducibility |
| `dl_epochs` | `60` | Epoch maksimum DL |
| `dl_batch_size` | `32` | |
| `dl_lr` | `0.001` | |
| `dl_weight_decay` | `0.001` | |
| `dl_early_stopping` | `15` | Patience |
| `dl_min_epochs` | `35` | Warm-up sebelum boleh berhenti |
| `dl_label_smoothing` | `0.05` | |
| `eegnet_dropout` | `0.3` | |
| `device` | `auto` | `auto` / `cpu` / `cuda` |

---

## 9. Hasil multimodal pada data ASLI (fitur wajah)

Dihitung dari `events.tsv` asli, **101 subjek ASD+TD** (ASD 61, TD 40):

| Fitur | ASD | TD | AUC | Cohen's d |
|---|---|---|---|---|
| **`salah_tekan`** | 0,211 | 0,137 | **0,671** | **+0,43** |
| `rt_sd_ms` | 133,7 | 116,4 | 0,574 | +0,28 |
| `efek_inversi_ms` | 7,37 | 8,66 | 0,536 | −0,04 |
| `rt_median_ms` | 430,7 | 444,5 | 0,535 | −0,15 |
| `akurasi` | 0,935 | 0,938 | 0,524 | −0,03 |
| `efek_kategori_ms` | 18,6 | 19,0 | 0,522 | −0,01 |

**Interpretasi sah:**
- `salah_tekan` (impulsivitas) paling membedakan → konsisten dengan literatur
  inhibisi respons pada ASD.
- `efek_inversi` **tidak mereplikasi** (d = −0,04) → laporkan apa adanya.

---

## 10. Berkas keluaran di `results/`

| Berkas | Isi |
|---|---|
| `comparison.csv` / `.md` / `.png` | Perbandingan 4 model: BA, AUC, F1, parameter, ukuran, waktu inferensi |
| `efficiency.png` | Grafik performa vs efisiensi |
| `baseline_metrics.json` | Metrik SVM & LightGBM per fold |
| `eegnet_metrics.json` | Metrik EEGNet per fold |
| `topomap_cnn_metrics.json` | Metrik Lightweight CNN per fold |
| `*_oof.npz` | Probabilitas out-of-fold per epoch (untuk DeLong) |
| `significance.json` | Uji Wilcoxon, bootstrap CI, DeLong antar-model |
| `multimodal_comparison.csv` / `.md` / `.png` | 4 kondisi × N model |
| `multimodal_features.csv` | AUC + Cohen's d tiap fitur |
| `multimodal_significance.json` / `.md` | Uji permutasi penambahan modalitas |
| `MULTIMODAL_RINGKASAN.md` | Ringkasan otomatis 6 tahap |
| `report.html` | Laporan mandiri (gambar ter-embed) |
| `report.pdf` | Laporan PDF |
| `models/*.pkl`, `models/*.pt` | Model terlatih untuk demo Streamlit |
| `figures/*.png` | Topomap + Grad-CAM contoh |

> Semua isi `results/` **di-ignore git** (`results/*`), kecuali `.gitkeep`.
> Jadi hasil latihan tidak masuk repo — ini disengaja agar repo tetap kecil.

---

## 11. Bug yang pernah terjadi — JANGAN diulang

| # | Bug | Akibat | Perbaikan |
|---|---|---|---|
| 1 | `pick("eeg")` menganggap EXG sebagai EEG | 72 kanal, epoch ditolak semua | Saring berdasarkan awalan nama |
| 2 | `filter_low: 3.0` | Pita delta hilang | Dua tahap: epoch 3 Hz, bandpower 0,5 Hz |
| 3 | `build_models().get("SVM")` | Diam-diam memakai LightGBM | Cari kunci berawalan `SVM` |
| 4 | `n_splits = min(5, n_kelas*2)` | Fold satu kelas, BA = 0,025 | Batasi jumlah **subjek per kelas** |
| 5 | `X_bandpower` ada tapi `None` | `AttributeError` | Cek nilai, bukan kunci |
| 6 | Respons FAST dipasangkan ke non-shadow | `efek_inversi` selalu NaN | Hanya stimulus `*_shadow` |
| 7 | Detektor kedipan pakai ambang | **620 kedip/menit** (mustahil) | Puncak lokal + jarak min 250 ms |
| 8 | ID tidak cocok → fusi nol semua | Hasil menyesatkan tanpa peringatan | Peringatan keras |
| 9 | Uji permutasi dua sisi | p mentok 1,0000 | Uji satu sisi |
| 10 | ZIP hasil menyertakan `.npz` | 106 MB | Kecualikan dataset → 1,2 MB |

---

## 12. Jebakan lingkungan

| Gejala | Arti |
|---|---|
| `Errno 28` | **Disk penuh**, bukan masalah jaringan |
| `No module named scripts.X` | Berkas tidak ada di folder lokal |
| `fatal: not a git repository` | Folder dari ZIP, bukan git → perlu 6 perintah konversi |
| `git pull` di folder ZIP | Gagal — konversi dulu |
| Git branch `master` pada `git init` lama | `git branch -M main` |
| Colab `--drive` di luar Colab | Keluar dengan kode 1 — **memang begitu**, bukan bug |
| Windows cmd | Tidak ada heredoc — tulis berkas, jangan `<<EOF` |
| `raw.githubusercontent.com` | Diblokir dari sandbox pengembangan; pakai `api.github.com/.../contents/` |
| OpenNeuro / S3 / `s3.amazonaws.com` | Diblokir dari sandbox (`HTTP 000`); **bisa** diakses dari Colab |

---

## 13. Konvensi kerja

1. **Selalu** jalankan `check_leakage` sebelum melatih.
2. **Selalu** jalankan `check_dataset` setelah `build_dataset`.
3. **Selalu** jalankan `tests/test_multimodal.py` setelah menyentuh kode multimodal.
4. Ubah kode → uji → commit → PR → merge. **Jangan** push langsung ke `main`.
5. Angka apa pun yang dilaporkan harus dapat dilacak ke berkas di `results/`.
6. Bila sebuah eksperimen gagal, **laporkan gagalnya** — jangan sembunyikan.
7. Setiap commit message menjelaskan **mengapa**, bukan hanya **apa**.

---

## 14. Perintah singkat yang bisa Anda berikan ke agen

Setelah menempelkan dokumen ini, perintah berikut sudah cukup:

| Perintah | Yang akan dikerjakan agen |
|---|---|
| `lanjutkan` | Melanjutkan pekerjaan yang tertunda sesuai bagian 2.2 |
| `buatkan Bab 1` / `Bab 2` / `Bab 5` | Menulis bab yang belum ada |
| `perbaiki X` | Membaca berkas terkait, memperbaiki, menguji |
| `jalankan semua uji` | `tests/test_multimodal.py` + `scripts/test_significance.py` |
| `periksa apakah ada kebocoran` | `check_leakage` + audit fold |
| `perbarui Bab 4 dengan hasil asli` | Membaca `results/` lalu menulis ulang Bab 4 |
| `jelaskan file X` | Membaca berkas itu dan menjelaskan fungsinya |

---

## 15. Alur data (ringkas)

```
OpenNeuro ds006780 (BDF 512 Hz, 73 kanal)
        │  download_dataset.py --subset rest2
        ▼
data/raw/ds006780/  (1,85 GB)
        │  build_dataset.py
        │    ├─ saring 64 kanal EEG (buang EXG1-8, Status)
        │    ├─ notch 60 Hz, bandpass 0,5-45 Hz
        │    ├─ epoch 4 detik, high-pass 3 Hz (tolak artefak)
        │    └─ X_bandpower = sinyal broadband 0,5 Hz
        ▼
data/eeg_dataset_asli.npz  (X, y, subject_id, sfreq, ch_names, X_bandpower)
        │  check_dataset.py  →  LAYAK / TIDAK
        │  check_leakage.py  →  AMAN / BOCOR
        ▼
run_all.py  ──┬─→ train_baseline.py      → SVM, LightGBM
              ├─→ train_eegnet.py        → EEGNet
              ├─→ train_topomap_cnn.py   → Lightweight CNN + Grad-CAM
              ├─→ evaluate.py            → comparison.csv/.md/.png, efficiency.png
              └─→ significance_test.py   → DeLong, bootstrap, Wilcoxon
        │
        ├─(opsional)→ run_multimodal.py + signifikansi_modalitas.py
        ▼
results/  →  make_report.py → report.html  |  make_pdf.py → report.pdf
```

---

## 16. LARANGAN KERAS

Agen AI **tidak boleh** melakukan hal-hal berikut:

1. **Menulis metrik sintetis sebagai temuan ilmiah.** Angka di bagian 2.3
   berasal dari data sintetis. Jangan pernah menaruhnya di Bab 4 seolah-olah
   hasil penelitian.
2. **Mengarang angka.** Bila data tidak ada, katakan tidak ada. Jangan mengisi
   tabel dengan perkiraan.
3. **Menulis "EEG + MRI"** atau modalitas yang tidak ada di dataset.
4. **Menaikkan `filter_low` menjadi 3,0** di `config.yaml`. Itu akan menghapus
   pita delta. Artefak ditolak lewat `--hp-epoch`, bukan lewat `filter_low`.
5. **Melatih tanpa `check_leakage`.**
6. **Melaporkan hasil tanpa menyebut batasan.**
7. **Menyarankan `pip install git+https://github.com/BoyLelah/EEG-Sempro.git`** —
   repo ini tidak punya `setup.py`/`pyproject.toml`. Pembaruan lewat
   `git pull`, `update.bat`, atau ZIP.
8. **Mencetak placeholder** seperti `<perintah>` atau `<isi di sini>`.
9. **Push langsung ke `main`.** Selalu PR lalu merge.
10. **Menghapus berkas pengguna** di luar repo (mis. `.docx` skripsi di
    `D:\Documents\Boy\SEMPRO\`).

---

## 17. Yang dibutuhkan dari pengguna sekarang

| Prioritas | Tugas |
|---|---|
| 1 | Menjalankan `colab_run.py --subset rest2 --multimodal` di Colab |
| 2 | Mengirimkan isi `results/comparison.md` dan `results/multimodal_significance.md` |
| 3 | Memutuskan apakah "multimodal" = fusi tiga sumber (diterima pembimbing?) |

Setelah butir 1 dan 2 selesai, Bab 4 bisa ditulis dengan angka asli dan
proyek ini siap untuk sidang.
