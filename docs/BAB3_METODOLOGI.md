# BAB III — METODOLOGI PENELITIAN

> **Cara pakai dokumen ini.** Seluruh angka, nama parameter, dan arsitektur di
> bawah diambil langsung dari kode di repositori ini (bukan perkiraan). Setiap
> klaim dapat diverifikasi ulang dengan perintah yang dicantumkan pada tiap
> subbab. Sesuaikan bagian 3.2 (dataset) dengan data yang benar-benar Anda
> pakai — saat ini kode berjalan pada data demo sintetis, bukan data asli.

---

## 3.1 Rancangan Penelitian

Penelitian ini bersifat **eksperimental komparatif** dengan alur sebagai
berikut:

1. Sinyal EEG 64 kanal dipraproses (filtering, epoching, ekstraksi bandpower).
2. Sinyal yang sama diolah melalui **tiga jalur** yang berbeda bentuk
   representasinya:
   - **Jalur A (Baseline 1, klasik):** bandpower tabular → SVM / LightGBM.
   - **Jalur B (Baseline 2, 1D):** sinyal mentah → EEGNet.
   - **Jalur C (Model utama, 2D):** topomap multi-frekuensi → CNN ringan.
3. Ketiga jalur dievaluasi dengan **skema validasi identik**
   (GroupKFold berdasarkan `subject_id`, seed 42).
4. Hasil dibandingkan pada dua dimensi: **performa** (Balanced Accuracy,
   ROC-AUC, F1) dan **efisiensi** (jumlah parameter, ukuran berkas model,
   waktu inferensi per subjek).
5. Model jalur C dilengkapi **Grad-CAM** untuk menjelaskan area topomap yang
   memengaruhi keputusan model.

**Variabel bebas:** bentuk representasi masukan (tabular / 1D / 2D) dan
arsitektur model.

**Variabel terikat:** Balanced Accuracy, ROC-AUC, F1, jumlah parameter,
ukuran model (MB), waktu inferensi (ms/subjek).

**Variabel kontrol:** data masukan yang sama, skema validasi yang sama,
`random_state` yang sama, dan konfigurasi pelatihan yang sama untuk kedua
model deep learning.

---

## 3.2 Dataset

### 3.2.1 Format data masukan

Pipeline menerima satu berkas `.npz` dengan kontrak berikut (lihat
`src/data_loader.py`):

| Kunci | Bentuk | Keterangan |
|---|---|---|
| `X` | `(n_epoch, 64, n_waktu)` | sinyal EEG per epoch |
| `y` | `(n_epoch,)` | `0` = TD, `1` = ASD |
| `subject_id` | `(n_epoch,)` | **wajib**, untuk validasi subject-independent |
| `sfreq` | skalar (opsional) | laju cuplik; bila kosong pakai `config.yaml` |
| `ch_names` | 64 nama kanal (opsional) | urutan kanal; bila kosong pakai montase bawaan |

### 3.2.2 Rekomendasi dataset publik

Kriteria yang dibutuhkan rancangan ini: **64 kanal**, label **ASD vs TD**
(dua kelas, bukan skor trait), dan tersedia `subject_id`. Kandidat terkuat:

| Dataset | Akses | Kanal | Subjek | Catatan |
|---|---|---|---|---|
| **SFARI_EEG** (`ds006780`, OpenNeuro) | terbuka | 64 (BioSemi ActiveTwo) | 66 ASD + 44 TD (+28 saudara) | usia 8–13 th, **single-modalitas EEG, 7 paradigma** termasuk *resting state*, 512 Hz, BIDS, **raw tanpa praproses** |
| Resting-state AQ-10 (`ds008763`, OpenNeuro) | terbuka | 64 (ANT Neuro) | 80 | label berbasis **skor AQ-10** (High-AQ vs Low-AQ), bukan diagnosis klinis |
| Simons Searchlight | pendaftaran + persetujuan | 64 | 56 (28 ASD / 28 kontrol) | akses terbatas, perlu aplikasi |
| HBN (Child Mind Institute) | pendaftaran + DUA | bervariasi | besar | perlu *data use agreement* |

### Modalitas yang tersedia

Dataset ini **murni EEG** — tidak ada MRI, DWI, MEG, fNIRS, maupun PET.
Setiap berkas memuat **73 kanal**: 64 kanal EEG (BioSemi64), 8 kanal EXG
(EMG), dan 1 kanal trigger `Status`. Perilaku tidak tersedia sebagai berkas
terpisah; ia terekam sebagai **trigger** di kanal `Status`.

Tujuh paradigma yang tersedia (semua dari peserta yang sama):

| Paradigma | Subjek | Yang diukur |
|---|---|---|
| `Restingstate` | 131 | osilasi spontan |
| `FAST` | 131 | atensi sosial (wajah vs objek) |
| `IC` | 127 | kontur ilusi Kanizsa |
| `motor` | 124 | berjalan/berdiri di treadmill |
| `ASSR` | 123 | auditory steady-state 27/40 Hz |
| `AVSRT` | 121 | waktu reaksi audio–visual |
| `Beepflash` | 119 | peralihan atensi antar-modalitas |

Rincian lengkap dan kalimat siap pakai: `docs/MODALITAS_DATASET.md`.

**Rekomendasi utama: SFARI_EEG `ds006780`, paradigma *resting state*.**
Alasannya: jumlah kanal tepat 64, label diagnosis klinis (ADOS-2/DSM-5),
kelompok TD tersedia, dan BIDS sehingga `subject_id` sudah terstruktur.

> **Catatan kejujuran untuk Bab 3.** `ds008763` sering dipakai sebagai
> "dataset ASD", padahal labelnya adalah **skor AQ-10** (kelompok High-AQ vs
> Low-AQ). Memakainya berarti Anda meneliti *trait* autistik, bukan diagnosis
> ASD. Jika memilih dataset ini, tulis secara eksplisit di Bab 3 dan ganti
> judul variabel dari "ASD vs TD" menjadi "High-AQ vs Low-AQ".

### 3.2.3 Praproses data mentah (yang perlu dilakukan di luar repo)

Pipeline ini **belum** menyertakan pemuat BIDS/EDF — itu pekerjaan terpisah
yang belum dikerjakan (lihat *Lampiran Rencana Kerja*). Langkah yang
diperlukan untuk mengubah `ds006780` menjadi berkas `.npz`:

1. Muat berkas EEG (BIDS `.set`/`.edf`) dengan MNE-Python.
2. Pilih 64 kanal EEG, buang kanal non-EEG (EOG, EMG, Status).
3. *Re-referencing* (mis. *average reference*).
4. Segmentasi menjadi epoch tetap (mis. 4 detik tanpa tumpang tindih untuk
   *resting state*). Untuk data tugas, potong relatif terhadap *stimulus
   onset*.
5. Buang epoch dengan artefak besar (ambang amplitudo dan/atau `autoreject`).
6. Simpan ke `.npz` sesuai kontrak 3.2.1.

### 3.2.4 Data demo sintetis (untuk verifikasi kode)

Karena dataset asli belum tersedia saat pengembangan, seluruh uji coba
end-to-end dijalankan pada data **sintetis** (`data/make_synthetic.py`,
20 subjek, 500 epoch). Generator menanamkan tiga jenis isyarat: (a) pola
bandpower per region, (b) pergeseran puncak alpha 0,9 Hz, (c) modulasi
amplitudo temporal.

> **Penting.** Angka hasil pada data sintetis **tidak boleh** dikutip sebagai
> temuan penelitian. Fungsinya hanya membuktikan bahwa pipeline berjalan dan
> bebas kebocoran.

---

## 3.3 Praproses Sinyal

Implementasi: `src/preprocessing.py`.

### 3.3.1 Filtering

Filter **Butterworth bandpass orde 4**, diterapkan *zero-phase* melalui
`sosfiltfilt` (dua arah, sehingga tidak menimbulkan pergeseran fasa), dengan
*cutoff* **0,5–45 Hz**. Batas atas 45 Hz dipilih untuk mempertahankan pita
*low-gamma* sekaligus menekan komponen jaringan listrik dan noise otot.

### 3.3.2 Estimasi spektrum daya

Spektrum daya diestimasi dengan metode **Welch**:

- `nperseg` = 256 sampel
- jendela default SciPy (Hann), *overlap* 50%
- resolusi frekuensi: `sfreq / nperseg` = 128 / 256 = **0,5 Hz**

### 3.3.3 Pita frekuensi

Lima pita sesuai rancangan:

| Pita | Rentang (Hz) | Jumlah bin (df = 0,5 Hz) |
|---|---|---|
| Delta | 0,5 – 4 | 7 |
| Theta | 4 – 8 | 8 |
| Alpha | 8 – 13 | 10 |
| Beta | 13 – 30 | 34 |
| Low-Gamma | 30 – 45 | 30 |

Jumlah bin dihitung dengan syarat `low ≤ f < high` pada vektor frekuensi
Welch (129 titik, 0–64 Hz).

### 3.3.4 Bandpower absolut dan relatif

Untuk setiap kanal dan pita, dihitung:

- **Bandpower absolut:** rata-rata PSD di dalam pita, ditransformasi
  `log10` untuk menstabilkan varians.
- **Bandpower relatif:** bandpower pita dibagi total daya 0,5–45 Hz,
  menghasilkan proporsi 0–1 yang mengurangi pengaruh perbedaan gain antar
  subjek/perangkat.

Keduanya digabung menjadi matriks fitur untuk Baseline 1
(`src/features.py`): `64 kanal × 5 pita × 2 jenis = 640 fitur` per epoch.

**Verifikasi:** `python -c "from src.config import load_config; print(load_config()['bands'])"`

---

## 3.4 Baseline 1 — Model Klasik pada Fitur Bandpower

Implementasi: `src/train_baseline.py`.

Dua model dibandingkan pada 640 fitur tabular:

**SVM (RBF).** Pipeline `StandardScaler → CalibratedClassifierCV(SVC(C=1.0,
kernel='rbf'), ensemble=False, cv=3)`. Standardisasi di-fit **hanya** pada
fold latih. Kalibrasi probabilitas memakai *internal cross-validation* 3-fold
di dalam fold latih, sehingga tidak menyentuh data uji.

> Catatan teknis: `SVC(probability=True)` sudah *deprecated* pada
> scikit-learn 1.9, karena itu dipakai `CalibratedClassifierCV` sesuai
> rekomendasi resmi.

**LightGBM.** `n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`,
`verbose=-1`. Bila pustaka LightGBM tidak tersedia, model ini dilewati secara
otomatis dan hanya SVM yang dijalankan.

---

## 3.5 Baseline 2 — EEGNet pada Sinyal 1D

Implementasi: `src/models/eegnet.py`, `src/train_eegnet.py`.

### 3.5.1 Persiapan masukan

- Filter bandpass 0,5–45 Hz (sama seperti jalur lain).
- Potong atau *pad* ke panjang `epoch_seconds × sfreq` = 4 × 128 = **512
  sampel**.
- **Standardisasi per-epoch global**: satu nilai mean dan std dihitung dari
  seluruh kanal+waktu pada epoch tersebut, **bukan per kanal**. Alasannya,
  standardisasi per kanal akan menghapus pola amplitudo antar-kanal yang
  justru menjadi informasi utama pada EEG. Keputusan ini diambil setelah
  pengujian menunjukkan standardisasi per kanal membuat model gagal belajar.

### 3.5.2 Arsitektur

Mengikuti EEGNet (Lawhern dkk., 2018) dengan `F1=8`, `D=2`, `F2=16`,
`kernel_length=64`, `dropout=0.3`. Dimensi tensor diverifikasi langsung dari
kode:

| Tahap | Operasi | Dimensi keluaran |
|---|---|---|
| Masukan | — | (1, 64, 512) |
| Temporal conv | Conv2d(1→8, (1,64)) + BN | (8, 64, 513) |
| Spatial conv | Conv2d(8→16, (64,1), *depthwise*) + BN + ELU + AvgPool(1,4) + Dropout | (16, 1, 128) |
| Separable conv | Conv2d((1,16), *depthwise*) + Conv2d(1×1) + BN + ELU + AvgPool(1,8) + Dropout | (16, 1, 16) |
| Klasifikasi | Flatten → Linear(256 → 2) | (2,) |

**Jumlah parameter: 2.642.**

> Catatan metodologis: keluaran model adalah **logit mentah** (tanpa Softmax),
> agar sesuai dengan `CrossEntropyLoss`. Softmax diterapkan saat inferensi.
> Versi awal kode memiliki dua Softmax berlapis yang membuat pelatihan gagal —
> ini dicatat sebagai temuan proses, bukan hasil.

---

## 3.6 Model Utama — Topomap Multi-Frekuensi + CNN Ringan

Implementasi: `src/topomap.py`, `src/models/lightweight_cnn.py`,
`src/train_topomap_cnn.py`.

### 3.6.1 Pembentukan citra topomap

Alur per epoch: `bandpower (64 kanal × 5 pita)` → interpolasi spasial →
`citra (5, 64, 64)`.

Interpolasi memakai **RBF thin-plate spline** (`RBFInterpolator`,
`smoothing=0.1`) dari 64 titik elektroda ke grid 64×64 pada bidang
koordinat ternormalisasi [-1, 1]. Setelah interpolasi:

1. Piksel di luar lingkaran kepala (radius > 1,02) diset 0.
2. Normalisasi min-max ke [0, 1] **per peta** (per epoch, per pita).

**Sumber koordinat.** Koordinat 64 elektroda di `src/channels.py` **tidak
disusun manual**, melainkan diturunkan dari montase resmi
`mne.channels.make_standard_montage("biosemi64")`. Prosedurnya
(`scripts/make_montage.py`):

1. Ambil posisi 3D setiap elektroda dari montase BioSemi64.
2. Proyeksikan ke bidang 2D dengan **proyeksi azimutal ekuidistan** terhadap Cz
   sebagai titik pusat: Cz → (0, 0), tepi kepala → radius 1, sumbu +y ke
   hidung, +x ke kanan.
3. Skrip menuliskan tabel koordinat hasil proyeksi ke `src/channels.py`.

Empat elektroda pada protokol 64-kanal BioSemi (FC7, FC8, TP9, TP10) tidak
ada di nama montase BioSemi64 (yang memuat P9, P10, Iz, AFz sebagai gantinya),
sehingga posisinya diturunkan: FC7/FC8 diambil sebagai titik tengah F7–FC5 dan
F8–FC6; TP9/TP10 dari montase `standard_1020` (posisi mastoid), lalu
disimetriskan.

Konsistensi koordinat dapat diperiksa kapan saja:

```bash
python -m scripts.make_montage --check
```

Skrip membandingkan tabel di `src/channels.py` dengan hasil hitung ulang dari
montase (toleransi 1e-3) dan mencetak `COCOK` bila identik. Hasil pemeriksaan
terakhir: **COCOK**. Statistik montase: `theta_max` = 2,007 rad,
Fpz = (0; 0,8), Oz = (0; −0,8), T7 = (−0,8; 0), FC7 = (−0,616; 0,347).

### 3.6.2 Arsitektur CNN ringan

Empat blok Konvolusi–BatchNorm–ReLU–MaxPool, lalu *Global Average Pooling*
dan satu lapisan linear:

| Tahap | Operasi | Dimensi keluaran |
|---|---|---|
| Masukan | — | (5, 64, 64) |
| Blok 1 | Conv3×3 (5→16) + BN + ReLU + MaxPool2 | (16, 32, 32) |
| Blok 2 | Conv3×3 (16→32) + BN + ReLU + MaxPool2 | (32, 16, 16) |
| Blok 3 | Conv3×3 (32→64) + BN + ReLU + MaxPool2 | (64, 8, 8) |
| Blok 4 | Conv3×3 (64→64) + BN + ReLU + MaxPool2 | (64, 4, 4) |
| GAP | AdaptiveAvgPool2d(1) | (64, 1, 1) |
| Kepala | Dropout(0,4) → Linear(64 → 2) | (2,) |

**Jumlah parameter: 61.106.**

Nama "ringan" dapat dipertanggungjawabkan secara kuantitatif: 61 ribu
parameter (≈0,24 MB) jauh di bawah MobileNetV2 (≈3,5 juta parameter,
≈14 MB), sehingga layak untuk aplikasi web demo dan dataset berskala kecil.

### 3.6.3 Grad-CAM

Implementasi: `src/gradcam.py`. Grad-CAM dihitung pada keluaran blok
konvolusi terakhir (peta fitur 4×4):

1. Gradien skor kelas target terhadap peta fitur diambil melalui *hook*.
2. Bobot kanal = rata-rata global gradien.
3. Peta CAM = ReLU(Σ bobot × aktivasi), lalu di-*upsample* bilinear ke 64×64
   dan dinormalisasi 0–1.

Untuk visualisasi, CAM dihaluskan (Gaussian, σ = 1,5), dibatasi hanya di
dalam lingkaran kepala, lalu di-*overlay* pada topomap dengan ambang 0,55
sehingga topomap asli tetap terbaca.

> **Batasan interpretasi:** Grad-CAM menunjukkan *di mana* model melihat,
> bukan bukti kausalitas neurologis. Pernyataan ini wajib ada di Bab 3/4.

---

## 3.7 Skema Validasi Subject-Independent

Implementasi: `src/utils.py`, `scripts/check_leakage.py`.

### 3.7.1 GroupKFold berdasarkan subjek

Digunakan `GroupKFold(n_splits=5)` dengan `subject_id` sebagai grup. Seluruh
epoch milik seorang subjek berada pada satu lipatan, sehingga subjek pada
data uji **tidak pernah** muncul di data latih.

Pada dataset demo (20 subjek), konfigurasi ini menghasilkan 4 subjek uji per
lipatan, masing-masing 50 epoch ASD dan 50 epoch TD.

### 3.7.2 Validasi internal untuk early stopping

Kesalahan yang umum terjadi: memakai fold uji sebagai *validation set* untuk
early stopping. Itu membuat akurasi uji optimistis — model "mengintip" data
uji saat memilih *checkpoint*.

Karena itu, setiap fold latih dipecah lagi **per subjek**:

- 16 subjek latih per fold → 13 subjek untuk pelatihan, 3 subjek untuk
  validasi internal (≈20%).
- Subjek validasi dipilih **berimbang kelas** (satu ASD + satu TD lebih
  dulu), agar balanced accuracy pada validasi tidak menyesatkan.
- Fold uji tidak pernah disentuh.

**Verifikasi:** `python -m scripts.check_leakage` → keluaran
`HASIL: AMAN` bila tidak ada irisan subjek antar-lipatan. Skrip ini berjalan
otomatis di awal `run_all.py` dan menghentikan pipeline jika menemukan
kebocoran.

### 3.7.3 Strategi mitigasi kebocoran lain

| Sumber potensial | Penanganan |
|---|---|
| Normalisasi memakai statistik data uji | `StandardScaler` di-fit di dalam fold latih (bagian pipeline) |
| Pemilihan hyperparameter pada data uji | Tidak dilakukan; setelan ditetapkan di `config.yaml` |
| Kalibrasi probabilitas | Dilakukan di dalam fold latih (`cv=3` internal) |
| Pemilihan *checkpoint* | Berdasarkan balanced accuracy validasi internal, bukan data uji |
| Data sintetis | Dinyatakan terbuka sebagai data demo, tidak dipakai untuk klaim |

---

## 3.8 Konfigurasi Pelatihan Deep Learning

Implementasi: `src/utils.py: train_dl_model`. Semua nilai ada di
`config.yaml`:

| Parameter | Nilai |
|---|---|
| Optimizer | Adam |
| Learning rate | 1 × 10⁻³ |
| Weight decay | 1 × 10⁻³ |
| Batch size | 32 |
| Maksimum epoch | 60 |
| Label smoothing | 0,05 |
| Dropout EEGNet | 0,3 |
| Early stopping patience | 15 epoch |
| **Minimum epoch sebelum early stopping** | **35** |

### 3.8.1 Dua temuan pelatihan yang wajib dilaporkan

**(a) Pemilihan checkpoint harus memakai balanced accuracy, bukan val_loss.**
Pada data EEG, *cross-entropy* dapat tertahan di sekitar ln(2) ≈ 0,69 jauh
setelah akurasi mulai naik. Versi awal kode memilih *checkpoint* dengan
`val_loss` terendah dan menyimpan model yang **belum belajar** — terekam
pada satu lipatan: `val_loss` 0,715 dengan akurasi validasi 0,35, sedangkan
akurasi uji hanya 0,47. Setelah kriteria diubah ke balanced accuracy,
lipatan yang sama mencapai 0,97.

**(b) Warm-up epoch diperlukan.** EEGNet butuh puluhan epoch sebelum mulai
membaik. Tanpa `dl_min_epochs`, early stopping berhenti pada epoch 16 saat
model masih di sekitar tebak acak, sehingga hasil antar-seed melonjak antara
0,50 dan 1,00.

Kedua hal ini penting ditulis karena berkaitan langsung dengan **validitas**
perbandingan: tanpa keduanya, varians proses pelatihan dapat disalahartikan
sebagai perbedaan performa antar-model.

### 3.8.2 Augmentasi data (hanya pada data latih)

Implementasi: `augment_signal_batch` di `src/utils.py`. Tiga transformasi
ringan diterapkan pada batch latih:

1. **Circular time shift** hingga ±1/8 durasi epoch (membuat model invarian
   terhadap posisi onset).
2. **Skala amplitudo acak** 0,85–1,15 per epoch (invarian terhadap gain).
3. **Channel dropout** 10% (ketahanan terhadap kanal bermasalah).

Augmentasi **tidak** diterapkan pada data validasi maupun uji.

**Cakupan augmentasi — perlu dinyatakan eksplisit karena memengaruhi
perbandingan:** dari dua model *deep learning*, hanya **EEGNet** yang memakai
augmentasi (`train_eegnet.py` mengirim `augment=augment_signal_batch`). Jalur
**CNN topomap tidak memakai augmentasi** (`train_topomap_cnn.py` tidak
mengirim argumen tersebut). Transformasi di atas memang dirancang untuk sinyal 1D
(pergeseran waktu, *channel dropout*), sehingga tidak dapat dipakai langsung
pada citra topomap 2D. Konsekuensinya, perbedaan performa EEGNet vs CNN topomap
sebagian mencerminkan perbedaan resep pelatihan, bukan hanya perbedaan
representasi. Asimetri ini dibahas pada Bab 4 §4.5.3 dan masuk daftar pekerjaan
lanjutan.

### 3.8.3 Reproducibilitas

Setiap lipatan memakai seed deterministik `random_state + fold` untuk
inisialisasi bobot, pengacakan batch, dan augmentasi. Konsekuensi yang
terverifikasi: dua kali eksekusi penuh menghasilkan **semua metrik identik**
(BA/AUC/F1 sama persis). Satu-satunya nilai yang berubah adalah kolom waktu
inferensi, karena itu pengukuran *wall-clock* yang bergantung beban mesin.

---

## 3.9 Metrik Evaluasi

Implementasi: `src/utils.py: compute_metrics`.

**Performa:**

- **Balanced Accuracy** — rata-rata *recall* tiap kelas. Dipilih sebagai
  metrik utama karena lebih jujur daripada akurasi biasa ketika kelas tidak
  seimbang.
- **ROC-AUC** — kemampuan memisahkan dua kelas di seluruh ambang.
- **F1-score** — rata-rata harmonik presisi dan *recall*.

**Efisiensi:**

- **Jumlah parameter** — parameter yang memerlukan gradien.
- **Ukuran berkas model** — ukuran `.pt`/`.pkl` (MB).
- **Waktu inferensi per subjek** — milidetik untuk memproses seluruh epoch
  milik satu subjek.

**Pelaporan:** setiap metrik dilaporkan sebagai **rata-rata ± simpangan baku
antar-lipatan**, bukan satu angka tunggal.

**Penanganan lipatan satu kelas:** bila suatu lipatan uji hanya berisi satu
kelas (mungkin terjadi pada GroupKFold dengan sedikit subjek), ROC-AUC dan F1
tidak terdefinisi. Keduanya dicatat `NaN` dan dikecualikan dari rata-rata;
jumlah lipatan valid dilaporkan eksplisit pada kolom "Fold valid".

### 3.9.1 Uji signifikansi statistik

Selisih antar-model **tidak dilaporkan secara deskriptif saja**. Tiga uji
dijalankan otomatis oleh `scripts/significance_test.py` (dipanggil di akhir
`run_all.py`) dan hasilnya ditulis ke `results/significance.json`:

| Uji | Data yang dipakai | Pertanyaan yang dijawab |
|---|---|---|
| **Wilcoxon signed-rank** berpasangan | BA tiap lipatan, dipasangkan per fold | Apakah median selisih antar-fold ≠ 0? |
| **Bootstrap 95% CI** (10.000 resampel, seed 42) | BA tiap lipatan | Seberapa lebar ketidakpastian selisih rata-rata? |
| **DeLong** (1988) berpasangan | probabilitas *out-of-fold* per subjek | Apakah dua ROC-AUC berbeda pada data yang sama? |

Wilcoxon dipilih karena lipatan **tidak independen** (data latih saling
tumpang tindih); ia hanya menguji konsistensi arah selisih di 5 lipatan.
Karena itu hasil utamanya dilengkapi *bootstrap* CI: keputusan dianggap
bermakna bila **seluruh interval tidak memuat nol**, bukan hanya bila p < 0,05.

DeLong bekerja pada probabilitas *out-of-fold* seluruh subjek (bukan rata-rata
lipatan), sehingga memakai n = 500 epoch dan memiliki daya uji jauh lebih
tinggi daripada uji 5 lipatan. Ketiga trainer menyimpan probabilitas tersebut
(`results/*_oof.npz`) khusus untuk keperluan ini.

Kebenaran implementasi DeLong diverifikasi oleh `scripts/test_significance.py`
(8 uji, semuanya lulus): AUC hasil hitung sendiri **sama persis** dengan
`sklearn.metrics.roc_auc_score` (selisih < 1e-12), model yang sangat berbeda
menghasilkan p < 0,001, dan dua model identik menghasilkan p = 1.

```bash
python -m scripts.test_significance    # verifikasi implementasi
python -m scripts.significance_test    # uji pada hasil pipeline
```

> **Keterbatasan:** dengan hanya 5 lipatan, daya uji Wilcoxon sangat rendah
> (p terkecil yang mungkin ≈ 0,0625 tanpa koreksi). Karena itu Wilcoxon
> dilaporkan sebagai pelengkap, bukan bukti tunggal; DeLong dan *bootstrap* CI
> adalah rujukan utama.

---

## 3.10 Lingkungan Implementasi

| Komponen | Versi / keterangan |
|---|---|
| Bahasa | Python 3.11 |
| Deep learning | PyTorch 2.15 (CPU) |
| Klasik | scikit-learn 1.9, LightGBM 4.7 |
| Sinyal | SciPy (Butterworth, Welch, RBF) |
| Visualisasi | Matplotlib, ReportLab (PDF) |
| Demo | Streamlit 1.67 |
| Perangkat keras | 2 vCPU, RAM 3,8 GiB (**tanpa GPU**) |

Seluruh eksperimen dapat dijalankan ulang dengan satu perintah:

```bash
python run_all.py
```

---

## 3.11 Etika dan Keterbatasan

1. **Data sekunder.** Penelitian memakai dataset publik yang telah memiliki
   persetujuan etik dari penyedia aslinya. Tidak ada pengambilan data baru
   dari pasien.
2. **Bukan alat diagnosis.** Model ini adalah objek penelitian akademik, bukan
   alat klinis. Tidak boleh digunakan untuk menegakkan diagnosis ASD.
3. **Data sintetis tidak diklaim sebagai temuan.** Seluruh angka pada data
   demo hanya bukti fungsional pipeline.
4. **Koordinat kanal** diturunkan dari montase BioSemi64 (bukan aproksimasi
   manual), tetapi tetap merupakan proyeksi 2D — distorsi lipatan kortikal
   tidak dimodelkan (lihat 3.6.1).
5. **Grad-CAM bersifat korelasional**, bukan penjelasan kausal.
6. **Tanpa GPU.** Waktu pelatihan dan inferensi pada penelitian ini tidak
   mewakili performa perangkat keras modern.

---

## Lampiran Rencana Kerja (apa yang belum selesai)

| # | Pekerjaan | Status | Alasan |
|---|---|---|---|
| 1 | Pemuat dataset BIDS/EDF → `.npz` | ❌ belum | dibutuhkan begitu dataset asli tersedia |
| 2 | Koordinat kanal dari montase resmi (MNE BioSemi64) | ✅ selesai | `scripts/make_montage.py`, terverifikasi `--check` |
| 3 | Uji signifikansi (Wilcoxon / DeLong / bootstrap CI) | ✅ selesai | `scripts/significance_test.py` + 8 uji otomatis |
| 4 | Praproses artefak otomatis (mis. `autoreject`) | ❌ belum | perlu untuk data asli yang bising |
| 5 | Analisis per-pita dan per-region | ❌ belum | bahan pembahasan Bab 4 |

Butir 1, 4, dan 5 masih terbuka. Butir 2 dan 3 sudah selesai dan terverifikasi;
yang tersisa sebagai syarat Bab 4 adalah **dataset asli** — selama angka masih
sintetis, seluruh perbandingan hanya membuktikan pipeline berfungsi, bukan
temuan ilmiah.
