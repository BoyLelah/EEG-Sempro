# Klasifikasi EEG ASD vs TD — Topomap Multi-Frekuensi + Lightweight CNN

> **Pindah ke agen AI / chat baru?** Tempelkan
> [`docs/MASTERPROMPT.md`](docs/MASTERPROMPT.md) sebagai pesan pertama —
> dokumen itu memuat seluruh konteks proyek: 62 berkas, dataset, bug yang
> pernah terjadi, dan larangan keras.
>
> **Baru pertama kali? Baca berurutan:**
> 1. [`docs/PANDUAN_SETUP_PYTHON.md`](docs/PANDUAN_SETUP_PYTHON.md) — siapkan Python (klik dua kali `setup_env.bat`)
> 2. [`docs/PANDUAN_UNDUH_DATA.md`](docs/PANDUAN_UNDUH_DATA.md) — unduh dataset asli
> 3. [`docs/RENCANA_DATA_ASLI.md`](docs/RENCANA_DATA_ASLI.md) — peta jalan 10 langkah
>    · modalitas & paradigma dataset: [`docs/MODALITAS_DATASET.md`](docs/MODALITAS_DATASET.md)
>    · fusi multimodal (EEG + wajah + mata): [`docs/MULTIMODAL.md`](docs/MULTIMODAL.md)
>      — jalankan: `python -m scripts.run_multimodal`
> 4. [`docs/CARA_PAKAI_AGEN_DI_LAPTOP.md`](docs/CARA_PAKAI_AGEN_DI_LAPTOP.md) — memakai agen AI di laptop sendiri
>
> **Disk penuh / laptop tidak kuat?** Kerjakan online di Colab — laptop tidak
> menyimpan data apa pun:
> [`docs/KERJAKAN_DI_COLAB.md`](docs/KERJAKAN_DI_COLAB.md) ·
> [buka notebook Colab](https://colab.research.google.com/github/BoyLelah/EEG-Sempro/blob/main/EEG_Sempro_Colab.ipynb)
>
> **Disk penuh saat mengunduh di laptop?** [`docs/DISK_PENUH_SAAT_UNDUH.md`](docs/DISK_PENUH_SAAT_UNDUH.md) — data Anda tidak hilang, ada cara lanjut tanpa mengulang.
>
> **Windows — langkah demi langkah:**
> ```
> setup_env.bat                          :: sekali saja, 5-20 menit
> .venv\Scripts\activate                 :: tandanya muncul (.venv) di prompt
> pip install openneuro-py               :: sekali saja
> python -m scripts.download_dataset --subset test
> ```
> **Catatan:** perintah `python -m ...` di atas hanya benar **setelah** venv
> aktif. Bila tidak ingin mengaktifkan venv, pakai `.venv\Scripts\python -m ...`
> — jalur lengkap, selalu bekerja.
>
> **Periksa kesehatan lingkungan kapan saja:**
> ```
> .venv\Scripts\python -m scripts.doctor
> ```
> Perintah ini menunjukkan Python mana yang dipakai, apakah `.venv` benar-benar
> aktif, dan paket apa yang terpasang. Bila output menyebut Python lain
> (mis. `C:\laragon\...`), venv Anda tidak dipakai — lihat
> [`docs/PANDUAN_SETUP_PYTHON.md`](docs/PANDUAN_SETUP_PYTHON.md).

Skripsi: mengubah sinyal EEG 64 kanal menjadi **citra topomap multi-frekuensi
(2D)**, lalu mengklasifikasikannya dengan **CNN ringan**, dengan validasi
**subject-independent** yang jujur (tanpa kebocoran data antar-subjek).

## Tiga pendekatan yang dibandingkan

| # | Pendekatan | Input | Model |
|---|-----------|-------|-------|
| 1 | **Baseline Klasik** | Fitur bandpower tabular (Delta, Theta, Alpha, Beta, Low-Gamma) | SVM (RBF) / LightGBM |
| 2 | **Baseline Sinyal 1D** | Sinyal mentah 64 kanal | EEGNet |
| 3 | **Model Utama (Citra 2D)** | Topomap 2D multi-frekuensi (5 pita × 64×64) | Lightweight CNN + Grad-CAM |

Ketiganya dibandingkan dari sisi **performa** (Balanced Accuracy, ROC-AUC, F1)
dan **efisiensi** (jumlah parameter, ukuran model, waktu inferensi per subjek).

## Validasi subject-independent (penting!)

Semua eksperimen memakai **GroupKFold berdasarkan `subject_id`** — subjek pada
fold uji tidak pernah muncul di fold latih. Ini mencegah *data leakage* yang
membuat akurasi terlihat tinggi padahal model hanya menghafal subjek.

Untuk model deep learning ada **lapisan pengaman kedua**: early stopping
memakai *validasi internal* yang dipisah **per subjek** dari fold latih
(`src/utils.py: split_internal_val`). Jadi fold uji sama sekali tidak dipakai
untuk memilih epoch/checkpoint — hanya untuk mengukur performa akhir.
Tanpa ini, akurasi bisa terlihat lebih tinggi dari yang sebenarnya
(*optimistic bias*) dan mudah diserang penguji.

**Reproducibility:** setiap fold memakai seed deterministik
(`random_state + fold`) untuk inisialisasi bobot dan augmentasi. Dua kali run
penuh menghasilkan **semua metrik identik** (BA/AUC/F1 per model sama persis);
satu-satunya yang berubah adalah kolom *waktu inferensi*, karena itu
pengukuran wall-clock — sebutkan ini di Bab 4 agar tidak dianggap tidak
konsisten.

**Warm-up epoch + checkpoint by Balanced Accuracy:** EEGNet butuh puluhan
epoch sebelum mulai belajar. Dua pengaman dipakai di `config.yaml`:

1. `dl_min_epochs: 35` — early stopping baru boleh aktif setelah epoch 35.
2. Checkpoint terbaik dipilih dari **balanced accuracy validasi**, bukan
   `val_loss`. Pada EEG, cross-entropy bisa tertahan di ~ln(2) (0.69) lama
   setelah akurasi naik; memilih berdasarkan loss menyimpan model yang belum
   belajar (pernah terjadi: loss "terbaik" 0.715 dengan akurasi 0.35).

Tanpa keduanya, hasil antar-fold melompat antara 0.47 dan 1.00. Ini temuan
penting untuk Bab 4 — varians pelatihan bisa disalahartikan sebagai perbedaan
performa antar-model.

## Instalasi

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Penting:** `pyyaml` wajib terpasang. Bila tidak, `config.yaml` diabaikan
> dan pipeline memakai nilai default (akan muncul peringatan). Cek dengan
> `python -c "import yaml; print(yaml.__version__)"`.

## Cara pakai

### 1. Siapkan data

Simpan dataset sebagai `data/eeg_dataset.npz` (format: lihat `data/README.md`).
Untuk mencoba dulu dengan data demo sintetis:

```bash
python -m data.make_synthetic
```

**Belum punya dataset asli?** Kandidat publik yang cocok (64 kanal, ASD vs TD):

| Dataset | Akses | Subjek | Catatan |
|---|---|---|---|
| [SFARI_EEG `ds006780`](https://openneuro.org/datasets/ds006780) | terbuka | 66 ASD + 44 TD | **rekomendasi utama** — BioSemi 64 kanal, 512 Hz, BIDS, raw |
| [`ds008763`](https://openneuro.org/datasets/ds008763) | terbuka | 80 | label **skor AQ-10**, bukan diagnosis klinis |
| Simons Searchlight | perlu persetujuan | 56 | akses terbatas |

Rincian kriteria pemilihan dan langkah praprosesnya ada di
`docs/BAB3_METODOLOGI.md` bagian 3.2.2–3.2.3.

### 2. Jalankan seluruh pipeline

```bash
python run_all.py               # data asli dari config.yaml
python run_all.py --synthetic   # buat data demo sintetis, lalu jalan
python run_all.py --skip-dl     # hanya baseline klasik (tanpa torch)
```

Hasil di `results/`:

```
results/
├── baseline_metrics.json      # metrik SVM/LightGBM per fold
├── eegnet_metrics.json        # metrik EEGNet
├── topomap_cnn_metrics.json   # metrik Lightweight CNN
├── comparison.csv / .md       # tabel perbandingan performa + efisiensi
├── comparison.png             # grafik batang BA / AUC / F1
├── efficiency.png             # grafik parameter / ukuran / waktu inferensi
├── models/                    # model terlatih (.pt / .pkl)
└── figures/                   # contoh topomap & Grad-CAM (2 baris:
                               # topomap asli + overlay area panas)
```

### 3. Verifikasi anti-kebocoran (dijalankan otomatis di awal pipeline)

```bash
python -m scripts.check_leakage
```

Membuktikan tiap fold: tidak ada subjek uji di data latih, subjek validasi
internal bukan subjek uji, dan tidak ada subjek yang ikut dilatih sekaligus
divalidasi. Keluar dengan kode ≠ 0 bila ada kebocoran.

### 4. Demo sidang (Streamlit)

```bash
streamlit run app.py
```

Menampilkan topomap, prediksi ketiga model, Grad-CAM, dan tombol hitung
akurasi pada subset demo.

### 5. (Opsional) Tuning EEGNet

```bash
python -m scripts.tune_eegnet     # grid kecil kernel_length × F1, 2 fold
```

Panduan menjawab penguji + checklist sidang: **`docs/PANDUAN_SIDANG.md`**.

## Struktur proyek

```
├── config.yaml              # semua parameter (band, fold, epoch, dll)
├── run_all.py               # jalankan semua eksperimen sekaligus
├── app.py                   # aplikasi demo Streamlit
├── data/
│   ├── README.md            # format dataset
│   └── make_synthetic.py    # generator data DEMO (bukan data asli!)
├── scripts/
│   ├── check_leakage.py     # verifikasi anti-kebocoran (wajib lulus)
│   ├── make_montage.py      # bangun/verifikasi koordinat dari BioSemi64
│   ├── significance_test.py # Wilcoxon + bootstrap CI + DeLong
│   ├── test_significance.py # uji otomatis implementasi DeLong
│   └── tune_eegnet.py       # alat bantu tuning EEGNet (opsional)
├── docs/
│   ├── BAB3_METODOLOGI.md   # draf Bab 3 lengkap (angka dari kode)
│   └── PANDUAN_SIDANG.md    # tanya-jawab penguji + checklist demo
└── src/
    ├── channels.py          # montase 64 kanal (koordinat dari BioSemi64)
    ├── data_loader.py       # loader .npz
    ├── preprocessing.py     # bandpass + bandpower (Welch)
    ├── topomap.py           # 64 kanal -> citra topomap 5 pita
    ├── features.py          # fitur tabular untuk baseline klasik
    ├── gradcam.py           # Grad-CAM
    ├── train_baseline.py    # Baseline 1: SVM / LightGBM
    ├── train_eegnet.py      # Baseline 2: EEGNet (1D)
    ├── train_topomap_cnn.py # Model utama: Lightweight CNN (2D)
    ├── evaluate.py          # tabel perbandingan + efisiensi
    ├── utils.py             # metrik, efisiensi, training loop + anti-leak split
    └── models/              # definisi EEGNet & Lightweight CNN
```

## Hasil demo pada data sintetis

Angka di bawah **hanya untuk memastikan kode berjalan** — bukan hasil skripsi
dan tidak boleh dikutip sebagai temuan ilmiah. Dataset demo punya 20 subjek,
500 epoch, dan isyarat kelas yang sengaja dibuat agar bisa dipelajari
(pola bandpower per region + pergeseran puncak alpha 0.9 Hz).

| Model | Balanced Acc | ROC-AUC | F1 | Parameter | Ukuran (MB) |
|---|---|---|---|---|---|
| SVM (RBF) | 0.972 ± 0.007 | 0.998 ± 0.001 | 0.972 ± 0.008 | – | – |
| LightGBM | 0.950 ± 0.017 | 0.992 ± 0.003 | 0.947 ± 0.019 | – | – |
| EEGNet | 0.992 ± 0.012 | 1.000 ± 0.001 | 0.992 ± 0.012 | 2.642 | 0.02 |
| Lightweight CNN (Topomap) | 0.844 ± 0.029 | 0.919 ± 0.022 | 0.832 ± 0.043 | 61.106 | 0.24 |

Waktu inferensi (ms/subjek) sengaja tidak dicantumkan di sini karena bergantung
perangkat; nilainya ada di `results/comparison.md` setiap kali pipeline jalan.

> Angka di atas adalah rerun deterministik terakhir (seed 42) dan **akan
> berubah** bila data demo dibuat ulang dengan seed/noise berbeda. Jalankan
> `python run_all.py` untuk memperbarui. Data sintetis memang mudah
> dipisahkan, jadi skor tinggi di sini **bukan** indikasi kualitas EEG asli.
>
> Perhatikan pola yang justru penting untuk skripsi: **EEGNet (1D) unggul
> akurasi**, sedangkan **CNN topomap kalah akurasi tetapi unggul
> interpretabilitas** (Grad-CAM) — dengan konsekuensi 61K parameter
> (≈23× EEGNet) namun inferensi 2,8× lebih cepat karena citra 64×64 lebih
> kecil dari masukan 1D 64×512. Hasil ini jujur
> menunjukkan bahwa citra 2D tidak otomatis menang — persis skenario yang
> diantisipasi di rancangan.
>
> **Satu catatan keadilan perbandingan:** hanya EEGNet yang dilatih dengan
> augmentasi (`augment_signal_batch`); CNN topomap dilatih tanpa augmentasi
> karena transformasi itu dirancang untuk sinyal 1D. Jadi sebagian selisih
> 0,148 BA mencerminkan resep pelatihan yang belum setara, bukan semata
> keunggulan representasi 1D. Menambahkan augmentasi citra pada jalur topomap
> adalah pekerjaan lanjutan yang jelas.
>
> **Catatan penting:** skor CNN topomap berubah dari 0.884 → 0.844 setelah
> koordinat kanal diganti dari aproksimasi manual ke proyeksi BioSemi64 yang
> sebenarnya. Penyebabnya bukan bug: generator data sintetis menanam pola per
> *region* berdasarkan nama kanal, sedangkan posisi antar-kanal dalam satu
> region kini lebih berdekatan secara geometris. Ini justru bukti bahwa
> perubahan koordinat **benar-benar berpengaruh** pada model berbasis citra —
> dan alasan mengapa montase harus akurat pada data asli.

## Uji signifikansi statistik

Perbedaan skor antar-model tidak dilaporkan sebagai angka mentah saja.
`run_all.py` otomatis memanggil `scripts/significance_test.py`, yang menulis
`results/significance.json` berisi:

| Uji | Basis | Kegunaan |
|---|---|---|
| Wilcoxon signed-rank | BA per fold (berpasangan) | konsistensi arah selisih di 5 fold |
| Bootstrap 95% CI (10.000×) | BA per fold | rentang ketidakpastian selisih rata-rata |
| DeLong (1988) | probabilitas *out-of-fold* per subjek | apakah dua ROC-AUC berbeda nyata |

Implementasi DeLong diverifikasi otomatis — AUC-nya identik dengan
`sklearn.roc_auc_score` (selisih < 1e-12):

```bash
python -m scripts.test_significance    # 8 uji, harus "SEMUA 8 UJI LULUS"
```

> Dengan n = 5 fold, Wilcoxon hanya bisa mencapai p ≈ 0,0625 (daya uji rendah).
> Karena itu DeLong (n = 500 epoch) dan bootstrap CI dipakai sebagai rujukan
> utama; Wilcoxon dilaporkan sebagai pelengkap.

## Catatan untuk penulisan skripsi

- **Bab 3 (Metodologi):** jelaskan preprocessing (bandpass 0.5–45 Hz, Welch),
  interpolasi topomap (thin-plate spline), arsitektur CNN ringan, dan
  GroupKFold subject-independent.
- **Bab 4 (Hasil):** pakai `results/comparison.csv` — diskusikan jujur:
  jika citra 2D menang tipis atau setara dengan 1D, nilai tambah skripsi ada
  pada perbandingan efisiensi + penjelasan visual (Grad-CAM).
- **Keterbatasan:** koordinat kanal di `src/channels.py` diturunkan dari
  montase BioSemi64 (`python -m scripts.make_montage --check` untuk
  memverifikasi) — bukan aproksimasi manual, tetapi tetap proyeksi 2D.
  Data sintetis hanya untuk uji kode.
- **Bahasan anti-kebocoran (nilai plus):** sebutkan bahwa fold uji tidak
  dipakai untuk early stopping; validasi internal diambil per subjek dari fold
  latih. Ini pertanyaan yang hampir pasti muncul saat sidang.
- **Kalau EEGNet kalah/menang jauh:** jangan sesuaikan data agar "bagus".
  Diskusikan bahwa data sintetis punya isyarat rekayasa; pada EEG asli hasil
  antar-model biasanya lebih berdekatan dan lebih rendah dari angka demo.
