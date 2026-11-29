# Rencana Kerja — Dari Data Sintetis ke Data Asli

> Dokumen ini adalah peta jalan operasional. Setiap langkah punya **perintah yang
> bisa dijalankan**, **keluaran yang diharapkan**, dan **kriteria selesai**.
> Jangan lompat langkah: Langkah 0–1 adalah gerbang yang menentukan apakah
> sisanya layak dikerjakan.

> **Konvensi perintah di dokumen ini.** Contoh ditulis untuk **macOS/Linux**
> (`.venv/bin/python`). Di **Windows**:
> - bila venv aktif (ada `(.venv)` di prompt): `python -m scripts.build_dataset ...`
> - bila venv tidak aktif: `.venv\Scripts\python -m scripts.build_dataset ...`
> - bila `run.bat` tersedia (repo versi terbaru): `run.bat -m scripts.build_dataset ...`

**Status awal:** pipeline selesai dan terverifikasi, tetapi seluruh angka Bab 4
masih dari `data/eeg_dataset.npz` sintetis (20 subjek). Belum ada pemuat dataset
asli (`BIDS/EDF → npz` belum ditulis — lihat Lampiran Bab 3, butir 1).

---

## Ringkasan keputusan yang sudah diambil

| Hal | Keputusan | Alasan |
|---|---|---|
| Dataset | **OpenNeuro ds006780** (SFARI_EEG, Molholm dkk. 2025) | BioSemi ActiveTwo 64 kanal — persis montase yang sudah dipakai kode; ada tugas resting-state; lisensi CC0 |
| Kelompok dipakai | **ASD (63) vs TD (40)** dengan data resting-state | SIB (saudara ASD) **dibuang** — bukan TD murni, akan mengaburkan perbandingan |
| Paradigma | Hanya `task-Restingstate` | Tugas lain (ASSR, FAST, motor, dst.) punya potensi ERP yang mengacaukan bandpower resting |
| Format | BDF (BioSemi 24-bit), dibaca dengan MNE | MNE 1.13.2 sudah terpasang di `.venv` |
| Pembagian lipatan | **StratifiedGroupKFold** 5 lipatan, grup = subjek | 63:40 tidak seimbang; GroupKFold biasa bisa menghasilkan lipatan timpang ekstrem (mis. 13:0) |

### Fakta dataset yang sudah diverifikasi

- 136 partisipan total; **103** punya data resting-state (63 ASD, 40 TD).
- Usia 8–14,5 tahun. Ada kolom `ados_css`, `fsiq`, `srs2_total_t` → **bisa dipakai
  untuk analisis korelasi severitas**, nilai tambah nyata dibanding data sintetis.
- Nama kanal: 64 EEG (persis BioSemi64) + 8 EXG + 1 Status.
- **Cacat kecil yang harus ditangani:** kode memakai `FC7, FC8, TP9, TP10`;
  dataset memakai `P9, Iz, AFz, P10`. MNE punya koordinat untuk keempat kanal
  dataset itu, jadi perbaikannya justru **membuang aproksimasi buatan**.
- Setiap subjek punya hingga **6 run** resting-state, masing-masing ~1 menit,
  ± 7 MB per berkas BDF.

---

## Langkah 0 — Gerbang kelayakan (30 menit, WAJIB)

Tujuannya membuktikan tiga hal sebelum berinvestasi berjam-jam: berkasnya bisa
diunduh, MNE bisa membacanya, dan sinyalnya tidak rusak.

> **Panduan langkah-demi-langkah yang sangat detail (dengan tangkapan layar
> verbal, penanganan galat, dan cara manual lewat browser) ada di
> [`docs/PANDUAN_UNDUH_DATA.md`](PANDUAN_UNDUH_DATA.md).** Mulai dari situ bila
> Anda belum pernah mengunduh dari OpenNeuro.

```bash
# 0a. Siapkan lingkungan dulu (sekali saja) — lihat docs/PANDUAN_SETUP_PYTHON.md
#     Windows : klik dua kali setup_env.bat
#     macOS/Linux: bash setup_env.sh
#     lalu AKTIFKAN setiap kali membuka terminal baru:
#     Windows : .venv\Scripts\activate
#     macOS   : source .venv/bin/activate

# Unduh satu subjek uji (± 10 MB) — skrip sudah menyusun polanya
python -m scripts.download_dataset --subset test
python -m scripts.download_dataset --subset test

# 0b. Baca dengan MNE dan periksa
.venv/bin/python - <<'EOF'
import mne, glob
f = sorted(glob.glob("data/raw/ds006780/**/*Restingstate*_eeg.bdf", recursive=True))[0]
raw = mne.io.read_raw_bdf(f, preload=True)
print("kanal :", len(raw.ch_names))
print("sfreq :", raw.info["sfreq"], "Hz")
print("durasi:", round(raw.n_times / raw.info["sfreq"], 1), "detik")
print("kanal EEG:", len(raw.copy().pick("eeg").ch_names))
EOF
```

Keluaran yang diharapkan: **73 kanal** total, **512 Hz**, **64 kanal EEG**,
durasi ± 60 detik.

**Kriteria selesai:** 73 kanal total terbaca (64 EEG + 8 EXG + Status),
sfreq 512 Hz, durasi ± 60 detik, dan `pick("eeg")` menyisakan tepat 64 kanal.

**Jika gagal:** jangan lanjut. Coba ekspor lewat antarmuka OpenNeuro, atau pakai
`openneuro-py`. Laporkan sebelum meneruskan.

---

## Langkah 1 — Putuskan nasib kode sintetis (15 menit)

Ini keputusan yang menentukan kejujuran skripsi Anda.

| Pendekatan | Kelebihan | Kekurangan | Kapan dipilih |
|---|---|---|---|
| **Ganti total** | Bab 4 langsung berisi hasil nyata | Kehilangan pembanding "pipeline terbukti jalan di data bersih" | Jika waktu mendesak |
| **Pertahankan keduanya** | Bisa tunjukkan pipeline berfungsi di data bersih *dan* data nyata | Harus mengerjakan Bab 4 dua kali | **Direkomendasikan** — hasil sintetis jadi lampiran/validasi, bukan temuan |

Rekomendasi: **pertahankan keduanya**, tapi turunkan status data sintetis menjadi
"uji fungsional" di Lampiran, dan pindahkan seluruh klaim ke data asli.

**Kriteria selesai:** keputusan tertulis di catatan Anda sebelum lanjut.

---

## Langkah 2 — Perbaiki montase jadi 64 kanal sejati (1–2 jam)

> **STATUS: SELESAI.** `src/channels.py` sudah memakai 64 kanal BioSemi64
> asli (P9, P10, Iz, AFz), dan `scripts/make_montage.py` sudah dibersihkan dari
> aproksimasi FC7/FC8/TP9/TP10. Terverifikasi: `--check` → COCOK, jarak minimum
> antar kanal **0,161**. Yang tersisa di bawah hanyalah catatan prosesnya.

Ini langkah kode yang **paling berisiko** dan harus dikerjakan pertama, karena
kalau salah, semua topomap dan Grad-CAM Anda salah.

```bash
# 2a. Ubah CHANNELS_64 di src/channels.py menjadi daftar kanal BioSemi asli:
#     Fp1 AF7 AF3 F1 F3 F5 F7 FT7 FC5 FC3 FC1 C1 C3 C5 T7 TP7 CP5 CP3 CP1
#     P1 P3 P5 P7 P9 PO7 PO3 O1 Iz Oz POz Pz CPz Fpz Fp2 AF8 AF4 AFz Fz F2
#     F4 F6 F8 FT8 FC6 FC4 FC2 FCz Cz C2 C4 C6 T8 TP8 CP6 CP4 CP2 P2 P4
#     P6 P8 P10 PO8 PO4 O2

# 2b. Ubah scripts/make_montage.py: hapus blok FC7/FC8/TP9/TP10 (tidak dipakai lagi)
# 2c. Regenerasi koordinat dari MNE
.venv/bin/python -m scripts.make_montage

# 2d. Verifikasi
.venv/bin/python -m scripts.make_montage --check     # harus COCOK
.venv/bin/python -m scripts.make_montage --check     # jarak minimum kanal > 0.1
```

**Kriteria selesai:** `--check` melaporkan COCOK, 64 kanal, tidak ada koordinat
`(0,0)`, jarak minimum antar-kanal > 0,1.

**Jebakan urutan:** urutan `CHANNELS_64` **harus sama** dengan urutan kanal di
data sesudah `pick("eeg")`. Kalau tidak, topomap akan menaruh nilai kanal di
posisi kanal lain — hasilnya tetap "terlihat wajar" dan tidak error, jadi bug ini
paling berbahaya. `scripts/check_dataset.py` menangkap kasus ini (melaporkan
"isi kanal sama tetapi URUTAN berbeda"); `build_dataset.py` juga sudah
menyusun ulang kanal secara eksplisit lewat `raw.reorder_channels()`.

**Jebakan saat regenerasi (sudah dialami):** `scripts/make_montage.py` mengimpor
`COORDS_64` dari `src/channels.py`, dan di sana ada
`assert set(CHANNELS_64) == set(COORDS_64)`. Begitu Anda mengganti
`CHANNELS_64` tetapi belum mengganti `COORDS_64`, assert itu langsung gagal —
termasuk saat menjalankan `make_montage` itu sendiri. Urutan yang benar:

1. Ganti `CHANNELS_64` **dan** `COORDS_64` sekaligus (blok koordinat baru bisa
   dibangun tanpa melewati assert, mis. dengan meng-`exec` `make_montage.py`
   sambil menyuntikkan daftar kanal baru).
2. Baru jalankan `.venv/bin/python -m scripts.make_montage --check`.

**Angka hasil regenerasi yang sudah diverifikasi** (bila Anda mengikuti daftar
kanal di atas): 64 kanal, jarak minimum antar kanal **0,161** (sebelumnya 0,127
pada daftar lama), radius maksimum 1,000, sebaran kuadran 15/11/12/17 dengan 10
kanal di garis tengah — lebih baik daripada daftar aproksimasi sebelumnya.

---

## Langkah 3 — Tulis pemuat BIDS → npz (2–4 jam)

> **STATUS: SELESAI (2026-11-28).** Skrip sudah ditulis dan diuji end-to-end
> pada BIDS tiruan. Yang Anda perlukan hanya menjalankannya pada data asli.
> Lihat `scripts/build_dataset.py` dan `scripts/check_dataset.py`.
>
> Bukti uji: BIDS 4 subjek -> `build_dataset` -> 60 epoch (64 kanal x 512
> sampel, float32) -> `check_dataset` melaporkan struktur benar. 3 bug ditemukan
> dan diperbaiki saat uji ini (deteksi `.fif`, grup `ASD SIBLING` tidak terbuang,
> dan epoching menghasilkan 513 sampel alih-alih 512).

**Langkah A — uji 4 subjek dulu** (Windows, venv tidak perlu aktif):
```bat
.venv\Scripts\python -m scripts.build_dataset --bids-dir data\raw\ds006780 --limit 4 --out data\eeg_sample.npz
.venv\Scripts\python -m scripts.check_dataset --path data\eeg_sample.npz
```

**Langkah B — semua subjek** (10–40 menit):
```bat
.venv\Scripts\python -m scripts.build_dataset --bids-dir data\raw\ds006780 --out data\eeg_dataset_asli.npz
.venv\Scripts\python -m scripts.check_dataset --path data\eeg_dataset_asli.npz
```

**Langkah C — latih pada data asli** (2–3 jam tanpa GPU):
```bat
.venv\Scripts\python run_all.py --data data\eeg_dataset_asli.npz
```

**macOS / Linux:** sama, ganti `.venv\Scripts\python` dengan `.venv/bin/python`
dan `\` dengan `/`.

### Bila Langkah A melaporkan `0 epoch`

Jalankan audit pada satu berkas — ia membandingkan high-pass 1/2/3/4 Hz dan
langsung menyimpulkan berapa epoch yang lolos dengan pengaturan sekarang:

```bat
.venv\Scripts\python -m scripts.build_dataset --single data\raw\ds006780\sub-1501\eeg\sub-1501_task-Restingstate_run-01_eeg.bdf --audit
```

Baca baris terakhirnya (`epoch lolos: X/Y`). Bila perlu, tambahkan
`--hp-epoch 4.0` atau longgarkan `--reject-uv` ke `200`–`250`; jangan lebih
tanpa alasan yang bisa dipertanggungjawabkan di Bab 4.

**Opsi penting `build_dataset`:**

| Opsi | Default | Kapan diubah |
|---|---|---|
| `--task` | `Restingstate` | hanya jika memakai paradigma lain |
| `--epoch-seconds` | `4.0` | samakan dengan `epoch_seconds` di config.yaml |
| `--target-sfreq` | `128` | samakan dengan `sfreq` di config.yaml |
| `--reject-uv` | `150` | naikkan bila terlalu banyak epoch terbuang pada data anak |
| `--hp-epoch` | `3.0` | **high-pass khusus epoching.** Ini pengendali utama penolakan artefak. Turunkan ke 1–2 bila sinyal sangat bersih; 0 = matikan |
| `--filter-low` | `0.5` | **jangan diubah.** high-pass sinyal broadband; dipakai menghitung pita delta 0,5–4 Hz |
| `--max-epoch-per-subjek` | `0` (semua) | set 12–15 bila berkas terlalu besar atau waktu latih mepet |
| `--limit` | `0` (semua) | **selalu pakai 4 dulu** untuk uji cepat |

> **Mengapa dua nilai high-pass?** Epoching butuh sinyal yang sudah dibuang
> drift-nya (3 Hz) supaya blink tidak menolak semua epoch. Bandpower butuh
> pita delta 0,5–4 Hz yang hanya ada di sinyal broadband. Pada data uji,
> power delta di sinyal 3 Hz **5.500x lebih kecil** daripada di sinyal
> broadband — memakai satu sinyal untuk keduanya akan menghapus fitur delta.
> Karena itu `.npz` menyimpan `X` (bersih, untuk EEGNet/CNN) dan
> `X_bandpower` (broadband, untuk fitur baseline).

Selain `.npz`, skrip menulis `<out>_meta.csv` berisi `ados_css`, `fsiq`, `age`,
`sex`, `srs2_total_t` per subjek — ini bahan analisis severitas di Langkah 9.

### Catatan penting: skrip ini MENOLAK data bila montase belum diperbaiki

Bila `CHANNELS_64` masih memuat `FC7/FC8/TP9/TP10` (aproksimasi), skrip akan
mencetak:

```
[lewati] kanal tidak tersedia: ['FC7', 'FC8', 'TP9', 'TP10'] -> 0 epoch
[gagal] tidak ada subjek yang berhasil diproses
```

Ini **disengaja**: lebih baik gagal terang-terangan daripada menghasilkan
topomap yang salah tanpa gejala. Kerjakan Langkah 2 lebih dulu.

---

### Catatan lama (sudah tidak relevan — pekerjaan ini selesai)


```bash
# Berkas yang dibuat: scripts/build_dataset.py
.venv/bin/python -m scripts.build_dataset \
    --bids-dir data/raw/ds006780 \
    --task Restingstate \
    --epoch-seconds 4 --target-sfreq 128 \
    --out data/eeg_dataset_asli.npz
```

**Yang harus dilakukan skrip ini, berurutan:**

1. **Pilih partisipan**: dari `participants.tsv`, ambil `group ∈ {ASD, TD}` dan
   `completed_Resting_state == yes`; buang SIB dan grup NAN. Simpan `ados_css`,
   `fsiq`, `age` sebagai metadata → nanti dipakai analisis severitas.
2. **Gabung run**: tiap subjek punya 1–6 run; sambung berurutan, sisipkan jeda
   (jangan samakan ujung run yang berbeda).
3. **Pilih kanal**: `raw.pick("eeg")` → harus menyisakan tepat 64 kanal; buang
   EXG1–8 dan Status (Status dipakai dulu untuk deteksi marker bila perlu).
4. **Filter**: `raw.filter(0.5, 45)` — **sama** dengan `config.yaml`.
5. **Re-referencing**: `raw.set_eeg_reference("average")` — **wajib dicatat** di
   Bab 3, karena data sintetis tidak memakainya.
6. **Downsample** 512 → 128 Hz (`raw.resample(128)`), agar `epoch_seconds: 4.0`
   menghasilkan 512 sampel seperti sekarang.
7. **Epoching** 4 detik tanpa overlap. Buang epoch dengan amplitudo ekstrem
   (mis. `reject=dict(eeg=150e-6)`) dan epoch yang bertumpuk artefak.
8. **Simpan** `X (n_epoch, 64, 512) float32`, `y` (0=TD, 1=ASD), `subject_id`,
   `sfreq=128`, `ch_names`. **float32, bukan float64** — ini yang membuat ukuran
   berkas ~2× lebih kecil.

**Kriteria selesai:**
```bash
.venv/bin/python - <<'EOF'
import numpy as np
d = np.load("data/eeg_dataset_asli.npz", allow_pickle=True)
print(d.files, d["X"].shape, d["X"].dtype)
subs = np.unique(d["subject_id"])
print("subjek:", len(subs), "| ASD:", len(np.unique(d["subject_id"][d["y"]==1])))
bad = [s for s in subs if len(np.unique(d["y"][d["subject_id"]==s])) > 1]
print("subjek multi-kelas (HARUS 0):", len(bad))
EOF
```
Ekspektasi: ± 100 subjek, 2.000–6.000 epoch. Berkas **< 400 MB** (float32,
epoch secukupnya — kalau lebih, kurangi epoch per subjek secara acak berimbang).

---

## Langkah 4 — Perbaiki pembagian lipatan (1 jam)

`GroupKFold` biasa **tidak aman** untuk 63:40 dengan 5 lipatan.

```bash
# Ubah src/train_baseline.py, train_eegnet.py, train_topomap_cnn.py:
#   from sklearn.model_selection import GroupKFold
# menjadi StratifiedGroupKFold, dengan shuffle=True dan random_state dari config
```

Lalu **buang semua asumsi "4 subjek uji per lipatan"** — asumsi itu hanya benar
untuk 20 subjek seimbang. Ganti dengan pencatatan dinamis per lipatan.

**Kriteria selesai:** cetak komposisi tiap lipatan dan simpan ke
`results/fold_composition.json`; setiap lipatan harus memuat ≥ 1 subjek ASD dan
≥ 1 subjek TD.

**Jebakan:** `StratifiedGroupKFold` di scikit-learn versi lama tidak punya
`shuffle`. Periksa versi; bila belum ada, pakai `GroupShuffleSplit` bertingkat
manual atau `StratifiedKFold` pada level subjek (bukan epoch) lalu petakan balik.

---

## Langkah 5 — Jalankan baseline lebih dulu (1–2 jam)

Jangan langsung ke deep learning. Baseline klasik cepat dan sifatnya
menentukan: kalau SVM tidak bisa memisahkan sama sekali (AUC ± 0,5), masalahnya
ada di data atau fitur, bukan di arsitektur.

```bash
.venv/bin/python -c "
import run_all" # atau langsung modul baselinenya
.venv/bin/python -m src.train_baseline
```

**Kriteria selesai:** `results/baseline_metrics.json` berisi 5 lipatan valid;
AUC dilaporkan apa adanya.

**Yang harus Anda siapkan mentalnya:** kemungkinan besar AUC **jauh lebih rendah**
daripada 0,998 sintetis. Literatur ASD vs TD resting-state umumnya berkisar
0,65–0,85. Angka rendah **bukan kegagalan** — itu hasil nyata yang justru lebih
kredibel di sidang.

---

## Langkah 6 — Latih model deep learning (4–8 jam, bisa semalam)

```bash
.venv/bin/python -m src.train_eegnet
.venv/bin/python -m src.train_topomap_cnn
```

**Sebelum mulai, sesuaikan `config.yaml`:**

| Parameter | Sintetis | Untuk data asli | Alasan |
|---|---|---|---|
| `dl_epochs` | 60 | 50–80 | tetap, pantau kurva |
| `dl_early_stopping` | 15 | 15–20 | data nyata lebih berisik |
| `n_splits` | 5 | 5 | boleh dicoba 10 lipatan bila waktu cukup |

**Kriteria selesai:** 5/5 lipatan valid, tidak ada NaN, `*_oof.npz` lengkap.

**Jebakan waktu:** 2 vCPU tanpa GPU. Data asli 5–10× lebih banyak epoch daripada
sintetis, jadi perkirakan **beberapa kali lipat** dari 30–35 menit. Jalankan
dengan `nohup`/latar belakang, jangan di terminal yang bisa tertutup.

---

## Langkah 7 — Kembalikan keadilan perbandingan (2–3 jam) — **SANGAT DIREKOMENDASIKAN**

Bab 4 sekarang mencatat bahwa CNN topomap dilatih **tanpa augmentasi** sementara
EEGNet memakai. Untuk data asli, latih juga CNN topomap dengan augmentasi
khusus citra:

- flip kiri-kanan (otak simetris — aman secara fisiologis),
- pergeseran ≤ 4 piksel,
- noise Gaussian ringan.

Lalu laporkan **dua versi**: tanpa dan dengan augmentasi. Ini langsung menjawab
pertanyaan penguji yang sudah kita siapkan di `PANDUAN_SIDANG.md`.

**Kriteria selesai:** ada dua baris CNN topomap di tabel hasil, dengan penjelasan
resep pelatihan masing-masing.

---

## Langkah 8 — Tulis ulang Bab 3 dan Bab 4 (3–5 hari)

Ini bagian yang paling banyak berubah, karena hampir semua angka berganti.

**Bab 3 — bagian yang wajib diubah:**

| Bagian | Perubahan |
|---|---|
| 3.2 Dataset | Ganti seluruhnya: ds006780, 103 subjek (63 ASD/40 TD), usia 8–14,5; sebutkan SIB dibuang dan alasannya; sitasi DOI + lisensi CC0 |
| 3.3 Praproses | Tambah re-referencing *average*, downsample 512→128, kriteria penolakan epoch |
| 3.6.1 Montase | Kanal sekarang BioSemi asli (P9/Iz/AFz/P10), bukan aproksimasi |
| 3.7 Validasi | Ganti `GroupKFold` → `StratifiedGroupKFold` + alasan ketidakseimbangan |
| 3.8.2 Augmentasi | Perbarui setelah Langkah 7 |
| 3.11 Etika | **Wajib**: data sekunder publik, lisensi CC0, tidak ada persetujuan baru yang diperlukan — dan cantumkan nomor etik/keterangan dari prodi Anda |

**Bab 4 — bagian yang wajib diubah:** 4.1 (semua angka), 4.2 (tabel utama),
4.3 (efisiensi — bisa berubah karena lebih banyak data), 4.4 (signifikansi: dengan
n = 5 uji Wilcoxon **masih** tidak berdaya; pertimbangkan 10 lipatan), 4.5
(pembahasan — alasan CNN kalah bisa berbeda pada data nyata), 4.6 (keterbatasan:
"data sintetis" **dihapus**, diganti keterbatasan dataset asli).

**Kriteria selesai:** tidak ada lagi kata "sintetis" di Bab 3/4 selain di bagian
yang secara eksplisit membahas validasi pipeline.

---

## Langkah 9 — Analisis tambahan yang menaikkan nilai skripsi (2–3 hari)

Data asli membuka peluang yang tidak mungkin dilakukan pada data sintetis:

1. **Sudah disiapkan di dataset**: kolom `ados_css` (severitas) → uji korelasi
   antara probabilitas model dan skor ADOS. Ini pertanyaan klinis nyata.
2. **Analisis per-pita** (butir 5 di Lampiran Bab 3): pita mana yang paling
   diskriminatif? Bandingkan dengan temuan literatur (theta frontal, alpha
   oksipital).
3. **Kontrol usia/IQ**: ASD dan TD mungkin berbeda usia atau FSIQ. Uji apakah model
   sebenarnya belajar dari usia, bukan kondisi — ini pertanyaan penguji yang
   tajam dan Anda sudah punya datanya.

**Kriteria selesai:** minimal satu analisis tambahan punya tabel + grafik sendiri.

---

## Langkah 10 — Perbarui seluruh dokumen pendukung (1–2 hari)

| Berkas | Yang diperbarui |
|---|---|
| `README.md` | Tabel hasil, catatan dataset, cara mengunduh |
| `docs/PANDUAN_SIDANG.md` | Angka baru, Q&A baru (mis. "kenapa AUC turun drastis?") |
| `scripts/make_report.py` + `make_pdf.py` | Regenerasi PDF dari hasil baru |
| `results/report.pdf` | Unggah ulang ke Drive, bagikan tautan baru |
| `docs/BAB3/BAB4` | Verifikasi ulang angka (skrip 28-pemeriksaan yang sudah ada) |

---

## Urutan waktu yang disarankan

| Pekan | Fokus | Keluaran |
|---|---|---|
| 1 | Langkah 0–4 | Gerbang lolos, montase benar, npz terbentuk, lipatan benar |
| 2 | Langkah 5–6 | Baseline + kedua model DL selesai dilatih |
| 3 | Langkah 7–9 | Perbandingan adil + analisis tambahan |
| 4 | Langkah 10 | Bab 3/4 final, PDF, latihan sidang |

**Total realistis: 3–4 pekan** bila dikerjakan konsisten. Langkah 2, 4, dan 6
adalah yang paling mudah memakan waktu ekstra.

---

## Risiko utama dan cara mengatasinya

| Risiko | Kemungkinan | Dampak | Mitigasi |
|---|---|---|---|
| Unduhan diblokir/kuota | Sedang | Sedang | Uji Langkah 0 lebih dulu; bila gagal, pakai `openneuro-py` atau minta bantuan lab |
| Hasil AUC mendekati 0,5 | Sedang | Tinggi | Itu temuan yang sah. Laporkan sebagai bukti kesulitan tugas, bukan kegagalan. Siapkan pembahasan tentang keterbatasan bandpower |
| Waktu komputasi melebihi tenggat | Tinggi | Tinggi | Batasi epoch per subjek (mis. 12), turunkan `dl_epochs`, atau kurangi lipatan |
| Montase salah tanpa gejala | Sedang | **Sangat tinggi** | Uji kanal buatan seperti di Langkah 2 |
| Penguji menanyakan etik | Sedang | Tinggi | Siapkan surat keterangan dari prodi sejak sekarang; data CC0 tetap perlu pernyataan |

---

## Hal yang TIDAK perlu Anda kerjakan

Agar tidak membuang waktu:

- **Jangan** mengejar angka setinggi data sintetis. Kejar **kejujuran dan
  konsistensi**.
- **Jangan** mencoba menyeimbangkan 63:40 dengan SMOTE/oversampling tanpa
  membahasnya. Ketidakseimbangan ringan ini wajar; cukup laporkan sensitivitas
  dan spesifisitas terpisah.
- **Jangan** memakai SIB sebagai TD hanya untuk menambah data.
- **Jangan** menghapus data sintetis dari repo — ia berguna sebagai uji regresi
  pipeline bila kode berubah lagi.

---

## Satu hal yang harus Anda putuskan lebih dulu

Dataset ini bersifat **sekunder dan publik (CC0)**. Banyak program studi tetap
mewajibkan **surat keterangan bebas etik / etik exemption** untuk penggunaan data
sekunder, walaupun Anda tidak mengambil data sendiri. **Tanyakan ke pembimbing
Anda sebelum mulai menulis Bab 3**, karena jawabannya bisa mengubah rumusan
subbab 3.11 Etika.
