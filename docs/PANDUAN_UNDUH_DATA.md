# Panduan Unduh Data — Sangat Detail, Satu Per Satu

> Dokumen ini untuk Anda yang **belum pernah** mengunduh data dari OpenNeuro.
> Tidak ada istilah yang diasumsikan. Ikuti berurutan.

> **Disk penuh di tengah unduhan?** Baca dulu
> **[DISK_PENUH_SAAT_UNDUH.md](DISK_PENUH_SAAT_UNDUH.md)** — berkas yang sudah
> terunduh tidak hilang, dan ada cara menyelesaikannya tanpa mengulang dari nol.

**Yang perlu Anda tahu lebih dulu:** OpenNeuro **tidak** menyimpan berkas secara
biasa. Berkas disimpan di balik sistem `git-annex`, jadi:
- tombol "klik kanan → Save link as" **tidak berfungsi**
- membuka tautan berkas langsung di browser akan menghasilkan **galat**
- berkas **harus** diambil lewat aplikasi/tool khusus, atau lewat tombol unduh
  di halaman web OpenNeuro

Karena itu ada **dua cara**. Pilih cara yang paling nyaman.

| Cara | Cocok untuk | Kesulitan | Butuh apa |
|---|---|---|---|
| **A. Satu perintah** (disarankan) | Semua orang, terutama bila ingin mengunduh semua data nanti | Mudah — hanya salin-tempel | Python + internet |
| **B. Lewat browser** | Bila cara A gagal (jaringan kampus sering memblokir) | Sedang — banyak klik | Browser saja |

---

# CARA A — Satu perintah (disarankan)

## A-1. Buka terminal di folder proyek

**Windows:**
1. Buka **File Explorer**, masuk ke folder `EEG-Sempro` (folder yang berisi
   `README.md`, `app.py`, `run_all.py`).
2. Klik pada **kolom alamat** di atas (yang menampilkan path folder).
3. Ketik `cmd` lalu tekan **Enter**. Jendela hitam akan terbuka.

**macOS:**
1. Buka **Finder**, masuk ke folder `EEG-Sempro`.
2. Klik kanan pada folder → **Services** → **New Terminal at Folder**.
   (Bila tidak ada: buka **Terminal** lalu ketik `cd ` dan **seret** folder
   `EEG-Sempro` ke jendela Terminal, lalu Enter.)

**Linux:**
```bash
cd ~/EEG-Sempro      # sesuaikan dengan lokasi folder Anda
```

**Cek Anda berada di folder yang benar:**
```bash
ls
```
Harus muncul `README.md`, `app.py`, `src`, `scripts`. Bila tidak, ulangi A-1.

---

## A-2. Aktifkan lingkungan Python (venv)

> **Bila muncul `The system cannot find the path specified`**, artinya folder
> `.venv` belum ada di komputer Anda — folder itu memang sengaja tidak ikut
> GitHub (lihat `.gitignore` baris pertama). **Lewati dulu ke
> [`docs/PANDUAN_SETUP_PYTHON.md`](PANDUAN_SETUP_PYTHON.md)**: cukup klik dua
> kali `setup_env.bat`, tunggu 5–20 menit, lalu kembali ke sini.

Proyek ini punya `.venv`. Anda harus "masuk" ke dalamnya.

**Windows:**
```
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

**Tanda berhasil:** muncul `(.venv)` di awal baris terminal.

**Bila venv belum ada**, buat dulu:
```bash
python -m venv .venv
# lalu aktifkan seperti di atas, kemudian:
pip install -r requirements.txt
```

---

## A-3. Pasang alat unduh (sekali saja, ± 1 menit)

Bila venv sudah aktif (ada `(.venv)` di prompt):
```bash
pip install openneuro-py
```

Bila venv **belum** aktif, pakai jalur lengkap Python (selalu bekerja di Windows):
```bat
.venv\Scripts\python -m pip install openneuro-py
```

**Tanda berhasil:** baris terakhir berbunyi `Successfully installed openneuro-py-...`

**Bila muncul `ERROR: externally-managed-environment`** (umum di Linux/macOS
yang lebih baru), tambahkan `--user` atau gunakan venv seperti di A-2.

---

## A-4. Uji dengan SATU subjek lebih dulu (± 10 MB, 1–3 menit)

**Jangan langsung mengunduh semuanya.** Uji dulu.

Bila venv sudah aktif (ada `(.venv)` di prompt):
```bash
python -m scripts.download_dataset --subset test
```

Bila venv belum aktif:
```bat
.venv\Scripts\python -m scripts.download_dataset --subset test
```

Yang akan terjadi, berurutan:

1. Muncul perintah lengkapnya (transparan, bukan sihir).
2. Muncul bar progres unduhan.
3. Di akhir, muncul ringkasan seperti ini:

```
==================================================================
SELESAI
==================================================================
  berkas terunduh : 8
  total ukuran    : 9.4 MB
  folder          : /Users/nama/EEG-Sempro/data/raw/ds006780
  berkas EEG (BDF): 2
     - sub-1501_task-Restingstate_run-01_eeg.bdf
     - sub-1501_task-Restingstate_run-02_eeg.bdf
```

**Kriteria berhasil:** ada minimal **1 berkas `*_eeg.bdf`** dan ukurannya
beberapa MB. Kalau muncul `[awas] tidak ada berkas *_eeg.bdf`, lihat bagian
"Kalau gagal" di bawah.

**Ingin lihat perintahnya saja tanpa mengunduh?**
```bash
python -m scripts.download_dataset --subset test --dry-run
```

---

## A-5. Buka berkasnya dengan Python (uji bahwa data benar-benar sehat)

**Windows** — salin seluruh blok ini ke terminal, lalu Enter:

```
python -c "import mne,glob; f=sorted(glob.glob('data/raw/ds006780/**/*Restingstate*_eeg.bdf',recursive=True))[0]; raw=mne.io.read_raw_bdf(f,preload=True); print('berkas  :',f); print('kanal   :',len(raw.ch_names)); print('sfreq   :',raw.info['sfreq'],'Hz'); print('durasi  :',round(raw.n_times/raw.info['sfreq'],1),'detik'); print('kanal EEG:',len(raw.copy().pick('eeg').ch_names))"
```

**macOS / Linux** — lebih mudah dibaca:

```bash
python - <<'EOF'
import mne, glob
f = sorted(glob.glob("data/raw/ds006780/**/*Restingstate*_eeg.bdf", recursive=True))[0]
raw = mne.io.read_raw_bdf(f, preload=True)
print("berkas    :", f)
print("kanal     :", len(raw.ch_names))
print("sfreq     :", raw.info["sfreq"], "Hz")
print("durasi    :", round(raw.n_times / raw.info["sfreq"], 1), "detik")
print("kanal EEG :", len(raw.copy().pick("eeg").ch_names))
EOF
```

**Keluaran yang diharapkan:**

```
berkas    : data/raw/ds006780/sub-1501/eeg/sub-1501_task-Restingstate_run-01_eeg.bdf
kanal     : 73
sfreq     : 512.0 Hz
durasi    : 60.0 detik
kanal EEG : 64
```

Angka penting: **73 kanal total** (64 EEG + 8 EXG + 1 Status), **512 Hz**,
**64 kanal EEG**. Bila ketiganya cocok, Langkah 0 **LULUS** — data ini layak
dipakai dan Anda boleh lanjut.

---

## A-6. Unduh data resting-state (pilih ukurannya dulu)

Lakukan **hanya setelah** A-5 lulus.

### Ukuran sebenarnya (sudah diukur, bukan perkiraan)

Dataset ini **besar**. Satu berkas BDF = **7,08 MB** (63 detik rekaman).
Tersedia **686 berkas BDF resting-state** dari **131 subjek**.

| Perintah | Isi | Ukuran | Subjek ASD/TD |
|---|---|---|---|
| `--subset rest1` | run-01 saja | **0,95 GB** | 103 (2 subjek tanpa run-01) |
| `--subset rest2` | run-01 & run-02 | **1,85 GB** | 103 |
| `--subset rest3` | run-01 s/d run-03 | **2,70 GB** | 103 |
| `--subset rest` | semua run (1–7) | **4,91 GB** | 103 |

> Versi panduan sebelumnya menyebut "± 1–3 GB". Itu **salah** dan menyebabkan
> disk penuh. Angka di tabel ini diambil dari metadata penyimpanan dataset.

### Cek dulu: apa yang sudah terunduh?

```bash
python -m scripts.download_dataset --status
```

Perintah ini **tidak mengunduh apa pun**. Ia melaporkan berapa subjek ASD/TD
yang sudah lengkap, berapa run per subjek, dan apakah sudah cukup untuk
melanjutkan. Jalankan ini dulu setiap kali unduhan terputus.

### Unduh

```bash
python -m scripts.download_dataset --subset rest2
```

Skrip ini **memeriksa ruang disk lebih dulu** dan membatalkan sebelum mulai
bila tidak cukup — jadi tidak lagi gagal di tengah setelah 8 jam.

**Tips agar tidak terputus:**
- **Windows:** biarkan jendela terminal terbuka; jangan tutup laptop.
- **macOS:** jalankan `caffeinate -i python -m scripts.download_dataset --subset rest2`
  agar Mac tidak tidur.
- **Linux:** `nohup python -m scripts.download_dataset --subset rest2 > unduh.log 2>&1 &`
  lalu pantau dengan `tail -f unduh.log`.

### Bila terputus di tengah jalan

1. Jalankan `--status` untuk melihat apa yang sudah ada.
2. Jalankan perintah unduh yang sama lagi — berkas yang sudah lengkap
   **dilewati**, tidak diunduh ulang.

### Bila muncul `No space left on device` (Errno 28)

Disk penuh. Berkas yang sudah terunduh **tidak hilang**. Pilih satu:

- Kosongkan disk (mis. `D:\`), lalu ulangi perintah yang sama.
- Pindahkan data ke disk lain:
  ```bash
  python -m scripts.download_dataset --subset rest2 --target-dir E:\EEG-data\ds006780
  ```
- Unduh lebih sedikit run: `--subset rest1` (0,95 GB).

Cek sisa ruang disk di Windows:
```bat
wmic logicaldisk get deviceid,freespace,size
```

### Hemat disk tanpa unduh ulang

Bila sebagian besar run sudah terunduh tetapi disk penuh, **jangan** mulai dari
nol. Sisakan run yang Anda perlukan dan hapus sisanya:

```bat
REM 1. Lihat apa yang akan dihapus (TIDAK menghapus apa pun)
.venv\Scripts\python -m scripts.download_dataset --hapus-run-diatas 2

REM 2. Bila daftarnya benar, hapus sungguhan
.venv\Scripts\python -m scripts.download_dataset --hapus-run-diatas 2 --ya
```

`--hapus-run-diatas 2` menyisakan `run-01` dan `run-02`, membebaskan sekitar
**3,0 GB** dari kondisi penuh. Hasilnya tetap **103 subjek ASD/TD**, dan
2 run = **30 epoch per subjek** — lebih dari cukup (batas minimum 40 subjek
× 2 run).

Setelah itu cek dengan `--status`, lalu lanjut ke Langkah 3.

---

# CARA B — Lewat browser (bila Cara A gagal)

Jaringan kampus, kantor, atau hotel sering memblokir alat seperti ini. Bila
demikian, pakai browser.

## B-1. Buka halaman dataset

Salin tautan ini ke browser:

```
https://openneuro.org/datasets/ds006780/versions/1.0.0
```

## B-2. Masuk ke folder subjek

1. Klik tab **"Files"** (di bagian atas halaman).
2. Anda akan melihat daftar folder: `sub-10003`, `sub-10025`, `sub-1501`, dst.
3. Klik folder **`sub-1501`** (huruf besar/kecil harus tepat).
4. Klik folder **`eeg`**.

## B-3. Unduh berkas

1. Cari berkas bernama **`sub-1501_task-Restingstate_run-01_eeg.bdf`**.
2. Klik berkas itu → akan muncul panel di kanan.
3. Klik tombol **Download** (ikon panah ke bawah).
4. Browser akan mengunduh berkas ± **7 MB**.

> **Penting:** bila Anda mengklik nama berkas dan browser menampilkan halaman
> galat atau teks aneh, itu normal — berkas tidak bisa dibuka langsung.
> Gunakan tombol **Download**, bukan klik-kanan-save.

## B-4. Pindahkan ke folder proyek

Berkas yang terunduh biasanya ada di folder **Downloads**. Pindahkan ke:

```
EEG-Sempro/data/raw/ds006780/sub-1501/eeg/
```

**Windows (lewat File Explorer):**
1. Buka folder `EEG-Sempro` → masuk ke `data` → `raw`.
2. Bila folder `ds006780` belum ada, buat: klik kanan → **New** → **Folder** →
   namai `ds006780`.
3. Di dalamnya buat folder `sub-1501`, di dalamnya lagi buat folder `eeg`.
4. Pindahkan berkas `.bdf` dari Downloads ke folder `eeg` itu.

**macOS / Linux (lewat terminal):**
```bash
mkdir -p data/raw/ds006780/sub-1501/eeg
mv ~/Downloads/sub-1501_task-Restingstate_run-01_eeg.bdf \
   data/raw/ds006780/sub-1501/eeg/
```

## B-5. Verifikasi

Jalankan perintah yang **sama** seperti A-5. Bila keluarannya sama
(73 kanal, 512 Hz, 64 kanal EEG), berhasil.

> **Catatan:** dengan Cara B Anda hanya mendapat **satu** berkas. Untuk
> menganalisis seluruh dataset (100+ subjek), Cara A jauh lebih praktis.
> Cara B terutama berguna untuk **membuktikan** bahwa data bisa diakses
> sebelum Anda memutuskan lanjut.

---

# Kalau gagal — cari gejalanya di sini

| Gejala | Artinya | Yang harus dilakukan |
|---|---|---|
| `ERROR: Could not find a version that satisfies the requirement openneuro-py` | Tidak ada internet, atau PyPI diblokir | Coba jaringan lain (hotspot HP) |
| `Timeout when retrieving metadata` | Server OpenNeuro lambat/diblokir | Coba lagi sekali; bila tetap, pakai Cara B |
| `[gagal] tidak ada subjek yang berhasil` | Pola `--include` tidak cocok | Pastikan `--dataset ds006780` dan `--subset test` |
| `[awas] tidak ada berkas *_eeg.bdf` | Unduhan jalan tapi tidak mengambil berkas EEG | Jalankan dengan `--dry-run`, periksa polanya |
| Unduhan berhenti di tengah | Koneksi terputus | Jalankan perintah yang sama lagi (melanjutkan) |
| `No module named mne` | venv belum aktif | Ulangi A-2, pastikan ada `(.venv)` |
| `No module named scripts` | Tidak berada di folder proyek | Ulangi A-1, pastikan `ls` menampilkan `scripts` |
| Berkas `.bdf` ukurannya 0 KB | Unduhan gagal, bukan data asli | Hapus, ulangi |
| `File is not a BDF file` | Yang terunduh berkas HTML (halaman galat) | Ulangi lewat tombol Download, atau pakai Cara A |

---

# Setelah Langkah 0 lulus, apa selanjutnya?

**Berhenti di sini dan laporkan ke saya** bahwa A-5/B-5 berhasil. Saya akan
kerjakan **Langkah 2** (perbaikan montase `src/channels.py`) untuk Anda, karena
langkah itu teknis dan mudah salah. Setelah itu baru Anda mengunduh seluruh
data (A-6) dan menjalankan `build_dataset`.

**Jangan** langsung mengunduh semuanya sebelum Langkah 0 lulus — bila ada
masalah akses, Anda akan membuang waktu mengunduh 2 GB untuk data yang tidak
bisa dipakai.
