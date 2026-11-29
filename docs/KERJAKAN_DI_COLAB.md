# Laptop Penuh? Kerjakan di Colab — dan Ini yang Boleh Dihapus

> **Dua pertanyaan yang dijawab dokumen ini:**
> 1. Boleh tidak folder lama dihapus? → **Boleh, semuanya bisa dibuat ulang.**
> 2. Boleh dikerjakan online saja? → **Boleh, dan memang lebih cocok untuk
>    kondisi Anda.**

---

## Bagian 1 — Apa yang boleh dihapus

Hal terpenting: **tidak ada berkas di laptop Anda yang tidak bisa dibuat ulang.**
Kode ada di GitHub. Data ada di OpenNeuro. Hasil latihan bisa dilatih ulang.
Model sintetis bisa dibuat ulang dengan satu perintah.

### Aman dihapus (bisa dibuat ulang)

| Yang dihapus | Ukuran | Cara membuat lagi |
|---|---|---|
| `data\raw\ds006780\` | 3,9 GB | unduh ulang (atau buat di Colab) |
| `data\eeg_dataset.npz` | 61 MB | `python -m scripts.build_dataset` |
| `.venv\` | ± 1,5 GB | klik dua kali `setup_env.bat` |
| `results\` | ± 5 MB | `python run_all.py` |
| `D:\EEG-Sempro` seluruhnya | ± 5,6 GB | unduh ZIP dari GitHub |

### Jangan dihapus (tidak ada di mana pun)

| Yang disimpan | Kenapa penting |
|---|---|
| `D:\Documents\Boy\SEMPRO\*.docx` | Bab 3 & Bab 4 tulisan Anda sendiri — tidak ada di GitHub |
| File skripsi lain di luar folder proyek | sama |

**Aturannya sederhana:** yang ada di dalam `D:\EEG-Sempro` aman dihapus.
Yang ada di luar folder itu, periksa dulu.

### Bila ingin menyimpan "untuk jaga-jaga"

Sebelum menghapus, salin **hanya hasil** ke Google Drive (± 5 MB, bukan 4 GB):

1. Buka **drive.google.com**
2. Buat folder `EEG-Sempro-Hasil`
3. Unggah isi `D:\EEG-Sempro\results\` (metrik, gambar, laporan)

Kode tidak perlu disalin — sudah ada di GitHub.

---

## Bagian 2 — Kerja di Colab (laptop tidak dipakai menyimpan apa pun)

### Kenapa Colab cocok untuk Anda

| | Laptop Anda | Google Colab |
|---|---|---|
| Ruang disk | penuh | 78 GB gratis |
| GPU | tidak ada | T4 gratis |
| waktu latih | 2–3 jam | 20–40 menit |
| penyimpanan di laptop | 5,6 GB | **0** |
| biaya | – | gratis |

Yang tetap butuh laptop hanyalah **browser**.

---

## Langkah-langkah (sekali saja, ± 10 menit)

### Langkah 1 — Kosongkan ruang

Hapus `D:\EEG-Sempro` seluruhnya (folder, bukan file lain di luarnya).

Disk Anda akan bertambah sekitar **5,6 GB**.

> Tidak yakin? Ganti nama dulu menjadi `D:\EEG-LAMA` dan baru hapus setelah
> Colab berjalan lancar.

### Langkah 2 — Buka notebook di Colab

Klik tautan ini:

**https://colab.research.google.com/github/BoyLelah/EEG-Sempro/blob/main/EEG_Sempro_Colab.ipynb**

Lalu **File → Save a copy in Drive** agar salinan Anda tersimpan.

### Langkah 3 — Aktifkan GPU (gratis)

Menu **Runtime → Change runtime type**
→ **Hardware accelerator: T4 GPU**
→ **Save**

Tanpa ini pelatihan tetap jalan, tetapi 10x lebih lambat.

### Langkah 4 — Jalankan sel 1 sampai 5

Tekan `Shift+Enter` di setiap sel, dari atas ke bawah.

- Sel 1: ambil kode dari GitHub
- Sel 2: pasang paket (± 2 menit)
- Sel 3: cek GPU
- Sel 4: cek ruang disk Colab
- **Sel 5: unduh + bangun + latih** (± 1 jam) ← ini yang lama

Sel 5 akan menampilkan progres unduhan. Biarkan tab terbuka.

### Langkah 5 — Simpan hasil

Setelah Sel 5 selesai, jalankan **Sel 8** untuk menyimpan hasil ke Google Drive.

Hasilnya di Drive folder **EEG-Sempro**: metrik, gambar, dan `hasil_eeg.zip`
(± 1 MB). Itu bahan Bab 4.

---

## Berapa besar yang diunduh di Colab?

| Subset | Ukuran | Subjek ASD/TD |
|---|---|---|
| `rest1` | 0,95 GB | 103 |
| `rest2` (dipakai notebook) | 1,85 GB | 103 |
| `rest3` | 2,70 GB | 103 |
| `rest` | 4,91 GB | 131 |

Notebook memakai `rest2` — 2 run per subjek, 30 epoch per subjek, lebih dari
cukup untuk skripsi ini. Jauh lebih hemat daripada laptop Anda yang hanya
punya sisa < 1 GB.

---

## Bila Colab terputus

Terjadi pada Colab gratis. Tidak ada yang hilang dari laptop Anda.

1. **Runtime → Restart session**
2. Jalankan Sel 1 dan Sel 2 lagi
3. Jalankan Sel 5 lagi — berkas yang sudah ada **dilewati**

Agar tidak pernah unduh ulang, ganti isi Sel 5 menjadi:

```python
!python -m scripts.colab_run --subset rest2 --drive
```

Dataset disimpan ke Drive. Sesi berikutnya langsung melatih tanpa mengunduh.

---

## Setelah data asli selesai

Bila sudah punya angka dari data asli, Anda perlu:

1. Memperbarui Bab 4 dengan angka sebenarnya
2. Membuat laporan PDF baru

Keduanya bisa dikerjakan dari Drive tanpa data mentah — `hasil_eeg.zip`
sudah cukup. Kirimkan berkas itu kepada saya bila ingin saya bantu menyusun
Bab 4.

---

## Ringkasan satu paragraf

Hapus `D:\EEG-Sempro` (5,6 GB, semuanya bisa dibuat ulang), buka
**notebook Colab** lewat tautan di atas, aktifkan **T4 GPU**, jalankan sel 1–5
(± 1 jam), lalu simpan hasil ke Drive. Laptop Anda tidak menyimpan data apa pun,
dan semua pekerjaan yang tadinya 8 jam di laptop selesai dalam ± 1 jam.
