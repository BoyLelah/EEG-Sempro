# Disk Penuh Saat Mengunduh — Cara Menyelamatkan 8 Jam Kerja Anda

> **Untuk siapa dokumen ini:** Anda yang menjalankan `--subset rest`, melihat
> `73% 3.9/5.4 GB`, lalu berhenti dengan 738 galat
> `OSError: [Errno 28] No space left on device`.
>
> **Kabar baik:** berkas yang sudah terunduh **tidak hilang**. Anda tidak perlu
> mulai dari nol.

---

## Apa yang sebenarnya terjadi

Pesan `No space left on device` artinya **disk D: penuh**. Ini **bukan** masalah
jaringan, bukan masalah OpenNeuro, dan bukan berkas yang rusak.

Penyebabnya kesalahan perkiraan ukuran di panduan lama:

| | Angka lama (salah) | Angka sebenarnya |
|---|---|---|
| Ukuran total | 1–3 GB | **4,91 GB** |
| Berkas BDF | – | 686 berkas |
| Ukuran 1 BDF | – | 7,08 MB (63 detik rekaman) |

Jadi program berjalan benar — ia hanya kehabisan tempat di 73%.

---

## Langkah 1 — Pastikan kode Anda versi terbaru (WAJIB)

Perintah `--status` dan `--hapus-run-diatas` baru ada di versi terbaru.
Tanpa ini, Langkah 2 dan 3 akan gagal dengan `unrecognized arguments`.

**Cara paling mudah:**

1. Unduh **https://github.com/BoyLelah/EEG-Sempro/archive/refs/heads/main.zip**
2. Ekstrak → hasilnya folder `EEG-Sempro-main`
3. Di File Explorer, **salin** dari `D:\EEG-Sempro` ke folder baru itu:
   - folder `data`
   - folder `.venv`
   - folder `results` (bila ada)
4. Ganti nama `D:\EEG-Sempro` → `D:\EEG-LAMA`
5. Ganti nama `D:\EEG-Sempro-main` → `D:\EEG-Sempro`

Jangan hapus `D:\EEG-LAMA` sampai semuanya berjalan.

**Cara alternatif (bila Git sudah terpasang):** Unduh
**https://github.com/BoyLelah/EEG-Sempro/blob/main/update.bat** → klik `Raw` →
`Ctrl+S` → simpan ke `D:\EEG-Sempro\update.bat` → klik dua kali.

**Verifikasi:** di Command Prompt dari `D:\EEG-Sempro`:

```bat
.venv\Scripts\python -m scripts.download_dataset --status
```

Harus muncul laporan (bukan `unrecognized arguments`).

---

## Langkah 2 — Lihat apa yang sudah Anda punya

```bat
cd D:\EEG-Sempro
.venv\Scripts\python -m scripts.download_dataset --status
```

Perintah ini **tidak mengunduh apa pun**. Contoh keluaran:

```
  ukuran : 3.90 GB
  subjek dengan resting-state : 131
  dipakai analisis           : 103 (ASD 63 | TD 40)
  BDF resting-state          : 551
  rata-rata run/subjek       : 4.2
```

Yang penting: baris **`dipakai analisis`**. Bila angkanya mendekati 103,
data Anda sudah hampir lengkap.

---

## Langkah 3 — Hemat disk TANPA unduh ulang

Ini kuncinya. Anda tidak perlu semua 1–7 run. **2 run sudah cukup** untuk
penelitian ini (30 epoch per subjek; batas minimum pipeline = 40 subjek × 2 run).

```bat
REM 1. Pratinjau: lihat apa yang AKAN dihapus. Tidak menghapus apa pun.
.venv\Scripts\python -m scripts.download_dataset --hapus-run-diatas 2

REM 2. Bila daftarnya terlihat benar, hapus sungguhan:
.venv\Scripts\python -m scripts.download_dataset --hapus-run-diatas 2 --ya
```

Perintah ini menyisakan `run-01` dan `run-02` di setiap subjek, lalu menghapus
run 03 ke atas. Hasilnya:

- Membebaskan sekitar **3,0 GB**
- Tetap **103 subjek ASD/TD**
- Tetap **30 epoch per subjek**

Bila `--ya` belum dijalankan, tidak ada satu berkas pun yang terhapus.

---

## Langkah 4 — Lengkapi sisanya (bila masih kurang)

```bat
.venv\Scripts\python -m scripts.download_dataset --subset rest2
```

Perintah ini hanya mengambil `run-01` & `run-02`. Berkas yang sudah ada
**dilewati**. Bila disk masih kurang, skrip akan berhenti **sebelum** mulai
dan memberi tahu berapa GB yang dibutuhkan.

Bila tetap tidak cukup, pindahkan data ke disk lain:

```bat
.venv\Scripts\python -m scripts.download_dataset --subset rest2 --target-dir E:\EEG-data\ds006780
```

Ingat: bila memakai `--target-dir` lain, perintah `build_dataset` juga harus
memakai folder itu (lihat Langkah 6).

---

## Langkah 5 — Verifikasi cukup atau tidak

```bat
.venv\Scripts\python -m scripts.download_dataset --status
```

Cari baris terakhir. Bila muncul:

```
  -> CUKUP: ... subjek (ASD/TD) punya >= 2 run.
```

Anda siap lanjut.

---

## Langkah 6 — Bangun dataset

```bat
.venv\Scripts\python -m scripts.build_dataset --bids-dir data\raw\ds006780 --limit 4 --out data\eeg_sample.npz
.venv\Scripts\python -m scripts.check_dataset --path data\eeg_sample.npz
```

Bila keduanya lancar, lanjut semua subjek:

```bat
.venv\Scripts\python -m scripts.build_dataset --bids-dir data\raw\ds006780 --out data\eeg_dataset_asli.npz
```

---

## Ringkasan ukuran (untuk perencanaan)

| Subset | Run yang diambil | Ukuran | Subjek ASD/TD |
|---|---|---|---|
| `rest1` | run-01 | 0,95 GB | 103 |
| `rest2` | run-01 & 02 | 1,85 GB | 103 |
| `rest3` | run-01 s/d 03 | 2,70 GB | 103 |
| `rest` | semua (1–7) | 4,91 GB | 131 |

**Untuk skripsi ini, `rest2` sudah lebih dari cukup.**

---

## Bila masih bingung

Kirimkan ke saya keluaran lengkap dari:

```bat
.venv\Scripts\python -m scripts.download_dataset --status
```

Saya akan menghitungkan persis apa langkah berikutnya untuk kondisi disk Anda.
