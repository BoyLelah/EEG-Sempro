# Modalitas Dataset ds006780 (SFARI_EEG) — Rujukan untuk Bab 3

> Semua angka di dokumen ini diambil langsung dari struktur berkas dataset
> (`OpenNeuroDatasets/ds006780`) dan `README` resmi dataset, bukan perkiraan.

---

## 1. Modalitas perekaman: hanya EEG

Dataset ini **murni EEG**. Tidak ada anatomi (MRI), DWI, MEG, fNIRS, PET,
maupun data perilaku terpisah.

| Modalitas | Ada? | Bukti |
|---|---|---|
| EEG | **Ya** | 1.351 berkas `_eeg.bdf` + 1.247 `_eeg.vhdr` |
| MRI / anatomi | Tidak | tidak ada folder `anat/` |
| DWI | Tidak | tidak ada folder `dwi/` |
| MEG / fNIRS / PET | Tidak | tidak ada |
| Perilaku terpisah (`beh/`) | Tidak | perilaku terekam sebagai **trigger** di kanal `Status` |

**Implikasi untuk skripsi:** pada sisi **perangkat**, dataset ini hanya
EEG. Namun ada tiga **sumber informasi** berbeda yang bisa difusikan —
EEG, perilaku wajah (dari `events.tsv`), dan sinyal mata (dari kanal
frontal). Rincian lengkap: [`MULTIMODAL.md`](MULTIMODAL.md).

Jangan menulis "EEG + MRI" — itu tidak ada. Tulis **"fusi EEG + perilaku
wajah + sinyal okular"** dan sebutkan batasannya.

---

## 2. Perangkat

| Item | Nilai |
|---|---|
| Sistem | BioSemi ActiveTwo, 64 kanal (BioSemi64) |
| Frekuensi sampling | 512 Hz |
| Frekuensi jala-jala | 60 Hz (Amerika Utara) — notch 60 Hz |
| Kanal trigger | `Status` (BioSemi) |
| Format | BIDS 1.10.1, data mentah **tanpa praproses** |

### Susunan kanal per berkas (73 kanal)

| Jenis | Jumlah | Nama |
|---|---|---|
| EEG | **64** | Fp1 … O2 (BioSemi64) |
| EMG (EXG) | **8** | `EXG1`–`EXG8` — BioSemi menamai kedelapan kanal tambahan "EXG"; di sini dideklarasikan `EMG` |
| Trigger | **1** | `Status` |

> **Catatan penting (bug yang pernah terjadi).** BDF menandai `EXG1`–`EXG8`
> sebagai `eeg` saat dibaca MNE, sehingga `pick("eeg")` menghasilkan **72**
> kanal — bukan 64. Amplitudonya ± 768 µV sehingga menolak semua epoch.
> Sudah diperbaiki dengan penyaringan berdasarkan awalan nama kanal.
> Rinciannya di `docs/BAB4_HASIL.md`.

---

## 3. Tujuh paradigma (modalitas tugas)

Semua terekam dari peserta yang sama, sehingga memungkinkan analisis
*within-subject* antar-paradigma.

| # | Paradigma | Nama folder/BIDS | Subjek | Subjek terbesar | Yang diukur | Format |
|---|---|---|---|---|---|---|
| 1 | **Resting state** | `Restingstate` | **131** | 686 BDF | aktivitas osilasi spontan saat mata terbuka/tertutup | BDF |
| 2 | **Face Processing** | `FAST` | **131** | 134 BDF | atensi sosial: wajah vs objek, tegak vs terbalik | BDF |
| 3 | **Illusory Contours** | `IC` | 127 | 134 BDF | kontur ilusi Kanizsa (persepsi visual tingkat tinggi) | BDF |
| 4 | **Motor** | `motor` | 124 | 1.247 Berkas | berjalan/berdiri di treadmill, gait + EEG mobile | **BrainVision** |
| 5 | **ASSR** | `ASSR` | 123 | 129 BDF | *auditory steady-state response* 27 & 40 Hz (klik binaural) | BDF |
| 6 | **AVSRT** | `AVSRT` | 121 | 132 BDF | waktu reaksi audio / visual / audiovisual | BDF |
| 7 | **Beep-Flash** | `Beepflash` | 119 | 136 BDF | peralihan atensi antar-modalitas (auditori ↔ visual) | BDF |

**Total 686 berkas BDF** untuk `Restingstate` saja (± 4,86 GB).

> **Ketidaksesuaian kecil yang perlu Anda tahu.** `README` resmi menulis
> **7 paradigma**, dan struktur berkas memang menunjukkan 7 nama task. Namun
> daftar rincian di README menyebut `Beepflash` **dua kali** (sebagai
> "Intersensory Attention" dan "Cross-sensory attentional switching
> task/Beep-Flash"). Untuk Bab 3, sebut **7 paradigma** dan rujuk nama
> task-nya; jangan menyalin daftar rincian README apa adanya.

### Format campuran

Enam paradigma memakai **BDF** (BioSemi), sedangkan `motor` memakai
**BrainVision** (`.vhdr` + `.eeg` + `.vmrk`). Bila suatu saat ingin memakai
paradigma motor, `scripts/build_dataset.py` sudah menerima `.vhdr`, tetapi
perlu pengujian terpisah — yang sudah teruji baru BDF.

---

## 4. Yang DIPAKAI skripsi ini

**Hanya paradigma `Restingstate`.**

| Aspek | Nilai |
|---|---|
| Paradigma | `Restingstate` (rekaman 63 detik per run) |
| Kanal dipakai | 64 EEG (EXG & Status dibuang) |
| Sampling | 512 Hz → diturunkan ke 128 Hz |
| Epoch | 4 detik → 512 sampel |
| Epoch per run | 15 |
| Subjek tersedia | 131 (termasuk 26 saudara ASD) |
| Subjek dipakai | **103** (ASD 63 | TD 40) |
| Run per subjek | 1–7 (median 6) |

**Alasan memilih resting state saja:**

1. Tidak memerlukan sinkronisasi trigger/stimulus — lebih sedikit sumber galat.
2. Durasi pendek (63 detik/run) sehingga hemat waktu dan ruang.
3. Literatur ASD vs TD paling banyak memakai resting state, jadi ada pembanding.
4. Cocok dengan model yang dibangun (bandpower + topomap), yang tidak butuh
   struktur trial.

**Konsekuensi yang harus ditulis di Bab 3 (keterbatasan):** tujuh paradigma
lain tersedia tetapi tidak dipakai. Ini keputusan cakupan, bukan karena
datanya tidak ada. Menuliskannya justru memperkuat Bab 3.

---

## 5. Kalimat siap pakai untuk Bab 3

> Dataset SFARI_EEG (`ds006780`) merupakan dataset **single-modalitas EEG
> multi-paradigma** yang direkam dengan BioSemi ActiveTwo 64 kanal pada
> frekuensi sampling 512 Hz. Setiap berkas memuat 73 kanal: 64 kanal EEG,
> delapan kanal EXG (EMG), dan satu kanal trigger `Status`. Dataset menyediakan
> tujuh paradigma — *resting state*, *face processing*, *illusory contours*,
> *motor*, ASSR, AVSRT, dan *beep-flash* — yang seluruhnya direkam dari
> peserta yang sama (131 subjek dengan data resting state).
>
> Penelitian ini **membatasi diri pada paradigma resting state** dengan dua
> alasan: (1) tidak memerlukan sinkronisasi stimulus–respons sehingga mengurangi
> sumber galat, dan (2) merupakan paradigma yang paling banyak dipakai dalam
> literatur klasifikasi ASD, sehingga hasilnya dapat dibandingkan. Enam
> paradigma lainnya tersedia untuk penelitian lanjutan.

---

## 6. Bila ingin memakai paradigma lain nanti

Semua sudah tersedia di dataset yang sama, tanpa perlu unduh dataset baru:

```bat
REM contoh: unduh paradigma ASSR
.venv\Scripts\python -m scripts.download_dataset --subset test --target-dir data\raw\assr
```

Namun `scripts/download_dataset.py` saat ini hanya punya pola untuk
`Restingstate` dan `sub-1501`. Untuk paradigma lain, ubah pola `--include`
menjadi `sub-*/eeg/*task-ASSR*` (atau `FAST`, `IC`, `AVSRT`, `Beepflash`).

Yang perlu diperhatikan bila berganti paradigma:

| Hal | Resting state | Paradigma tugas |
|---|---|---|
| Epoching | potong tetap 4 detik | potong **berdasarkan trigger** di `events.tsv` |
| Baseline | tidak perlu | perlu (−200 s/d 0 ms) |
| Fitur | bandpower seluruh epoch | bandpower per jendela pasca-stimulus |
| Trigger | diabaikan | **wajib** dibaca dari kanal `Status` |

`scripts/build_dataset.py` saat ini memotong tetap (fixed-length), jadi
**belum** bisa dipakai langsung untuk paradigma berbasis trigger.
