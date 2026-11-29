# Panduan Setup Python — Mengatasi "The system cannot find the path specified"

> **PENTING — baca ini dulu.** Bila `setup_env.bat` **tidak ada** di folder
> Anda, penyebabnya bukan setup Python, melainkan: branch `main` di GitHub
> hanya berisi `README.md`, sedangkan seluruh kode ada di branch lain. Ini
> **sudah diperbaiki** — `main` sekarang berisi seluruh 45 berkas. Unduh ulang
> lewat **Code → Download ZIP** di https://github.com/BoyLelah/EEG-Sempro
> (pastikan label branch berbunyi `main`), lalu kembali ke sini.

## Kenapa ini terjadi

Anda menjalankan:

```
D:\Documents\Boy\SEMPRO\EEG-Sempro>.venv\Scripts\activate
The system cannot find the path specified.
```

Pesan itu berarti: **folder `.venv` tidak ada** di komputer Anda.

Ini **bukan** kesalahan Anda, dan **bukan** berarti repo-nya rusak. Folder
`.venv` adalah *lingkungan virtual Python* — yaitu salinan pribadi Python beserta
semua pustaka (numpy, torch, dst.) yang dipakai proyek ini. Ukurannya sekitar
**2–6 GB**, jadi **sengaja tidak dimasukkan ke GitHub**. Anda bisa lihat sendiri
di baris pertama `.gitignore`:

```
.venv/
```

Artinya: siapa pun yang mengunduh repo ini (termasuk Anda) **wajib membuat
`.venv` sendiri**. Sekali saja, lalu bisa dipakai selamanya.

---

# Cara tercepat — jalankan skrip otomatis

Saya sudah membuatkan skrip yang melakukan semuanya untuk Anda. Anda tidak perlu
memahami isinya.

## Windows

1. Buka **File Explorer**, masuk ke folder:
   ```
   D:\Documents\Boy\SEMPRO\EEG-Sempro
   ```
2. Cari berkas bernama **`setup_env.bat`**.
3. **Klik dua kali** berkas itu.

Jendela hitam akan terbuka dan berjalan sendiri. **Jangan tutup** sampai muncul
tulisan `SELESAI - LINGKUNGAN SIAP`.

**Berapa lama?** 5–20 menit, tergantung kecepatan internet. Itu normal —
PyTorch ukurannya besar.

**Yang akan dilakukan skrip, berurutan:**

| # | Langkah | Yang Anda lihat |
|---|---|---|
| 1 | Memastikan Anda di folder yang benar | `[OK] Berada di folder proyek yang benar.` |
| 2 | Mencari Python | `[OK] Ditemukan: Python 3.11.x` |
| 3 | Membuat `.venv` | `[OK] .venv dibuat.` |
| 4 | Memperbarui pip | `[OK] pip diperbarui.` |
| 5 | Memasang PyTorch versi CPU (hemat ~4 GB) | `[OK] PyTorch versi CPU terpasang` |
| 6 | Memasang pustaka lain dari `requirements.txt` | daftar panjang paket |
| 7 | Memverifikasi | `numpy : 2.x`, `torch : 2.x` |
| 8 | Selesai | `SELESAI - LINGKUNGAN SIAP` |

> **Catatan soal langkah 5:** PyTorch bawaan menyertakan paket CUDA ~4 GB yang
> hanya berguna bila Anda punya GPU NVIDIA. Skrip ini mencoba versi CPU dulu
> sehingga hemat ~4 GB. Bila server PyTorch tidak bisa diakses, skrip otomatis
> memakai versi biasa — tetap berfungsi, hanya lebih besar.

## macOS / Linux

```bash
cd ~/EEG-Sempro          # sesuaikan lokasi folder Anda
bash setup_env.sh
```

---

# Cara manual (bila skrip gagal)

Lakukan satu per satu di Command Prompt, **dari folder proyek**:

```
cd D:\Documents\Boy\SEMPRO\EEG-Sempro
```

### 1. Pastikan di folder yang benar

```
dir
```
Harus terlihat `requirements.txt`, `app.py`, `run_all.py`, `src`, `scripts`.
Bila tidak, `cd` ke folder yang benar dulu.

### 2. Cek Python tersedia

```
python --version
```

- Keluar seperti `Python 3.11.2` → lanjut langkah 3.
- Muncul `'python' is not recognized...` → coba `py --version`.
  Bila itu juga gagal: **Python belum terpasang**. Unduh dari
  https://www.python.org/downloads/ , dan **centang "Add python.exe to PATH"**
  saat instalasi. Setelah itu tutup Command Prompt, buka lagi.

### 3. Buat lingkungan virtual

```
python -m venv .venv
```
Tidak ada keluaran apa pun = berhasil. Muncul folder `.venv` di File Explorer.

### 4. Aktifkan

```
.venv\Scripts\activate
```
Tanda berhasil: baris perintah berubah menjadi
```
(.venv) D:\Documents\Boy\SEMPRO\EEG-Sempro>
```
Ada `(.venv)` di depan.

### 5. Pasang PyTorch versi CPU (opsional, hemat 4 GB)

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 6. Pasang pustaka lain

```
pip install -r requirements.txt
```

### 7. Verifikasi

```
python -c "import numpy, torch, mne; print('OK', numpy.__version__, torch.__version__, mne.__version__)"
```

Berhasil bila muncul `OK 2.x.x 2.x.x 1.x.x`.

---

# Gejala khusus: paket "hilang" padahal sudah dipasang

Ini yang terjadi bila venv Anda **tidak benar-benar dipakai**. Cirinya:

```
(.venv) D:\EEG-Sempro>python -m scripts.download_dataset --subset test
  perintah:
    C:\laragon\bin\python\python-3.13\python.exe -m openneuro ...
                ^^^^^^^^^^^^^^^^^^^^^^^^
```

Perhatikan: Python yang dipakai adalah **`C:\laragon\...`**, bukan
`D:\EEG-Sempro\.venv\Scripts\python.exe`. Artinya venv tidak berfungsi —
`python` di PATH menunjuk ke instalasi lain (Laragon, Anaconda, atau Python
toko Windows).

**Akibatnya:** paket yang Anda pasang dengan `pip install` masuk ke Python
Laragon, bukan ke `.venv`. Bisa jadi "berhasil" tetapi tidak terlihat, atau
sebaliknya.

## Cara memastikan

Jalankan perintah diagnosa:

```bat
python -m scripts.doctor
```

Bila muncul **`[GAGAL] berjalan pada Python GLOBAL (bukan .venv proyek)`**,
lanjutkan ke perbaikan di bawah.

## Perbaikan (pilih satu — cara 1 paling pasti)

### Cara 1: pakai jalur lengkap Python venv (selalu bekerja)

```bat
.venv\Scripts\python -m scripts.doctor
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m scripts.download_dataset --subset test
```

Tidak peduli apa yang ada di PATH — perintah ini menyebut Python venv secara
eksplisit, jadi **tidak mungkin salah**.

### Cara 2: perbaiki `activate` agar benar-benar bekerja

1. Tutup Command Prompt, buka lagi
2. Masuk ke folder proyek: `cd /d D:\EEG-Sempro`
3. Jalankan: `.venv\Scripts\activate`
4. **Verifikasi** (jangan dilewati):
   ```bat
   where python
   ```
   Baris **pertama** harus:
   ```
   D:\EEG-Sempro\.venv\Scripts\python.exe
   ```
   Bila yang muncul `C:\laragon\...`, activate tidak bekerja.

5. Bila `where python` masih salah, **buat ulang venv**:
   ```bat
   rmdir /s /q .venv
   python -m venv .venv
   .venv\Scripts\activate
   where python
   pip install -r requirements.txt
   ```

### Cara 3: keluarkan Laragon/Python lain dari PATH

Bila Laragon selalu menang, itu karena `C:\laragon\bin\python\...` berada
lebih awal di PATH. Cara aman: gunakan **Cara 1** dan abaikan PATH.

---

# Kalau gagal — cari gejalanya

| Pesan galat | Artinya | Tindakan |
|---|---|---|
| `The system cannot find the path specified` | `.venv` belum dibuat | Jalankan langkah 3, atau klik dua kali `setup_env.bat` |
| `'python' is not recognized as an internal or external command` | Python belum di PATH | Pasang ulang Python, **centang "Add python.exe to PATH"** |
| `'py' is not recognized` | Python Launcher tidak ada | Pakai `python` saja; bila itu juga gagal, pasang Python |
| `error: externally-managed-environment` | Anda tidak di dalam venv | Aktifkan dulu: `.venv\Scripts\activate` |
| `Could not find a version that satisfies the requirement torch` | Internet bermasalah / diblokir | Coba jaringan lain; skrip otomatis memakai versi biasa |
| `No space left on device` | Disk penuh | Perlu ≥ 8 GB ruang kosong |
| Proses berhenti di tengah | Koneksi terputus | Jalankan `setup_env.bat` lagi — skrip melanjutkan, tidak mengulang dari nol |
| `Access is denied` saat buat `.venv` | Folder dilindungi | Klik kanan Command Prompt → **Run as administrator**, atau pindahkan proyek ke folder lain (mis. `D:\EEG-Sempro`) |
| Paket "hilang" padahal sudah dipasang; output menyebut `C:\laragon\...` | venv tidak dipakai, `python` menunjuk Python lain | Lihat bagian **"Gejala khusus: paket hilang"** di atas. Paling cepat: `.venv\Scripts\python -m ...` |

---

# Setelah setup berhasil

**Penting:** `activate` hanya berlaku untuk **satu jendela Command Prompt**.
Setiap kali Anda membuka Command Prompt baru, ulangi:

```
.venv\Scripts\activate
```

Tanda sudah aktif: ada `(.venv)` di depan baris perintah. Setelah itu baru:

```
python -m scripts.download_dataset --subset test
```

---

# Berapa lama dan berapa besar?

| Hal | Nilai |
|---|---|
| Waktu setup | 5–20 menit |
| Ukuran `.venv` (versi CPU) | ± 2 GB |
| Ukuran `.venv` (versi CUDA penuh) | ± 6 GB |
| Ruang disk yang perlu disiapkan | ≥ 8 GB |

---

# Kalau masih bingung

Jalankan perintah ini dan **kirimkan hasilnya** (salin-tempel ke chat):

```
python --version
py --version
dir
```

Tiga keluaran itu cukup untuk memastikan masalahnya di mana.
