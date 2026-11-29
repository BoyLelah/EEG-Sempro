# Cara Memakai Agen Seperti Ini di Laptop Sendiri

## Jawaban singkat

**Ya, ada — beberapa cara.** Yang paling mudah dan paling cocok untuk Anda
sekarang adalah **VS Code + GitHub Copilot**, karena:

- gratis untuk mahasiswa (GitHub Student Pack)
- berjalan **di laptop Anda** → bisa membuat/mengubah berkas langsung
- bisa menjalankan terminal sendiri (jadi tidak perlu salin-tempel perintah)
- terhubung ke GitHub, jadi repo ini langsung terbaca

Sebelum itu, ada **satu hal yang harus dibereskan dulu** — lihat bagian
"Masalah repo Anda" di bawah.

---

## Masalah repo Anda (sudah saya perbaiki)

Branch `main` di `BoyLelah/EEG-Sempro` **hanya berisi 1 berkas**:
`README.md`. Seluruh pekerjaan (45 berkas: `setup_env.bat`, `scripts/`,
`docs/`, dst.) ada di branch lain (`arena/0b0f0927-eeg-sempro`).

Itu sebabnya berkas-berkas yang saya sebut **tidak muncul** di laptop Anda,
meskipun sebenarnya sudah ada di GitHub.

**Sudah saya perbaiki:** seluruh pekerjaan sudah digabung ke `main`.
Sekarang `main` berisi 49 berkas, dan tombol **Code → Download ZIP** di halaman
repo menghasilkan kode lengkap.

**Yang perlu Anda lakukan:** unduh ulang repo (lihat bagian "Ambil kode
terbaru" di bawah). Folder lama boleh dihapus atau ditimpa.

---

## Cara 0 — Ambil kode terbaru (WAJIB, 2 menit)

> **Muncul `fatal: not a git repository`?** Itu karena folder Anda hasil
> ekstrak ZIP, bukan hasil `git clone`. Jangan pakai `git pull` dulu.
> Ikuti **Opsi A** di bawah (paling cepat), atau **Opsi B** untuk mengubah
> folder lama Anda menjadi repo git sungguhan sekali dan seterusnya.

Pilih salah satu.

### Opsi A: Unduh ZIP (paling mudah, tanpa Git)

1. Buka: **https://github.com/BoyLelah/EEG-Sempro**
2. Pastikan tulisan di atas daftar berkas berbunyi **`main`**
3. Klik tombol hijau **`<> Code`** → **Download ZIP**
4. Ekstrak ke `D:\Documents\Boy\SEMPRO\`
5. Hasilnya folder `EEG-Sempro-main` — **ganti nama jadi `EEG-Sempro`**

Setelah itu `setup_env.bat` akan ada di dalamnya.

### Opsi B: Anda punya Git dan ingin `git pull` berfungsi seterusnya

ZIP yang diekstrak **tidak punya folder `.git`**, jadi `git pull` akan gagal
dengan pesan:

```
fatal: not a git repository (or any of the parent directories): .git
```

Satu kali saja, ubah folder lama Anda menjadi repo git sungguhan. Perintah di
bawah **tidak menghapus** `data\raw\` (BDF hasil unduhan), `data\*.npz`, atau
`.venv\` — ketiganya tidak dilacak Git.

```bat
cd D:\EEG-Sempro
git init
git remote add origin https://github.com/BoyLelah/EEG-Sempro.git
git fetch origin main
git reset --hard origin/main
git branch -M main
git branch --set-upstream-to=origin/main main
```

Setelah itu `git pull` berfungsi normal untuk seterusnya:

```bat
cd D:\EEG-Sempro
git pull
```

**Bila `git init` melaporkan `fatal: not a git repository` juga**, berarti Git
belum terpasang. Pasang dari **https://git-scm.com/download/win** (Next terus),
tutup Command Prompt, buka lagi, lalu ulangi perintah di atas.

### Verifikasi

Di Command Prompt, dari dalam folder proyek:

```bat
dir setup_env.bat
```

Harus muncul `1 File(s)`. Kalau muncul "File Not Found", Anda masih di folder
lama atau ZIP belum diekstrak.

---

## Cara 1 — VS Code + GitHub Copilot (disarankan)

Ini agen yang berjalan **di laptop Anda**, bukan di server jauh. Ia bisa
membaca seluruh proyek, mengubah berkas, dan menjalankan perintah terminal.

### 1.1 Pasang VS Code (gratis)

1. Buka **https://code.visualstudio.com/**
2. Klik **Download for Windows**
3. Jalankan installer → **Next** terus → **Install**
4. Buka VS Code

### 1.2 Aktifkan Copilot gratis (mahasiswa)

1. Buka **https://github.com/settings/copilot**
2. Pilih **"Free"** atau daftar **GitHub Student Developer Pack** di
   https://education.github.com/pack (pakai email kampus) → dapat Copilot Pro gratis
3. Setelah aktif, di VS Code: klik ikon **Copilot** di sidebar kiri → **Sign in**

### 1.3 Buka proyek

1. VS Code → **File** → **Open Folder**
2. Pilih `D:\Documents\Boy\SEMPRO\EEG-Sempro` → **Select Folder**

### 1.4 Pakai agennya

Tekan **`Ctrl + Alt + I`** → muncul kotak obrolan. Contoh permintaan:

```
Jalankan setup_env.bat, lalu laporkan kalau ada yang gagal
```
```
Baca docs/RENCANA_DATA_ASLI.md dan kerjakan Langkah 2:
perbaiki CHANNELS_64 dan COORDS_64 di src/channels.py
```
```
Kenapa import torch gagal? periksa .venv saya
```

**Boleh minta ia menjalankan terminal:** Copilot akan meminta izin sebelum
menjalankan perintah — Anda klik **Allow**.

### Batasannya

Copilot bagus untuk mengubah kode, tetapi **tidak otomatis tahu konteks
proyek sepanjang ini**. Untuk tugas besar, sebutkan berkas mana yang relevan:
*"baca docs/RENCANA_DATA_ASLI.md dulu, lalu kerjakan Langkah 2"*.

---

## Cara 2 — Claude Code (agen terminal, paling mendekati "seperti ini")

Kalau Anda ingin agen yang **langsung bekerja di terminal** seperti saya:

1. Pasang Node.js: https://nodejs.org/ (pilih LTS)
2. Buka Command Prompt, jalankan:
   ```bat
   npm install -g @anthropic-ai/claude-code
   ```
3. Masuk ke folder proyek, lalu:
   ```bat
   cd D:\Documents\Boy\SEMPRO\EEG-Sempro
   claude
   ```
4. Anda perlu akun Anthropic (berbayar, ada uji coba terbatas)

**Kelebihan:** bisa mengedit banyak berkas sekaligus, menjalankan tes, dan
membaca seluruh repo — paling mirip dengan yang saya lakukan.

**Kekurangan:** berbayar, dan perlu terbiasa dengan terminal.

---

## Cara 3 — Cursor (VS Code + AI bawaan)

https://cursor.com/ — mirip VS Code tetapi AI-nya sudah terpasang sejak awal.
Ada paket gratis terbatas. Cocok bila Cara 1 terasa ribet.

---

## Perbandingan

| | Berjalan di laptop | Bisa ubah berkas | Jalankan terminal | Biaya |
|---|---|---|---|---|
| **Agen ini (Arena)** | ❌ (sandbox) | ✅ di sandbox | ✅ di sandbox | — |
| **VS Code + Copilot** | ✅ | ✅ | ✅ | Gratis (mahasiswa) |
| **Claude Code** | ✅ | ✅ | ✅ | Berbayar |
| **Cursor** | ✅ | ✅ | ✅ | Freemium |

**Catatan penting:** agen mana pun yang berjalan di laptop Anda **tetap perlu
izin** untuk menjalankan perintah, dan Anda tetap harus memeriksa hasilnya.
Jangan menyerahkan keputusan penting (mis. menghapus data) sepenuhnya ke agen.

---

## Rekomendasi untuk Anda

Mengingat posisi Anda sekarang (baru mulai, banyak langkah teknis):

**Pakai Cara 1 (VS Code + Copilot)**, dan **tetap pakai saya** untuk hal-hal
besar seperti menulis Bab, merancang eksperimen, dan memeriksa hasil.
Pembagian tugas yang masuk akal:

| Tugas | Kerjakan dengan |
|---|---|
| Menulis/merevisi Bab 3, 4, 5 | **Saya** (di sini) |
| Merancang analisis & menafsirkan hasil | **Saya** (di sini) |
| Menjalankan `setup_env.bat`, unduh data | **Anda** di laptop |
| Memperbaiki error yang muncul di laptop | **Copilot** di laptop, atau kirim pesan galatnya ke saya |
| Menjalankan pipeline berjam-jam | **Anda** di laptop (saya tidak bisa) |

---

## Kalau tetap ingin semua diurus saya

Anda bisa terus mengirim hasil perintah ke sini (salin-tempel keluaran
terminal), dan saya yang menyiapkan perintah berikutnya. Cara ini **sudah
berjalan** dan tidak perlu memasang apa pun — hanya lebih lambat karena
bolak-balik lewat chat.
