# Panduan Sidang — EEG ASD vs TD (Topomap + CNN Ringan)

Dokumen ini merangkum cara menjawab pertanyaan penguji dan cara mengutip hasil
dari repo ini secara jujur. Semua angka **wajib** diambil dari
`results/comparison.md` hasil run terakhir, bukan dari memori atau dari data
demo.

---

## 1. Satu menit menjelaskan penelitian

> Saya mengubah sinyal EEG 64 kanal menjadi citra topomap multi-frekuensi
> (5 pita: delta, theta, alpha, beta, low-gamma), lalu mengklasifikasikannya
> dengan CNN ringan. Sebagai pembanding saya pakai dua baseline: fitur
> bandpower + SVM/LightGBM, dan sinyal 1D mentah + EEGNet. Semua dievaluasi
> dengan GroupKFold berdasarkan `subject_id`, jadi subjek uji tidak pernah
> muncul saat latihan. Saya membandingkan bukan hanya akurasi, tetapi juga
> jumlah parameter, ukuran model, dan waktu inferensi per subjek, plus
> Grad-CAM untuk menjelaskan area otak yang dipakai model.

## 2. Pertanyaan yang hampir pasti muncul

| Pertanyaan penguji | Jawaban singkat | Bukti di repo |
|---|---|---|
| "Bagaimana mencegah data leakage?" | GroupKFold per `subject_id`; fold uji tidak dipakai untuk early stopping. Validasi internal diambil dari subjek fold latih. | `scripts/check_leakage.py` (5/5 fold OK), `src/utils.py: split_internal_val` |
| "Normalisasi di-fit di mana?" | StandardScaler hanya di-fit di fold latih (pipeline sklearn). Topomap dihitung per epoch, tanpa statistik global data uji. | `src/train_baseline.py`, `src/train_topomap_cnn.py` |
| "Kenapa topomap, bukan sinyal 1D?" | Topomap mengeksploitasi struktur spasial antar-elektroda sehingga CNN ringan (+Grad-CAM) bisa menjelaskan lokasi. Baseline 1D jadi pembanding jujur. | `src/topomap.py`, `results/figures/` |
| "Apa kelebihan model Anda kalau kalah akurasi?" | Efisiensi (parameter/ukuran/waktu) dan interpretabilitas visual. Perbandingan dilakukan apa adanya. | `results/comparison.csv`, `comparison.png` |
| "Kenapa CNN ringan, bukan MobileNetV2?" | Dataset kecil per subjek -> model besar mudah overfit. CNN ringan ~61K parameter, file 0.24 MB, cukup untuk demo web. | `src/models/lightweight_cnn.py` |
| "Apa arti Grad-CAM di sini?" | Peta kontribusi area spasial topomap terhadap prediksi; membantu melihat band/region mana yang dominan. | `src/gradcam.py`, `app.py` |
| "Kenapa hasil data demo tinggi sekali?" | Data demo sintetis ditanam isyarat, jadi bukan bukti performa nyata. Hasil skripsi harus dari data asli. | `data/README.md` bagian "Data demo" |
| "Bagaimana reproducibility?" | Semua seed dari `config.yaml` (seed 42), urutan fold deterministik, satu perintah `python run_all.py`. | `config.yaml`, `run_all.py` |

## 3. Alur demo di depan penguji

1. `python run_all.py --synthetic` (atau data asli) — tunjukkan log berurutan:
   verifikasi kebocoran → baseline → EEGNet → topomap CNN → tabel.
2. Buka `results/comparison.md` — jelaskan kolom performa **dan** efisiensi,
   lalu tunjukkan `comparison.png` (performa) dan `efficiency.png`
   (parameter/ukuran/waktu). Grafik efisiensi inilah bukti poin #4 rancangan.
3. Buka `results/figures/topomap_contoh_ASD.png` (topomap 5 pita) dan
   `gradcam_contoh_ASD.png` (baris atas topomap asli, baris bawah overlay
   Grad-CAM; tanda ★ = band paling berpengaruh menurut model).
4. Jalankan `streamlit run app.py` — pilih epoch, tunjukkan topomap, prediksi
   ketiga model, Grad-CAM, lalu tombol "Hitung akurasi pada subset ini".
5. Tutup dengan keterbatasan (bagian 5).

## 4. Cara mengutip angka di skripsi

- Tulis: "Berdasarkan `results/comparison.md` (run tanggal ..., seed 42), ..."
- Selalu sertakan **mean ± std antar-fold**, bukan satu angka saja.
- Sebutkan jumlah fold valid (`Fold valid` di tabel), terutama bila ada fold
  satu kelas.
- Jangan membulatkan berlebihan: 0.976 bukan "98% akurasi sempurna".

## 5. Keterbatasan yang harus disebut (jujur)

1. Koordinat 64 kanal di `src/channels.py` diturunkan dari montase resmi
   **BioSemi64** lewat proyeksi azimutal ekuidistan berpusat di Cz
   (`scripts/make_montage.py`, terverifikasi `--check` → COCOK). Yang tetap
   menjadi keterbatasan: proyeksi 2D tidak memodelkan lipatan kortikal, dan
   empat elektroda (FC7, FC8, TP9, TP10) diturunkan dari titik tengah /
   mastoid karena tidak ada di nama montase.
2. Data sintetis hanya untuk uji kode; hasilnya near-ceiling dan **tidak boleh**
   dijadikan klaim ilmiah.
3. Topomap dihitung dari bandpower per epoch (4 detik); perubahan sangat cepat
   di bawah 4 detik tidak tertangkap.
4. Jumlah subjek memengaruhi stabilitas GroupKFold; laporkan varians antar-fold.
5. Grad-CAM hanya menjelaskan "di mana model melihat", bukan bukti kausalitas
   neurologis.
6. Uji signifikansi Wilcoxon hanya memakai 5 lipatan, sehingga p terkecil yang
   mungkin ≈ 0,0625. Rujukan utama adalah DeLong (n = 500 epoch) dan bootstrap
   CI — sebutkan ini bila penguji mempertanyakan nilai p.

### Pertanyaan yang hampir pasti muncul

**"Selisih 0.992 dan 0.844 itu nyata atau kebetulan?"**
→ Buka `results/significance.json`. Wilcoxon membandingkan BA antar-fold,
bootstrap memberi CI selisih, DeLong menguji ROC-AUC berbasis probabilitas
per subjek. Jawab dengan CI-nya, bukan hanya p.

**"Koordinat topomap-nya dari mana?"**
→ `mne.channels.make_standard_montage("biosemi64")`, diproyeksikan 2D dengan Cz
sebagai pusat. Bisa dibuktikan langsung: `python -m scripts.make_montage --check`.

**"Bagaimana Anda tahu uji statistiknya benar?"**
→ `python -m scripts.test_significance` — 8 uji lulus, termasuk pemeriksaan
bahwa AUC hasil hitung sendiri identik dengan `sklearn.roc_auc_score`.

**"Perbandingan EEGNet vs CNN topomap adil? Bukankah resep latihnya beda?"**
→ Ini pertanyaan tajam, dan jawaban terbaik adalah mengakui lalu menjelaskan.
Hanya EEGNet yang memakai augmentasi (`augment_signal_batch`); CNN topomap
tidak, karena transformasi itu (pergeseran waktu, channel dropout) dirancang
untuk sinyal 1D dan tidak bisa dipakai langsung pada citra 2D. Jadi selisih
0.148 BA **sebagian** berasal dari resep pelatihan yang belum setara, bukan
murni keunggulan representasi 1D. Tambahan yang wajar: CNN topomap juga punya
61K parameter dengan hanya 400 epoch latih per fold (rasio ±153:1) — jauh lebih
rawan overfit. Rencana perbaikan: augmentasi citra (flip kiri-kanan, shift
kecil, noise) untuk jalur topomap. Menyebut ini lebih kuat daripada dibantah
penguji.

**"Kalau augmentasinya ditambah, apakah CNN topomap bisa menang?"**
→ Jangan berjanji. Jawab: belum diuji, jadi tidak diklaim. Yang bisa dikatakan
adalah celah 0.148 BA terlalu besar untuk dijelaskan augmentasi saja, dan
keunggulan EEGNet juga datang dari mempertahankan informasi fase dan bentuk
gelombang yang memang hilang saat topomap diringkas menjadi 320 nilai.

## 6. Checklist sebelum sidang

- [ ] `python -m scripts.check_leakage` → "HASIL: AMAN"
- [ ] `python run_all.py` selesai tanpa error dan `comparison.md` terbaru
- [ ] `python -m scripts.test_significance` → "SEMUA 8 UJI LULUS"
- [ ] `python -m scripts.make_montage --check` → "COCOK"
- [ ] Siap menjelaskan asimetri augmentasi (EEGNet pakai, CNN topomap tidak)
- [ ] `results/significance.json` ada dan bisa dijelaskan
- [ ] Figur topomap & Grad-CAM ada di `results/figures/`
- [ ] `streamlit run app.py` terbuka, tombol penilaian subset berfungsi
- [ ] Cadangkan `results/` (screenshot tabel + grafik) untuk jaga-jaga
- [ ] Siapkan tabel hasil asli (bukan sintetis) bila sudah punya dataset
