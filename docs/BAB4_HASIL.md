# BAB IV — HASIL DAN PEMBAHASAN

> **Cara pakai dokumen ini.** Seluruh angka di bawah diambil langsung dari
> berkas hasil pipeline pada repositori (`results/*.json`, `results/*.npz`,
> `results/comparison.md`) setelah run final `2874b8f` dengan seed 42. Setiap
> tabel dapat diverifikasi ulang dengan perintah yang dicantumkan. **Semua angka
> berasal dari data demo sintetis** (20 subjek, 500 epoch) — bukan EEG asli.
> Angka ini membuktikan pipeline berjalan dan memberi kerangka pembahasan;
> jangan dikutip sebagai temuan klinis.

---

## 4.1 Ringkasan Pelaksanaan Eksperimen

Pipeline dijalankan satu kali penuh melalui `python run_all.py`, yang
mengeksekusi berurutan: verifikasi anti-kebocoran → baseline klasik → EEGNet →
CNN topomap → tabel perbandingan + efisiensi → uji signifikansi. Seluruh
tahap selesai tanpa error.

| Item | Nilai |
|---|---|
| Data | Demo sintetis: 500 epoch, 64 kanal, 512 sampel (4 detik @ 128 Hz) |
| Subjek | 20 (10 ASD, 10 TD), 25 epoch per subjek |
| Skema validasi | GroupKFold 5 lipatan, subject-independent |
| Subjek uji per lipatan | 4 (2 ASD + 2 TD) — seimbang sempurna |
| Seed | 42 (data dan pelatihan) |
| Perangkat | CPU 2 vCPU, tanpa GPU |
| Waktu jalan penuh | ± 30–35 menit |

Komposisi lipatan perlu dicatat karena sangat rapi. `GroupKFold` membagi 20
subjek berdasarkan urutan kemunculannya lalu mengambil sisa bagi 5, sehingga
lipatan ke-*k* berisi subjek dengan indeks ≡ (*k*−1) mod 5:

| Lipatan | Subjek uji | Epoch uji | Komposisi |
|---|---|---|---|
| 1 | sub-04, sub-09, sub-14, sub-19 | 100 | 2 ASD + 2 TD |
| 2 | sub-03, sub-08, sub-13, sub-18 | 100 | 2 ASD + 2 TD |
| 3 | sub-02, sub-07, sub-12, sub-17 | 100 | 2 ASD + 2 TD |
| 4 | sub-01, sub-06, sub-11, sub-16 | 100 | 2 ASD + 2 TD |
| 5 | sub-00, sub-05, sub-10, sub-15 | 100 | 2 ASD + 2 TD |

**Tidak ada lipatan yang timpang kelas**, dan setiap lipatan mengevaluasi 100
epoch dari 16 subjek latih. Ini membuat varians antar-lipatan berasal dari
variasi subjek, bukan dari ketidakseimbangan kelas.

Satu catatan kejujuran tentang mengapa keseimbangan ini bisa begitu sempurna:
pada data demo, label disusun berurutan — sub-00…sub-09 adalah TD dan
sub-10…sub-19 adalah ASD. Karena 20 habis dibagi 5, pola sisa bagi ini kebetulan
menghasilkan tepat 2 ASD dan 2 TD di setiap lipatan. **Pada data asli, urutan
subjek tidak akan sebaik ini**, sehingga keseimbangan kelas per lipatan harus
diperiksa ulang, bukan diasumsikan. Yang tetap berlaku umum adalah jaminan
anti-kebocoran dari `GroupKFold`, bukan kerapian komposisinya.

**Verifikasi anti-kebocoran lulus 5/5 lipatan.** `python -m scripts.check_leakage`
melaporkan setiap lipatan **AMAN**: tidak ada subjek uji yang muncul di data
latih, dan validasi internal untuk early stopping diambil dari subjek di dalam
fold latih — bukan dari fold uji.

---

## 4.2 Hasil Performa Klasifikasi

### 4.2.1 Tabel perbandingan utama

Nilai adalah rata-rata ± simpangan baku antar 5 lipatan.

| Model | Balanced Accuracy | ROC-AUC | F1 | Lipatan valid |
|---|---|---|---|---|
| SVM (RBF) | 0,972 ± 0,007 | 0,998 ± 0,001 | 0,972 ± 0,008 | 5/5 |
| LightGBM | 0,950 ± 0,017 | 0,992 ± 0,003 | 0,947 ± 0,019 | 5/5 |
| EEGNet | **0,992 ± 0,012** | **1,000 ± 0,001** | **0,992 ± 0,012** | 5/5 |
| Lightweight CNN (Topomap) | 0,844 ± 0,029 | 0,919 ± 0,022 | 0,832 ± 0,043 | 5/5 |

Sumber: `results/comparison.md` (dibuat otomatis oleh `src/evaluate.py`).

Tiga hal yang langsung terlihat:

1. **EEGNet unggul** pada ketiga metrik, dengan selisih nyata dari baseline
   terbaik (SVM) sebesar +0,020 BA.
2. **Seluruh model jauh di atas garis dasar 0,50**, tetapi ini perlu dibaca hati-hati —
   data demo memang dirancang agar dapat dipisahkan (lihat 4.6).
3. **CNN topomap bukan yang terbaik**, padahal ia model utama yang diusulkan.
   Ini hasil yang jujur dan justru menjadi inti pembahasan di 4.5.

### 4.2.2 Konsistensi antar-lipatan

Rincian per lipatan penting untuk menilai kestabilan, bukan hanya rata-ratanya.

| Model | Lipatan 1 | 2 | 3 | 4 | 5 | Rentang |
|---|---|---|---|---|---|---|
| SVM (RBF) | 0,960 | 0,980 | 0,970 | 0,980 | 0,970 | 0,020 |
| LightGBM | 0,920 | 0,950 | 0,950 | 0,960 | 0,970 | 0,050 |
| EEGNet | 1,000 | 0,970 | 1,000 | 1,000 | 0,990 | 0,030 |
| CNN Topomap | 0,870 | 0,840 | 0,850 | 0,870 | 0,790 | 0,080 |

Dua pola yang layak dibahas:

- **SVM paling stabil** (rentang hanya 0,020) meskipun rata-ratanya bukan yang
  tertinggi. Untuk penerapan yang menuntut prediktabilitas, ini argumen nyata
  bagi model klasik.
- **CNN topomap paling tidak stabil** (0,790–0,870). Lipatan 5 turun 0,080 dari
  lipatan terbaik. Dengan hanya 4 subjek uji per lipatan, satu subjek yang
  "sulit" dapat menggeser BA sebesar 0,25 — jadi rentang ini lebih mencerminkan
  variasi subjek daripada ketidakstabilan arsitektur. Ini keterbatasan ukuran
  sampel, bukan cacat model (lihat 4.6).
- **LightGBM punya tren naik** dari 0,920 ke 0,970 seiring bertambahnya lipatan;
  karena lipatan berbeda komposisi subjek, tren ini kebetulan urutan dan tidak
  boleh ditafsirkan sebagai proses belajar.

### 4.2.3 Confusion matrix agregat

Digabung dari seluruh 500 prediksi out-of-fold per model (bukan rata-rata
confusion matrix per lipatan).

| Model | TN | FP | FN | TP | Sensitivitas (ASD) | Spesifisitas (TD) |
|---|---|---|---|---|---|---|
| SVM (RBF) | 246 | 4 | 10 | 240 | 0,960 | 0,984 |
| LightGBM | 249 | 1 | 24 | 226 | 0,904 | **0,996** |
| EEGNet | 249 | 1 | 3 | 247 | **0,988** | 0,996 |
| CNN Topomap | 225 | 25 | 53 | 197 | 0,788 | 0,900 |

**Temuan yang paling penting untuk dibahas: LightGBM tidak simetris.** Ia nyaris
sempurna mengenali TD (hanya 1 dari 250 epoch TD salah) tetapi melewatkan 24
dari 250 epoch ASD (9,6%). SVM dan EEGNet jauh lebih seimbang. Untuk skrining, arah
kesalahan ini yang paling berbahaya — **false negative berarti satu epoch ASD
lolos dari deteksi**, sedangkan false positive hanya memicu pemeriksaan lanjutan.

Karena kelima lipatan berisi komposisi kelas identik (2 ASD + 2 TD), asimetri
ini bukan efek komposisi lipatan. Penjelasan yang paling masuk akal adalah
interaksi antara ambang 0,5 dan cara LightGBM mengkalibrasi probabilitas pada
data yang sangat mudah dipisahkan: model condong memberi probabilitas ekstrem,
dan sedikit pergeseran ambang mengubah banyak prediksi sekaligus. Ini juga
terlihat dari F1 LightGBM yang terendah di antara tiga model teratas (0,947).

**Implikasi praktis:** jika model ini dipakai untuk skrining, ambang keputusan
tidak boleh dibiarkan 0,5. Ambang harus digeser ke bawah (misalnya ke titik yang
menyamakan sensitivitas dan spesifisitas) dan dilaporkan bersama hasilnya. Tabel
di atas menunjukkan bahwa melaporkan balanced accuracy saja **menyembunyikan**
masalah ini: BA 0,950 terlihat baik, padahal 24 dari 250 epoch ASD lolos.

---

## 4.3 Hasil Efisiensi Komputasi

| Model | Parameter | Ukuran model | Inferensi (ms/subjek) | Relatif terhadap EEGNet |
|---|---|---|---|---|
| SVM (RBF) | – (640 fitur) | 1,59 MB (pickle) | 4,1 | 19× lebih cepat |
| LightGBM | – (640 fitur) | 1,59 MB (pickle) | **1,1** | **71× lebih cepat** |
| EEGNet | 2.642 | 0,02 MB | 78,1 | 1× (acuan) |
| CNN Topomap | 61.106 | 0,24 MB | 27,9 | 2,8× lebih cepat |

Sumber: `results/comparison.csv`, `results/efficiency.png`.

Tiga pengamatan yang saling terkait:

1. **Jumlah parameter tidak menentukan waktu inferensi.** CNN topomap punya
   **23× lebih banyak parameter** daripada EEGNet, tetapi inferensinya
   **2,8× lebih cepat**. Penyebabnya ukuran masukan: EEGNet memproses 64×512 =
   32.768 nilai mentah, sedangkan CNN topomap memproses citra 5×64×64 = 20.480
   nilai yang sudah diringkas. Konvolusi 1D pada deret panjang lebih mahal
   daripada konvolusi 2D pada citra kecil.
2. **Model klasik menang mutlak pada kecepatan.** LightGBM 1,1 ms/subjek berarti
   ± 900 subjek per detik pada satu inti CPU. Untuk skrining populasi besar,
   biaya komputasi bukan lagi kendala.
3. **Ukuran model ketiga model DL dapat diabaikan** (0,02–0,24 MB). Klaim
   "ringan untuk perangkat tepi" terpenuhi oleh keduanya; yang membedakan
   adalah latensi, bukan ukuran.

Perlu dicatat bahwa angka 1,59 MB untuk kedua model klasik berasal dari berkas
pickle yang sama (berisi objek pipeline, bukan hanya modelnya); angka ini tidak
sebanding langsung dengan ukuran berkas `.pt` milik model deep learning.

---

## 4.4 Hasil Uji Signifikansi Statistik

Selisih skor tidak dilaporkan sebagai angka mentah saja. Tiga uji dijalankan
otomatis di akhir pipeline (`results/significance.json`).

### 4.4.1 DeLong — perbandingan ROC-AUC

Uji DeLong memakai probabilitas out-of-fold seluruh 500 epoch, sehingga daya
ujinya jauh lebih tinggi daripada uji antar-lipatan.

| Model A | Model B | AUC A | AUC B | z | p | Kesimpulan |
|---|---|---|---|---|---|---|
| SVM | LightGBM | 0,998 | 0,992 | +2,59 | 0,010 | berbeda nyata |
| SVM | EEGNet | 0,998 | 1,000 | −2,18 | 0,030 | berbeda nyata |
| SVM | CNN Topomap | 0,998 | 0,908 | +6,86 | < 0,001 | berbeda nyata |
| LightGBM | EEGNet | 0,992 | 1,000 | −3,06 | 0,002 | berbeda nyata |
| LightGBM | CNN Topomap | 0,992 | 0,908 | +6,63 | < 0,001 | berbeda nyata |
| EEGNet | CNN Topomap | 1,000 | 0,908 | +7,00 | < 0,001 | berbeda nyata |

**Keenam pasangan berbeda nyata (p < 0,05).** Urutan AUC dari tertinggi:
**EEGNet > SVM > LightGBM > CNN Topomap**. Perhatikan bahwa selisih SVM vs
LightGBM yang hanya 0,006 AUC tetap signifikan — inilah yang membuat uji ini
layak dilaporkan: mata tidak dapat memutuskan apakah selisih sekecil itu nyata.

Implementasi DeLong diverifikasi otomatis: `python -m scripts.test_significance`
menjalankan 8 uji dan memastikan AUC hasil hitung sendiri **identik** dengan
`sklearn.roc_auc_score` (selisih < 1e-12), serta bahwa dua model identik
menghasilkan p = 1.

### 4.4.2 Wilcoxon antar-lipatan dan bootstrap CI

| Model A | Model B | Δ BA | Bootstrap 95% CI | p Wilcoxon |
|---|---|---|---|---|
| SVM | LightGBM | +0,022 | [+0,006; +0,038] | 0,125 |
| SVM | EEGNet | −0,020 | [−0,032; −0,008] | 0,125 |
| SVM | CNN Topomap | +0,128 | [+0,104; +0,156] | 0,0625 |
| LightGBM | EEGNet | −0,042 | [−0,060; −0,024] | 0,0625 |
| LightGBM | CNN Topomap | +0,106 | [+0,078; +0,138] | 0,0625 |
| EEGNet | CNN Topomap | +0,148 | [+0,122; +0,178] | 0,0625 |

**Konvensi tanda:** Δ BA = BA model A − BA model B, dan interval kepercayaan
sudah disesuaikan dengan konvensi yang sama. (Berkas `significance.json`
menyimpan selisih dalam arah sebaliknya, B − A; tabel di atas adalah negasinya,
sehingga tandanya dapat dibaca langsung sebagai "apakah A lebih baik".)

**Semua interval kepercayaan tidak memuat nol**, artinya arah selisih konsisten,
tetapi **tidak satu pun uji Wilcoxon signifikan** — bahkan yang selisihnya
0,148. Ini bukan kontradiksi, melainkan konsekuensi matematis:

> Dengan n = 5 pasangan, nilai p terkecil yang mungkin dicapai uji Wilcoxon
> signed-rank adalah 2/2⁵ = 0,0625. Karena 0,0625 **lebih besar** dari ambang
> 0,05, tingkat signifikan 5% secara prinsip **tidak dapat dicapai** untuk
> berapa pun besarnya selisih. Dengan demikian uji Wilcoxon **tidak berdaya**
> pada desain 5 lipatan ini.

Karena itu, kesimpulan statistik pada penelitian ini **didasarkan pada DeLong
dan bootstrap CI**, sedangkan Wilcoxon dilaporkan sebagai pelengkap untuk
menunjukkan arah selisih. Ini juga bentuk kejujuran metodologis: melaporkan
bahwa sebuah uji tidak berdaya lebih baik daripada membuangnya diam-diam.

### 4.4.3 Ringkasan bukti

| Pertanyaan | Alat uji | Jawaban |
|---|---|---|
| Apakah EEGNet lebih baik dari SVM? | DeLong | Ya, p = 0,030 |
| Apakah CNN topomap berbeda dari EEGNet? | DeLong | Ya, p < 0,001 |
| Apakah arah selisih konsisten antar-lipatan? | Bootstrap CI | Ya, semua CI tidak memuat 0 |
| Apakah Wilcoxon mendukung? | Wilcoxon | Tidak dapat dinilai (p minimum 0,0625 > 0,05) |

---

## 4.5 Pembahasan: Mengapa CNN Topomap Kalah

Ini pertanyaan yang paling mungkin diajukan penguji, karena model yang diusulkan
justru berperingkat terakhir pada akurasi.

### 4.5.1 Penyebab pertama: informasi hilang saat meringkas

Baseline klasik memakai **640 fitur** (64 kanal × 5 pita × 2 jenis bandpower:
absolut dan relatif). CNN topomap memakai citra 5×64×64, tetapi citra itu
dibangun dari **320 nilai** (64 kanal × 5 pita) yang diinterpolasi ke grid.
Artinya jalur topomap membuang fitur bandpower relatif dan menambah informasi
spasial yang **direkonstruksi**, bukan diukur.

EEGNet memakai sinyal mentah penuh 64×512 = 32.768 nilai, sehingga ia masih
memegang seluruh informasi fase dan bentuk gelombang yang tidak tersedia bagi
kedua model lain. Untuk data dengan rasio sinyal-derau tinggi seperti demo ini,
informasi terbanyak menang.

### 4.5.2 Penyebab kedua: efek koordinat yang baru saja diperbaiki

Skor CNN topomap **turun dari 0,884 ke 0,844** setelah koordinat kanal diganti
dari aproksimasi manual ke proyeksi BioSemi64 yang sebenarnya (lihat Bab 3,
§3.6.1). Ini bukan regresi, dan bukan bug:

- Ketiga model lain **tidak berubah sama sekali**: SVM 0,972; LightGBM 0,950;
  EEGNet 0,992 — identik pada kedua versi. Hanya CNN topomap yang bergeser
  (0,884 → 0,844), dan hanya itu satu-satunya model yang memakai koordinat
  kanal. Ini bukti bahwa pergeseran berasal dari koordinat, bukan dari
  perubahan lain di pipeline.
- Topomap dan Grad-CAM tetap sehat secara visual (tidak ada citra rusak).
- Montase terverifikasi: `python -m scripts.make_montage --check` → **COCOK**,
  jarak minimum antar-kanal 0,127 (tidak ada kanal bertumpuk), sebaran kuadran
  simetris 12/12/12/12.

Penjelasannya: generator data demo menanam pola per *region* berdasarkan nama
kanal. Setelah koordinat diperbaiki, kanal-kanal dalam satu region menjadi lebih
berdekatan secara geometris, sehingga interpolasi antar-region menjadi lebih
tajam dan batas region pada citra lebih sempit. Model jadi kurang "longgar"
dalam memisahkan pola.

**Justru inilah temuan metodologis yang layak dilaporkan:** model berbasis citra
**sensitif terhadap akurasi montase**, sedangkan model berbasis fitur tabular
tidak. Pada data asli, ini berarti koordinat yang salah akan menurunkan performa
model topomap secara sistematis tanpa gejala yang jelas — alasan kuat untuk
memverifikasi montase lebih dulu, seperti yang sekarang dilakukan
`scripts/make_montage.py`.

### 4.5.3 Penyebab ketiga: jumlah data per citra

CNN topomap punya 61.106 parameter dengan hanya 400 epoch latih per lipatan
(16 subjek × 25). Rasio parameter terhadap sampel ± 153:1, jauh lebih rawan
overfitting daripada EEGNet (2.642 parameter, rasio ± 7:1).

Ada satu asimetri yang memperparah ini dan perlu disebut apa adanya: **CNN
topomap dilatih tanpa augmentasi sama sekali** (`train_topomap_cnn.py` tidak
mengirim argumen `augment`), sedangkan EEGNet memakai augmentasi ringan
(`augment_signal_batch`: pergeseran waktu sirkular, skala amplitudo acak
0,85–1,15, dan *channel dropout* 10%). Jadi sebagian celah 0,148 BA bukan murni
soal representasi topomap versus sinyal mentah, melainkan juga soal resep
pelatihan yang tidak setara. Untuk perbandingan yang lebih adil, augmentasi
khusus citra (flip kiri-kanan, pergeseran kecil, noise ringan) seharusnya
ditambahkan ke jalur topomap — ini masuk daftar pekerjaan lanjutan, bukan
sesuatu yang sudah dilakukan di penelitian ini.

Meski begitu, augmentasi bukan obat mujarab: pada data asli dengan ribuan epoch
rasio parameter:sampel membaik dan celah ini diperkirakan menyempit, tetapi
klaim tersebut belum diuji di sini.

### 4.5.4 Yang tetap menjadi keunggulan CNN topomap

Kalah akurasi bukan berarti tidak berguna. Tiga keunggulan tetap berlaku:

| Aspek | Angka |
|---|---|
| Kecepatan inferensi | 27,9 ms vs 78,1 ms EEGNet (2,8× lebih cepat) |
| Interpretabilitas | Grad-CAM per pita frekuensi — EEGNet tidak punya padanan 2D |
| Lokalisasi | Peta spasial per pita (delta…low-gamma) langsung terbaca |

Grad-CAM pada `results/figures/gradcam_contoh_ASD.png` menunjukkan model
memusatkan perhatian pada area frontal untuk semua pita, dengan pita
**low-gamma** mendapat tanda ★ (skor tumpang-tindih tertinggi) pada contoh ASD.
Perlu ditegaskan: ini menjelaskan **ke mana model melihat**, bukan bukti
kausalitas neurologis, dan tidak boleh ditafsirkan sebagai temuan klinis pada
data sintetis.

---

## 4.6 Keterbatasan yang Harus Disebut

| No | Keterbatasan | Dampak pada kesimpulan |
|---|---|---|
| 1 | **Data sintetis, bukan EEG asli** | Semua angka hanya membuktikan pipeline berjalan. Tidak ada klaim klinis. |
| 2 | **Hanya 20 subjek** (4 subjek uji per lipatan) | Satu subjek dapat menggeser BA hingga 0,25. Rentang antar-lipatan lebih mencerminkan variasi subjek daripada kualitas model. |
| 3 | **Rasio epoch:subjek = 25:1** | Model dapat mengenali subjek, bukan kondisi. Lihat catatan di bawah. |
| 4 | **n = 5 lipatan** | Wilcoxon tidak berdaya (p minimum 0,0625). Rujukan utama adalah DeLong. |
| 5 | **Satu run, satu seed (42)** | Tidak ada estimasi variabilitas antar-seed. Untuk Deep Learning, angka dapat bergeser beberapa poin. |
| 6 | **Inferensi diukur di CPU 2 vCPU** | Waktu absolut bergantung perangkat; rasio antar-model lebih bermakna daripada angka ms. |
| 7 | **Target kelas = level subjek** | Satu model memprediksi satu kondisi per subjek dari rata-rata 25 epoch; ini menyederhanakan masalah klinis. |

### Catatan khusus: risiko model mengenali subjek, bukan kondisi

Dengan 25 epoch per subjek, ciri-ciri khas individu (bentuk kepala, impedansi
elektroda, ritme alfa bawaan) berpotensi lebih dominan daripada ciri ASD.
GroupKFold mencegah kebocoran subjek antar fold, sehingga skor tidak
"menggembung" — tetapi skor tinggi tetap dapat berarti **model belajar
membedakan individu**, bukan membedakan kondisi, jika ciri individu berkorelasi
dengan label.

Uji yang dapat memisahkan kedua kemungkinan ini (dan disarankan sebagai
pekerjaan lanjutan) adalah **leave-one-subject-out dengan pelabelan ulang**:
latih model, lalu uji pada subjek yang sama dengan label dibalik. Jika akurasi
tetap tinggi, model mengenali identitas, bukan kondisi.

Untuk skripsi, keterbatasan ini **wajib disebut** di Bab 4 dan Bab 5. Menyebut
kelemahan ini secara eksplisit justru memperkuat kredibilitas, karena
menunjukkan penulis memahami batas metodenya.

### Catatan tentang pemilihan model untuk rekomendasi

Berdasarkan Bab 4 ini, rekomendasi yang dapat dipertahankan:

- **Untuk akurasi maksimal:** EEGNet (BA 0,992), dengan catatan inferensi
  terlama (78,1 ms) dan tanpa interpretabilitas spasial.
- **Untuk skrining cepat:** LightGBM (1,1 ms) — **hanya jika ambang keputusan
  dikalibrasi**, karena pada ambang 0,5 ia melewatkan 9,6% ASD.
- **Untuk penjelasan visual:** CNN topomap (Grad-CAM), dengan pengakuan bahwa
  akurasinya 0,148 BA di bawah EEGNet.
- **Untuk stabilitas:** SVM (rentang antar-lipatan hanya 0,020).

Tidak ada satu model yang menang di semua kriteria. Inilah jawaban atas rumusan
masalah perbandingan performa **dan** efisiensi: pilihannya bergantung pada
kebutuhan, dan penelitian ini menyediakan datanya untuk memilih.

---

## 4.7 Cara Mereproduksi Seluruh Angka di Bab Ini

```bash
python run_all.py                      # pipeline penuh, seed 42 (± 30-35 menit)
python -m scripts.check_leakage        # verifikasi anti-kebocoran (5/5 AMAN)
python -m scripts.make_montage --check # verifikasi koordinat (COCOK)
python -m scripts.test_significance    # 8 uji implementasi DeLong (lulus)
python -m scripts.make_pdf             # laporan PDF dengan tabel signifikansi
```

Berkas hasil: `results/comparison.{md,csv,png}`, `results/{baseline,eegnet,topomap_cnn}_metrics.json`,
`results/{baseline,eegnet,topomap_cnn}_oof.npz`, `results/significance.json`,
`results/report.pdf`, dan `results/figures/*.png`.

---

## Lampiran — Daftar Tabel dan Gambar untuk Bab 4

| Kode | Isi | Berkas sumber |
|---|---|---|
| Tabel 4.1 | Ringkasan pelaksanaan eksperimen | Bab ini, §4.1 |
| Tabel 4.2 | Komposisi subjek per lipatan | Bab ini, §4.1; `scripts/check_leakage.py` |
| Tabel 4.3 | Perbandingan performa utama | `results/comparison.md` |
| Tabel 4.4 | BA per lipatan | `results/*_metrics.json` → `fold_metrics` |
| Tabel 4.5 | Confusion matrix agregat | `results/*_oof.npz` |
| Tabel 4.6 | Efisiensi komputasi | `results/comparison.csv`, `efficiency.png` |
| Tabel 4.7 | Uji DeLong | `results/significance.json` → `delong` |
| Tabel 4.8 | Wilcoxon + bootstrap CI | `results/significance.json` → `fold_tests` |
| Tabel 4.9 | Ringkasan bukti statistik | Bab ini, §4.4.3 |
| Tabel 4.10 | Keunggulan CNN topomap | Bab ini, §4.5.4 |
| Tabel 4.11 | Keterbatasan penelitian | Bab ini, §4.6 |
| Gambar 4.1 | Perbandingan performa per model | `results/comparison.png` |
| Gambar 4.2 | Grafik efisiensi | `results/efficiency.png` |
| Gambar 4.3 | Topomap contoh ASD & TD | `results/figures/topomap_contoh_*.png` |
| Gambar 4.4 | Grad-CAM contoh ASD & TD | `results/figures/gradcam_contoh_*.png` |

Semua gambar dibuat otomatis oleh pipeline, sehingga konsisten dengan angka di
tabel pada run yang sama.
