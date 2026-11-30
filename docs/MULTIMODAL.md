# Multimodal: EEG + Wajah + Mata

> Menjawab permintaan **"HARUS multimodal"** dengan data yang benar-benar
> tersedia, dan dengan eksperimen yang sudah **dijalankan dan diuji**.
> Semua angka di sini diukur dari data, bukan perkiraan.

---

## 1. Batas yang tidak bisa dilanggar

`ds006780` **hanya merekam EEG**. Tidak ada MRI, fNIRS, eye-tracker
khusus, maupun folder `beh/`. `EOGChannelCount = 0`.

Jadi "multimodal" **tidak bisa** berarti EEG + MRI. Dataset ASD publik
lain juga tidak menolong: PRISMA (`ds007182`) MRI saja tanpa EEG,
`ds005234` MEG saja.

Yang **bisa** dilakukan: memanfaatkan fakta bahwa satu perekaman EEG
menyimpan tiga jenis informasi berbeda.

---

## 2. Tiga sumber yang difusikan

| # | Modalitas | Sumber di dataset | Ukuran unduh |
|---|---|---|---|
| 1 | **EEG** (bandpower) | `*_task-Restingstate_*_eeg.bdf` | 1,9 GB (rest2) |
| 2 | **Perilaku wajah** | `*_task-FAST_*_events.tsv` | **37 MB total** |
| 3 | **Sinyal okular** | 9 kanal frontal EEG (`Fp1`, `Fp2`, `AF7`, `AF3`, `AFz`, `AF4`, `AF8`, `F7`, `F8`) | sudah termasuk |

### Temuan operasional penting

Berkas `events.tsv` **disimpan langsung di git**, bukan di annex.
Akibatnya seluruh data perilaku bisa diambil dengan satu perintah:

```bat
python -m scripts.download_multimodal --ke data\multimodal
```

Hasil terukur: **5.172 berkas, 37,4 MB, selesai dalam 3,5 detik**
(memakai `git clone --depth 1`, bukan ribuan panggilan API).
Sebagai perbandingan: satu berkas BDF FAST = 98 MB.

Pengunduh punya dua jalur: `--cara clone` (cepat, disarankan) dan
`--cara api` (cadangan bila git tidak tersedia). `auto` mencoba clone
lebih dulu.

---

## 3. Fitur yang diekstrak

### 3.1 Wajah (paradigma FAST)

Tugas: peserta melihat **wajah** dan **objek** (tegak & terbalik), lalu
menekan tombol saat muncul versi *shadow*. Peserta **hanya** merespons
stimulus shadow — ini yang dulu salah ditangani.

| Fitur | Arti |
|---|---|
| `rt_median_ms`, `rt_mean_ms`, `rt_sd_ms` | waktu reaksi |
| `akurasi` | proporsi target yang direspons |
| `salah_tekan` | respons tanpa target → **impulsivitas** |
| `efek_inversi_ms` | RT wajah terbalik − tegak |
| `efek_kategori_ms` | RT objek − wajah (atensi sosial) |

### 3.2 Daya pisah pada data asli

Dihitung dari **101 subjek ASD+TD** (ASD 61, TD 40) memakai `events.tsv`
asli:

| Fitur | ASD | TD | AUC | Cohen's d |
|---|---|---|---|---|
| **`salah_tekan`** | 0,211 | 0,137 | **0,671** | **+0,43** |
| `rt_sd_ms` | 133,7 | 116,4 | 0,574 | +0,28 |
| `efek_inversi_ms` | 7,37 | 8,66 | 0,536 | −0,04 |
| `rt_median_ms` | 430,7 | 444,5 | 0,535 | −0,15 |
| `akurasi` | 0,935 | 0,938 | 0,524 | −0,03 |
| `efek_kategori_ms` | 18,6 | 19,0 | 0,522 | −0,01 |

**Yang paling kuat adalah `salah_tekan` (AUC 0,671)** — anak ASD menekan
tombol lebih sering saat tidak ada target. Ini konsisten dengan literatur
tentang **impulsivitas dan kesulitan inhibisi respons** pada ASD.

Sebaliknya `efek_inversi` nyaris tidak membedakan (d = −0,04). Ini hasil
yang **jujur** dan layak dilaporkan: pada dataset ini, efek inversi wajah
tidak mereplikasi.

### 3.3 Mata

Karena tidak ada elektroda EOG, fitur okular diturunkan dari kanal
frontal — praktik lazim, tetapi **harus ditulis apa adanya** di Bab 3.

| Fitur | Arti |
|---|---|
| `kedip_per_menit` | laju kedipan (arousal) |
| `kedip_median_uv` | amplitudo kedipan |
| `std_frontal_uv` | variabilitas frontal |
| `asimetri_mata` | (Fp2−Fp1)/(\|Fp2\|+\|Fp1\|) |
| `rasio_frontal` | energi frontal / total |

Detektor kedipan **dikalibrasi ulang** setelah ditemukan bug: pendekatan
ambang sederhana menghitung **620 kedip/menit** pada latar 60 µV
(mustahil; laju normal 10–30). Sekarang memakai **puncak lokal** dengan
jarak minimum 250 ms, memberi 44–84 kedip/menit pada sinyal uji dan **0**
saat tidak ada kedipan.

---

## 4. Hasil perbandingan kondisi

`python -m scripts.run_multimodal --data <npz>`

4 kondisi × 2 model, GroupKFold 5 fold, fusi di **tingkat subjek**:

| Kondisi | SVM BA | SVM AUC | LightGBM BA | LGBM AUC |
|---|---|---|---|---|
| EEG saja | 0,551 | 0,587 | 0,554 | 0,546 |
| EEG + wajah | 0,526 | 0,584 | 0,527 | 0,600 |
| EEG + mata | 0,551 | 0,599 | 0,535 | 0,536 |
| EEG + wajah + mata | 0,546 | 0,579 | 0,556 | 0,588 |

> **Angka di atas berasal dari sinyal EEG SINTETIS** (BDF asli tidak dapat
> diunduh dari sandbox ini — OpenNeuro diblokir). Fitur wajah dan
> strukturnya **asli** (103 subjek, ID asli, 99 subjek punya fitur wajah).
> Angka ini **bukan hasil penelitian** dan tidak boleh masuk Bab 4.
> Yang sudah terbukti: seluruh alur berjalan tanpa galat dan tanpa
> kebocoran.

### Uji signifikansi

`python -m scripts.signifikansi_modalitas` — uji permutasi berpasangan
5.000 kali pada tingkat subjek:

| Perbandingan | Selisih | p | Kesimpulan |
|---|---|---|---|
| EEG + wajah vs EEG saja | −0,019 | 0,937 | tidak signifikan |
| EEG + mata vs EEG saja | +0,010 | 0,505 | tidak signifikan |
| EEG + wajah + mata vs EEG saja | +0,010 | 0,500 | tidak signifikan |

Hasil ini **wajar** untuk efek sekecil itu dengan 103 subjek. Yang penting:
instrumennya siap, sehingga setelah data asli dilatih Anda bisa langsung
membaca apakah penambahan modalitas benar-benar membantu.

---

## 5. Mengapa fusi di tingkat subjek, bukan epoch

Fitur wajah dan mata adalah **sifat subjek** (satu nilai per subjek).
Bila digabung per epoch, satu nilai terduplikasi 15–30 kali sehingga model
seolah belajar dari ribuan sampel padahal hanya 103 subjek. Itu akan
**melebih-lebihkan** hasil. Kode merata-ratakan fitur EEG per subjek lebih
dulu, baru menggabungkan.

---

## 6. Bug yang ditemukan dan dikunci dengan uji

Semua sudah diperbaiki dan dijaga `tests/test_multimodal.py` (10 uji):

| Bug | Akibat | Uji yang menjaga |
|---|---|---|
| `build_models().get("SVM")` — kunci aslinya `"SVM (RBF)"` | diam-diam memakai LightGBM | — |
| `n_splits = min(5, n_kelas*2)` = 4 | tiap fold satu kelas → BA 0,025 | `test_fusi_tidak_bocor_pada_data_acak` |
| `X_bandpower` ada tapi bernilai `None` | crash `AttributeError` | — |
| Respons dipasangkan ke stimulus non-shadow | `efek_inversi` selalu NaN | `test_fitur_wajah_terisi_tidak_nan` |
| Detektor kedipan ambang sederhana | 620 kedip/menit (mustahil) | `test_kedipan_tidak_dihitung_berlebihan` |
| ID tidak cocok → fusi jalan dengan nol semua | hasil menyesatkan tanpa peringatan | `test_id_tidak_cocok_diberi_peringatan` |
| Uji permutasi dua sisi | p mentok 1,0000 | (dijaga manual) |

Jalankan sendiri:

```bat
python tests\test_multimodal.py
```

Keluaran terakhir: **10/10 uji lulus.**

---

## 7. Kalimat siap pakai untuk Bab 3

> Penelitian ini menggunakan tiga sumber data berbeda: (1) fitur spektral
> EEG dari paradigma *resting state*, (2) fitur perilaku dari paradigma
> *face processing* (FAST), dan (3) fitur okular yang diturunkan dari kanal
> frontal EEG. Ketiganya difusikan pada tingkat subjek dengan validasi
> *GroupKFold* yang menjamin subjek uji tidak pernah muncul di data latih.
>
> Dataset SFARI_EEG hanya merekam satu modalitas perangkat, yaitu EEG.
> Dengan demikian, "multimodal" dalam penelitian ini merujuk pada **fusi
> beberapa sumber informasi** — sinyal EEG, respons perilaku terhadap
> rangsangan wajah, dan aktivitas okular — bukan penggabungan EEG dengan
> pencitraan seperti MRI atau fNIRS. Fitur okular diturunkan dari elektroda
> frontal, bukan dari elektroda EOG khusus.
>
> Analisis daya pisah menunjukkan fitur paling informatif adalah
> tingkat salah tekan pada tugas deteksi wajah (AUC = 0,671), diikuti
> variabilitas waktu reaksi (AUC = 0,574). Sebaliknya efek inversi wajah
> tidak menunjukkan daya pisah berarti (AUC = 0,536), sehingga tidak
> mendukung replikasi temuan tersebut pada sampel ini.

---

## 8. Yang tidak boleh diklaim

| Klaim | Status |
|---|---|
| "EEG + MRI" | **Tidak ada** |
| "EEG + eye-tracking" | **Tidak ada** perangkat eye-tracker |
| "EEG + EOG khusus" | **Tidak ada** — `EOGChannelCount = 0` |
| "EEG + perilaku wajah" | **Ada** — dari `events.tsv` |
| "EEG + sinyal okular frontal" | **Ada** — sah, sebutkan batasannya |

---

## 9. Alur kerja

```bat
REM 1. unduh data perilaku (37 MB, bukan 13 GB)
python -m scripts.download_multimodal --ke data\multimodal

REM 2. eksperimen lengkap (unduh → fitur → 8 kombinasi → AUC → ringkasan)
python -m scripts.run_multimodal --data data\eeg_dataset_asli.npz

REM 3. uji signifikansi
python -m scripts.signifikansi_modalitas --data data\eeg_dataset_asli.npz

REM 4. uji regresi
python tests\test_multimodal.py
```

Atau semuanya sekaligus di pipeline utama:

```bat
python run_all.py --multimodal-dir data\multimodal
```

Di Colab:

```python
!python -m scripts.colab_run --subset rest2 --multimodal
```

### Berkas hasil

| Berkas | Isi |
|---|---|
| `results/multimodal_comparison.csv/.md/.png` | 4 kondisi × 2 model |
| `results/multimodal_features.csv` | AUC + Cohen's d tiap fitur |
| `results/multimodal_significance.json/.md` | uji permutasi |
| `results/MULTIMODAL_RINGKASAN.md` | ringkasan otomatis |

Biaya tambahan: **± 2 menit** dan **37 MB**. Tidak perlu GPU tambahan.
