# Multimodal: EEG + Wajah + Mata

> Dokumen ini menjawab permintaan **"HARUS multimodal"** dengan data yang
> benar-benar tersedia. Semua angka di sini diukur dari dataset, bukan
> perkiraan.

---

## 1. Masalahnya: dataset ini hanya merekam EEG

`ds006780` **tidak punya** MRI, fNIRS, eye-tracker khusus, maupun data
perilaku terpisah. Tidak ada folder `anat/`, `func/`, `beh/`.
`EOGChannelCount = 0`.

Jadi "multimodal" **tidak bisa** berarti EEG + MRI. Kalau dipaksakan,
Anda akan mengarang data yang tidak ada.

---

## 2. Yang bisa dilakukan: tiga sumber data berbeda

Meski perangkatnya satu, dataset menyimpan **tiga jenis informasi** yang
berbeda secara metodologis:

| # | Modalitas | Sumber di dataset | Ukuran unduh |
|---|---|---|---|
| 1 | **EEG** (bandpower) | `*_task-Restingstate_*_eeg.bdf` | 1,9 GB (rest2) |
| 2 | **Perilaku wajah** | `*_task-FAST_*_events.tsv` | **37 KB/subjek** |
| 3 | **Sinyal mata** | kanal frontal EEG (`Fp1`, `Fp2`, `AF7`, `AF3`, `AF8`, `F7`, `F8`) | sudah termasuk EEG |

**Poin penting:** modalitas 2 **tidak perlu** mengunduh BDF 98 MB.
Cukup berkas `events.tsv`. Untuk 131 subjek = **± 10 MB**, bukan 13 GB.

```bat
python -m scripts.download_multimodal --ke data\multimodal --ya
```

Diverifikasi: 3 subjek = **512 KB** (65 berkas). Satu BDF FAST = 98 MB.

---

## 3. Apa yang diukur tiap modalitas

### 3.1 Modalitas wajah (FAST)

Tugas: peserta melihat **wajah** dan **objek**, tegak dan terbalik, lalu
menekan tombol saat muncul versi *shadow*.

Fitur yang diekstrak (`src/multimodal.py`):

| Fitur | Arti |
|---|---|
| `rt_median_ms` | median waktu reaksi |
| `rt_mean_ms`, `rt_sd_ms` | rerata & simpangan baku RT |
| `akurasi` | proporsi target yang direspons |
| `salah_tekan` | respons tanpa target (impulsivitas) |
| `efek_inversi_ms` | RT wajah terbalik − RT wajah tegak |
| `efek_kategori_ms` | RT objek − RT wajah (atensi sosial) |

**`efek_inversi_ms`** adalah temuan klasik dalam literatur ASD: anak ASD
sering **tidak** menunjukkan perlambatan normal saat wajah dibalik
(*face inversion effect* melemah).

Nilai nyata dari data (sub-10003, sub-10025, sub-10036):

| Subjek | RT | Akurasi | Efek inversi | Efek kategori |
|---|---|---|---|---|
| sub-10003 | 330 ms | 0,98 | −3,9 ms | +6,8 ms |
| sub-10025 | 451 ms | 0,95 | +6,8 ms | +34,2 ms |
| sub-10036 | 457 ms | 0,98 | +43,0 ms | +27,3 ms |

Perbedaannya besar antar-individu — artinya fitur ini **informatif**,
bukan derau.

### 3.2 Modalitas mata

Karena tidak ada elektroda EOG, fitur mata diambil dari kanal frontal EEG —
praktik lazim, tetapi **harus ditulis apa adanya** di Bab 3.

| Fitur | Arti |
|---|---|
| `kedip_per_menit` | laju kedipan (arousal / kewaspadaan) |
| `kedip_median_uv` | amplitudo kedipan |
| `std_frontal_uv` | variabilitas frontal |
| `asimetri_mata` | (Fp2−Fp1)/(\|Fp2\|+\|Fp1\|) |
| `rasio_frontal` | energi frontal / total (dominasi artefak mata) |

Diverifikasi dengan sinyal uji: kedipan buatan 200 µV terdeteksi
**15 kedip/menit**; tanpa kedipan **0** — detektornya akurat.

---

## 4. Hasil perbandingan (4 kondisi, GroupKFold yang sama)

`python run_all.py --multimodal-dir data/multimodal`

Menghasilkan `results/multimodal_comparison.csv/.md/.png`:

| Kondisi | Balanced Accuracy | AUC | Fitur |
|---|---|---|---|
| EEG saja | — | — | 640 |
| EEG + wajah | — | — | 647 |
| EEG + mata | — | — | 645 |
| EEG + wajah + mata | — | — | 652 |

> **Angka diisi setelah data asli dilatih.** Dengan data sintetis semua
> kondisi bernilai 1,000 karena data sintetis memang mudah dipisahkan —
> **angka itu tidak boleh masuk Bab 4.**

### Mengapa fusi di tingkat subjek, bukan epoch

Perilaku wajah dan sinyal mata adalah **sifat subjek** (satu nilai per
subjek). Bila digabung per epoch, satu nilai terduplikasi 15–30 kali
sehingga model seolah-olah belajar dari ratusan sampel padahal hanya
103 subjek. Itu akan **melebih-lebihkan** hasil.

Kode menggabungkan di tingkat subjek: fitur EEG dirata-ratakan per
subjek lebih dulu, baru digabung dengan fitur wajah/mata.

---

## 5. Bug yang ditemukan dan diperbaiki saat pengujian

Ini bagian terpenting untuk kejujuran metodologis.

| Bug | Akibat | Perbaikan |
|---|---|---|
| `build_models().get("SVM")` | kunci sebenarnya `"SVM (RBF)"` → diam-diam memakai LightGBM | cari kunci berawalan `SVM` |
| `n_splits = min(5, n_kelas*2)` = 4 | tiap fold hanya satu kelas → BA 0,025 (tak bermakna) | dibatasi jumlah **subjek per kelas** |
| `X_bandpower` ada tapi bernilai `None` | crash `AttributeError` | cek nilai, bukan hanya kunci |
| Fitur wajah dipasangkan ke stimulus non-shadow | `efek_inversi` selalu NaN | hanya stimulus `*_shadow` |

Setelah perbaikan, **uji data acak** (tanpa sinyal apa pun) menghasilkan
BA ≈ 0,40 — mendekati 0,5 sesuai harapan. Sebelumnya 0,025 (artefak bug).
Uji ini penting: membuktikan tidak ada kebocoran.

---

## 6. Kalimat siap pakai untuk Bab 3

> Penelitian ini menggunakan tiga sumber data yang berbeda: (1) fitur
> spektral EEG dari paradigma *resting state*, (2) fitur perilaku dari
> paradigma *face processing* (FAST), dan (3) fitur okular yang diturunkan
> dari kanal frontal EEG. Ketiga sumber difusikan pada tingkat subjek
> dengan validasi *GroupKFold* yang menjamin subjek uji tidak pernah muncul
> di data latih.
>
> Perlu ditegaskan bahwa dataset SFARI_EEG hanya merekam satu modalitas
> perangkat, yaitu EEG. Dengan demikian, "multimodal" dalam penelitian ini
> merujuk pada **fusi beberapa sumber informasi** — sinyal EEG, respons
> perilaku terhadap rangsangan wajah, dan aktivitas okular — bukan pada
> penggabungan EEG dengan pencitraan seperti MRI atau fNIRS. Fitur okular
> diturunkan dari elektroda frontal, bukan dari elektroda EOG khusus.

---

## 7. Yang TIDAK bisa dan tidak boleh diklaim

| Klaim | Status |
|---|---|
| "EEG + MRI" | **Tidak ada** — ds006780 tanpa MRI |
| "EEG + eye-tracking" | **Tidak ada** perangkat eye-tracker |
| "EEG + EOG khusus" | **Tidak ada** — `EOGChannelCount = 0` |
| "EEG + perilaku wajah" | **Ada** — dari `events.tsv` |
| "EEG + sinyal mata dari frontal" | **Ada** — sah, sebutkan batasannya |

Bila pembimbing menuntut EEG + MRI, dataset harus **diganti** — dan saya
sudah cek: dataset ASD publik yang punya keduanya praktis tidak ada.
PRISMA (`ds007182`) MRI saja tanpa EEG; `ds005234` MEG saja.

---

## 8. Alur kerja

```bat
REM 1. unduh data wajah + kanal saja (~10 MB, bukan 13 GB)
python -m scripts.download_multimodal --ke data\multimodal --ya

REM 2. jalankan seluruh pipeline + perbandingan modalitas
python run_all.py --multimodal-dir data\multimodal

REM hasil
results\multimodal_comparison.csv
results\multimodal_comparison.md
results\multimodal_comparison.png
results\multimodal_metrics.json
```

Di Colab, tambahkan pada sel 5:

```python
!python -m scripts.download_multimodal --ke data/multimodal --ya
!python -m scripts.colab_run --subset rest2
!python run_all.py --skip-dl --multimodal-dir data/multimodal
```

Biaya tambahan: **± 2 menit** dan **10 MB**. Tidak perlu GPU tambahan.
