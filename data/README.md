# Folder Data

## Format file yang diharapkan

Simpan dataset sebagai **`data/eeg_dataset.npz`** dengan isi:

| Kunci         | Bentuk                     | Keterangan                                              |
|---------------|----------------------------|---------------------------------------------------------|
| `X`           | `(n_epoch, 64, n_waktu)`   | Sinyal EEG mentah per epoch (sudah di-epoching)         |
| `y`           | `(n_epoch,)`               | Label: `0` = TD (tipikal), `1` = ASD                    |
| `subject_id`  | `(n_epoch,)`               | ID subjek — **wajib** untuk validasi subject-independent |
| `sfreq`       | skalar (opsional)          | Sampling rate (Hz), default dari `config.yaml`          |
| `ch_names`    | list 64 nama (opsional)    | Urutan kanal; default montase di `src/channels.py`      |

## Cara menyiapkan dari data mentah

1. Muat data mentah (mis. `.set`/`.edf`/`.mat`) dengan MNE-Python atau scipy.
2. Re-referencing (mis. average reference), lalu potong menjadi epoch
   (mis. 4 detik per epoch).
3. Simpan sebagai `.npz` dengan format di atas. Contoh:

```python
import numpy as np
np.savez_compressed("data/eeg_dataset.npz",
                    X=X, y=y, subject_id=subject_id,
                    sfreq=128, ch_names=np.array(ch_names))
```

## Data demo

Untuk mencoba pipeline tanpa data asli:

```bash
python -m data.make_synthetic   # membuat data/eeg_dataset.npz (SINTETIS!)
```

⚠️ Data sintetis hanya untuk uji kode — **jangan dipakai untuk hasil skripsi**.

### Apa yang sengaja ditanamkan di data demo

Agar semua model bisa "belajar sesuatu" (bukan tebak-tebakan), generator
menanamkan tiga jenis isyarat:

1. **Pola bandpower per region** — ASD: theta & low-gamma frontal lebih
   tinggi, alpha oksipital lebih rendah. Ini isyarat yang ditangkap baseline
   klasik dan topomap CNN.
2. **Pergeseran puncak alpha 0.9 Hz** (TD 10.2 Hz → ASD 11.1 Hz) — isyarat
   halus di domain temporal/frekuensi yang bisa dipelajari EEGNet.
3. **Modulasi amplitudo temporal** (burst) yang lebih kuat pada theta &
   low-gamma untuk ASD.

Kekuatan efek kelas dibuat **acak per epoch** (`effect` 0.2–1.0) ditambah
noise sensor 0.25 σ, jadi tidak semua epoch terpisah sempurna dan varians
antar-fold tetap wajar. Ini mendekati sifat data nyata yang bising, tetapi
**tetap data rekayasa**: angka hasil tidak boleh diklaim sebagai temuan EEG.

Karena isyaratnya cukup jelas, model bisa mencapai skor tinggi/near-ceiling
pada data demo. Jika ingin eksperimen lebih menantang, naikkan noise di
`_synthesize_epoch` atau turunkan `ALPHA_PEAK_SHIFT`.
