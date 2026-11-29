"""Bangun dataset .npz dari dataset BIDS asli (OpenNeuro ds006780 / SFARI_EEG).

Alur lengkap (semua langkah dicatat agar bisa dilaporkan di Bab 3):

    participant -> gabung run -> pilih 64 kanal EEG -> notch -> bandpass
    -> average reference -> resample -> epoching -> tolak epoch buruk -> .npz

Penggunaan:

    # Uji cepat: hanya 4 subjek, simpan ke berkas terpisah
    python -m scripts.build_dataset --bids-dir data/raw/ds006780 --limit 4 \
        --out data/eeg_sample.npz

    # Bangun penuh
    python -m scripts.build_dataset --bids-dir data/raw/ds006780 \
        --out data/eeg_dataset_asli.npz

Format keluaran mengikuti src/data_loader.py:
    X (n_epoch, 64, n_times) float32, y (0=TD, 1=ASD), subject_id, sfreq, ch_names

Metadatavariabel klinis (ados_css, fsiq, age) disimpan terpisah di
`--meta-out` sebagai CSV, agar analisis korelasi severitas (Langkah 9) bisa
dilakukan tanpa membongkar .npz.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.channels import CHANNELS_64

# Nama grup di participants.tsv -> label biner
GROUP_TO_LABEL = {"TD": 0, "ASD": 1}
# Grup yang sengaja dibuang (saudara ASD, bukan TD murni)
GROUP_DROP = {"ASD SIBLING", "NAN", ""}


# Awalan nama kanal non-EEG yang harus DIBUANG sebelum analisis.
# Di BDF, kanal EXG (EOG/ECG/EMG bantu) ikut bertipe "eeg", sehingga
# pick("eeg") TIDAK membuangnya. Ini menyebabkan epoch ditolak semua
# karena amplitudo EXG jauh lebih besar daripada EEG.
AWALAN_NON_EEG = ("EXG", "STATUS", "TRIG", "ECG", "EOG", "EMG", "RESP", "GSR")


def _pilih_kanal_eeg(raw, ch_names_64: list[str]) -> list[str]:
    """Kembalikan daftar nama kanal yang benar-benar EEG.

    Urutan prioritas:
    1. Persis 64 kanal montase jika tersedia -> pakai itu.
    2. Selain itu: buang semua kanal dengan awalan AWALAN_NON_EEG.
    """
    tersedia = set(raw.ch_names)
    if all(c in tersedia for c in ch_names_64):
        return list(ch_names_64)
    return [c for c in raw.ch_names
            if not c.upper().startswith(AWALAN_NON_EEG)]


def _baca_participants(bids_dir: Path) -> dict:
    """Baca participants.tsv -> {participant_id: {group, age, ados_css, fsiq, ...}}."""
    f = bids_dir / "participants.tsv"
    if not f.exists():
        raise FileNotFoundError(f"participants.tsv tidak ditemukan di {bids_dir}")
    out = {}
    with open(f, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            pid = (row.get("participant_id") or "").strip()
            if pid:
                out[pid] = row
    return out


def _pilih_subjek(parts: dict, task: str) -> list[tuple[str, int]]:
    """Kembalikan [(participant_id, label)] untuk ASD & TD yang punya run `task`."""
    terpilih, dibuang = [], {"SIB": 0, "lain": 0, "tanpa_run": 0}
    for pid, row in sorted(parts.items()):
        grup = (row.get("group") or "").strip()
        # "ASD SIBLING" = saudara ASD, BUKAN TD murni -> harus dibuang
        if "SIB" in grup.upper():
            dibuang["SIB"] += 1
            continue
        if grup in GROUP_DROP:
            dibuang["lain"] += 1
            continue
        if grup not in GROUP_TO_LABEL:
            dibuang["lain"] += 1
            continue
        terpilih.append((pid, GROUP_TO_LABEL[grup]))

    print(f"[pilih] {len(terpilih)} subjek ASD/TD dari participants.tsv")
    print(f"        dibuang: saudara-ASD={dibuang['SIB']}, "
          f"grup lain={dibuang['lain']}")
    return terpilih


def _daftar_berkas_eeg(bids_dir: Path, pid: str, task: str) -> list[Path]:
    """Semua berkas EEG untuk satu subjek & satu task, urut menurut nomor run."""
    d = bids_dir / pid / "eeg"
    if not d.is_dir():
        return []
    pola = f"{pid}_task-{task}_run-*_eeg.*"
    kandidat = [p for p in d.glob(pola)
                if p.suffix.lower() in {".bdf", ".edf", ".set", ".vhdr", ".fif"}]
    # buang berkas pendamping (.vmrk/.eeg/.fdt sudah tidak masuk lewat sufiks di atas)

    def nomor_run(p: Path) -> int:
        try:
            return int(p.stem.split("run-")[1].split("_")[0])
        except (IndexError, ValueError):
            return 0

    return sorted(kandidat, key=nomor_run)


def _bangun_subjek(berkas: list[Path], ch_names_64: list[str],
                   sfreq_target: float, filter_low: float, filter_high: float,
                   notch: float | None, epoch_seconds: float,
                   reject_uv: float | None, verbose: bool,
                   hp_epoch: float | None = None) -> tuple[np.ndarray, dict]:
    """Proses semua run satu subjek -> array epoch (n_epoch, 64, n_times)."""
    import mne

    mne.set_log_level("ERROR" if not verbose else "INFO")

    segmen = []
    segmen_lebar = []
    for p in berkas:
        try:
            raw = mne.io.read_raw(p, preload=True)
        except Exception as e:  # noqa: BLE001
            print(f"    [lewati] {p.name}: gagal dibaca ({type(e).__name__}: {e})")
            continue

        # --- 1. hanya kanal EEG (buang EXG/Status secara eksplisit) ---
        try:
            raw.pick("eeg")
        except Exception:  # noqa: BLE001
            pass
        kanal_eeg = _pilih_kanal_eeg(raw, ch_names_64)
        if len(kanal_eeg) < 64:
            print(f"    [lewati] {p.name}: hanya {len(kanal_eeg)} kanal EEG "
                  f"(dari {len(raw.ch_names)} total)")
            continue
        raw.pick(kanal_eeg)

        # --- 2. notch (hanya bila di bawah Nyquist) ---
        nyquist = raw.info["sfreq"] / 2.0
        if notch and notch < nyquist * 0.98:
            raw.notch_filter(notch, verbose="ERROR")

        # --- 3. bandpass ---
        # Broadband dulu (filter_low, mis. 0.5 Hz) supaya pita delta pada
        # bandpower tetap utuh. Versi high-pass tinggi (hp_epoch) diturunkan
        # setelah resample, hanya untuk epoching/EEGNet.
        raw.filter(filter_low, filter_high, verbose="ERROR")

        # --- 4. average reference ---
        raw.set_eeg_reference("average", verbose="ERROR")

        # --- 5. resample ---
        if abs(raw.info["sfreq"] - sfreq_target) > 1e-6:
            raw.resample(sfreq_target, verbose="ERROR")

        # --- 5b. broadband utk bandpower + versi epoching yg lebih bersih ---
        _lebar = None
        if hp_epoch and hp_epoch > filter_low + 1e-6:
            _lebar = raw.copy()
            raw.filter(hp_epoch, filter_high, verbose="ERROR")
        segmen.append(raw)
        segmen_lebar.append(_lebar)

    if not segmen:
        return np.empty((0, 64, 0), np.float32), {}

    # --- 6. gabung semua run sekaligus (anneling) ---
    if len(segmen) == 1:
        raw = segmen[0]
        raw_lebar = segmen_lebar[0]
    else:
        raw = mne.concatenate_raws(segmen, verbose="ERROR")
        lebar = [r for r in segmen_lebar if r is not None]
        raw_lebar = (mne.concatenate_raws(lebar, verbose="ERROR")
                     if lebar else None)

    # --- 7. penyelarasan nama kanal dengan urutan mengajar di kode ---
    # Dataset BIDS ini punya tepat 64 kanal BioSemi; urutannya berbeda dari
    # CHANNELS_64, jadi WAJIB disusun ulang. Bila ada yang hilang, laporkan.
    tersedia = set(raw.ch_names)
    hilang = [c for c in ch_names_64 if c not in tersedia]
    if hilang:
        print(f"    [lewati] kanal tidak tersedia: {hilang[:6]}"
              f"{'...' if len(hilang) > 6 else ''}")
        return np.empty((0, 64, 0), np.float32), {}
    raw.reorder_channels(ch_names_64)
    if raw_lebar is not None:
        raw_lebar.reorder_channels(ch_names_64)

    # --- 8. epoching ---
    info_ringkas = {
        "n_run": len(berkas),
        "durasi_detik": round(raw.n_times / raw.info["sfreq"], 1),
        "sfreq": raw.info["sfreq"],
    }

    # Jumlah sampel harus tepat round(sfreq * durasi). MNE bisa menghasilkan
    # satu sampel lebih bila tmax dihitung dengan pembulatan float, jadi
    # tmax ditentukan dari jumlah sampel yang diinginkan.
    n_times = int(round(epoch_seconds * raw.info["sfreq"]))
    tmax = (n_times - 1) / raw.info["sfreq"]
    events = mne.make_fixed_length_events(raw, duration=epoch_seconds)
    reject = {"eeg": reject_uv * 1e-6} if reject_uv else None
    epochs = mne.Epochs(raw, events, tmin=0.0, tmax=tmax,
                        baseline=None, reject=reject, preload=True,
                        verbose="ERROR")

    X = epochs.get_data().astype(np.float32)          # (n, 64, n_times)
    if X.shape[2] != n_times:
        print(f"    [awas] bentuk epoch {X.shape[2]} sampel, diharapkan {n_times}")
    info_ringkas["n_epoch_kotor"] = int(len(events))
    info_ringkas["n_epoch_bersih"] = int(X.shape[0])

    # --- 9. bandpower dari sinyal BROADBAND (pita delta tetap utuh) -------
    # Epoch di atas memakai high-pass tinggi agar artefak tertolak; bandpower
    # butuh delta 0,5-4 Hz, jadi dihitung dari segmen yang belum dinaikkan
    # high-pass-nya, memakai sampel waktu yang sama.
    if raw_lebar is not None and X.shape[0] > 0:
        ep_lebar = mne.Epochs(raw_lebar, events[epochs.selection], tmin=0.0,
                              tmax=tmax, baseline=None, reject=None,
                              preload=True, verbose="ERROR")
        X_lebar = ep_lebar.get_data().astype(np.float32)
        if X_lebar.shape[0] == X.shape[0]:
            return X, info_ringkas, X_lebar
    return X, info_ringkas, X


def _bangun_satu(berkas, ch_names_64, sfreq_target, filter_low, filter_high,
                 notch, epoch_seconds, reject_uv, verbose, verbose_mne,
                 hp_epoch=None):
    """Memproses satu berkas tunggal (bukan BIDS) -> array epoch.

    Dipakai untuk `--single` agar pengguna bisa memeriksa satu berkas BDF
    hasil unduhan tanpa menyiapkan struktur folder BIDS.
    """
    X, info, X_lebar = _bangun_subjek(berkas, ch_names_64, sfreq_target,
                                      filter_low, filter_high, notch,
                                      epoch_seconds, reject_uv, verbose_mne,
                                      hp_epoch=hp_epoch)
    if X.shape[0] == 0:
        return None, info, None
    return X, info, X_lebar


def _mode_audit(path, args) -> int:
    """--audit: ukur amplitudo semua epoch tanpa menolak, lalu sarankan ambang."""
    import mne

    f = Path(path)
    if not f.exists():
        sys.exit(f"[gagal] berkas tidak ada: {f.resolve()}")

    print("=" * 66)
    print(f"AUDIT AMPLITUDO: {f.name}")
    print("=" * 66)
    print("Semua epoch diukur TANPA penolakan, agar terlihat distribusi aslinya.")

    mne.set_log_level("ERROR")
    raw = mne.io.read_raw(f, preload=True, verbose="ERROR")
    raw.pick("eeg")
    kanal = _pilih_kanal_eeg(raw, CHANNELS_64)
    raw.pick(kanal)
    nyq = raw.info["sfreq"] / 2.0
    if args.notch and args.notch < nyq * 0.98:
        raw.notch_filter(args.notch, verbose="ERROR")
    raw.filter(args.filter_low, args.filter_high, verbose="ERROR")
    raw.set_eeg_reference("average", verbose="ERROR")
    if abs(raw.info["sfreq"] - args.target_sfreq) > 1e-6:
        raw.resample(args.target_sfreq, verbose="ERROR")

    n_times = int(round(args.epoch_seconds * raw.info["sfreq"]))
    tmax = (n_times - 1) / raw.info["sfreq"]
    events = mne.make_fixed_length_events(raw, duration=args.epoch_seconds)
    ep = mne.Epochs(raw, events, tmin=0.0, tmax=tmax, baseline=None,
                    reject=None, preload=True, verbose="ERROR")
    data = ep.get_data()
    if data.shape[0] == 0:
        sys.exit("[gagal] tidak ada epoch; periksa durasi berkas")

    ptp = (data.max(axis=2) - data.min(axis=2)) * 1e6     # µV per kanal
    per_epoch = ptp.max(axis=1)
    per_kanal = ptp.max(axis=0)

    print(f"\n  Epoch        : {data.shape[0]} "
          f"(masing-masing {args.epoch_seconds:g} detik)")
    print(f"  Kanal        : {data.shape[1]}")
    print("\n  Amplitudo peak-to-peak per EPOCH (µV):")
    for q in (50, 75, 90, 95, 99, 100):
        print(f"    persentil {q:3d} : {np.percentile(per_epoch, q):8.0f}")
    print(f"    maksimum     : {per_epoch.max():8.0f}")

    print("\n  5 kanal dengan amplitudo terbesar (kandidat artefak):")
    urut = np.argsort(per_kanal)[::-1][:5]
    for i in urut:
        nm = ep.ch_names[i] if i < len(ep.ch_names) else f"idx{i}"
        print(f"    {nm:6s} : {per_kanal[i]:8.0f} µV")

    print("\n  Berapa epoch yang lolos pada berbagai ambang:")
    for a in (150, 200, 250, 300, 400, 500, 0):
        if a == 0:
            print("    tanpa ambang : 100%")
            continue
        lolos = int((per_epoch <= a).sum())
        print(f"    {a:3d} µV      : {lolos}/{data.shape[0]} "
              f"({100*lolos/data.shape[0]:.0f}%)")

    # --- berapa epoch lolos pada beberapa pilihan high-pass ---------
    print("\n  Pengaruh high-pass terhadap amplitudo (penting untuk data asli):")
    print("    high-pass | median ptp |  lolos 150 uV")
    for hp in (1.0, 2.0, 3.0, 4.0):
        try:
            r = mne.io.read_raw(f, preload=True, verbose="ERROR")
            r.pick(kanal)
            nyq = r.info["sfreq"] / 2.0
            if args.notch and args.notch < nyq * 0.98:
                r.notch_filter(args.notch, verbose="ERROR")
            r.filter(hp, args.filter_high, verbose="ERROR")
            r.set_eeg_reference("average", verbose="ERROR")
            if abs(r.info["sfreq"] - args.target_sfreq) > 1e-6:
                r.resample(args.target_sfreq, verbose="ERROR")
            ev2 = mne.make_fixed_length_events(r, duration=args.epoch_seconds)
            ep2 = mne.Epochs(r, ev2, tmin=0.0, tmax=tmax, baseline=None,
                             reject=None, preload=True, verbose="ERROR")
            d2 = ep2.get_data()
            if d2.shape[0]:
                p2 = (d2.max(2) - d2.min(2)) * 1e6
                pe = p2.max(1)
                print(f"    {hp:>6.1f} Hz | {np.median(pe):>8.0f} | "
                      f"{int((pe <= 150).sum()):>3d}/{d2.shape[0]}")
            del r, ep2, d2
        except Exception:  # noqa: BLE001
            continue

    saran = int(np.percentile(per_epoch, 95))
    saran = int(round(saran / 50.0) * 50) or 100
    print("\n" + "=" * 66)
    if np.median(per_epoch) > 500:
        print("CATATAN: amplitudo median masih besar (>500 uV). Ini biasanya")
        print("        drift/gerakan, bukan EEG. JANGAN sekadar melonggarkan")
        print("        ambang -- itu memasukkan artefak ke dalam data latih.")
        print("        Yang benar: naikkan high-pass EPOCHING lebih dulu:")
        print("            --hp-epoch 3.0        (default, sudah aktif)")
        print("        Bila masih besar, audit memakai high-pass yang lebih")
        print("        tinggi: --hp-epoch 4.0 lalu audit lagi.")
    else:
        print(f"SARAN: pakai --reject-uv {saran} "
              f"(mempertahankan ~95% epoch)")
        print("       Atau --reject-uv 0 bila ingin semua epoch dipakai,")
        print("       lalu tangani artefak di tahap analisis.")

    # --- kesimpulan utama: hasil dengan pengaturan default sekarang ----
    print()
    print("-" * 66)
    print("DENGAN PENGATURAN DEFAULT SEKARANG (yang akan dipakai pipeline):")
    hp_ep = args.hp_epoch if args.hp_epoch else args.filter_low
    print(f"  high-pass epoching : {hp_ep:g} Hz")
    print(f"  ambang penolakan   : {args.reject_uv:g} uV")
    try:
        r = mne.io.read_raw(f, preload=True, verbose="ERROR")
        r.pick(kanal)
        nyq2 = r.info["sfreq"] / 2.0
        if args.notch and args.notch < nyq2 * 0.98:
            r.notch_filter(args.notch, verbose="ERROR")
        r.filter(args.filter_low, args.filter_high, verbose="ERROR")
        r.set_eeg_reference("average", verbose="ERROR")
        if abs(r.info["sfreq"] - args.target_sfreq) > 1e-6:
            r.resample(args.target_sfreq, verbose="ERROR")
        if hp_ep > args.filter_low + 1e-6:
            r.filter(hp_ep, args.filter_high, verbose="ERROR")
        ev3 = mne.make_fixed_length_events(r, duration=args.epoch_seconds)
        ep3 = mne.Epochs(r, ev3, tmin=0.0, tmax=tmax, baseline=None,
                         reject=({"eeg": args.reject_uv * 1e-6}
                                 if args.reject_uv else None),
                         preload=True, verbose="ERROR")
        lolos = len(ep3)
        print(f"  epoch lolos        : {lolos}/{len(ev3)}")
        if lolos == 0:
            print("  -> MASIH 0. Coba --hp-epoch 4.0, atau naikkan")
            print("     --reject-uv ke 200-250 bila artefaknya wajar.")
        elif lolos < len(ev3) * 0.4:
            print("  -> kurang dari 40%. Naikkan --hp-epoch ke 4.0,")
            print("     atau --reject-uv ke 200-250 (jangan lebih tanpa alasan).")
        else:
            print("  -> cukup untuk analisis. Lanjut ke Langkah 3.")
        del r, ep3
    except Exception as e:  # noqa: BLE001
        print(f"  (gagal menghitung: {e})")
    print("-" * 66)
    print("=" * 66)
    return 0


def _diagnosa_epoch_penuh(berkas: Path, args) -> None:
    """Jelaskan MENGAPA epoching menghasilkan nol epoch.

    Bila `reject` membuang semua epoch, pengguna tidak tahu penyebabnya.
    Fungsi ini mengukur amplitudo puncak-ke-puncak (peak-to-peak) per epoch
    dan melaporkan berapa yang melewati ambang, plus saran nilai ambang.
    """
    import mne

    try:
        raw = mne.io.read_raw(berkas, preload=True, verbose="ERROR")
    except Exception as e:  # noqa: BLE001
        print(f"         (diagnosa gagal membaca berkas: {e})")
        return

    raw.pick("eeg")
    nyq = raw.info["sfreq"] / 2.0
    if args.notch and args.notch < nyq * 0.98:
        raw.notch_filter(args.notch, verbose="ERROR")
    raw.filter(args.filter_low, args.filter_high, verbose="ERROR")
    raw.set_eeg_reference("average", verbose="ERROR")
    if abs(raw.info["sfreq"] - args.target_sfreq) > 1e-6:
        raw.resample(args.target_sfreq, verbose="ERROR")

    # epoching TANPA reject untuk mengukur
    n_times = int(round(args.epoch_seconds * raw.info["sfreq"]))
    tmax = (n_times - 1) / raw.info["sfreq"]
    events = mne.make_fixed_length_events(raw, duration=args.epoch_seconds)
    ep = mne.Epochs(raw, events, tmin=0.0, tmax=tmax, baseline=None,
                    reject=None, preload=True, verbose="ERROR")
    data = ep.get_data()                       # (n, ch, t) dalam volt
    if data.shape[0] == 0:
        print("         (tidak ada epoch bahkan tanpa ambang reject)")
        return

    # peak-to-peak per epoch (kanal mana pun)
    ptp = (data.max(axis=2) - data.min(axis=2)) * 1e6      # µV
    per_epoch_max = ptp.max(axis=1)                        # µV
    ambang = args.reject_uv
    lewat = int((per_epoch_max > ambang).sum()) if ambang and ambang > 0 else 0

    print()
    print("         PENYEBAB: ambang penolakan epoch terlalu ketat.")
    print(f"         Total epoch (tanpa ambang) : {data.shape[0]}")
    print(f"         Ambang saat ini            : {ambang:g} µV peak-to-peak"
          if ambang else "         Ambang saat ini            : tidak ada")
    print(f"         Amplitudo peak-to-peak     : median "
          f"{np.median(per_epoch_max):.0f} µV, "
          f"maks {per_epoch_max.max():.0f} µV")
    if ambang and ambang > 0:
        print(f"         Epoch melewati ambang      : {lewat} dari "
              f"{data.shape[0]} ({100*lewat/data.shape[0]:.0f}%)")
    # saran: ambang pada persentil 95 agar ~95% epoch lolos
    saran = float(np.percentile(per_epoch_max, 95))
    print()
    print("         SARAN: naikkan ambang, mis.")
    print(f"             --reject-uv {int(round(saran/50.0)*50) or 400}"
          f"        (atau --reject-uv 0 untuk mematikan)")
    print("         EEG anak memang lebih besar karena blink/gerak —")
    print("         ambang 150 µV terlalu ketat untuk data nyata.")


def _mode_single(path, args):
    """--single: periksa satu berkas BDF/EDF dan laporkan kesehatan --."""
    import mne

    f = Path(path)
    if not f.exists():
        sys.exit(f"[gagal] berkas tidak ada: {f.resolve()}")

    mne.set_log_level("ERROR")
    raw = mne.io.read_raw(f, preload=False, verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    durasi = raw.n_times / sfreq
    eeg = [c for c in raw.ch_names
           if not c.upper().startswith(AWALAN_NON_EEG)]

    print("=" * 66)
    print(f"MEMERIKSA BERKAS: {f.name}")
    print("=" * 66)
    print(f"  kanal total : {len(raw.ch_names)}")
    print(f"  kanal EEG   : {len(eeg)}")
    print(f"  sfreq       : {sfreq:g} Hz")
    print(f"  durasi      : {durasi:.1f} detik")

    masalah = 0
    if len(eeg) == 64:
        print("  [OK   ] 64 kanal EEG (sesuai pipeline)")
    else:
        print(f"  [GAGAL] kanal EEG {len(eeg)}, seharusnya 64")
        masalah += 1
    if durasi >= 20:
        print("  [OK   ] durasi cukup untuk epoching 4 detik")
    else:
        print(f"  [AWAS ] durasi pendek ({durasi:.0f} s)")
    del raw

    # jalankan pipeline nyata (filter+epoch) untuk membuktikan bisa diproses
    print("\n  Mencoba praproses (filter, avg-ref, resample, epoching) ...")
    X, info, _ = _bangun_subjek([f], CHANNELS_64, args.target_sfreq,
                                args.filter_low, args.filter_high,
                                None if not args.notch else args.notch,
                                args.epoch_seconds,
                                args.reject_uv if args.reject_uv > 0 else None,
                                args.verbose, hp_epoch=args.hp_epoch)
    if X.shape[0] == 0:
        print("  [GAGAL] tidak ada epoch yang dihasilkan")
        _diagnosa_epoch_penuh(f, args)
        masalah += 1
    else:
        print(f"  [OK   ] {X.shape[0]} epoch x {X.shape[1]} kanal x "
              f"{X.shape[2]} sampel")
        med = float(np.median(X.std(axis=(0, 2))) * 1e6)
        print(f"  [OK   ] amplitudo pasca-filter: median std {med:.1f} µV")
        if not np.all(np.isfinite(X)):
            print("  [GAGAL] ada NaN/inf setelah praproses")
            masalah += 1

    print("\n" + "=" * 66)
    if masalah:
        print(f"HASIL: {masalah} masalah — BERKAS INI BERMASALAH")
    else:
        print("HASIL: LULUS — berkas ini siap dipakai pipeline")
        print()
        print("Langkah berikutnya — bangun dataset dari semua subjek:")
        py = sys.executable
        if " " in py:
            py = f'"{py}"'
        print(f'  {py} -m scripts.build_dataset --bids-dir '
              f'{f.parent.parent.parent} --limit 4 --out data/eeg_sample.npz')
    print("=" * 66)
    return 0 if masalah == 0 else 1


def main():
    ap = argparse.ArgumentParser(
        description="BIDS (OpenNeuro ds006780) -> data/eeg_dataset_asli.npz")
    ap.add_argument("--bids-dir",
                    help="folder dataset BIDS (berisi participants.tsv & sub-*)")
    ap.add_argument("--single", default=None,
                    help="PERIKSA SATU BERKAS EEG saja (BDF/EDF/SET), "
                         "tanpa perlu struktur BIDS. Gunakan ini untuk "
                         "memastikan unduhan Anda sehat.")
    ap.add_argument("--all", action="store_true",
                    help="periksa SEMUA berkas EEG di --path untuk laporan ringkas")
    ap.add_argument("--out", default="data/eeg_dataset_asli.npz")
    ap.add_argument("--meta-out", default=None,
                    help="CSV metadata klinis per subjek (default: <out>_meta.csv)")
    ap.add_argument("--task", default="Restingstate",
                    help="nama task di nama berkas (default: Restingstate)")
    ap.add_argument("--epoch-seconds", type=float, default=4.0)
    ap.add_argument("--target-sfreq", type=float, default=128.0)
    ap.add_argument("--filter-low", type=float, default=0.5,
                    help="high-pass sinyal broadband (Hz), default 0.5. "
                         "JANGAN dinaikkan: pita delta 0.5-4 Hz dipakai "
                         "sebagai fitur, jadi menaikkan nilai ini menghapus "
                         "fitur tersebut. Untuk menolak artefak pakai "
                         "--hp-epoch.")
    ap.add_argument("--filter-high", type=float, default=45.0)
    ap.add_argument("--notch", type=float, default=60.0,
                    help="frekuensi notch (Hz); dataset ini 60 Hz. 0 = matikan")
    ap.add_argument("--reject-uv", type=float, default=150.0,
                    help="tolak epoch dengan amplitudo peak-to-peak > ini (µV); "
                         "0 = matikan. Untuk EEG anak asli, 150 terlalu ketat: "
                         "coba 250-400 atau --audit dulu untuk melihat datanya")
    ap.add_argument("--hp-epoch", type=float, default=3.0,
                    help="high-pass KHUSUS untuk epoching/EEGNet (Hz), default 3.0. "
                         "Bandpower tetap dihitung dari sinyal broadband "
                         "(0.5 Hz) sehingga pita delta tidak hilang. "
                         "Pakai 1.0 bila artefak sedikit, 0 = matikan "
                         "(epoch & bandpower dari sinyal yang sama).")
    ap.add_argument("--denoise", choices=["none", "standard", "agresif"],
                    default="standard",
                    help="standard: high-pass sesuai --filter-low + notch 60 Hz. "
                         "agresif: high-pass 3 Hz (untuk data anak dengan blink "
                         "besar) -- lihat hasil --audit dulu.")
    ap.add_argument("--audit", action="store_true",
                    help="laporkan amplitudo semua epoch TANPA menolak apa pun, "
                         "lalu sarankan ambang yang masuk akal")
    ap.add_argument("--max-epoch-per-subjek", type=int, default=0,
                    help="batasi epoch per subjek (acak berimbang); 0 = semua")
    ap.add_argument("--limit", type=int, default=0,
                    help="hanya proses N subjek pertama (untuk uji cepat)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    # ---- terapkan mode denoise SEBELUM mode apa pun ------------------
    if args.hp_epoch and args.hp_epoch <= 0:
        args.hp_epoch = None

    if args.denoise == "agresif":
        # Hanya mengubah high-pass EPOCHING. filter_low tetap broadband
        # (0.5 Hz) agar pita delta pada bandpower tidak ikut terhapus.
        if args.hp_epoch is None or args.hp_epoch < 3.0:
            args.hp_epoch = 3.0
        print("[denoise] mode agresif: epoching high-pass 3.0 Hz "
              "(bandpower tetap broadband 0.5 Hz)")

    # ---- mode audit amplitudo ---------------------------------------
    if args.audit:
        if not args.single:
            ap.error("--audit membutuhkan --single <berkas>")
        sys.exit(_mode_audit(args.single, args))

    # ---- mode periksa satu berkas -----------------------------------
    if args.single:
        sys.exit(_mode_single(args.single, args))

    if not args.bids_dir:
        ap.error("--bids-dir wajib (atau gunakan --single untuk memeriksa 1 berkas)")

    bids_dir = Path(args.bids_dir)
    if not bids_dir.is_dir():
        sys.exit(f"[gagal] folder tidak ada: {bids_dir}")

    try:
        parts = _baca_participants(bids_dir)
    except FileNotFoundError:
        sys.exit(
            f"[gagal] participants.tsv tidak ada di {bids_dir}\n"
            f"        Folder ini bukan dataset BIDS yang lengkap, atau\n"
            f"        unduhan belum selesai. Periksa dengan:\n"
            f"            python -m scripts.inspect_bdf {bids_dir}\n"
            f"        dan pastikan ada sub-*/eeg/*.bdf di dalamnya."
        )
    subjek = _pilih_subjek(parts, args.task)
    if args.limit:
        # ambil berimbang: separuh ASD, separuh TD
        asd = [s for s in subjek if s[1] == 1][: args.limit // 2]
        td = [s for s in subjek if s[1] == 0][: args.limit - len(asd)]
        subjek = sorted(asd + td)
        print(f"[uji] dibatasi {len(subjek)} subjek")

    rng = np.random.default_rng(args.seed)
    reject_uv = args.reject_uv if args.reject_uv and args.reject_uv > 0 else None
    notch = args.notch if args.notch and args.notch > 0 else None

    semua_X, semua_y, semua_sid, semua_meta = [], [], [], []
    semua_X_lebar = []
    gagal = []

    for i, (pid, label) in enumerate(subjek, 1):
        berkas = _daftar_berkas_eeg(bids_dir, pid, args.task)
        if not berkas:
            print(f"[{i}/{len(subjek)}] {pid}: tidak ada run '{args.task}' — lewati")
            gagal.append((pid, "tanpa_run"))
            continue

        print(f"[{i}/{len(subjek)}] {pid} ({'ASD' if label else 'TD'}): "
              f"{len(berkas)} run", end="", flush=True)
        X, info, X_lebar = _bangun_subjek(
            berkas, CHANNELS_64, args.target_sfreq, args.filter_low,
            args.filter_high, notch, args.epoch_seconds, reject_uv,
            args.verbose, hp_epoch=args.hp_epoch)

        if X.shape[0] == 0:
            print(" -> 0 epoch, dilewati")
            gagal.append((pid, "0_epoch"))
            continue

        # batasi epoch per subjek secara acak berimbang
        if args.max_epoch_per_subjek and X.shape[0] > args.max_epoch_per_subjek:
            idx = np.sort(rng.choice(X.shape[0], args.max_epoch_per_subjek,
                                     replace=False))
            X = X[idx]
            X_lebar = X_lebar[idx]

        semua_X.append(X)
        semua_X_lebar.append(X_lebar)
        semua_y.append(np.full(X.shape[0], label, np.int64))
        semua_sid.append(np.full(X.shape[0], pid, dtype=object))
        row = parts[pid]
        semua_meta.append({
            "subject_id": pid,
            "group": (row.get("group") or "").strip(),
            "label": label,
            "age": row.get("age", ""),
            "sex": row.get("sex", ""),
            "fsiq": row.get("fsiq", ""),
            "ados_css": row.get("ados_css", ""),
            "srs2_total_t": row.get("srs2_total_t", ""),
            "n_epoch": X.shape[0],
            "n_run": info.get("n_run", len(berkas)),
            "durasi_detik": info.get("durasi_detik", ""),
            "n_epoch_kotor": info.get("n_epoch_kotor", ""),
        })
        print(f" -> {X.shape[0]} epoch "
              f"({info.get('n_epoch_kotor', '?')} kotor, "
              f"{info.get('durasi_detik', '?')} s)")

    if not semua_X:
        sys.exit("[gagal] tidak ada subjek yang berhasil diproses")

    X = np.concatenate(semua_X, axis=0)
    X_lebar = np.concatenate(semua_X_lebar, axis=0)
    y = np.concatenate(semua_y)
    sid = np.concatenate(semua_sid)

    # --- validasi akhir: tidak boleh ada subjek dengan dua label ---
    multi = [s for s in np.unique(sid)
             if len(np.unique(y[sid == s])) > 1]
    if multi:
        sys.exit(f"[gagal] subjek punya dua label: {multi[:5]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    simpan = dict(X=X, y=y, subject_id=sid,
                  sfreq=np.float32(args.target_sfreq),
                  ch_names=np.array(CHANNELS_64))
    # Sinyal broadband utk bandpower: X sudah difilter high-pass 3 Hz utk
    # epoching, sedangkan pita delta (0.5-4 Hz) butuh sinyal aslinya.
    if np.any(np.abs(X_lebar - X) > 0):
        simpan["X_bandpower"] = X_lebar
    np.savez_compressed(out, **simpan)

    meta_out = Path(args.meta_out) if args.meta_out else out.with_name(out.stem + "_meta.csv")
    with open(meta_out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(semua_meta[0].keys()))
        w.writeheader()
        w.writerows(semua_meta)

    # ---------------------------------------------------------------- ringkas --
    n_asd = len(np.unique(sid[y == 1]))
    n_td = len(np.unique(sid[y == 0]))
    ukuran = out.stat().st_size / 1e6
    ep_per_sub = np.array([len(np.unique(np.where(sid == s)[0])) for s in np.unique(sid)])

    print("\n" + "=" * 62)
    print("SELESAI")
    print("=" * 62)
    print(f"  X            : {X.shape}  ({X.dtype})")
    if "X_bandpower" in simpan:
        print("  X_bandpower  : sinyal broadband (0.5 Hz) utk fitur bandpower")
    print(f"  subjek       : {n_asd + n_td}  (ASD {n_asd} | TD {n_td})")
    print(f"  epoch        : {len(y)}  (ASD {(y == 1).sum()} | TD {(y == 0).sum()})")
    print(f"  epoch/subjek : min {ep_per_sub.min()}, median "
          f"{int(np.median(ep_per_sub))}, maks {ep_per_sub.max()}")
    print(f"  berkas       : {out} ({ukuran:.1f} MB)")
    print(f"  metadata     : {meta_out}")
    if gagal:
        print(f"  dilewati     : {len(gagal)} subjek -> {gagal[:8]}"
              f"{'...' if len(gagal) > 8 else ''}")
    print("\nPeriksa dulu sebelum melatih:")
    print(f"  python -m scripts.check_dataset --path {out}")


if __name__ == "__main__":
    main()
