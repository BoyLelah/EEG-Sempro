"""
Jalankan seluruh pipeline dalam satu perintah:

    python run_all.py                # pakai data di config.yaml
    python run_all.py --synthetic    # buat data demo sintetis dulu, lalu jalan
    python run_all.py --skip-dl      # hanya baseline klasik (tanpa torch)

Hasil tersimpan di results/:
    baseline_metrics.json, eegnet_metrics.json, topomap_cnn_metrics.json
    comparison.csv / comparison.md / comparison.png / efficiency.png
    significance.json (uji Wilcoxon, bootstrap CI, DeLong)
    models/*.pt, *.pkl  |  figures/*.png
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Pipeline EEG ASD vs TD")
    parser.add_argument("--synthetic", action="store_true",
                        help="Generate data demo sintetis sebelum jalan")
    parser.add_argument("--skip-dl", action="store_true",
                        help="Lewati EEGNet & Topomap CNN (hanya baseline klasik)")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data", default=None,
                        help="file .npz yang dipakai (default: data_path di "
                             "config.yaml). Pakai ini untuk melatih pada "
                             "hasil build_dataset tanpa mengedit config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.data:
        cfg["data_path"] = args.data
        print(f"[info] dataset: {args.data}")

    if args.synthetic:
        from data.make_synthetic import generate
        generate(cfg["data_path"])

    from src.data_loader import load_dataset
    data = load_dataset(cfg["data_path"])

    # Buktikan dulu tidak ada kebocoran subjek antar fold
    from scripts.check_leakage import main as check_leakage
    if check_leakage(cfg["data_path"]) != 0:
        print("[STOP] Kebocoran data terdeteksi — perbaiki sebelum lanjut.")
        sys.exit(1)

    from src import train_baseline
    train_baseline.run(cfg, data)

    if not args.skip_dl:
        from src import train_eegnet, train_topomap_cnn
        train_eegnet.run(cfg, data)
        train_topomap_cnn.run(cfg, data)
    else:
        print("\n[info] --skip-dl: EEGNet & Topomap CNN dilewati.")

    from src import evaluate
    evaluate.run(cfg)

    # uji signifikansi statistik antar model
    from scripts import significance_test
    try:
        significance_test.main()
    except SystemExit as exc:  # main() memakai sys.exit
        if exc.code:
            print(f"[info] significance_test keluar dengan kode {exc.code}")
    print("\nSelesai! Lihat folder results/ untuk metrik, model, dan figure.")


if __name__ == "__main__":
    main()
