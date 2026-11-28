"""
Perbandingan akhir ketiga pendekatan: performa + efisiensi.

Membaca results/*_metrics.json -> tabel perbandingan (CSV + Markdown)
dan grafik batang Balanced Accuracy / ROC-AUC / F1.
"""

import json
from pathlib import Path

import pandas as pd

from .config import load_config


def collect_results(cfg):
    rows = []
    files = {
        "baseline_metrics.json": None,
        "eegnet_metrics.json": None,
        "topomap_cnn_metrics.json": None,
    }
    for fname in files:
        path = Path(cfg["results_dir"]) / fname
        if not path.exists():
            print(f"[info] {fname} belum ada — lewati.")
            continue
        with open(path) as f:
            data = json.load(f)
        for model_name, res in data.items():
            s = res["summary"]
            row = {
                "Model": model_name,
                "Balanced Accuracy": f"{s['balanced_accuracy']['mean']:.3f} ± {s['balanced_accuracy']['std']:.3f}",
                "ROC-AUC": f"{s['roc_auc']['mean']:.3f} ± {s['roc_auc']['std']:.3f}",
                "F1": f"{s['f1']['mean']:.3f} ± {s['f1']['std']:.3f}",
                "BA_mean": s["balanced_accuracy"]["mean"],
                "AUC_mean": s["roc_auc"]["mean"],
                "F1_mean": s["f1"]["mean"],
                "Parameter": res.get("n_parameters", "-"),
                "Ukuran Model (MB)": (f"{res['model_size_mb']:.2f}"
                                       if "model_size_mb" in res else "-"),
                "Inferensi (ms/subjek)": f"{res['inference_ms_per_subject']:.1f}",
                "Fold valid": f"{s['balanced_accuracy'].get('n_folds', '-')}/"
                              f"{cfg['n_splits']}",
            }
            rows.append(row)
    return pd.DataFrame(rows)


def _to_markdown(df):
    """Tulis tabel Markdown manual (tanpa dependency tabulate)."""
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def run(cfg=None):
    cfg = cfg or load_config()
    df = collect_results(cfg)
    if df.empty:
        print("Belum ada hasil. Jalankan run_all.py terlebih dahulu.")
        return df

    print("\n=== Perbandingan performa & efisiensi ===")
    cols = ["Model", "Balanced Accuracy", "ROC-AUC", "F1", "Fold valid",
            "Parameter", "Ukuran Model (MB)", "Inferensi (ms/subjek)"]
    print(df[cols].to_string(index=False))

    out_dir = Path(cfg["results_dir"])
    df.to_csv(out_dir / "comparison.csv", index=False)
    with open(out_dir / "comparison.md", "w") as f:
        f.write(_to_markdown(df[cols]))
    print(f"\nTabel disimpan: {out_dir / 'comparison.csv'} & comparison.md")

    # grafik batang
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, col, title in zip(axes, ["BA_mean", "AUC_mean", "F1_mean"],
                              ["Balanced Accuracy", "ROC-AUC", "F1"]):
        ax.bar(df["Model"], df[col], color=["#4C72B0", "#DD8452", "#55A868"][:len(df)])
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=20)
        for i, v in enumerate(df[col]):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafik disimpan: {out_dir / 'comparison.png'}")
    return df


if __name__ == "__main__":
    run()
