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


def _plot_efficiency(df, save_path, colors):
    """Grafik efisiensi: parameter, ukuran model, waktu inferensi.

    Hanya model yang punya angka parameter/ukuran yang diplot (baseline
    klasik tidak punya bobot jaringan, jadi dicatat sebagai '-').
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mask = df["Parameter"].apply(lambda v: isinstance(v, (int, float)))
    if not mask.any():
        return
    sub = df[mask]
    params = sub["Parameter"].astype(float).values
    size_mb = sub["Ukuran Model (MB)"].astype(float).values
    infer = sub["Inferensi (ms/subjek)"].astype(float).values
    names = sub["Model"].tolist()
    colors_sub = [colors[list(df["Model"]).index(n)] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = [(params, "Jumlah Parameter", "{:.0f}", False),
              (size_mb, "Ukuran Model (MB)", "{:.2f}", False),
              (infer, "Inferensi (ms/subjek)", "{:.1f}", False)]
    for ax, (vals, title, fmt, logy) in zip(axes, panels):
        bars = ax.bar(names, vals, color=colors_sub)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=15)
        if max(vals) / max(min(vals), 1e-9) > 30:
            ax.set_yscale("log")
            ax.set_ylabel("log scale")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.05 if ax.get_yscale() == "log" else v,
                    fmt.format(v), ha="center", fontsize=9)
    fig.suptitle("Efisiensi model (parameter, ukuran file, waktu inferensi)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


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

    # grafik performa + efisiensi
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = ["#4C72B0", "#DD8452", "#55A868", "#8172B3", "#937860"]
    colors = palette[:len(df)]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col, title in zip(axes, ["BA_mean", "AUC_mean", "F1_mean"],
                              ["Balanced Accuracy", "ROC-AUC", "F1"]):
        ax.bar(df["Model"], df[col], color=colors)
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=20)
        for i, v in enumerate(df[col]):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafik disimpan: {out_dir / 'comparison.png'}")

    _plot_efficiency(df, out_dir / "efficiency.png", colors)
    print(f"Grafik efisiensi disimpan: {out_dir / 'efficiency.png'}")
    return df


if __name__ == "__main__":
    run()


if __name__ == "__main__":
    run()
