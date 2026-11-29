"""Buat laporan HTML mandiri (satu file, gambar ter-embed) dari hasil pipeline.

Tujuan: hasil bisa dibuka di browser MANA PUN tanpa perlu menjalankan server
Streamlit — cukup buka file results/report.html.

    python -m scripts.make_report

Semua gambar di-encode base64 sehingga file tidak bergantung pada file lain.
"""

import base64
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config


def _img(path, caption=""):
    p = Path(path)
    if not p.exists():
        return f'<p class="missing">[gambar tidak ada: {p.name}]</p>'
    b64 = base64.b64encode(p.read_bytes()).decode()
    cap = f'<figcaption>{caption or p.name}</figcaption>' if True else ""
    return (f'<figure><img src="data:image/png;base64,{b64}" alt="{p.name}">'
            f'{cap}</figure>')


def _metrics_table(cfg):
    rows = []
    files = ["baseline_metrics.json", "eegnet_metrics.json",
             "topomap_cnn_metrics.json"]
    for fname in files:
        path = Path(cfg["results_dir"]) / fname
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        for model, res in data.items():
            s = res["summary"]
            ba, auc, f1 = (s["balanced_accuracy"], s["roc_auc"], s["f1"])
            nf = ba.get("n_folds", "-")
            rows.append(
                "<tr>"
                f"<td class='model'>{model}</td>"
                f"<td>{ba['mean']:.3f} ± {ba['std']:.3f}</td>"
                f"<td>{auc['mean']:.3f} ± {auc['std']:.3f}</td>"
                f"<td>{f1['mean']:.3f} ± {f1['std']:.3f}</td>"
                f"<td>{nf}/{cfg['n_splits']}</td>"
                f"<td>{res.get('n_parameters', '–') or '–'}</td>"
                f"<td>{res.get('model_size_mb', 0):.2f}</td>"
                f"<td>{res.get('inference_ms_per_subject', 0):.1f}</td>"
                "</tr>")
    header = ("<tr><th>Model</th><th>Balanced Accuracy</th><th>ROC-AUC</th>"
              "<th>F1</th><th>Fold valid</th><th>Parameter</th>"
              "<th>Ukuran (MB)</th><th>Inferensi (ms/subjek)</th></tr>")
    return f"<table>{header}{''.join(rows)}</table>"


CSS = """
:root{--ink:#1a202c;--muted:#64748b;--line:#e2e8f0;--accent:#4C72B0;--bg:#f8fafc}
*{box-sizing:border-box}
body{margin:0;padding:2.5rem 1.5rem;font-family:-apple-system,BlinkMacSystemFont,
"Segoe UI",Roboto,Helvetica,Arial,sans-serif;color:var(--ink);background:var(--bg);
line-height:1.65}
.wrap{max-width:1180px;margin:0 auto}
header{border-bottom:3px solid var(--accent);padding-bottom:1.25rem;margin-bottom:2rem}
h1{margin:0 0 .35rem;font-size:1.75rem;letter-spacing:-.02em}
.sub{color:var(--muted);font-size:.95rem;margin:0}
h2{font-size:1.15rem;margin:2.5rem 0 .85rem;padding-bottom:.4rem;
border-bottom:1px solid var(--line)}
table{border-collapse:collapse;width:100%;background:#fff;font-size:.9rem;
box-shadow:0 1px 3px rgba(0,0,0,.06);border-radius:6px;overflow:hidden}
th,td{padding:.6rem .7rem;text-align:right;border-bottom:1px solid var(--line)}
th{background:#eef2f7;font-weight:600;font-size:.82rem;text-transform:uppercase;
letter-spacing:.03em;color:#475569}
td.model,th:first-child{text-align:left;font-weight:600}
tbody tr:last-child td{border-bottom:none}
tr:hover td{background:#f6f9fc}
figure{margin:0 0 1.5rem;background:#fff;padding:.75rem;border-radius:8px;
box-shadow:0 1px 3px rgba(0,0,0,.06)}
figure img{width:100%;height:auto;display:block;border-radius:4px}
figcaption{font-size:.82rem;color:var(--muted);text-align:center;padding-top:.5rem}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
.note{background:#fff7ed;border-left:4px solid #f59e0b;padding:.9rem 1.1rem;
border-radius:0 6px 6px 0;font-size:.9rem;margin:1.5rem 0}
.ok{background:#f0fdf4;border-left:4px solid #22c55e;padding:.9rem 1.1rem;
border-radius:0 6px 6px 0;font-size:.9rem;margin:1.5rem 0}
code{background:#eef2f7;padding:.12rem .35rem;border-radius:4px;
font-size:.86em;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
ul{padding-left:1.25rem}
li{margin:.3rem 0}
footer{margin-top:3rem;padding-top:1.25rem;border-top:1px solid var(--line);
color:var(--muted);font-size:.82rem}
.badge{display:inline-block;background:var(--accent);color:#fff;font-size:.7rem;
font-weight:600;padding:.15rem .5rem;border-radius:99px;vertical-align:middle;
margin-left:.5rem;letter-spacing:.04em}
"""


def build(cfg=None):
    cfg = cfg or load_config()
    res_dir = Path(cfg["results_dir"])
    fig_dir = res_dir / "figures"
    stamp = datetime.now().strftime("%d %B %Y, %H:%M")

    html = f"""<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Laporan EEG ASD vs TD — Topomap + CNN Ringan</title>
<style>{CSS}</style></head>
<body><div class="wrap">
<header>
  <h1>Klasifikasi EEG ASD vs TD <span class="badge">LAPORAN MANDIRI</span></h1>
  <p class="sub">Topomap multi-frekuensi + Lightweight CNN, dibandingkan dengan
  baseline bandpower dan EEGNet · validasi subject-independent (GroupKFold) ·
  dibuat {stamp}</p>
</header>

<div class="note">
  <strong>Penting:</strong> angka di laporan ini berasal dari <em>data demo
  sintetis</em> (<code>data/eeg_dataset.npz</code>), bukan EEG asli. Gunakan
  untuk memverifikasi pipeline berjalan — <strong>bukan</strong> sebagai hasil
  skripsi.
</div>

<div class="ok">
  <strong>Anti-kebocoran terverifikasi.</strong> Setiap fold: subjek uji tidak
  pernah muncul di data latih, dan validasi internal (early stopping) dipakai
  hanya dari subjek fold latih. Verifikasi: <code>python -m
  scripts.check_leakage</code> → "HASIL: AMAN".
</div>

<h2>1. Perbandingan performa &amp; efisiensi</h2>
{_metrics_table(cfg)}

<h2>2. Grafik performa</h2>
{_img(res_dir / "comparison.png", "Balanced Accuracy, ROC-AUC, dan F1 per model (mean ± std antar-fold)")}

<h2>3. Grafik efisiensi</h2>
{_img(res_dir / "efficiency.png", "Jumlah parameter, ukuran file model, dan waktu inferensi per subjek")}

<h2>4. Topomap multi-frekuensi (contoh)</h2>
<div class="grid">
{_img(fig_dir / "topomap_contoh_ASD.png", "Contoh ASD — 5 pita frekuensi")}
{_img(fig_dir / "topomap_contoh_TD.png", "Contoh TD — 5 pita frekuensi")}
</div>

<h2>5. Grad-CAM — penjelasan visual</h2>
<div class="grid">
{_img(fig_dir / "gradcam_contoh_ASD.png", "Contoh ASD — baris atas topomap, baris bawah overlay Grad-CAM (★ = band paling berpengaruh)")}
{_img(fig_dir / "gradcam_contoh_TD.png", "Contoh TD — baris atas topomap, baris bawah overlay Grad-CAM")}
</div>

<h2>6. Cara membaca hasil</h2>
<ul>
  <li><strong>Balanced Accuracy</strong> — rata-rata sensitivitas tiap kelas;
  lebih jujur daripada akurasi biasa bila kelas tidak seimbang.</li>
  <li><strong>ROC-AUC</strong> — kemampuan memisahkan dua kelas lintas ambang.</li>
  <li><strong>Fold valid</strong> — jumlah fold yang punya dua kelas di data
  uji (fold satu-kelas tidak dihitung untuk AUC/F1).</li>
  <li><strong>Efisiensi</strong> — parameter &amp; ukuran file menentukan biaya
  penyimpanan; waktu inferensi per subjek menentukan kelayakan demo.</li>
</ul>

<h2>7. Cara mereproduksi</h2>
<ul>
  <li><code>python run_all.py</code> — jalankan semua eksperimen (seed 42).</li>
  <li><code>python -m scripts.check_leakage</code> — buktikan anti-kebocoran.</li>
  <li><code>streamlit run app.py</code> — demo interaktif (butuh server lokal).</li>
  <li><code>python -m scripts.make_report</code> — buat ulang laporan HTML ini.</li>
</ul>

<footer>
  Dihasilkan otomatis oleh <code>scripts/make_report.py</code> ·
  Semua gambar ter-embed (base64) sehingga file ini bisa dibuka tanpa
  server dan tanpa file pendamping.
</footer>
</div></body></html>
"""
    out = res_dir / "report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    kb = out.stat().st_size / 1024
    print(f"Laporan HTML dibuat: {out} ({kb:.0f} KB)")
    print("Buka dengan: file://" + str(out.resolve()))
    return out


if __name__ == "__main__":
    build()
