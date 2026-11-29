"""Buat laporan PDF dari hasil pipeline (untuk dibuka di browser/HP).

    python -m scripts.make_pdf

Output: results/report.pdf
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from src.config import load_config

ACCENT = colors.HexColor("#4C72B0")


def _styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle("Title2", parent=ss["Title"], fontSize=17,
                          textColor=colors.HexColor("#1a202c"), spaceAfter=4))
    ss.add(ParagraphStyle("Sub", parent=ss["Normal"], fontSize=9,
                          textColor=colors.HexColor("#64748b"),
                          alignment=TA_CENTER, spaceAfter=14))
    ss.add(ParagraphStyle("H", parent=ss["Heading2"], fontSize=12,
                          textColor=ACCENT, spaceBefore=14, spaceAfter=6))
    ss.add(ParagraphStyle("Body2", parent=ss["Normal"], fontSize=9.5,
                          alignment=TA_JUSTIFY, leading=13.5))
    ss.add(ParagraphStyle("Note", parent=ss["Normal"], fontSize=8.5,
                          leading=12, textColor=colors.HexColor("#78350f")))
    ss.add(ParagraphStyle("Cap", parent=ss["Normal"], fontSize=8,
                          textColor=colors.HexColor("#64748b"),
                          alignment=TA_CENTER, spaceBefore=3))
    ss.add(ParagraphStyle("Cell", parent=ss["Normal"], fontSize=7.6,
                          leading=9.4))
    ss.add(ParagraphStyle("CellB", parent=ss["Normal"], fontSize=7.6,
                          leading=9.4, fontName="Helvetica-Bold"))
    return ss


def _table(cfg, ss):
    rows = [[Paragraph(h, ss["CellB"]) for h in
             ["Model", "Balanced Acc", "ROC-AUC", "F1", "Fold",
              "Param", "MB", "ms/subj"]]]
    files = ["baseline_metrics.json", "eegnet_metrics.json",
             "topomap_cnn_metrics.json"]
    for fname in files:
        p = Path(cfg["results_dir"]) / fname
        if not p.exists():
            continue
        for model, res in json.loads(p.read_text()).items():
            s = res["summary"]
            ba, auc, f1 = (s["balanced_accuracy"], s["roc_auc"], s["f1"])
            rows.append([
                Paragraph(model, ss["Cell"]),
                Paragraph(f"{ba['mean']:.3f} ± {ba['std']:.3f}", ss["Cell"]),
                Paragraph(f"{auc['mean']:.3f} ± {auc['std']:.3f}", ss["Cell"]),
                Paragraph(f"{f1['mean']:.3f} ± {f1['std']:.3f}", ss["Cell"]),
                Paragraph(f"{ba.get('n_folds', '-')}/{cfg['n_splits']}",
                          ss["Cell"]),
                Paragraph(str(res.get("n_parameters", "–") or "–"), ss["Cell"]),
                Paragraph(f"{res.get('model_size_mb', 0):.2f}", ss["Cell"]),
                Paragraph(f"{res.get('inference_ms_per_subject', 0):.1f}",
                          ss["Cell"]),
            ])
    t = Table(rows, colWidths=[3.9 * cm, 2.5 * cm, 2.4 * cm, 2.2 * cm,
                               1.2 * cm, 1.4 * cm, 1.2 * cm, 1.6 * cm],
              repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f7")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#475569")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f8fafc")]),
    ]))
    return t


def _sig_table(cfg, ss):
    """Tabel uji signifikansi dari results/significance.json (bila ada)."""
    path = Path(cfg["results_dir"]) / "significance.json"
    if not path.exists():
        return [Paragraph(
            "<i>results/significance.json belum ada — jalankan "
            "<font name='Courier'>python -m scripts.significance_test</font> "
            "untuk mengisinya.</i>", ss["Body2"])]
    data = json.loads(path.read_text())
    block = []

    # --- DeLong (rujukan utama) ---
    rows = data.get("delong", [])
    if rows:
        body = [["Model A", "Model B", "AUC A", "AUC B", "z", "p", "Kesimpulan"]]
        for r in rows:
            body.append([r["model_a"], r["model_b"],
                         f"{r['auc_a']:.3f}", f"{r['auc_b']:.3f}",
                         f"{r['z']:+.2f}",
                         "< 0.001" if r["p_value"] < 0.001 else f"{r['p_value']:.3f}",
                         "berbeda nyata" if r["signifikan"] else "tidak"])
        t = Table(body, colWidths=[3.6 * cm, 3.9 * cm, 1.6 * cm, 1.6 * cm,
                                   1.4 * cm, 1.9 * cm, 3.6 * cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cfd8e3")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#f5f8fc")]),
        ]))
        block.append(Paragraph("Uji DeLong — ROC-AUC dari probabilitas "
                               "out-of-fold per subjek (n = 500 epoch)",
                               ss["Body2"]))
        block.append(Spacer(1, 3))
        block.append(t)
        block.append(Spacer(1, 8))

    # --- Wilcoxon + bootstrap ---
    rows = data.get("fold_tests", [])
    if rows:
        body = [["Model A", "Model B", "BA A", "BA B", "Selisih",
                 "Bootstrap 95% CI", "p Wilcoxon"]]
        for r in rows:
            body.append([r["model_a"], r["model_b"],
                         f"{r['ba_a']:.3f}", f"{r['ba_b']:.3f}",
                         f"{r['diff']:+.3f}",
                         f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]",
                         f"{r['p_value']:.4f}"])
        t = Table(body, colWidths=[3.5 * cm, 3.8 * cm, 1.3 * cm, 1.3 * cm,
                                   1.6 * cm, 3.5 * cm, 2.0 * cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cfd8e3")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#f5f8fc")]),
        ]))
        block.append(Paragraph("Wilcoxon antar-fold + bootstrap 95% CI "
                               "selisih Balanced Accuracy", ss["Body2"]))
        block.append(Spacer(1, 3))
        block.append(t)
    return block


def _img(path, width, ss, caption=""):
    p = Path(path)
    if not p.exists():
        return Paragraph(f"[gambar tidak ada: {p.name}]", ss["Cell"])
    from PIL import Image as PILImage
    with PILImage.open(p) as im:
        w, h = im.size
    return Image(str(p), width=width, height=width * h / w)


def build(cfg=None):
    cfg = cfg or load_config()
    ss = _styles()
    out = Path(cfg["results_dir"]) / "report.pdf"
    res_dir = Path(cfg["results_dir"])
    fig_dir = res_dir / "figures"
    stamp = datetime.now().strftime("%d %B %Y, %H:%M")

    doc = SimpleDocTemplate(str(out), pagesize=A4,
                            leftMargin=1.7 * cm, rightMargin=1.7 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title="Laporan EEG ASD vs TD",
                            author="Pipeline EEG-Sempro")
    flow = [
        Paragraph("Klasifikasi EEG ASD vs TD", ss["Title2"]),
        Paragraph("Topomap multi-frekuensi + Lightweight CNN · baseline "
                  "bandpower &amp; EEGNet · GroupKFold subject-independent"
                  f"<br/>Dibuat {stamp}", ss["Sub"]),
    ]

    note = Table([[Paragraph(
        "<b>Penting:</b> angka berasal dari <i>data demo sintetis</i>, bukan EEG "
        "asli. Gunakan untuk memverifikasi pipeline berjalan — <b>bukan</b> "
        "sebagai hasil skripsi.", ss["Note"])]],
        colWidths=[17.6 * cm])
    note.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff7ed")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#f59e0b")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    flow.append(note)
    flow.append(Spacer(1, 8))

    flow.append(Paragraph("1. Perbandingan performa &amp; efisiensi",
                          ss["H"]))
    flow.append(_table(cfg, ss))
    flow.append(Spacer(1, 5))
    flow.append(Paragraph(
        "Verifikasi anti-kebocoran: <font name='Courier'>python -m "
        "scripts.check_leakage</font> → semua fold AMAN (subjek uji tidak "
        "pernah muncul di data latih; early stopping memakai validasi internal "
        "dari subjek fold latih).", ss["Body2"]))

    flow.append(Paragraph("2. Grafik performa", ss["H"]))
    flow.append(_img(res_dir / "comparison.png", 17.2 * cm, ss))
    flow.append(Paragraph("Balanced Accuracy, ROC-AUC, F1 per model "
                          "(mean ± std antar-fold)", ss["Cap"]))

    flow.append(Paragraph("3. Grafik efisiensi", ss["H"]))
    flow.append(_img(res_dir / "efficiency.png", 17.2 * cm, ss))
    flow.append(Paragraph("Jumlah parameter, ukuran file, waktu inferensi "
                          "per subjek", ss["Cap"]))

    flow.append(PageBreak())
    flow.append(Paragraph("4. Topomap multi-frekuensi (contoh)", ss["H"]))
    flow.append(KeepTogether([
        _img(fig_dir / "topomap_contoh_ASD.png", 17.2 * cm, ss),
        Paragraph("Contoh ASD — 5 pita frekuensi", ss["Cap"])]))
    flow.append(Spacer(1, 8))
    flow.append(KeepTogether([
        _img(fig_dir / "topomap_contoh_TD.png", 17.2 * cm, ss),
        Paragraph("Contoh TD — 5 pita frekuensi", ss["Cap"])]))

    flow.append(PageBreak())
    flow.append(Paragraph("5. Grad-CAM — penjelasan visual", ss["H"]))
    flow.append(Paragraph(
        "Baris atas: topomap asli. Baris bawah: overlay Grad-CAM pada area "
        "yang paling memengaruhi keputusan model. Tanda ★ menandai band dengan "
        "skor tumpang-tindih tertinggi.", ss["Body2"]))
    flow.append(Spacer(1, 6))
    flow.append(KeepTogether([
        _img(fig_dir / "gradcam_contoh_ASD.png", 17.2 * cm, ss),
        Paragraph("Contoh ASD", ss["Cap"])]))
    flow.append(Spacer(1, 8))
    flow.append(KeepTogether([
        _img(fig_dir / "gradcam_contoh_TD.png", 17.2 * cm, ss),
        Paragraph("Contoh TD", ss["Cap"])]))

    flow.append(Paragraph("6. Uji signifikansi statistik", ss["H"]))
    flow.append(Paragraph(
        "Selisih skor antar-model diuji, tidak hanya dilaporkan. Wilcoxon "
        "memakai 5 lipatan sehingga p terkecil yang mungkin adalah 0.0625 — "
        "karena itu <b>DeLong</b> (n = 500 epoch) dan <b>bootstrap CI</b> "
        "menjadi rujukan utama. Implementasi DeLong diverifikasi otomatis: "
        "AUC identik dengan sklearn (selisih &lt; 1e-12).", ss["Body2"]))
    flow.append(Spacer(1, 6))
    for item in _sig_table(cfg, ss):
        flow.append(item)
    flow.append(Paragraph(
        "Perintah verifikasi: <font name='Courier'>python -m "
        "scripts.test_significance</font> (8 uji) dan <font "
        "name='Courier'>python -m scripts.significance_test</font>.",
        ss["Body2"]))

    flow.append(Paragraph("7. Cara mereproduksi", ss["H"]))
    for line in [
        "<font name='Courier'>python run_all.py</font> — jalankan semua "
        "eksperimen (seed 42).",
        "<font name='Courier'>python -m scripts.check_leakage</font> — "
        "buktikan anti-kebocoran.",
        "<font name='Courier'>streamlit run app.py</font> — demo interaktif "
        "(butuh server lokal).",
        "<font name='Courier'>python -m scripts.test_significance</font> — "
        "uji implementasi DeLong.",
        "<font name='Courier'>python -m scripts.make_montage --check</font> — "
        "verifikasi koordinat BioSemi64.",
        "<font name='Courier'>python -m scripts.make_pdf</font> — buat ulang "
        "PDF ini.",
    ]:
        flow.append(Paragraph("• " + line, ss["Body2"]))

    doc.build(flow)
    kb = out.stat().st_size / 1024
    print(f"Laporan PDF dibuat: {out} ({kb:.0f} KB)")
    return out


if __name__ == "__main__":
    build()
