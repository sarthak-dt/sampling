"""Generate downloadable HTML, DOCX, and PDF validation reports."""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path

from .constants import METHOD_DEFINITIONS
from .exports import read_signal
from .formatting import format_file_size
from .graphs import chart_png
from .statistics import calculate_statistics

COLORS = ("#3277c8", "#15966a", "#d58a22")


def _display(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.6g}"
    return str(value)


def generate_reports(run, signal_id, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_by_id = {
        method_key: {signal["id"]: signal for signal in method["signals"]}
        for method_key, method in run["methods"].items()
    }
    graph_bytes = {}
    stats = {}
    signal_label = None
    for index, (method_key, title, _, data_source) in enumerate(METHOD_DEFINITIONS):
        descriptor = metadata_by_id.get(method_key, {}).get(signal_id)
        if descriptor is None:
            continue
        signal_label = descriptor["label"]
        timestamps, values, unit = read_signal(run["methods"][method_key]["path"], descriptor)
        stats[method_key] = calculate_statistics(values)
        graph_bytes[method_key] = chart_png(
            timestamps,
            values,
            descriptor["name"],
            unit,
            COLORS[index],
            f"{title} · {data_source}",
        )
    if signal_label is None:
        raise ValueError("The selected signal is not available in any output.")

    info = run["input_info"]
    html_sections = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Sampling Validation Report</title>",
        "<style>body{font:14px Arial,sans-serif;color:#182536;margin:32px}h1,h2{color:#17365d}section{margin:28px 0;page-break-inside:avoid}img{width:100%;max-width:900px}table{border-collapse:collapse}td,th{border:1px solid #dbe2ea;padding:7px 12px;text-align:left}</style></head><body>",
        "<h1>Sampling Validation Report</h1>",
        f"<p>CAN log: {html.escape(info['mf4_name'])} ({format_file_size(info['mf4_size'])})<br>DBC: {html.escape(info['dbc_name'])} ({format_file_size(info['dbc_size'])})<br>Selected signal: {html.escape(signal_label)}</p>",
    ]
    for method_key, title, _, data_source in METHOD_DEFINITIONS:
        if method_key not in stats:
            continue
        image = base64.b64encode(graph_bytes[method_key]).decode("ascii")
        rows = "".join(
            f"<tr><th>{html.escape(str(key))}</th><td>{html.escape(_display(value))}</td></tr>"
            for key, value in stats[method_key].items()
        )
        html_sections.append(
            f"<section><h2>{html.escape(title)}</h2><p>Statistics calculated from: {html.escape(data_source)}.</p>"
            f"<img alt='{html.escape(title)} chart' src='data:image/png;base64,{image}'><table>{rows}</table></section>"
        )
    html_sections.append("</body></html>")
    html_path = output_dir / "sampling_validation_report.html"
    html_path.write_text("".join(html_sections), encoding="utf-8")

    from docx import Document
    from docx.shared import Inches

    document = Document()
    document.add_heading("Sampling Validation Report", level=0)
    document.add_paragraph(f"CAN log: {info['mf4_name']} ({format_file_size(info['mf4_size'])})")
    document.add_paragraph(f"DBC: {info['dbc_name']} ({format_file_size(info['dbc_size'])})")
    document.add_paragraph(f"Selected signal: {signal_label}")
    for method_key, title, _, data_source in METHOD_DEFINITIONS:
        if method_key not in stats:
            continue
        document.add_heading(title, level=1)
        document.add_paragraph(f"Statistics calculated from: {data_source}.")
        document.add_picture(io.BytesIO(graph_bytes[method_key]), width=Inches(6.2))
        table = document.add_table(rows=0, cols=2)
        table.style = "Light Shading Accent 1"
        for key, value in stats[method_key].items():
            cells = table.add_row().cells
            cells[0].text = str(key)
            cells[1].text = _display(value)
    word_path = output_dir / "sampling_validation_report.docx"
    document.save(word_path)

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    pdf_path = output_dir / "sampling_validation_report.pdf"
    pdf = SimpleDocTemplate(str(pdf_path), pagesize=letter, rightMargin=0.55 * inch, leftMargin=0.55 * inch)
    styles = getSampleStyleSheet()
    story = [Paragraph("Sampling Validation Report", styles["Title"]), Spacer(1, 12)]
    for text in (
        f"CAN log: {html.escape(info['mf4_name'])} ({format_file_size(info['mf4_size'])})",
        f"DBC: {html.escape(info['dbc_name'])} ({format_file_size(info['dbc_size'])})",
        f"Selected signal: {html.escape(signal_label)}",
    ):
        story.append(Paragraph(text, styles["BodyText"]))
    for method_key, title, _, data_source in METHOD_DEFINITIONS:
        if method_key not in stats:
            continue
        story.extend([Spacer(1, 14), Paragraph(html.escape(title), styles["Heading2"]), Paragraph(f"Statistics calculated from: {html.escape(data_source)}.", styles["BodyText"])])
        story.append(Image(io.BytesIO(graph_bytes[method_key]), width=6.5 * inch, height=2.4 * inch))
        rows = [["Statistic", "Value"], *[[str(key), _display(value)] for key, value in stats[method_key].items()]]
        table = Table(rows, colWidths=[2.5 * inch, 2.5 * inch], repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf0f7")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(table)
    pdf.build(story)
    return {"html": html_path, "word": word_path, "pdf": pdf_path}
