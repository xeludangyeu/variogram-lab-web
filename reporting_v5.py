# -*- coding: utf-8 -*-
"""Report, workbook and high-resolution figure exporters for VARIOGRAM LAB V5."""
from __future__ import annotations

import base64
import html
import io
import json
from typing import Mapping

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side


def figure_bytes(fig, fmt: str = "png", dpi: int = 240) -> bytes:
    """Render a Matplotlib Figure to a crisp PNG or vector SVG in memory."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format=fmt, dpi=dpi, bbox_inches="tight", facecolor="white")
    return buffer.getvalue()


def build_excel_workbook(sheets: Mapping[str, pd.DataFrame]) -> bytes:
    """Create a formatted multi-sheet workbook without altering source values."""
    buffer = io.BytesIO()
    used = set()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for requested_name, frame in sheets.items():
            name = str(requested_name)[:31] or "Results"
            base = name
            suffix = 2
            while name in used:
                tail = f"_{suffix}"
                name = base[:31-len(tail)] + tail
                suffix += 1
            used.add(name)
            (frame if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)).to_excel(
                writer, sheet_name=name, index=False
            )
        workbook = writer.book
        navy = "17365D"
        teal = "0E7490"
        white = "FFFFFF"
        thin = Side(style="thin", color="D9E2F0")
        for worksheet in workbook.worksheets:
            worksheet.freeze_panes = "A2"
            if worksheet.max_row >= 1 and worksheet.max_column >= 1:
                worksheet.auto_filter.ref = worksheet.dimensions
                for cell in worksheet[1]:
                    cell.fill = PatternFill("solid", fgColor=navy)
                    cell.font = Font(name="Aptos", bold=True, color=white, size=10)
                    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                    cell.border = Border(bottom=thin)
                worksheet.row_dimensions[1].height = 30
                for row in worksheet.iter_rows(min_row=2):
                    for cell in row:
                        cell.font = Font(name="Aptos", size=10, color="24364B")
                        cell.alignment = Alignment(vertical="center")
                for col in worksheet.columns:
                    letter = col[0].column_letter
                    values = [str(c.value) if c.value is not None else "" for c in col[:150]]
                    width = min(38, max(11, max((len(v) for v in values), default=10) + 2))
                    worksheet.column_dimensions[letter].width = width
            worksheet.sheet_view.showGridLines = False
    return buffer.getvalue()


def _summary_rows(summary: Mapping) -> str:
    rows = []
    for key, value in summary.items():
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, ensure_ascii=False, default=str)
        rows.append(
            "<tr><th>" + html.escape(str(key)) + "</th><td>" +
            html.escape(str(value)) + "</td></tr>"
        )
    return "".join(rows)


def build_html_report(
    summary: Mapping,
    figures: Mapping[str, bytes] | None = None,
    tables: Mapping[str, pd.DataFrame] | None = None,
) -> bytes:
    """Build a self-contained, printable HTML report with embedded figures."""
    figures = figures or {}
    tables = tables or {}
    figure_sections = []
    for name, raw in figures.items():
        encoded = base64.b64encode(raw).decode("ascii")
        caption = html.escape(str(name).replace("_", " ").rsplit(".", 1)[0].title())
        figure_sections.append(
            f'<section class="figure"><h2>{caption}</h2>'
            f'<img src="data:image/png;base64,{encoded}" alt="{caption}"></section>'
        )
    table_sections = []
    for name, frame in tables.items():
        if frame is None:
            continue
        preview = frame
        note = ""
        if len(frame) > 100:
            preview = frame.head(100)
            note = f'<p class="note">Previewing first 100 of {len(frame):,} rows. The complete table is included in the Excel workbook; selected raw outputs are also available as CSV files.</p>'
        table_sections.append(
            f'<section><h2>{html.escape(str(name))}</h2>'
            f'{note}{preview.to_html(index=False, border=0, classes="data-table", escape=True, na_rep="—")}'
            '</section>'
        )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VARIOGRAM LAB V5 · Analysis report</title>
<style>
:root{{--navy:#10243e;--blue:#2457d6;--teal:#0e8f91;--ink:#24364b;--muted:#66788d;--line:#dce5ef;--paper:#f4f7fb}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:14px/1.55 Arial,sans-serif}}
header{{padding:30px 5vw;background:linear-gradient(115deg,#0d1b31,#173a69 58%,#126d7d);color:#fff}}
header .kicker{{font-size:11px;letter-spacing:.18em;text-transform:uppercase;color:#b8d7f2;font-weight:700}}
header h1{{margin:6px 0;font-size:30px;letter-spacing:-.03em}}
header p{{margin:0;color:#d7e5f4}}
main{{max-width:1200px;margin:24px auto;padding:0 22px 48px}}
section{{background:#fff;border:1px solid var(--line);border-radius:14px;padding:20px;margin:18px 0;box-shadow:0 5px 18px rgba(24,48,82,.045);break-inside:avoid}}
h2{{font-size:17px;color:var(--navy);margin:0 0 14px}}
.summary{{width:100%;border-collapse:collapse}}.summary th,.summary td{{padding:9px 11px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
.summary th{{width:26%;color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em}}
.data-table{{border-collapse:collapse;width:100%;font-size:11px;display:block;overflow-x:auto}}
.data-table th{{background:#17365d;color:#fff;text-align:left;padding:8px}}
.data-table td{{padding:7px 8px;border-bottom:1px solid var(--line);white-space:nowrap}}
.data-table tr:nth-child(even) td{{background:#f7f9fc}}
.figure img{{width:100%;height:auto;display:block;border-radius:8px}}
.note{{font-size:12px;color:var(--muted)}}
footer{{color:var(--muted);font-size:11px;text-align:center;padding:20px}}
@media print{{body{{background:#fff}}main{{max-width:none;margin:0;padding:0 10mm}}section{{box-shadow:none;break-inside:avoid}}header{{print-color-adjust:exact;-webkit-print-color-adjust:exact}}}}
</style></head><body>
<header><div class="kicker">Independent spatial geostatistics</div>
<h1>VARIOGRAM LAB WEB · V5 VIP</h1>
<p>Experimental variography · AutoFit · Geometric anisotropy · Kriging · Validation</p></header>
<main>
<section><h2>Analysis overview</h2><table class="summary">{_summary_rows(summary)}</table>
<p class="note">Interpretation note: a smooth display is not additional evidence. Review pair support, variogram assumptions, coordinate units, model warnings and cross-validation before engineering use.</p></section>
{''.join(figure_sections)}
{''.join(table_sections)}
</main><footer>VARIOGRAM LAB WEB · V5 VIP · Independent implementation; not GS+ software.</footer>
</body></html>"""
    return document.encode("utf-8")
