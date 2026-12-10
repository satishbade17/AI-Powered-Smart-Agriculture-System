"""Generate a downloadable PDF farm report."""
from io import BytesIO
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


def build_report(farmer: str, location: str, sections: dict) -> bytes:
    """sections: {"Crop Recommendation": {"Best crop": "rice", ...}, ...}"""
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title="Smart Agriculture Report")
    s = getSampleStyleSheet()
    els = [Paragraph("AI-Powered Smart Agriculture - Farm Report", s["Title"]),
           Paragraph(f"Farmer: {farmer} &nbsp;|&nbsp; Location: {location} &nbsp;|&nbsp; "
                     f"Date: {datetime.now():%d %b %Y}", s["Normal"]), Spacer(1, 14)]
    for title, rows in sections.items():
        els.append(Paragraph(title, s["Heading2"]))
        t = Table([[str(k), str(v)] for k, v in rows.items()], colWidths=[170, 330])
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .4, colors.grey),
                               ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e8f5e9")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        els += [t, Spacer(1, 12)]
    doc.build(els)
    return buf.getvalue()
