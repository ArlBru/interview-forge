from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
import sys
st = getSampleStyleSheet()
def deco(c, d):
    c.setFont("Helvetica", 8)
    c.drawString(40, 815, "Halcyon Re - Claims Bordereaux Q3 2026 - CONFIDENTIAL")
    c.drawString(270, 20, f"Page {d.page} of 3")
rows = [["Claim ID", "Peril", "Reported", "Paid (GBP)"]] + \
       [[f"CLM-{i:05d}", ["Flood", "Fire", "Theft"][i % 3], f"2026-0{1 + i % 9}-1{i % 9}", f"{(i * 7919) % 90000 + 1000:,}"] for i in range(70)]
story = [Paragraph("Section 4. Claims notified in the quarter", st["Heading2"]),
         Paragraph("The table below lists all claims notified. Paid amounts are net of excess. "
                   "Flood claims rose after the September storms.", st["BodyText"]), Spacer(1, 8),
         Table(rows, repeatRows=1, style=[("GRID", (0, 0), (-1, -1), 0.4, "#888888")]), Spacer(1, 10),
         Paragraph("Section 5. Exclusions", st["Heading2"]),
         Paragraph("Losses caused by gradual seepage are excluded unless the insured notified "
                   "the insurer within 14 days of discovery.", st["BodyText"])]
SimpleDocTemplate(sys.argv[1], pagesize=A4).build(story, onFirstPage=deco, onLaterPages=deco)
