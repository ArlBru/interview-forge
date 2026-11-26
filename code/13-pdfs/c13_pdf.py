# Messy PDFs: text, tables that span pages, running headers, page-level provenance
import re
import sys
from collections import Counter
import pdfplumber

def to_markdown(rows):
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows]
    md = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * len(rows[0])]
    return "\n".join(md + ["| " + " | ".join(r) + " |" for r in rows[1:]])

def extract(path):
    pages, tables = [], []
    with pdfplumber.open(path) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            found = page.find_tables()   # borderless? table_settings={"vertical_strategy": "text"}
            boxes = [t.bbox for t in found]
            inside = lambda o: any(b[0] <= o["x0"] and o["x1"] <= b[2] and
                                   b[1] <= o["top"] and o["bottom"] <= b[3] for b in boxes)
            text = page.filter(lambda o: not inside(o)).extract_text() or ""
            pages.append((pno, text.splitlines()))       # no text layer? -> OCR this page
            for t in found:
                rows, prev = t.extract(), tables[-1] if tables else None
                continues = (prev and prev["end"] == pno - 1 and len(rows[0]) == len(prev["rows"][0])
                             and t.bbox[1] < 0.2 * page.height)   # starts at the top of the page
                if continues:
                    if rows[0] == prev["rows"][0]:
                        rows = rows[1:]                  # repeated header row
                    prev["rows"] += rows; prev["end"] = pno
                else:
                    tables.append({"rows": rows, "start": pno, "end": pno})
    # Running headers/footers repeat on most pages: drop them, they poison retrieval
    seen = Counter(line for _, lines in pages for line in set(lines))
    boiler = {l for l, c in seen.items() if c >= max(2, 0.6 * len(pages))}
    keep = lambda l: l not in boiler and not re.fullmatch(r"Page \d+ of \d+", l)
    blocks = [{"type": "text", "pages": [pno], "content": "\n".join(filter(keep, lines))}
              for pno, lines in pages if any(map(keep, lines))]
    blocks += [{"type": "table", "pages": list(range(t["start"], t["end"] + 1)),
                "content": to_markdown(t["rows"])} for t in tables]
    # Charts: render the region (page.to_image) and ask a vision model for a caption
    # plus the underlying numbers; store that as a "figure" block with its page.
    return blocks

for b in extract(sys.argv[1] if len(sys.argv) > 1 else "bordereaux.pdf"):
    rows = b["content"].count("\n") - 1 if b["type"] == "table" else None
    print(b["type"], "pages", b["pages"], f"{rows} data rows" if rows else repr(b["content"][:70]))
