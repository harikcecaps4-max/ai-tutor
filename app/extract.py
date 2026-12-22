import re
import pymupdf

# running headers, footers and page numbers
NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)

def _dedupe_lines(text: str) -> str:
    """Drop noise lines and consecutive repeats."""
    out = []
    for ln in (l.strip() for l in text.splitlines()):
        if not ln or NOISE.match(ln):
            continue
        if out and ln == out[-1]:
            continue
        # "Fig. 11.7:" followed by "Fig. 11.7: Low pitch..." -> keep the longer one
        if out and out[-1].startswith("Fig.") and ln.startswith(out[-1]):
            out[-1] = ln
            continue
        out.append(ln)
    return "\n".join(out)

def extract_pages(pdf_path: str):
    """Return a list of {"page": int, "text": str}."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Not a valid PDF: {e}")

    pages = []
    for i, page in enumerate(doc, start=1):
        mid = page.rect.width / 2
        blocks = [b for b in page.get_text("blocks") if b[6] == 0]  # text only

        # left column top to bottom, then right column
        blocks.sort(key=lambda b: (0 if b[0] < mid - 20 else 1, round(b[1]), b[0]))

        text = _dedupe_lines("\n".join(b[4] for b in blocks))
        if text:
            pages.append({"page": i, "text": text})

    if sum(len(p["text"]) for p in pages) < 200:
        raise ValueError("No extractable text (scanned PDF?). OCR is not supported.")
    return pages