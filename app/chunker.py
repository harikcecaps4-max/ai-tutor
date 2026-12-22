import re

# split after . ! ? but not after "Fig."
SENT = re.compile(r"(?<=[.!?])(?<!Fig\.)\s+(?=[A-Z0-9(•])")
HEAD = re.compile(r"^(\d{1,2}\.\d(?:\.\d)?)\s+([A-Za-z].{2,80})$")

def _words(s):
    return len(s.split())

def chunk_pages(pages, target_words=140, overlap_words=30):
    chunks, section = [], "Introduction"
    buf = []       # list of (sentence, page)
    fresh = False  # does buf hold anything beyond the overlap?

    def flush():
        nonlocal buf, fresh
        text = " ".join(s for s, _ in buf)
        if fresh and _words(text) >= 15:
            chunks.append({"id": f"c{len(chunks):03d}", "text": text,
                           "pages": sorted({p for _, p in buf}),
                           "section": section})
        # keep the last few sentences as overlap
        tail, n = [], 0
        for s, p in reversed(buf):
            tail.insert(0, (s, p))
            n += _words(s)
            if n >= overlap_words:
                break
        buf, fresh = tail, False

    def add(text, page):
        nonlocal fresh
        for s in SENT.split(text):
            w = s.split()
            # hard-split very long "sentences" such as bullet lists
            for i in range(0, len(w), target_words):
                buf.append((" ".join(w[i:i + target_words]), page))
                fresh = True
                if sum(_words(x) for x, _ in buf) >= target_words:
                    flush()

    for p in pages:
        para = []
        for ln in p["text"].split("\n"):
            if HEAD.match(ln):
                add(" ".join(para), p["page"])
                flush()
                buf, para, section = [], [], ln  # no overlap across sections
            else:
                para.append(ln)
        add(" ".join(para), p["page"])
    flush()
    return chunks