import numpy as np
from app import extract, chunker, llm

np.seterr(all="ignore")
tests = [
    ("What is frequency?", "frequency of the sound"),
    ("What is amplitude?", "called the amplitude"),
    ("What is the time period of a wave?", "called the time period"),
    ("What is pitch?", "called its pitch"),
    ("What decides loudness?", "determined basically by its amplitude"),
    ("How do we produce voice?", "vocal cord"),
    ("What is an echo?", "echo"),
    ("What are the uses of ultrasound?", "ultrasound"),
    ("What is rarefaction?", "rarefaction"),
    ("How does a school bell make sound?", "bell"),
]
pages = extract.extract_pages("Sound.pdf")
for size in (80, 140, 250):
    chunks = chunker.chunk_pages(pages, target_words=size)
    vecs = llm.embed(["search_document: " + c["text"] for c in chunks])
    missed = []
    for q, phrase in tests:
        sims = vecs @ llm.embed(["search_query: " + q])[0]
        top = np.argsort(-sims)[:4]
        if not any(phrase in chunks[i]["text"].lower() for i in top):
            missed.append(q)
    print(f"size={size} chunks={len(chunks)} hits={len(tests)-len(missed)}/{len(tests)} missed={missed}")
