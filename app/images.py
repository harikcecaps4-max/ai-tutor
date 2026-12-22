import json
import os

import numpy as np

from . import config as C, llm

# silence false matmul warnings seen on some Macs
np.seterr(divide="ignore", over="ignore", invalid="ignore")


def load_images(path="data/images.json"):
    """Read the image metadata and check that every file exists."""
    with open(path) as f:
        items = json.load(f)
    for it in items:
        full = os.path.join("static/images", it["filename"])
        assert os.path.exists(full), f"missing {it['filename']}"
    return items


def build_image_index(items):
    """One embedding per image, from its title, keywords and description."""
    return llm.embed([
        f"search_document: {i['title']}. {', '.join(i['keywords'])}. {i['description']}"
        for i in items
    ])


def pick_image(query, answer_text, items, img_vecs, grounded=True):
    """Return the single best image, or None."""
    if not grounded:  # no picture for a refusal
        return None

    qv = llm.embed(["search_query: " + query,
                    "search_query: " + answer_text[:500]])
    scores = 0.6 * (img_vecs @ qv[0]) + 0.4 * (img_vecs @ qv[1])

    # small bonus per matching keyword, as a tie-breaker
    text = (query + " " + answer_text).lower()
    for j, it in enumerate(items):
        scores[j] += 0.03 * sum(k.lower() in text for k in it["keywords"])

    best = int(np.argmax(scores))
    if scores[best] < C.IMG_MIN_SIM:
        return None

    return {**items[best],
            "url": f"/static/images/{items[best]['filename']}",
            "score": round(float(scores[best]), 3)}