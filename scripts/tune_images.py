import json
from app import rag, images, store, config as C

chunks, vectors = store.load("test")
items = images.load_images()
vecs = images.build_image_index(items)
with open("tests/golden.json") as f:
    gold = json.load(f)

C.IMG_MIN_SIM = 0  # show every score
rows = []
for g in gold:
    r = rag.answer(g["q"], chunks, vectors)
    img = images.pick_image(g["q"], r["answer"], items, vecs, r["grounded"])
    got, score = (img["id"], img["score"]) if img else (None, 0)
    rows.append((got, score, g["image"]))
    print(f"{score:.3f} got={got} want={g['image']} grounded={r['grounded']} | {g['q']}")

print()
for t in [0.50, 0.60, 0.65, 0.70, 0.74, 0.78, 0.80, 0.85]:
    ok = sum((got if s >= t else None) == want for got, s, want in rows)
    print(f"threshold {t}: {ok}/{len(rows)}")
