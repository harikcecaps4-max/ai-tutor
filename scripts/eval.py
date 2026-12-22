import json
from app import rag, images, store

chunks, vectors = store.load("test")
items = images.load_images()
vecs = images.build_image_index(items)
with open("tests/golden.json") as f:
    gold = json.load(f)

ok_ans = ok_img = 0
for g in gold:
    r = rag.answer(g["q"], chunks, vectors)
    img = images.pick_image(g["q"], r["answer"], items, vecs, r["grounded"])
    got = img["id"] if img else None
    a = r["grounded"] != g.get("refuse", False)
    b = got == g["image"]
    ok_ans += a
    ok_img += b
    print(f"{'OK  ' if a and b else 'FAIL'} {r['top_score']:.2f} {got} | {g['q']}")

print(f"answer-gating {ok_ans}/{len(gold)}  image {ok_img}/{len(gold)}")
