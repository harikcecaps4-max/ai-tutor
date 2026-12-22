from app import extract, chunker, llm, store, rag, images

chunks = chunker.chunk_pages(extract.extract_pages("Sound.pdf"))
vectors = llm.embed(["search_document: " + c["text"] for c in chunks])
store.save("test", chunks, vectors)

items = images.load_images()
img_vecs = images.build_image_index(items)

questions = [
    "How is sound produced by a school bell?",
    "What happens when you pluck a stretched rubber band?",
    "How do we produce voice?",
    "Which part of a sitar or drum vibrates?",
    "What are compression and rarefaction?",
    "What is an echo?",
    "Who won the cricket world cup?",
]

for q in questions:
    r = rag.answer(q, chunks, vectors)
    img = images.pick_image(q, r["answer"], items, img_vecs, r["grounded"])
    print(f"\nQ: {q}\nscore={r['top_score']:.2f} grounded={r['grounded']}\n{r['answer']}")
    print("IMAGE:", f"{img['filename']} ({img['score']})" if img else "none")