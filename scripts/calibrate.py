from app import llm, store

_, vectors = store.load("test")

IN = ["How is sound produced?", "What is frequency?",
      "Why can't sound travel in vacuum?", "What is an echo?",
      "What are the uses of ultrasound?"]
OUT = ["Who won the cricket world cup?", "How do I bake a cake?",
       "What is the capital of France?", "Explain photosynthesis",
       "Write a python loop"]

def top(q):
    return float((vectors @ llm.embed(["search_query: " + q])[0]).max())

i, o = [top(q) for q in IN], [top(q) for q in OUT]
print("in :", [round(x, 2) for x in i])
print("out:", [round(x, 2) for x in o])
print("lowest in:", round(min(i), 2), " highest out:", round(max(o), 2))