import json, os
import numpy as np
from . import config as C

def tdir(topic_id):
    if not topic_id.isalnum():  # blocks paths like ../../etc
        raise ValueError("bad topicId")
    return os.path.join(C.DATA_DIR, topic_id)

def save(topic_id, chunks, vectors):
    d = tdir(topic_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "chunks.json"), "w") as f:
        json.dump(chunks, f)
    np.save(os.path.join(d, "vectors.npy"), vectors)

def load(topic_id):
    d = tdir(topic_id)
    path = os.path.join(d, "chunks.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        chunks = json.load(f)
    return chunks, np.load(os.path.join(d, "vectors.npy"))