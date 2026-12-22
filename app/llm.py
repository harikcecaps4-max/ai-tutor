import httpx
import numpy as np
from . import config as C

def embed(texts: list[str]) -> np.ndarray:
    """Turn texts into unit-length vectors, one row per text."""
    r = httpx.post(f"{C.OLLAMA_URL}/api/embed",
                   json={"model": C.EMBED_MODEL, "input": texts}, timeout=120)
    r.raise_for_status()
    m = np.array(r.json()["embeddings"], dtype="float32")
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1  # avoid divide-by-zero
    return m / n

def chat(system: str, user: str) -> str:
    """Ask the chat model one question and return its reply."""
    r = httpx.post(f"{C.OLLAMA_URL}/api/chat", timeout=180, json={
        "model": C.CHAT_MODEL,
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 4096},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
    })
    r.raise_for_status()
    return r.json()["message"]["content"].strip()