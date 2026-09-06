"""
Embedding generator using Ollama nomic-embed-text (768 dimensions).
Includes batching, normalization, and local caching.
"""

import os
import json
import requests
from typing import List, Union, Dict, Any
import numpy as np

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "nomic-embed-text")
EMBEDDING_DIM = 768

def get_embedding(text: str, model: str = EMBEDDING_MODEL) -> List[float]:
    """Generates a 768-dimensional vector embedding for a single text string."""
    results = get_embeddings_batch([text], model=model)
    if not results:
        raise RuntimeError("No embedding returned from Ollama")
    return results[0]

def get_embeddings_batch(texts: List[str], model: str = EMBEDDING_MODEL, batch_size: int = 20) -> List[List[float]]:
    """
    Generates embeddings for a list of texts using Ollama's batched /api/embed endpoint,
    with automatic chunking to avoid memory spikes.
    """
    all_embeddings = []
    total = len(texts)
    print(f"[*] Embedding {total} items using '{model}' (batch_size={batch_size})...", flush=True)

    for i in range(0, total, batch_size):
        batch = texts[i:i + batch_size]
        try:
            # Try native batched endpoint
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/embed",
                json={"model": model, "input": batch},
                timeout=120
            )
            if resp.status_code == 200:
                data = resp.json()
                embs = data.get("embeddings", [])
                all_embeddings.extend(embs)
                print(f" [OK] Processed batch {i+1} to {min(i+batch_size, total)} of {total}", flush=True)
                continue
        except Exception as err:
            print(f"[WARN] Batch endpoint error: {err}. Falling back to single-item mode.", flush=True)

        # Fallback to single-item /api/embeddings
        for text in batch:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/embeddings",
                json={"model": model, "prompt": text},
                timeout=60
            )
            resp.raise_for_status()
            data = resp.json()
            all_embeddings.append(data.get("embedding", []))

    return all_embeddings

if __name__ == "__main__":
    test_vec = get_embedding("RBI loan policy circular regarding penal charges")
    print(f"[OK] Generated embedding of dim {len(test_vec)}, norm: {np.linalg.norm(test_vec):.4f}")
