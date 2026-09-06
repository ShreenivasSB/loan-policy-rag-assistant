"""
Vector Storage layer supporting both Supabase pgvector and Local Persistent Store.
Implements exact Cosine Similarity matching identical to pgvector's <=> operator.
"""

import os
import json
import numpy as np
from typing import List, Dict, Any, Optional
from src.embeddings import get_embedding, get_embeddings_batch, EMBEDDING_DIM

class LocalPersistentVectorStore:
    """
    Local persistent vector store implementing exact pgvector Cosine Distance (<=>) semantics.
    Saves chunks and embeddings to disk (data/vector_store.json + data/embeddings.npy).
    """
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.metadata_path = os.path.join(data_dir, "vector_metadata.json")
        self.embeddings_path = os.path.join(data_dir, "vector_embeddings.npy")
        self.chunks: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None
        self._load()

    def _load(self):
        if os.path.exists(self.metadata_path) and os.path.exists(self.embeddings_path):
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            self.embeddings = np.load(self.embeddings_path)
            print(f"[VectorStore] Loaded {len(self.chunks)} chunks and embeddings of shape {self.embeddings.shape} from disk.")

    def save(self):
        os.makedirs(self.data_dir, exist_ok=True)
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, indent=2, ensure_ascii=False)
        if self.embeddings is not None:
            np.save(self.embeddings_path, self.embeddings)
        print(f"[VectorStore] Saved {len(self.chunks)} chunks to {self.data_dir}.")

    def insert_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        self.chunks = chunks
        self.embeddings = np.array(embeddings, dtype=np.float32)
        # L2-normalize for rapid dot-product cosine similarity
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        self.normalized_embeddings = self.embeddings / norms
        self.save()

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        filter_doc: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Executes Cosine Similarity search matching Supabase pgvector RPC:
        similarity = 1 - (embedding <=> query_embedding) = dot(u, v) / (||u|| * ||v||)
        """
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        q_vec = np.array(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            q_norm = 1e-10
        q_normed = q_vec / q_norm

        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        normed_matrix = self.embeddings / norms

        # Cosine similarities
        similarities = np.dot(normed_matrix, q_normed).flatten()

        results = []
        for idx, sim in enumerate(similarities):
            chunk = self.chunks[idx]
            if filter_doc and chunk["doc_name"] != filter_doc:
                continue
            item = dict(chunk)
            item["similarity"] = float(sim)
            item["score"] = float(sim)
            results.append(item)

        # Sort descending by similarity
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]

class SupabaseVectorStore:
    """
    Client for Supabase Postgres pgvector.
    Requires SUPABASE_URL and SUPABASE_KEY.
    """
    def __init__(self, supabase_url: str, supabase_key: str):
        from supabase import create_client
        self.client = create_client(supabase_url, supabase_key)
        print(f"[VectorStore] Connected to Supabase at {supabase_url[:25]}...")

    def insert_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        records = []
        for c, emb in zip(chunks, embeddings):
            records.append({
                "chunk_id": c["chunk_id"],
                "doc_name": c["doc_name"],
                "page_number": c["page_number"],
                "chunk_index": c["chunk_index"],
                "section": c["section"],
                "chunk_text": c["text"],
                "char_length": c["char_length"],
                "word_count": c["word_count"],
                "embedding": emb,
                "metadata": {"source": "rbi_circular"}
            })
        print(f"[Supabase] Upserting {len(records)} records...")
        self.client.table("loan_policy_chunks").upsert(records).execute()

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        filter_doc: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        rpc_params = {
            "query_embedding": query_embedding,
            "match_threshold": 0.10,
            "match_count": top_k,
            "filter_doc": filter_doc
        }
        resp = self.client.rpc("match_loan_chunks", rpc_params).execute()
        return resp.data or []

def get_vector_store():
    supabase_url = os.environ.get("SUPABASE_URL")
    supabase_key = os.environ.get("SUPABASE_KEY")
    if supabase_url and supabase_key:
        try:
            return SupabaseVectorStore(supabase_url, supabase_key)
        except Exception as e:
            print(f"[WARN] Failed to connect to Supabase: {e}. Falling back to LocalPersistentVectorStore.")
    return LocalPersistentVectorStore()

def index_all_chunks(chunks_path: str = "data/chunks.json"):
    """
    Reads chunks.json, generates nomic-embed-text embeddings, and persists to vector store.
    """
    if not os.path.exists(chunks_path):
        raise FileNotFoundError(f"Chunks file '{chunks_path}' not found. Run chunking first.")
        
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
        
    texts = [c["text"] for c in chunks]
    print(f"[*] Embedding {len(texts)} chunks via Ollama nomic-embed-text...")
    embeddings = get_embeddings_batch(texts)
    
    store = get_vector_store()
    store.insert_chunks(chunks, embeddings)
    print(f"[OK] Successfully indexed {len(chunks)} chunks into vector store!")

if __name__ == "__main__":
    index_all_chunks()
