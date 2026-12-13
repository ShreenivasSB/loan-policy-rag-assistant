"""
Hybrid Retrieval Engine for Loan Policy Documents.
Combines Dense Semantic Search (nomic-embed-text via pgvector)
with Lexical BM25 Search (rank-bm25) and Reciprocal Rank Fusion (RRF).
"""

import os
import re
import json
import numpy as np
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi

from src.embeddings import get_embedding
from src.vector_store import get_vector_store

def simple_tokenize(text: str) -> List[str]:
    """Basic alphanumeric lowercased tokenizer without external nltk dependency."""
    return re.findall(r'[a-zA-Z0-9]+', text.lower())

class BM25Retriever:
    """Lexical keyword retriever powered by BM25Okapi."""
    def __init__(self, chunks: List[Dict[str, Any]]):
        self.chunks = chunks
        self.tokenized_corpus = [simple_tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        query_tokens = simple_tokenize(query)
        raw_scores = self.bm25.get_scores(query_tokens)
        max_score = np.max(raw_scores) if len(raw_scores) > 0 and np.max(raw_scores) > 0 else 1.0
        
        results = []
        for idx, score in enumerate(raw_scores):
            item = dict(self.chunks[idx])
            item["bm25_raw"] = float(score)
            item["bm25_score"] = float(score / max_score)
            item["score"] = item["bm25_score"]
            results.append(item)
            
        results.sort(key=lambda x: x["bm25_score"], reverse=True)
        return results[:top_k]

class HybridRetriever:
    """
    Hybrid retriever combining Dense Semantic Search with Lexical BM25 Search.
    Fuses rankings via Reciprocal Rank Fusion (RRF).
    """
    def __init__(self, vector_store=None, chunks_path: str = "data/chunks.json"):
        self.vector_store = vector_store or get_vector_store()
        
        if os.path.exists(chunks_path):
            with open(chunks_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
        else:
            self.chunks = getattr(self.vector_store, "chunks", [])
            
        self.bm25_retriever = BM25Retriever(self.chunks) if self.chunks else None

    def dense_search(self, query: str, top_k: int = 10, filter_doc=None) -> List[Dict[str, Any]]:
        try:
            query_emb = get_embedding(query)
            if filter_doc:
                return self.vector_store.search(query_emb, top_k=top_k, filter_doc=filter_doc)
            return self.vector_store.search(query_emb, top_k=top_k)
        except Exception as e:
            print(f"[WARN] Dense search unavailable (Ollama offline?): {e}. Falling back to BM25 search.")
            return []

    def bm25_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        if not self.bm25_retriever:
            return []
        return self.bm25_retriever.search(query, top_k=top_k)

    def search(
        self,
        query: str,
        top_k: int = 10,
        rrf_k: int = 60,
        dense_weight: float = 0.6,
        bm25_weight: float = 0.4,
        filter_doc: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Executes hybrid retrieval with Reciprocal Rank Fusion and normalized score blending.
        """
        if filter_doc:
            dense_results = self.dense_search(query, top_k=top_k * 2, filter_doc=filter_doc)
            bm25_results = [c for c in self.bm25_search(query, top_k=len(self.chunks))
                            if c["doc_name"] == filter_doc][:top_k * 2]
        else:
            dense_results = self.dense_search(query, top_k=top_k * 2)
            bm25_results = self.bm25_search(query, top_k=top_k * 2)

        # Build candidate map
        candidates: Dict[int, Dict[str, Any]] = {}

        for rank, item in enumerate(dense_results):
            cid = item["chunk_id"]
            if cid not in candidates:
                candidates[cid] = dict(item)
                candidates[cid]["dense_rank"] = rank + 1
                candidates[cid]["bm25_rank"] = 999
                candidates[cid]["dense_similarity"] = item.get("similarity", 0.0)
                candidates[cid]["bm25_score"] = 0.0
            else:
                candidates[cid]["dense_rank"] = rank + 1
                candidates[cid]["dense_similarity"] = item.get("similarity", 0.0)

        for rank, item in enumerate(bm25_results):
            cid = item["chunk_id"]
            if cid not in candidates:
                candidates[cid] = dict(item)
                candidates[cid]["dense_rank"] = 999
                candidates[cid]["bm25_rank"] = rank + 1
                candidates[cid]["dense_similarity"] = 0.0
                candidates[cid]["bm25_score"] = item.get("bm25_score", 0.0)
            else:
                candidates[cid]["bm25_rank"] = rank + 1
                candidates[cid]["bm25_score"] = item.get("bm25_score", 0.0)

        # Compute RRF score & blended hybrid score
        for cid, item in candidates.items():
            d_rank = item["dense_rank"]
            b_rank = item["bm25_rank"]
            rrf = (1.0 / (rrf_k + d_rank)) + (1.0 / (rrf_k + b_rank))
            blended = (dense_weight * item["dense_similarity"]) + (bm25_weight * item["bm25_score"])
            item["rrf_score"] = float(rrf)
            item["blended_score"] = float(blended)
            item["score"] = float(blended)

        ranked = list(candidates.values())
        ranked.sort(key=lambda x: x["blended_score"], reverse=True)
        return ranked[:top_k]

def compute_retrieval_features(query: str, chunk: Dict[str, Any], dense_sim: float, bm25_score: float) -> Dict[str, float]:
    """
    Computes 5 handcrafted retrieval features for the supervised re-ranking classifier:
    1. cosine_similarity (dense semantic alignment)
    2. bm25_score (lexical keyword match)
    3. keyword_overlap (Jaccard token overlap between query and chunk)
    4. chunk_length (character length of chunk text)
    5. doc_position (page_number normalized)
    """
    q_tokens = set(simple_tokenize(query))
    c_tokens = set(simple_tokenize(chunk.get("text", "")))
    intersection = len(q_tokens.intersection(c_tokens))
    union = len(q_tokens.union(c_tokens)) if len(q_tokens.union(c_tokens)) > 0 else 1
    jaccard_overlap = intersection / union

    return {
        "cosine_similarity": float(dense_sim),
        "bm25_score": float(bm25_score),
        "keyword_overlap": float(jaccard_overlap),
        "chunk_length": float(chunk.get("char_length", len(chunk.get("text", "")))),
        "doc_position": float(chunk.get("page_number", 1))
    }
