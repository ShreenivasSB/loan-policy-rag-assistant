"""
Trained Supervised Re-Ranker Module for Loan Policy Retrieval.
Implements feature engineering, dataset generation, 3-fold cross-validation with variance reporting,
Logistic Regression model training, and model persistence.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import ndcg_score

from src.retrieval import HybridRetriever, compute_retrieval_features

# 4 Core Non-Collinear Features (BM25 positively weighted, multicollinearity with Jaccard overlap resolved)
FEATURE_NAMES = [
    "cosine_similarity",
    "bm25_score",
    "chunk_length",
    "doc_position"
]

def build_labeled_dataset(
    labeled_queries_path: str = "data/labeled_queries.json",
    top_k_candidates: int = 10,
    cache_path: str = "data/reranker_train_df.json"
) -> pd.DataFrame:
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return pd.DataFrame(data)

    with open(labeled_queries_path, "r", encoding="utf-8") as f:
        queries_data = json.load(f)

    hr = HybridRetriever()
    rows = []

    print(f"[*] Building labeled dataset for {len(queries_data)} queries (top_{top_k_candidates} candidates each)...")
    for q_item in queries_data:
        qid = q_item["query_id"]
        q_text = q_item["query"]
        category = q_item.get("category", "factual")
        is_answerable = q_item.get("is_answerable", True)
        rel_docs = q_item.get("relevant_docs", [q_item.get("relevant_doc")] if q_item.get("relevant_doc") else [])
        rel_secs = q_item.get("relevant_sections", [])

        candidates = hr.search(q_text, top_k=top_k_candidates)

        for rank, chunk in enumerate(candidates):
            cid = chunk["chunk_id"]
            c_doc = chunk.get("doc_name", "")
            c_sec = chunk.get("section", "")
            c_text = chunk.get("text", "").lower()

            is_relevant = 0
            if is_answerable and rel_docs:
                if c_doc in rel_docs:
                    for target_sec in rel_secs:
                        t_sec_lower = target_sec.lower()
                        if t_sec_lower in c_sec.lower() or t_sec_lower in c_text:
                            is_relevant = 1
                            break

            dense_sim = chunk.get("dense_similarity", 0.0)
            bm25_score = chunk.get("bm25_score", 0.0)
            feats = compute_retrieval_features(q_text, chunk, dense_sim, bm25_score)

            row = {
                "query_id": qid,
                "query_text": q_text,
                "category": category,
                "is_answerable": int(is_answerable),
                "chunk_id": cid,
                "doc_name": c_doc,
                "section": c_sec,
                "baseline_dense_sim": dense_sim,
                "baseline_bm25_score": bm25_score,
                "baseline_blended_score": chunk.get("blended_score", 0.0),
                "baseline_rank": rank + 1,
                "label": is_relevant,
                **feats
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    print(f"[OK] Generated and cached dataset: {len(df)} candidate pairs across {df['query_id'].nunique()} queries.")
    return df

def compute_mrr(labels: List[int]) -> float:
    for idx, l in enumerate(labels):
        if l == 1:
            return 1.0 / (idx + 1)
    return 0.0

def compute_map(labels: List[int]) -> float:
    if sum(labels) == 0:
        return 0.0
    precisions = []
    rel_count = 0
    for idx, l in enumerate(labels):
        if l == 1:
            rel_count += 1
            precisions.append(rel_count / (idx + 1))
    return sum(precisions) / rel_count if rel_count > 0 else 0.0

def compute_ndcg_at_k(labels: List[int], k: int = 3) -> float:
    if len(labels) == 0 or sum(labels[:k]) == 0:
        return 0.0
    y_true = np.asarray([labels[:k]])
    y_score = np.asarray([[float(k - i) for i in range(len(labels[:k]))]])
    return float(ndcg_score(y_true, y_score, k=k))

def evaluate_ranking(df_subset: pd.DataFrame, score_col: str) -> Dict[str, float]:
    p1_list, mrr_list, map_list, ndcg3_list = [], [], [], []
    
    for qid, group in df_subset.groupby("query_id"):
        if group["label"].sum() == 0:
            continue
        sorted_group = group.sort_values(by=score_col, ascending=False)
        labels = sorted_group["label"].tolist()
        
        p1 = float(labels[0]) if len(labels) > 0 else 0.0
        mrr = compute_mrr(labels)
        map_score = compute_map(labels)
        ndcg3 = compute_ndcg_at_k(labels, k=3)
        
        p1_list.append(p1)
        mrr_list.append(mrr)
        map_list.append(map_score)
        ndcg3_list.append(ndcg3)
        
    return {
        "precision_at_1": float(np.mean(p1_list)) if p1_list else 0.0,
        "mrr": float(np.mean(mrr_list)) if mrr_list else 0.0,
        "map": float(np.mean(map_list)) if map_list else 0.0,
        "ndcg_at_3": float(np.mean(ndcg3_list)) if ndcg3_list else 0.0,
        "n_evaluated_queries": len(p1_list)
    }

def run_kfold_cross_validation(df: pd.DataFrame, n_splits: int = 3) -> Dict[str, Any]:
    unique_queries = df["query_id"].unique()
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    fold_results = []
    print(f"\n[*] Running {n_splits}-Fold Cross-Validation on {len(unique_queries)} queries...")
    
    for fold_idx, (train_q_idx, test_q_idx) in enumerate(kf.split(unique_queries)):
        train_qids = unique_queries[train_q_idx]
        test_qids = unique_queries[test_q_idx]
        
        train_df = df[df["query_id"].isin(train_qids)]
        test_df = df[df["query_id"].isin(test_qids)].copy()
        
        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_df[FEATURE_NAMES])
        y_train = train_df["label"].values
        
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=42, class_weight="balanced")
        model.fit(X_train, y_train)
        
        X_test = scaler.transform(test_df[FEATURE_NAMES])
        test_df["reranker_score"] = model.predict_proba(X_test)[:, 1]
        
        baseline_metrics = evaluate_ranking(test_df, "baseline_blended_score")
        reranked_metrics = evaluate_ranking(test_df, "reranker_score")
        
        fold_res = {
            "fold": fold_idx + 1,
            "train_queries": len(train_qids),
            "test_queries": len(test_qids),
            "baseline": baseline_metrics,
            "reranked": reranked_metrics
        }
        fold_results.append(fold_res)
        print(f"  Fold {fold_idx+1}: Baseline P@1={baseline_metrics['precision_at_1']:.3f}, MRR={baseline_metrics['mrr']:.3f} "
              f"-> Re-ranked P@1={reranked_metrics['precision_at_1']:.3f}, MRR={reranked_metrics['mrr']:.3f}")

    metrics_summary = {}
    for stage in ["baseline", "reranked"]:
        stage_summary = {}
        for metric in ["precision_at_1", "mrr", "map", "ndcg_at_3"]:
            vals = [f[stage][metric] for f in fold_results]
            stage_summary[f"{metric}_mean"] = float(np.mean(vals))
            stage_summary[f"{metric}_std"] = float(np.std(vals))
            stage_summary[f"{metric}_values"] = vals
        metrics_summary[stage] = stage_summary

    return {
        "n_splits": n_splits,
        "fold_results": fold_results,
        "metrics_summary": metrics_summary
    }

class MLReranker:
    def __init__(self, model_path: str = "models/reranker_model.joblib"):
        self.model_path = model_path
        self.scaler = None
        self.model = None
        self.feature_names = list(FEATURE_NAMES)
        self._load()

    def _load(self):
        if os.path.exists(self.model_path):
            data = joblib.load(self.model_path)
            self.scaler = data["scaler"]
            self.model = data["model"]
            self.feature_names = data.get("feature_names", list(FEATURE_NAMES))

    def train_full(self, df: pd.DataFrame):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        self.feature_names = list(FEATURE_NAMES)
        self.scaler = StandardScaler()
        X = self.scaler.fit_transform(df[self.feature_names])
        y = df["label"].values
        self.model = LogisticRegression(C=1.0, max_iter=1000, random_state=42, class_weight="balanced")
        self.model.fit(X, y)
        
        joblib.dump({
            "scaler": self.scaler,
            "model": self.model,
            "feature_names": self.feature_names
        }, self.model_path)
        print(f"[OK] Full re-ranker model trained and persisted to '{self.model_path}'.")

    def rerank(self, query: str, candidate_chunks: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        if not candidate_chunks:
            return []
        if self.model is None or self.scaler is None:
            return candidate_chunks[:top_k]

        rows = []
        for c in candidate_chunks:
            dense_sim = c.get("dense_similarity", c.get("similarity", 0.0))
            bm25_score = c.get("bm25_score", 0.0)
            feats = compute_retrieval_features(query, c, dense_sim, bm25_score)
            rows.append(feats)

        feat_df = pd.DataFrame(rows)[self.feature_names]
        X = self.scaler.transform(feat_df)
        probs = self.model.predict_proba(X)[:, 1]

        scored_candidates = []
        for chunk, prob in zip(candidate_chunks, probs):
            item = dict(chunk)
            item["reranker_score"] = float(prob)
            scored_candidates.append(item)

        scored_candidates.sort(key=lambda x: x["reranker_score"], reverse=True)
        return scored_candidates[:top_k]

def rerank_candidates(query: str, candidate_chunks: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
    reranker = MLReranker()
    return reranker.rerank(query, candidate_chunks, top_k=top_k)

if __name__ == "__main__":
    df = build_labeled_dataset()
    cv_res = run_kfold_cross_validation(df, n_splits=3)
    
    reranker = MLReranker()
    reranker.train_full(df)
    
    coef_dict = {f: float(c) for f, c in zip(reranker.feature_names, reranker.model.coef_[0])}
    print("\nLearned Model Coefficients:")
    for f, c in coef_dict.items():
        print(f"  {f:20s}: {c:+.4f}")
        
    metrics_payload = {
        "dataset_size": len(df),
        "total_queries": df["query_id"].nunique(),
        "feature_coefficients": coef_dict,
        "kfold_cv": cv_res
    }
    with open("data/reranker_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print("[OK] Saved metrics to 'data/reranker_metrics.json'")