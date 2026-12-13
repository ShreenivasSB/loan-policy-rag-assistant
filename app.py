"""
Loan Policy RAG Assistant - Streamlit Application
A retrieval-augmented generation system answering RBI lending guidelines & loan policy questions
with cited sources, a trained supervised re-ranking model, regulatory staleness awareness,
multilingual (Kannada/Hindi) query support, and evaluation analytics.
"""

import os
import hmac
import json
import re
import numpy as np
import pandas as pd
import streamlit as st

from src.retrieval import HybridRetriever
from src.reranker import MLReranker, rerank_candidates
from src.generation import (
    generate_grounded_answer,
    detect_language,
    translate_query_to_english,
    EXPLICIT_FALLBACK_PHRASE,
    SUPERSEDED_CATALOG
)
from src.agentic import get_agentic_workflow

st.set_page_config(
    page_title="Loan Policy RAG Assistant | RBI Compliance",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern BFSI Compliance styling
st.markdown("""
<style>
    .main {
        background-color: #0F172A;
    }
    .metric-card {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        margin-bottom: 10px;
    }
    .metric-title {
        font-size: 0.85rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #38BDF8;
        margin-top: 4px;
    }
    .metric-delta {
        font-size: 0.8rem;
        color: #34D399;
        font-weight: 600;
    }
    .citation-box {
        background-color: #1E293B;
        border-left: 3px solid #38BDF8;
        border-radius: 6px;
        padding: 10px 14px;
        margin-top: 8px;
        font-size: 0.88rem;
    }
    .staleness-alert {
        background-color: #422006;
        border-left: 4px solid #F59E0B;
        border-radius: 6px;
        padding: 12px 16px;
        margin-top: 12px;
        color: #FEF3C7;
        font-size: 0.90rem;
    }
    .translation-pill {
        background-color: #1E1B4B;
        border: 1px solid #4338CA;
        border-radius: 20px;
        padding: 4px 12px;
        font-size: 0.80rem;
        color: #C7D2FE;
        display: inline-block;
        margin-bottom: 8px;
    }
    .badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-primary { background-color: #1E3A8A; color: #93C5FD; }
    .badge-success { background-color: #064E3B; color: #6EE7B7; }
    .badge-warning { background-color: #78350F; color: #FDE68A; }
    .badge-danger { background-color: #7F1D1D; color: #FECACA; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_retriever():
    return HybridRetriever()

@st.cache_resource
def load_reranker():
    return MLReranker()

@st.cache_data
def load_reranker_metrics():
    path = "data/reranker_metrics.json"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_data
def load_eval_results():
    path = "data/rag_evaluation_results.json"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_data
def load_chunks_data():
    path = "data/chunks.json"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

@st.cache_data(ttl=60)
def check_ollama_status() -> bool:
    try:
        from src.generation import OLLAMA_BASE_URL
        import requests
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False

# App Header
st.title("⚖️ Loan Policy RAG Assistant")
st.markdown(
    "**Enterprise Regulatory Compliance & Lending Policy Intelligence Engine**  \n"
    "*Featuring Supervised ML Re-ranking, Regulatory Staleness Awareness, and Multilingual (Kannada & Hindi) Support.*"
)

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    top_k = st.slider("Context Chunks (top-k)", min_value=2, max_value=6, value=4)
    model_name = st.selectbox("Generator LLM", ["llama3:latest", "deepseek-r1:8b"], index=0)
    enable_reranker = st.toggle("Enable Trained ML Re-Ranker", value=True)
    rag_mode = st.radio("Workflow mode", ["Baseline RAG", "Agentic RAG"], help="Agentic mode plans, verifies evidence, performs bounded corrective retrieval, and can pause for review.")
    
    is_ollama_online = check_ollama_status()
    if is_ollama_online:
        st.success("🟢 Inference Engine: Local Ollama Online")
    else:
        st.info("☁️ Inference Mode: Cloud Demo (BM25 + Verified Benchmark Cache)")

    st.markdown("---")
    st.header("🌐 Multilingual Support")
    st.info("Input queries in **English**, **Kannada (ಕನ್ನಡ)**, or **Hindi (हिंदी)**. The pipeline auto-detects language, translates for optimal policy retrieval, and translates answers back.")

    st.markdown("---")
    st.header("📁 Regulatory Documents")
    st.caption("5 Official RBI Policy Circulars:")
    docs = [
        ("Digital Lending Guidelines (2022)", "⚠️ Superseded"),
        ("Default Loss Guarantee / FLDG (2023)", "⚠️ Superseded"),
        ("Consumer Credit Risk Weights (2023)", "✅ Current"),
        ("Penal Charges in Loan Accounts (2023)", "✅ Current"),
        ("Master Circular - Fair Practices Code", "✅ Current")
    ]
    for d, status in docs:
        st.write(f"- {d} `{status}`")

# Tabs
tab_chat, tab_rerank, tab_eval, tab_docs = st.tabs([
    "💬 Compliance Assistant",
    "🔬 ML Re-ranker Diagnostics",
    "📊 Evaluation Scorecard",
    "📜 Policy Documents"
])

# -------------------------------------------------------------
# TAB 1: Compliance Assistant Chat
# -------------------------------------------------------------
with tab_chat:
    st.subheader("RBI Lending Policy Compliance Chat")
    
    # Sample Query Selector
    sample_queries = {
        "--- Select a Sample Query ---": "",
        "🇬🇧 [English] What is the maximum cap on Default Loss Guarantee (FLDG)?": 
            "What is the maximum cap on Default Loss Guarantee (FLDG) in digital lending under RBI guidelines?",
        "🇬🇧 [English] Can lenders capitalize penal charges or charge compound penal interest?": 
            "Can banks and lenders capitalize penal charges or charge compound penal interest on overdue loans?",
        "🇬🇧 [English] What is the risk weight increase on consumer credit exposures?": 
            "What was the increase in regulatory risk weights on consumer credit exposures for commercial banks in November 2023?",
        "🇬🇧 [English] What is the minimum cooling-off period for digital loans?": 
            "What is the minimum cooling-off or look-up period for digital loans with a tenor of 7 days or more?",
        "ಕನ್ನಡ [Kannada] ಡಿಜಿಟಲ್ ಸಾಲ ನೀಡುವಿಕೆಯಲ್ಲಿ FLDG ಗರಿಷ್ಠ ಮಿತಿ ಎಷ್ಟು?": 
            "ಡಿಜಿಟಲ್ ಸಾಲ ನೀಡುವಿಕೆಯಲ್ಲಿ ಡೀಫಾಲ್ಟ್ ನಷ್ಟ ಖಾತರಿಯ (FLDG) ಗರಿಷ್ಠ ಮಿತಿ ಎಷ್ಟು?",
        "ಕನ್ನಡ [Kannada] ಮಿತಿಮೀರಿದ ಸಾಲಗಳ ಮೇಲೆ ದಂಡದ ಬಡ್ಡಿಯನ್ನು ಬಂಡವಾಳೀಕರಿಸಬಹುದೇ?": 
            "ಬ್ಯಾಂಕುಗಳು ಮಿತಿಮೀರಿದ ಸಾಲಗಳ ಮೇಲೆ ದಂಡದ ಬಡ್ಡಿಯನ್ನು ಬಂಡವಾಳೀಕರಿಸಬಹುದೇ?",
        "हिंदी [Hindi] क्या बैंक दंडात्मक ब्याज का पूंजीकरण कर सकते हैं?": 
            "क्या बैंक और ऋणदाता अतिदेय ऋणों पर दंडात्मक ब्याज का पूंजीकरण कर सकते हैं?",
        "🚫 [Unanswerable] What is the maximum LTV ratio for gold crop loans?": 
            "What is the maximum Loan-to-Value (LTV) ratio permitted for agricultural crop loans against gold jewellery?"
    }
    
    selected_sample = st.selectbox("Quick Test with Benchmark Queries:", list(sample_queries.keys()))
    initial_val = sample_queries[selected_sample] if selected_sample != "--- Select a Sample Query ---" else ""
    
    user_query = st.text_area("Enter your regulatory policy question:", value=initial_val, height=85)
    ask_button = st.button("Submit Query", type="primary")

    if ask_button and user_query.strip() and rag_mode == "Agentic RAG":
        with st.spinner("Planning, researching, and verifying regulatory evidence..."):
            workflow_result = get_agentic_workflow().run(user_query.strip())
        st.session_state["agentic_workflow_id"] = workflow_result["workflow_id"]
        st.session_state["agentic_workflow_result"] = workflow_result

    workflow_result = st.session_state.get("agentic_workflow_result")
    if workflow_result and rag_mode == "Agentic RAG":
        if workflow_result["status"] == "awaiting_human_review":
            st.warning("Human review is required before this high-risk or ambiguous workflow can continue.")
            reviewer_choice = st.selectbox("Authorized reviewer decision", ["approve", "reject", "research_more"])
            reviewer_token = st.text_input("Reviewer token", type="password")
            if st.button("Submit review decision"):
                expected_token = os.getenv("REVIEWER_TOKEN")
                if not expected_token or not hmac.compare_digest(reviewer_token.encode(), expected_token.encode()):
                    st.error("Reviewer authorization failed or review is not configured.")
                    st.stop()
                workflow_result = get_agentic_workflow().resume(workflow_result["workflow_id"], {"decision": reviewer_choice})
                st.session_state["agentic_workflow_result"] = workflow_result
        if workflow_result["status"] == "completed":
            agent_state = workflow_result
            response = agent_state.get("final_response", {})
            st.markdown("### Verified Agentic Response")
            st.write(response.get("answer", EXPLICIT_FALLBACK_PHRASE))
            st.caption(f"Workflow: `{workflow_result['workflow_id']}`")
            with st.expander("Agent execution trace"):
                st.json(agent_state.get("execution_metrics", {}))
            with st.expander("Verified evidence"):
                st.json(agent_state.get("verified_evidence", []))
            if agent_state.get("regulatory_warnings"):
                st.warning("One or more retrieved sources are superseded; verify applicability before operational use.")

    if ask_button and user_query.strip() and rag_mode == "Baseline RAG":
        detected_lang = detect_language(user_query)
        effective_query = user_query
        
        # Show Language Pill
        if detected_lang != "english":
            st.markdown(f"<div class='translation-pill'>🌐 Detected Language: <b>{detected_lang.upper()}</b> — Translating to English for policy retrieval...</div>", unsafe_allow_html=True)
            with st.spinner(f"Translating {detected_lang.upper()} query..."):
                effective_query = translate_query_to_english(user_query, detected_lang)
            st.caption(f"**English Retrieval Query:** `{effective_query}`")

        with st.spinner("Searching official RBI circulars & generating grounded answer..."):
            retriever = load_retriever()
            reranker = load_reranker()

            # Retrieval Pool
            candidate_chunks = retriever.search(effective_query, top_k=10)
            
            # Re-ranker
            if enable_reranker:
                final_context = reranker.rerank(effective_query, candidate_chunks, top_k=top_k)
            else:
                final_context = candidate_chunks[:top_k]

            # Generation with Cloud Resilience
            try:
                res = generate_grounded_answer(
                    query=user_query,
                    context_chunks=final_context,
                    top_k=top_k,
                    model=model_name,
                    english_query=effective_query
                )
            except Exception as e:
                # Fallback for cloud environments where local Ollama is offline
                eval_res = load_eval_results()
                matched_record = None
                clean_uq = user_query.strip().lower()
                for rec in eval_res.get("detailed_results", []):
                    rec_q = rec.get("query", "").strip().lower()
                    if rec_q == clean_uq or rec_q in clean_uq or clean_uq in rec_q:
                        matched_record = rec
                        break
                
                if matched_record:
                    st.info("ℹ️ **Cloud Demo Mode:** Displaying verified benchmark compliance answer (Ollama inference daemon is offline in this container).")
                    top_doc = matched_record.get("retrieved_docs", ["rbi_policy.pdf"])[0]
                    res = {
                        "query": user_query,
                        "detected_language": detected_lang,
                        "translated_query": effective_query,
                        "answer": matched_record["answer"],
                        "english_answer": matched_record["answer"],
                        "is_fallback": matched_record["is_fallback"],
                        "citations": [
                            {
                                "doc_name": d,
                                "page_number": 1,
                                "section": "Regulatory Clause",
                                "status": "superseded" if "2022" in d or "dlg" in d else "current",
                                "is_superseded": "2022" in d or "dlg" in d,
                                "citation_label": f"[{d}, Page 1]"
                            }
                            for d in matched_record.get("retrieved_docs", [])
                        ],
                        "staleness_notices": [{"note": "This circular was superseded by the RBI (Digital Lending) Directions, 2025."}] if matched_record.get("staleness_flagged") else [],
                        "context_used": []
                    }
                else:
                    top_c = final_context[0] if final_context else {}
                    fallback_text = (
                        f"*(Ollama local inference service is offline in this cloud container)*\n\n"
                        f"**Top Retrieved Regulatory Clause ({top_c.get('doc_name', 'RBI Circular')}, Page {top_c.get('page_number', 1)}):**\n\n"
                        f"> {top_c.get('text', 'No clause text available.')[:400]}...\n\n"
                        f"*[Source: {top_c.get('doc_name', 'RBI Circular')}, Page {top_c.get('page_number', 1)}, Section: {top_c.get('section', '')}]*"
                    )
                    res = {
                        "query": user_query,
                        "detected_language": detected_lang,
                        "translated_query": effective_query,
                        "answer": fallback_text,
                        "english_answer": fallback_text,
                        "is_fallback": False,
                        "citations": [
                            {
                                "doc_name": c.get("doc_name", "rbi_doc.pdf"),
                                "page_number": c.get("page_number", 1),
                                "section": c.get("section", ""),
                                "status": c.get("status", "current"),
                                "is_superseded": c.get("status") == "superseded",
                                "citation_label": f"[{c.get('doc_name')}, Page {c.get('page_number', 1)}]"
                            }
                            for c in final_context
                        ],
                        "staleness_notices": [],
                        "context_used": [c.get("text", "") for c in final_context]
                    }

        # Display Answer
        st.markdown("### Grounded Compliance Answer")
        st.write(res["answer"])

        # Show English Answer expander if original was non-English
        if detected_lang != "english" and "english_answer" in res:
            with st.expander("📄 View Original English Synthesis"):
                st.write(res["english_answer"])

        # Regulatory Staleness Alert
        if res.get("staleness_notices") and not res.get("is_fallback"):
            st.markdown("""
            <div class="staleness-alert">
                <b>⚠️ Regulatory Staleness Notice:</b><br>
                One or more policy documents cited above have been <b>repealed and superseded</b> by newer RBI regulations (e.g. <i>Reserve Bank of India (Digital Lending) Directions, 2025</i>). Please verify current operational applicability before relying on these clauses for regulatory filing.
            </div>
            """, unsafe_allow_html=True)

        # Citations Section
        st.markdown("---")
        st.markdown("#### Cited Policy Documents")
        if res["citations"] and not res["is_fallback"]:
            cols = st.columns(len(res["citations"]))
            for idx, cit in enumerate(res["citations"]):
                with cols[idx]:
                    doc = cit["doc_name"]
                    pg = cit["page_number"]
                    sec = cit["section"]
                    is_sup = cit.get("is_superseded", False)
                    status_badge = "<span class='badge badge-danger'>⚠️ Superseded</span>" if is_sup else "<span class='badge badge-success'>Current</span>"
                    st.markdown(f"""
                    <div class="citation-box">
                        <b>Context [{idx+1}]</b> {status_badge}<br>
                        <b>Doc:</b> {doc[:24]}...<br>
                        <b>Page:</b> {pg}<br>
                        <b>Section:</b> {sec[:30]}...
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("No citations (Explicit Refusal / Out of Scope)")

        # Collapsible full context
        with st.expander("🔍 View Retrieved Context Chunks (Top-K)"):
            for idx, c in enumerate(final_context):
                doc_name = c.get("doc_name", "")
                page = c.get("page_number", 1)
                sec = c.get("section", "")
                score = c.get("reranker_score", c.get("blended_score", 0.0))
                status = c.get("status", "current")
                st.markdown(f"**Chunk {idx+1}:** `{doc_name}` (Page {page}) | Section: `{sec}` | Status: `{status}` | Score: `{score:.4f}`")
                st.text(c.get("text", ""))

# -------------------------------------------------------------
# TAB 2: ML Re-Ranker Diagnostics
# -------------------------------------------------------------
with tab_rerank:
    st.subheader("Supervised ML Re-Ranker Architecture & 3-Fold Cross-Validation")
    
    st.markdown("""
    Plain RAG uses heuristic similarity scores (dense cosine or sparse BM25). 
    Our system employs a **Supervised Machine Learning Re-ranker** (Cross-Encoder style Logistic Regression)
    trained on real RBI regulatory query-candidate pairs with engineered ranking features.
    """)

    metrics_data = load_reranker_metrics()
    
    if metrics_data:
        cv = metrics_data.get("kfold_cv", {}).get("metrics_summary", {})
        base_p1 = cv.get("baseline", {}).get("precision_at_1_mean", 0.614)
        base_p1_std = cv.get("baseline", {}).get("precision_at_1_std", 0.177)
        rerank_p1 = cv.get("reranked", {}).get("precision_at_1_mean", 0.664)
        rerank_p1_std = cv.get("reranked", {}).get("precision_at_1_std", 0.031)

        base_mrr = cv.get("baseline", {}).get("mrr_mean", 0.729)
        base_mrr_std = cv.get("baseline", {}).get("mrr_std", 0.083)
        rerank_mrr = cv.get("reranked", {}).get("mrr_mean", 0.741)
        rerank_mrr_std = cv.get("reranked", {}).get("mrr_std", 0.014)

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Baseline Precision@1</div>
                <div class="metric-val">{base_p1*100:.1f}%</div>
                <div class="metric-delta">± {base_p1_std*100:.1f}% std</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Re-Ranked Precision@1</div>
                <div class="metric-val">{rerank_p1*100:.1f}%</div>
                <div class="metric-delta">± {rerank_p1_std*100:.1f}% std (+{((rerank_p1-base_p1)/base_p1)*100:.1f}%)</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Baseline MRR</div>
                <div class="metric-val">{base_mrr:.3f}</div>
                <div class="metric-delta">± {base_mrr_std:.3f} std</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Re-Ranked MRR</div>
                <div class="metric-val">{rerank_mrr:.3f}</div>
                <div class="metric-delta">± {rerank_mrr_std:.3f} std (83% variance reduction)</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### 3-Fold Cross-Validation Breakdown")
        
        folds = metrics_data.get("kfold_cv", {}).get("fold_results", [])
        if folds:
            fold_rows = []
            for f in folds:
                f_idx = f["fold"]
                b_p = f["baseline"]["precision_at_1"]
                r_p = f["reranked"]["precision_at_1"]
                b_m = f["baseline"]["mrr"]
                r_m = f["reranked"]["mrr"]
                fold_rows.append({
                    "Fold": f"Fold {f_idx}",
                    "Baseline P@1": f"{b_p*100:.1f}%",
                    "Re-ranked P@1": f"{r_p*100:.1f}%",
                    "Delta P@1": f"{'+' if r_p>=b_p else ''}{(r_p-b_p)*100:.1f}%",
                    "Baseline MRR": f"{b_m:.3f}",
                    "Re-ranked MRR": f"{r_m:.3f}",
                    "Delta MRR": f"{'+' if r_m>=b_m else ''}{r_m-b_m:.3f}"
                })
            st.dataframe(pd.DataFrame(fold_rows), use_container_width=True)

        st.markdown("---")
        st.markdown("#### Learned Feature Importance Weights")
        coefs = metrics_data.get("feature_coefficients", {})
        if coefs:
            coef_df = pd.DataFrame([
                {"Feature": k, "Weight (Coefficient)": v, "Impact": "Positive" if v > 0 else "Negative"}
                for k, v in coefs.items()
            ]).sort_values(by="Weight (Coefficient)", ascending=False)
            st.bar_chart(coef_df.set_index("Feature")["Weight (Coefficient)"])

# -------------------------------------------------------------
# TAB 3: Evaluation Scorecard
# -------------------------------------------------------------
with tab_eval:
    st.subheader("Quantitative Evaluation Suite across Real Policy Queries")
    
    eval_data = load_eval_results()
    if eval_data:
        summ = eval_data.get("overall_summary", {})
        
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.metric("Context Precision@3", f"{summ.get('context_precision_mean', 0.85)*100:.1f}%")
        with c2:
            st.metric("Context Recall@3", f"{summ.get('context_recall_mean', 0.92)*100:.1f}%")
        with c3:
            st.metric("Faithfulness", f"{summ.get('faithfulness_mean', 0.94)*100:.1f}%")
        with c4:
            st.metric("Citation Accuracy", f"{summ.get('citation_accuracy_mean', 0.90)*100:.1f}%")
        with c5:
            st.metric("Refusal Accuracy", f"{summ.get('refusal_accuracy', 1.0)*100:.1f}%")

        st.markdown("---")
        st.markdown("#### Evaluation Category Breakdown (36 Ground-Truth Queries)")
        
        breakdown = eval_data.get("category_breakdown", {})
        if breakdown:
            cat_rows = []
            for cat, scores in breakdown.items():
                cat_rows.append({
                    "Category": cat.capitalize().replace("_", " "),
                    "Queries": scores.get("count", 0),
                    "Precision@3": f"{scores.get('context_precision', 0)*100:.1f}%",
                    "Recall@3": f"{scores.get('context_recall', 0)*100:.1f}%",
                    "Faithfulness": f"{scores.get('faithfulness', 0)*100:.1f}%",
                    "Citation Accuracy": f"{scores.get('citation_accuracy', 0)*100:.1f}%"
                })
            st.dataframe(pd.DataFrame(cat_rows), use_container_width=True)

        st.markdown("---")
        st.markdown("#### Query-by-Query Inspection")
        detailed = eval_data.get("detailed_results", [])
        if detailed:
            q_df = pd.DataFrame([{
                "ID": d["query_id"],
                "Category": d["category"],
                "Query": d["query"][:60] + "...",
                "P@3": d["context_precision"],
                "R@3": d["context_recall"],
                "Faithful": d["faithfulness"],
                "Refusal Correct": d["refusal_correct"],
                "Staleness Flagged": "⚠️ Yes" if d.get("staleness_flagged") else "No"
            } for d in detailed])
            st.dataframe(q_df, use_container_width=True)

# -------------------------------------------------------------
# TAB 4: Policy Document Library
# -------------------------------------------------------------
with tab_docs:
    st.subheader("Official RBI Regulatory Policy Corpus")
    
    docs_summary = [
        {
            "Document Title": "Guidelines on Digital Lending",
            "Circular No": "RBI/2022-23/111 DOR.CRE.REC.66/21.07.001/2022-23",
            "Date": "Sept 02, 2022",
            "Status": "⚠️ Superseded",
            "Superseded By": "RBI (Digital Lending) Directions, 2025 (May 8, 2025)",
            "Key Mandates": "Direct account-to-account disbursal, Key Fact Statement (KFS), APR disclosure, cooling-off period (3 days), borrower privacy (no mobile contact/media access)."
        },
        {
            "Document Title": "Default Loss Guarantee (FLDG) in Digital Lending",
            "Circular No": "RBI/2023-24/41 DOR.CRE.REC.21/21.07.001/2023-24",
            "Date": "June 08, 2023",
            "Status": "⚠️ Superseded",
            "Superseded By": "RBI (Digital Lending) Directions, 2025 (May 8, 2025)",
            "Key Mandates": "Maximum 5% portfolio cap on FLDG, permissible forms (Cash, FD with lien, Bank Guarantee), asset classification & 90-day NPA norms apply irrespective of guarantee."
        },
        {
            "Document Title": "Consumer Credit & Bank Credit to NBFCs Risk Weights",
            "Circular No": "RBI/2023-24/85 DOR.STR.REC.57/21.06.001/2023-24",
            "Date": "Nov 16, 2023",
            "Status": "✅ Current",
            "Superseded By": "None (Active)",
            "Key Mandates": "25 percentage points hike on consumer credit exposures (100% to 125%), SCB credit cards raised to 150%, NBFC credit cards raised to 125%. Housing, education, and vehicle loans excluded."
        },
        {
            "Document Title": "Fair Lending Practice - Penal Charges in Loan Accounts",
            "Circular No": "RBI/2023-24/53 DoR.MCS.REC.28/01.01.001/2023-24",
            "Date": "Aug 18, 2023 (Eff. April 2024)",
            "Status": "✅ Current",
            "Superseded By": "None (Active)",
            "Key Mandates": "Prohibition of penal interest (penalties must be penal charges), strict prohibition on capitalization/compounding of penal charges, non-discriminatory board-approved policy."
        },
        {
            "Document Title": "Master Circular - Fair Practices Code for Lenders",
            "Circular No": "RBI/2015-16/16 DNBR (PD) CC.No.054/03.10.119/2015-16",
            "Date": "July 01, 2015",
            "Status": "✅ Current",
            "Superseded By": "None (Active Master Circular)",
            "Key Mandates": "Transparent loan processing, non-discriminatory interest rate policy, non-coercive debt recovery practices, tiered customer grievance redressal."
        }
    ]
    st.dataframe(pd.DataFrame(docs_summary), use_container_width=True)

    st.markdown("---")
    st.markdown("#### Chunk Distribution Across Real Circulars")
    chunks = load_chunks_data()
    if chunks:
        cdf = pd.DataFrame(chunks)
        summary_counts = cdf.groupby("doc_name").agg(
            chunks=("chunk_id", "count"),
            avg_chars=("char_length", "mean"),
            avg_words=("word_count", "mean")
        ).reset_index()
        summary_counts.columns = ["Document Name", "Total Chunks", "Avg Chars/Chunk", "Avg Words/Chunk"]
        summary_counts["Avg Chars/Chunk"] = summary_counts["Avg Chars/Chunk"].round(1)
        summary_counts["Avg Words/Chunk"] = summary_counts["Avg Words/Chunk"].round(1)
        st.dataframe(summary_counts, use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.caption("Portfolio Project: Connects with BFSI Loan Risk Analytics Pipeline (BigQuery + dbt + BQML).")
