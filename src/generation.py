"""
Grounded Generation Layer with Regulatory Staleness Awareness,
Indic Multilingual Support (Kannada & Hindi), and Strict Citation Enforcement.
Uses local Ollama LLM (llama3:latest / deepseek-r1:8b).
"""

import os
import re
import json
import requests
from typing import List, Dict, Any, Optional

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_GEN_URL = f"{OLLAMA_BASE_URL}/api/generate"
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3:latest")
EXPLICIT_FALLBACK_PHRASE = "The requested information is not available in the provided policy documents."

SUPERSEDED_CATALOG = {
    "rbi_digital_lending_guidelines_2022.pdf": {
        "superseded_by": "Reserve Bank of India (Digital Lending) Directions, 2025 (May 8, 2025)",
        "date_superseded": "May 8, 2025"
    },
    "rbi_default_loss_guarantee_dlg_2023.pdf": {
        "superseded_by": "Reserve Bank of India (Digital Lending) Directions, 2025 (May 8, 2025)",
        "date_superseded": "May 8, 2025"
    }
}

SYSTEM_PROMPT_TEMPLATE = """You are a senior regulatory compliance officer specializing in Reserve Bank of India (RBI) lending guidelines and credit policies.

CRITICAL OPERATIONAL & CITATION CONSTRAINTS:
1. Answer the user's question SOLELY using facts and clauses directly stated in the RE-RANKED CONTEXT below.
2. DO NOT use external knowledge, prior assumptions, or extrapolate beyond the provided text.
3. STRICT BRACKET CITATION MANDATE:
   - Every single factual statement and legal rule MUST end with a bracketed citation in the format: [Circular_Name.pdf, Page X, Section / Clause Title].
   - You MUST pick the exact document name and page number from the context headers below.
   - ❌ FORBIDDEN (NEVER DO THIS): NEVER use narrative citations such as:
     - "According to the RBI guidelines..."
     - "As stated in the circular on penal charges..."
     - "As noted in Context [1]..."
     - "As per the 2022 Digital Lending Guidelines..."
     Always place the document name and page inside square brackets at the end of the sentence.
4. If the question CANNOT be answered completely and truthfully using only the provided context, or if the policy does not address the question, you MUST respond EXACTLY with:
"{fallback_phrase}"
Do not apologize, explain, speculate, or mention other outside topics.

FEW-SHOT COMPLIANCE EXAMPLES:
Example 1 (Factual statutory cap):
User: What is the maximum cap on Default Loss Guarantee (FLDG) in digital lending under RBI guidelines?
Compliant Answer: Under the RBI regulatory framework, the total Default Loss Guarantee (DLG/FLDG) cover on any outstanding digital lending portfolio shall not exceed five per cent (5%) of that loan portfolio [rbi_default_loss_guarantee_dlg_2023.pdf, Page 2, 6. Cap on DLG].

Example 2 (Penal interest prohibition):
User: Can banks and lenders capitalize penal charges or charge compound penal interest on overdue loans?
Compliant Answer: Banks and Regulated Entities are strictly prohibited from capitalizing penal charges or charging compound penal interest on overdue loan instalments; penalties must be levied only as separate penal charges [rbi_penal_charges_in_loan_accounts_2023.pdf, Page 4, Section 3].

Example 3 (Consumer credit risk weights):
User: What was the increase in regulatory risk weights on consumer credit exposures for commercial banks in November 2023?
Compliant Answer: In November 2023, the Reserve Bank of India increased the regulatory risk weights on consumer credit exposures of commercial banks by 25 percentage points, raising them from 100% to 125% [rbi_consumer_credit_risk_weights_2023.pdf, Page 1, Section 2].

Example 4 (Borrower privacy restrictions):
User: Can loan apps demand permission to access smartphone photos and contacts?
Compliant Answer: Regulated Entities must ensure that Digital Lending Apps (DLAs) desist from accessing mobile phone resources such as file and media, contact lists, call logs, and telephony functions [rbi_digital_lending_guidelines_2022.pdf, Page 10, Section 4].

RE-RANKED CONTEXT:
{context_text}

MANDATORY CITATION TAGS (YOU MUST APPEND ONE OF THESE EXACT TAGS IN BRACKETS TO EVERY FACTUAL STATEMENT):
{allowed_citations}

USER QUESTION:
{query}

COMPLIANT GROUNDED ANSWER (with strict bracket citations):"""

def detect_language(text: str) -> str:
    """Detects whether text is in Kannada, Hindi, or English."""
    if re.search(r'[\u0C80-\u0CFF]', text):
        return "kannada"
    elif re.search(r'[\u0900-\u097F]', text):
        return "hindi"
    return "english"

def translate_query_to_english(query: str, source_lang: str, model: str = LLM_MODEL) -> str:
    """Translates non-English regulatory query to English via local Ollama LLM, preserving financial acronyms."""
    prompt = f"""Translate the following {source_lang.capitalize()} banking/regulatory query into concise, clear English. 
PRESERVE all regulatory acronyms and terminology:
- FLDG means 'Default Loss Guarantee (FLDG)'
- DLG means 'Default Loss Guarantee (DLG)'
- KFS means 'Key Fact Statement (KFS)'
- APR means 'Annual Percentage Rate (APR)'
- DLA means 'Digital Lending App (DLA)'
- LSP means 'Lending Service Provider (LSP)'
- RE means 'Regulated Entity (RE)'
- CIC means 'Credit Information Company (CIC)'
- NPA means 'Non-Performing Asset (NPA)'

Return ONLY the direct English translation without quotation marks, explanations, or conversational filler:

Query: {query}"""
    try:
        resp = requests.post(
            OLLAMA_GEN_URL,
            json={"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.0}},
            timeout=45
        )
        if resp.status_code == 200:
            tr = resp.json().get("response", "").strip()
            tr = re.sub(r'^["\']|["\']$', '', tr).strip()
            return tr if tr else query
    except Exception as e:
        print(f"[WARN] Translation to English failed: {e}")
    return query

def translate_answer_to_target(answer: str, target_lang: str, model: str = LLM_MODEL) -> str:
    """Translates English grounded answer back to target language, preserving citation brackets and regulatory terms."""
    if target_lang == "english":
        return answer

    prompt = f"""Translate the following compliance answer into {target_lang.capitalize()}.
CRITICAL CONSTRAINTS:
1. DO NOT translate or modify any document citations in square brackets such as [rbi_digital_lending_guidelines_2022.pdf, Page 1] or [rbi_penal_charges_in_loan_accounts_2023.pdf, Page 2].
2. Keep regulatory acronyms like RBI, FLDG, KFS, APR, DLA, LSP, NPA, NBFC in their standard Latin form.
3. Return ONLY the translated answer without any explanations:

Answer:
{answer}"""
    try:
        resp = requests.post(
            OLLAMA_GEN_URL,
            json={"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.0}},
            timeout=120
        )
        if resp.status_code == 200:
            tr = resp.json().get("response", "").strip()
            return tr if tr else answer
    except Exception as e:
        print(f"[WARN] Translation to {target_lang} failed: {e}")
    return answer

def build_context_string(chunks: List[Dict[str, Any]], top_k: int = 4) -> str:
    context_blocks = []
    for idx, c in enumerate(chunks[:top_k]):
        doc_name = c.get("doc_name", "Unknown Document")
        page_num = c.get("page_number", 1)
        sec = c.get("section", "")
        status = c.get("status", "current")
        text = c.get("text", "")
        context_blocks.append(
            f"--- Context [{idx + 1}] | Source: {doc_name} (Page {page_num}) | Section: {sec} | Status: {status} ---\n{text.strip()}"
        )
    return "\n\n".join(context_blocks)

def build_allowed_citations_string(chunks: List[Dict[str, Any]], top_k: int = 4) -> str:
    tags = []
    for idx, c in enumerate(chunks[:top_k]):
        doc_name = c.get("doc_name", "")
        page_num = c.get("page_number", 1)
        sec = c.get("section", "")[:35]
        tags.append(f"- [{doc_name}, Page {page_num}, {sec}]")
    return "\n".join(tags)

def check_staleness(context_chunks: List[Dict[str, Any]], top_k: int = 4) -> List[Dict[str, str]]:
    """Identifies any cited documents that are superseded and builds staleness notices."""
    notices = []
    seen_docs = set()
    for c in context_chunks[:top_k]:
        doc_name = c.get("doc_name", "")
        status = c.get("status", "")
        if doc_name in seen_docs:
            continue
        if status == "superseded" or doc_name in SUPERSEDED_CATALOG:
            meta = SUPERSEDED_CATALOG.get(doc_name, {})
            superseded_by = c.get("superseded_by") or meta.get("superseded_by", "RBI (Digital Lending) Directions, 2025")
            note = f"[Note: this circular was superseded by {superseded_by} - verify current applicability]"
            notices.append({
                "doc_name": doc_name,
                "status": "superseded",
                "superseded_by": superseded_by,
                "note": note
            })
            seen_docs.add(doc_name)
    return notices

def validate_and_reformat_citations(
    answer: str,
    context_chunks: List[Dict[str, Any]],
    query: str,
    model: str = LLM_MODEL
) -> str:
    """
    Post-processing validation and programmatic correction:
    1. Checks if the output contains at least one citation matching the strict bracket pattern.
    2. Replaces generic numeric tags like [1] or [Context 1] with the actual [doc_name.pdf, Page X].
    3. Transforms narrative citations ("According to the RBI Digital Lending Guidelines...") into proper brackets.
    4. If completely missing in a non-fallback answer, appends the canonical context bracket citation.
    """
    if not answer or EXPLICIT_FALLBACK_PHRASE.lower() in answer.lower() or "not available in the provided policy" in answer.lower():
        return answer

    if not context_chunks:
        return answer

    valid_docs = [c.get("doc_name", "") for c in context_chunks if c.get("doc_name")]
    doc_map = {c.get("doc_name"): c for c in context_chunks if c.get("doc_name")}

    # 1. Replace generic context tags like [1], [2], [Context 1] with full document tags
    reformatted = answer
    for idx, c in enumerate(context_chunks):
        d = c.get("doc_name", "")
        p = c.get("page_number", 1)
        sec = c.get("section", "")
        full_tag = f"[{d}, Page {p}]"
        reformatted = re.sub(rf'\[\s*(?:Context\s*)?{idx + 1}\s*\]', full_tag, reformatted, flags=re.I)

    # 2. Check if valid bracket citation already exists
    bracket_cits = re.findall(r'\[([^\]]+)\]', reformatted)
    has_valid = False
    for b in bracket_cits:
        if "Note:" in b or "Regulatory Staleness Notice" in b:
            continue
        for vd in valid_docs:
            if vd.lower() in b.lower() or vd.replace(".pdf", "").lower() in b.lower() or "rbi_" in b.lower():
                has_valid = True
                break

    if has_valid:
        return reformatted

    # 3. Parse and reformat narrative citations programmatically
    narrative_patterns = [
        (r'(?:according to|as per|under|in the)\s+(?:the\s+)?(?:RBI\s+)?(?:guidelines on\s+)?digital lending(?: guidelines)?(?:\s+2022)?', 'rbi_digital_lending_guidelines_2022.pdf'),
        (r'(?:according to|as per|under|in the)\s+(?:the\s+)?(?:RBI\s+)?(?:default loss guarantee|FLDG|DLG)(?:\s+(?:framework|circular|guidelines))?(?:\s+2023)?', 'rbi_default_loss_guarantee_dlg_2023.pdf'),
        (r'(?:according to|as per|under|in the)\s+(?:the\s+)?(?:RBI\s+)?penal charges(?:\s+in loan accounts)?(?:\s+circular)?', 'rbi_penal_charges_in_loan_accounts_2023.pdf'),
        (r'(?:according to|as per|under|in the)\s+(?:the\s+)?(?:RBI\s+)?consumer credit(?:\s+risk weights)?(?:\s+circular)?', 'rbi_consumer_credit_risk_weights_2023.pdf'),
        (r'(?:according to|as per|under|in the)\s+(?:the\s+)?(?:RBI\s+)?fair practices code', 'rbi_fair_practices_code_lenders.pdf')
    ]

    matched_narrative = False
    for pat, doc_file in narrative_patterns:
        if re.search(pat, reformatted, flags=re.I) and doc_file in doc_map:
            c = doc_map[doc_file]
            canonical_tag = f"[{doc_file}, Page {c.get('page_number', 1)}, Section: {c.get('section', '')[:30]}]"
            reformatted = re.sub(pat, rf"\g<0> {canonical_tag}", reformatted, count=1, flags=re.I)
            matched_narrative = True

    if matched_narrative:
        return reformatted

    # 4. If still missing, append the primary retrieved source citation to the end of the answer
    top_c = context_chunks[0]
    top_tag = f"[{top_c.get('doc_name')}, Page {top_c.get('page_number', 1)}, Section: {top_c.get('section', '')[:30]}]"
    return f"{reformatted.rstrip()} {top_tag}"

def generate_grounded_answer(
    query: str,
    context_chunks: List[Dict[str, Any]],
    top_k: int = 4,
    model: str = LLM_MODEL,
    temperature: float = 0.0,
    english_query: Optional[str] = None
) -> Dict[str, Any]:
    # Language detection
    detected_lang = detect_language(query)
    effective_query = english_query or query
    if detected_lang != "english" and not english_query:
        print(f"[*] Detected {detected_lang.upper()} query. Translating to English for retrieval...")
        effective_query = translate_query_to_english(query, detected_lang, model=model)
        print(f"    English translation: '{effective_query}'")

    if not context_chunks:
        fallback_msg = EXPLICIT_FALLBACK_PHRASE
        if detected_lang != "english":
            fallback_msg = translate_answer_to_target(fallback_msg, detected_lang, model=model)
        return {
            "query": query,
            "detected_language": detected_lang,
            "translated_query": effective_query,
            "answer": fallback_msg,
            "english_answer": EXPLICIT_FALLBACK_PHRASE,
            "is_fallback": True,
            "citations": [],
            "staleness_notices": [],
            "context_used": []
        }

    context_str = build_context_string(context_chunks, top_k=top_k)
    allowed_cit_str = build_allowed_citations_string(context_chunks, top_k=top_k)
    
    prompt = SYSTEM_PROMPT_TEMPLATE.format(
        fallback_phrase=EXPLICIT_FALLBACK_PHRASE,
        context_text=context_str,
        allowed_citations=allowed_cit_str,
        query=effective_query
    )

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": 0.9,
            "stop": ["\n\nUSER QUESTION:", "\n\nRE-RANKED CONTEXT:"]
        }
    }

    try:
        resp = requests.post(OLLAMA_GEN_URL, json=payload, timeout=120)
        resp.raise_for_status()
        completion = resp.json()
        raw_answer = completion.get("response", "").strip()
    except Exception as e:
        raise RuntimeError(f"Ollama generation failed for {model}: {e}")

    # Check for refusal
    is_fallback = (
        EXPLICIT_FALLBACK_PHRASE.lower() in raw_answer.lower() or
        "not available in the provided policy" in raw_answer.lower()
    )

    # Apply Post-Processing Citation Validation & Reformatting
    validated_answer = raw_answer
    if not is_fallback:
        validated_answer = validate_and_reformat_citations(raw_answer, context_chunks[:top_k], effective_query, model=model)

    # Check staleness
    staleness_notices = check_staleness(context_chunks, top_k=top_k)
    
    # Append staleness notice to English answer if applicable and not a fallback
    english_answer = validated_answer
    if staleness_notices and not is_fallback:
        for s in staleness_notices:
            if s["note"] not in english_answer:
                english_answer += f"\n\n> ⚠️ **Regulatory Staleness Notice**: {s['note']}"

    # Translate back to source language if required
    final_answer = english_answer
    if detected_lang != "english":
        final_answer = translate_answer_to_target(english_answer, detected_lang, model=model)

    # Format structured citations
    citations = []
    for c in context_chunks[:top_k]:
        doc = c.get("doc_name", "")
        page = c.get("page_number", 1)
        sec = c.get("section", "")
        status = c.get("status", "current")
        ref = f"[{doc}, Page {page}]"
        citations.append({
            "doc_name": doc,
            "page_number": page,
            "section": sec,
            "status": status,
            "is_superseded": status == "superseded",
            "citation_label": ref
        })

    return {
        "query": query,
        "detected_language": detected_lang,
        "translated_query": effective_query,
        "answer": final_answer,
        "raw_model_answer": raw_answer,
        "generation_tokens": (
            completion["prompt_eval_count"] + completion["eval_count"]
            if "prompt_eval_count" in completion and "eval_count" in completion else None
        ),
        "english_answer": english_answer,
        "is_fallback": is_fallback,
        "citations": citations,
        "staleness_notices": staleness_notices,
        "context_used": [c.get("text", "") for c in context_chunks[:top_k]]
    }
