"""
Chunking engine for authentic RBI Loan Policy documents.
Implements context-aware sliding window chunking with hierarchical boundary detection
and contextual metadata prepending (including staleness/superseded versioning).
"""

import os
import re
import json
from typing import List, Dict, Any
import pymupdf

DOC_METADATA = {
    "rbi_digital_lending_guidelines_2022.pdf": {
        "title": "Guidelines on Digital Lending",
        "circular_no": "RBI/2022-23/111 DOR.CRE.REC.66/21.07.001/2022-23",
        "effective_date": "2022-09-02",
        "status": "superseded",
        "superseded_by": "Reserve Bank of India (Digital Lending) Directions, 2025 (May 8, 2025)"
    },
    "rbi_default_loss_guarantee_dlg_2023.pdf": {
        "title": "Guidelines on Default Loss Guarantee (DLG) in Digital Lending",
        "circular_no": "RBI/2023-24/41 DOR.CRE.REC.21/21.07.001/2023-24",
        "effective_date": "2023-06-08",
        "status": "superseded",
        "superseded_by": "Reserve Bank of India (Digital Lending) Directions, 2025 (May 8, 2025)"
    },
    "rbi_consumer_credit_risk_weights_2023.pdf": {
        "title": "Regulatory measures towards consumer credit and bank credit to NBFCs",
        "circular_no": "RBI/2023-24/85 DOR.STR.REC.57/21.06.001/2023-24",
        "effective_date": "2023-11-16",
        "status": "current",
        "superseded_by": None
    },
    "rbi_penal_charges_in_loan_accounts_2023.pdf": {
        "title": "Fair Lending Practice - Penal Charges in Loan Accounts",
        "circular_no": "RBI/2023-24/53 DoR.MCS.REC.28/01.01.001/2023-24",
        "effective_date": "2024-04-01",
        "status": "current",
        "superseded_by": None
    },
    "rbi_fair_practices_code_lenders.pdf": {
        "title": "Master Circular - Fair Practices Code",
        "circular_no": "RBI/2015-16/16 DNBR (PD) CC.No.054/03.10.119/2015-16",
        "effective_date": "2015-07-01",
        "status": "current",
        "superseded_by": None
    }
}

DEFAULT_CHUNK_SIZE = 600
DEFAULT_CHUNK_OVERLAP = 100

def extract_text_from_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    doc = pymupdf.open(pdf_path)
    pages = []
    doc_name = os.path.basename(pdf_path)
    for idx in range(len(doc)):
        text = doc[idx].get_text("text")
        cleaned = re.sub(r'[ \t]+', ' ', text)
        cleaned = re.sub(r'\n\s*\n', '\n\n', cleaned).strip()
        pages.append({
            "doc_name": doc_name,
            "page_number": idx + 1,
            "text": cleaned
        })
    return pages

def split_text_into_chunks(
    text: str,
    doc_name: str,
    page_number: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP
) -> List[Dict[str, Any]]:
    chunks = []
    meta = DOC_METADATA.get(doc_name, {
        "status": "current",
        "superseded_by": None,
        "effective_date": "2023-01-01",
        "circular_no": "RBI"
    })
    status = meta["status"]
    
    section_pattern = r'(?=(?:Section\s+\d+|Para(?:graph)?\s+\d+|\b\d+\.\d*\s+[A-Z]|\b[A-Z]\.\s+[A-Z]))'
    section_blocks = re.split(section_pattern, text)
    
    for block in section_blocks:
        block = block.strip()
        if not block:
            continue
            
        heading_match = re.search(r'^(?:Section\s+\d+[^:\n]*:?|Para(?:graph)?\s+\d+[^:\n]*:?|\b\d+\.\d*\s+[^\n]+|\b[A-Z]\.\s+[^\n]+)', block)
        if heading_match and len(heading_match.group(0)) < 120:
            current_sec = heading_match.group(0).strip()
            content = block[heading_match.end():].strip()
        else:
            current_sec = "Regulatory Framework / Clause"
            content = block
            
        if not content:
            continue
            
        sentences = re.split(r'(?<=[.!?])\s+', content)
        curr = ""
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            test_c = (curr + " " + s).strip() if curr else s
            if len(test_c) > chunk_size and len(curr) >= (chunk_size // 3):
                header = f"[{doc_name} | Page {page_number} | {current_sec} | Status: {status}]\n"
                full_c = header + curr.strip()
                chunks.append({
                    "doc_name": doc_name,
                    "page_number": page_number,
                    "section": current_sec,
                    "status": status,
                    "superseded_by": meta["superseded_by"],
                    "effective_date": meta["effective_date"],
                    "circular_no": meta["circular_no"],
                    "text": full_c,
                    "char_length": len(full_c),
                    "word_count": len(full_c.split())
                })
                overlap_text = curr[-overlap:] if len(curr) > overlap else ""
                curr = (overlap_text + " " + s).strip()
            else:
                curr = test_c
                
        if curr.strip():
            header = f"[{doc_name} | Page {page_number} | {current_sec} | Status: {status}]\n"
            full_c = header + curr.strip()
            chunks.append({
                "doc_name": doc_name,
                "page_number": page_number,
                "section": current_sec,
                "status": status,
                "superseded_by": meta["superseded_by"],
                "effective_date": meta["effective_date"],
                "circular_no": meta["circular_no"],
                "text": full_c,
                "char_length": len(full_c),
                "word_count": len(full_c.split())
            })
            
    return chunks

def process_all_documents(
    pdf_dir: str = "data/raw_pdfs",
    output_json: str = "data/chunks.json",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP
) -> List[Dict[str, Any]]:
    all_chunks = []
    chunk_id = 0
    pdf_files = sorted([f for f in os.listdir(pdf_dir) if f.endswith(".pdf")])
    print(f"[*] Processing {len(pdf_files)} policy PDFs with chunk_size={chunk_size}, overlap={overlap}...")
    
    for filename in pdf_files:
        filepath = os.path.join(pdf_dir, filename)
        pages = extract_text_from_pdf(filepath)
        doc_chunks = []
        for p in pages:
            page_chunks = split_text_into_chunks(
                p["text"],
                doc_name=filename,
                page_number=p["page_number"],
                chunk_size=chunk_size,
                overlap=overlap
            )
            for c in page_chunks:
                c["chunk_id"] = chunk_id
                c["chunk_index"] = len(doc_chunks)
                chunk_id += 1
                doc_chunks.append(c)
                
        print(f" [CHUNKED] {filename}: {len(pages)} page(s) -> {len(doc_chunks)} chunks")
        all_chunks.extend(doc_chunks)
        
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)
        
    print(f"[OK] Total chunks created: {len(all_chunks)}. Saved to '{output_json}'.")
    return all_chunks

if __name__ == "__main__":
    process_all_documents()