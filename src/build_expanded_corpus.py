"""Build the isolated V2 corpus from the verified official RBI snapshots."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pymupdf

from src.chunking import split_text_into_chunks
from src.embeddings import EMBEDDING_DIM, EMBEDDING_MODEL, get_embeddings_batch

OUTPUT = Path("data/expanded_v2")
INVENTORY = Path("docs/rbi_successor_sources.json")
PAGES = {
    # Physical PDF pages for the covered material in each pinned edition.
    "154": (range(18, 32), "Digital lending"),
    "347": (range(14, 29), "Digital lending"),
    "151": (range(112, 115), "Consumer credit risk weights"),
    "345": (range(21, 24), "Consumer credit risk weights"),
    "170": (range(98, 104), "Responsible lending conduct"),
    "362": (range(7, 17), "Fair practices and responsible lending"),
}
LEGACY_TOPICS = {
    "rbi_digital_lending_guidelines_2022.pdf": ("2025-05-08", "154", "347"),
    "rbi_default_loss_guarantee_dlg_2023.pdf": ("2025-05-08", "154", "347"),
    "rbi_consumer_credit_risk_weights_2023.pdf": ("2025-11-28", "151", "345"),
    "rbi_penal_charges_in_loan_accounts_2023.pdf": ("2025-11-28", "170", "362"),
    "rbi_fair_practices_code_lenders.pdf": ("2025-11-28", "362"),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    manifest = json.loads(INVENTORY.read_text(encoding="utf-8"))
    original_path = Path("data/chunks.json")
    original_vectors = Path("data/vector_embeddings.npy")
    if (sha256(original_path) != manifest["original_corpus_sha256"]
            or sha256(Path("data/vector_metadata.json")) != manifest["original_corpus_sha256"]
            or sha256(original_vectors) != "04a2055dffa6ac3abd31970dbd9750a2a20bf82685a9a830f65cff19724f0ce6"):
        raise ValueError("Original chunks or embeddings differ from the pinned V1 inputs")
    original = json.loads(original_path.read_text(encoding="utf-8"))
    vectors = np.load(original_vectors, allow_pickle=False)
    next_id = max(c["chunk_id"] for c in original) + 1
    records = manifest["successor_candidates"]
    names = {row["id"].rsplit("/", 1)[-1]: row["snapshot"] for row in records}
    added = []
    for row in records:
        path = Path(manifest["snapshot_directory"]) / row["snapshot"]
        if sha256(path) != row["sha256"] or row["withdrawal_date"] is not None:
            raise ValueError(f"Source failed checksum or withdrawal check: {path}")
        pages, topic = PAGES[row["id"].rsplit("/", 1)[-1]]
        with pymupdf.open(path) as pdf:
            if row.get("pdf_id", row["id"]) not in " ".join(pdf[0].get_text().split()):
                raise ValueError(f"Source identifier did not match: {path}")
            doc_index = 0
            for page_number in pages:
                page = pdf[page_number - 1]
                raw = page.get_text()
                for chunk in split_text_into_chunks(raw, path.name, page_number, chunk_size=1050):
                    # The later consolidated text is verified for this edition. Do
                    # not use it to reconstruct dates earlier than the snapshot.
                    body = chunk["text"].split("\n", 1)[1]
                    chunk.update(
                        text=f"{topic} | {row['entity']}\n{body}",
                        effective_date=row["effective_date_default"],
                        verified_from=row["version_displayed"],
                        entity=row["entity"], status="current",
                        circular_no=row["id"], source_url=row["pdf_url"],
                        source_sha256=row["sha256"], chunk_id=next_id, chunk_index=doc_index,
                    )
                    chunk["char_length"] = len(chunk["text"])
                    chunk["word_count"] = len(chunk["text"].split())
                    added.append(chunk)
                    next_id += 1
                    doc_index += 1
    derived_original = []
    for c in original:
        end, *successors = LEGACY_TOPICS[c["doc_name"]]
        derived_original.append(c | {"status": "superseded", "withdrawal_date": end,
                                     "successor_docs": [names[s] for s in successors]})
    if vectors.shape != (len(original), EMBEDDING_DIM):
        raise ValueError("Original embeddings and metadata do not align")
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite corpus version {OUTPUT}")
    extra_vectors = np.asarray(get_embeddings_batch([c["text"] for c in added]), dtype=np.float32)
    if extra_vectors.shape != (len(added), EMBEDDING_DIM) or not np.isfinite(extra_vectors).all():
        raise ValueError("Expanded embeddings and metadata do not align")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    corpus = derived_original + added
    payload = json.dumps(corpus, ensure_ascii=False, indent=2)
    for filename in ("chunks.json", "vector_metadata.json"):
        (OUTPUT / filename).write_text(payload, encoding="utf-8")
    np.save(OUTPUT / "vector_embeddings.npy", np.concatenate((vectors, extra_vectors)), allow_pickle=False)
    (OUTPUT / "manifest.json").write_text(json.dumps({
        "version": "expanded_v2", "corpus_sha256": sha256(OUTPUT / "chunks.json"),
        "original_sha256": manifest["original_corpus_sha256"], "embedding_model": EMBEDDING_MODEL,
        "original_chunks": len(original), "successor_chunks": len(added),
        "sources": [{**r, "physical_pdf_pages": list(PAGES[r["id"].rsplit("/", 1)[-1]][0])} for r in records],
        "scope": "Pinned excerpts for commercial banks and NBFCs. Separate historic editions and provisions outside these pages are not covered.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(corpus)} chunks ({len(added)} successor chunks) to {OUTPUT}")


if __name__ == "__main__":
    build()
