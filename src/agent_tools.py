"""Typed, allow-listed tools for the agentic regulatory workflow.

The tools deliberately expose only the project's local RBI corpus.  They do
not provide shell, SQL, or network execution to the workflow.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from src.retrieval import HybridRetriever
from src.reranker import MLReranker

LOGGER = logging.getLogger("loan_policy.agent_tools")
DATA_PATH = Path("data/chunks.json")


class ToolError(BaseModel):
    code: str
    message: str


class ToolResult(BaseModel):
    tool_name: str
    duration_ms: float
    data: Any = None
    error: Optional[ToolError] = None


class SearchInput(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=8, ge=1, le=20)
    document: Optional[str] = None
    status: Optional[Literal["current", "superseded"]] = None

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        return value.strip()


class MetadataInput(BaseModel):
    document: str = Field(min_length=3, max_length=300)


class RelatedClausesInput(SearchInput):
    related_to: str = Field(min_length=2, max_length=300)


class CompareVersionsInput(BaseModel):
    document: str = Field(min_length=3, max_length=300)
    compared_with: Optional[str] = Field(default=None, max_length=300)


class CitationInput(BaseModel):
    citations: list[dict[str, Any]] = Field(default_factory=list)
    evidence: list[dict[str, Any]] = Field(default_factory=list)


class RegulatoryTools:
    """Small tool facade around the existing hybrid retrieval and re-ranker."""

    def __init__(self, retriever: Optional[HybridRetriever] = None, reranker: Optional[MLReranker] = None):
        self.retriever = retriever or HybridRetriever()
        self.reranker = reranker or MLReranker()
        self._chunks = self.retriever.chunks

    def _execute(self, name: str, callback):
        started = time.perf_counter()
        try:
            data = callback()
            result = ToolResult(tool_name=name, duration_ms=round((time.perf_counter() - started) * 1000, 2), data=data)
            LOGGER.info("agent_tool=%s duration_ms=%s status=ok", name, result.duration_ms)
            return result.model_dump()
        except Exception as exc:  # tools must return structured, non-sensitive failures
            result = ToolResult(
                tool_name=name,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
                error=ToolError(code="tool_execution_failed", message="The regulatory corpus tool could not complete."),
            )
            LOGGER.warning("agent_tool=%s duration_ms=%s status=error error=%s", name, result.duration_ms, type(exc).__name__)
            return result.model_dump()

    @staticmethod
    def _filter(items: list[dict[str, Any]], document: Optional[str], status: Optional[str]) -> list[dict[str, Any]]:
        return [
            item for item in items
            if (not document or item.get("doc_name") == document)
            and (not status or item.get("status") == status)
        ]

    def search_regulatory_documents(self, payload: SearchInput) -> dict[str, Any]:
        def run():
            # Request a wider pool before metadata filtering to avoid returning too few clauses.
            options = {"filter_doc": payload.document} if payload.document else {}
            candidates = self.retriever.search(payload.query, top_k=min(payload.top_k * 3, 20), **options)
            candidates = self._filter(candidates, payload.document, payload.status)
            ranked = self.reranker.rerank(payload.query, candidates, top_k=payload.top_k) if candidates else []
            return ranked or candidates[:payload.top_k]
        return self._execute("search_regulatory_documents", run)

    def get_document_metadata(self, payload: MetadataInput) -> dict[str, Any]:
        def run():
            matching = [item for item in self._chunks if item.get("doc_name") == payload.document]
            if not matching:
                return None
            first = matching[0]
            return {
                "doc_name": first.get("doc_name"), "circular_no": first.get("circular_no"),
                "effective_date": first.get("effective_date"), "status": first.get("status", "current"),
                "superseded_by": first.get("superseded_by"), "chunk_count": len(matching),
            }
        return self._execute("get_document_metadata", run)

    def check_regulatory_status(self, payload: MetadataInput) -> dict[str, Any]:
        def run():
            matching = [item for item in self._chunks if item.get("doc_name") == payload.document]
            if not matching:
                return None
            item = matching[0]
            return {"doc_name": payload.document, "status": item.get("status", "current"),
                    "effective_date": item.get("effective_date"), "superseded_by": item.get("superseded_by")}
        return self._execute("check_regulatory_status", run)

    def retrieve_related_clauses(self, payload: RelatedClausesInput) -> dict[str, Any]:
        query = f"{payload.query} {payload.related_to}".strip()
        return self.search_regulatory_documents(SearchInput(query=query, top_k=payload.top_k, document=payload.document, status=payload.status)) | {"tool_name": "retrieve_related_clauses"}

    def compare_regulatory_versions(self, payload: CompareVersionsInput) -> dict[str, Any]:
        def run():
            docs = [payload.document] + ([payload.compared_with] if payload.compared_with else [])
            items = []
            for document in docs:
                found = [c for c in self._chunks if c.get("doc_name") == document]
                if found:
                    c = found[0]
                    items.append({"doc_name": document, "status": c.get("status"), "effective_date": c.get("effective_date"), "superseded_by": c.get("superseded_by")})
            return items
        return self._execute("compare_regulatory_versions", run)

    def validate_citations(self, payload: CitationInput) -> dict[str, Any]:
        def run():
            valid_sources = {(str(c.get("doc_name")), int(c.get("page_number", 1))) for c in payload.evidence}
            validated, invalid = [], []
            for citation in payload.citations:
                key = (str(citation.get("doc_name")), int(citation.get("page_number", 1)))
                (validated if key in valid_sources else invalid).append(citation)
            return {"validated": validated, "invalid": invalid, "is_valid": not invalid and bool(validated)}
        return self._execute("validate_citations", run)
