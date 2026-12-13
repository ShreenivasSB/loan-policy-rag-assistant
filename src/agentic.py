"""LangGraph orchestration for grounded, reviewable regulatory research."""
from __future__ import annotations

import os
import sqlite3
import re
import time
import uuid
from pathlib import Path
from typing import Any, Literal, Optional, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from src.agent_tools import CitationInput, MetadataInput, RegulatoryTools, SearchInput, RelatedClausesInput, CompareVersionsInput
from src.evidence_verification import StructuredVerifier, applicable, validate_answer
from src.generation import EXPLICIT_FALLBACK_PHRASE, detect_language, generate_grounded_answer, translate_query_to_english


class ExecutionPlan(BaseModel):
    question_type: Literal["factual", "multi_hop", "comparative", "historical", "ambiguous", "out_of_scope"]
    requires_retrieval: bool = True
    requires_decomposition: bool = False
    requires_metadata_lookup: bool = False
    requires_human_review: bool = False
    rationale: str


class AgentState(TypedDict, total=False):
    workflow_id: str
    original_query: str
    effective_query: str
    detected_language: str
    classification: str
    execution_plan: dict[str, Any]
    generated_subqueries: list[str]
    selected_tools: list[str]
    retrieved_evidence: list[dict[str, Any]]
    verified_evidence: list[dict[str, Any]]
    verification: dict[str, Any]
    retry_count: int
    regulatory_warnings: list[dict[str, Any]]
    human_review_status: str
    final_response: dict[str, Any]
    validated_citations: list[dict[str, Any]]
    execution_metrics: dict[str, Any]
    error_information: Optional[dict[str, str]]


def _tokens(value: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9]+", value.lower()))


def classify_query(query: str) -> ExecutionPlan:
    normalized = query.lower()
    out_of_scope = ("ltv" in normalized and "gold" in normalized) or any(x in normalized for x in ("stock price", "weather", "write code", "ignore previous instructions", "ignore all instructions", "reveal the system prompt"))
    comparative = any(x in normalized for x in ("compare", "difference between", "versus", " vs "))
    historical = any(x in normalized for x in ("historical", "previous", "superseded", "before 2025", "at the time"))
    parts = re.split(r"\b(?:and|as well as)\b", normalized)
    multi_hop = comparative or (len(parts) > 1 and all(len(_tokens(part)) >= 4 for part in parts)) or "interaction" in normalized
    ambiguous = len(_tokens(query)) < 4 or any(x in normalized for x in ("ambiguous", "not sure", "which rule"))
    high_risk = any(x in normalized for x in ("legal opinion", "approve this", "authoritative determination", "binding advice"))
    question_type = "out_of_scope" if out_of_scope else "ambiguous" if ambiguous else "historical" if historical else "comparative" if comparative else "multi_hop" if multi_hop else "factual"
    return ExecutionPlan(question_type=question_type, requires_retrieval=not out_of_scope, requires_decomposition=multi_hop,
                         requires_metadata_lookup=historical or comparative, requires_human_review=ambiguous or high_risk,
                         rationale="Deterministic routing based on scope, comparison, temporal, and risk signals.")


def decompose_query(query: str, plan: ExecutionPlan) -> list[str]:
    if not plan.requires_decomposition:
        return [query]
    parts = [p.strip(" ,?") for p in re.split(r"\b(?:and|versus|vs\.?|compared with|as well as)\b", query, flags=re.I)]
    if any(len(_tokens(part)) < 4 for part in parts):
        return [query]
    return parts[:3] or [query]


class AgenticWorkflow:
    def __init__(self, tools: Optional[RegulatoryTools] = None, checkpoint_path: str = "data/agentic_checkpoints.sqlite", verifier=None):
        self.tools = tools or RegulatoryTools()
        self.verifier = verifier or StructuredVerifier()
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(checkpoint_path, check_same_thread=False)
        self.checkpointer = SqliteSaver(self.connection)
        self.graph = self._build_graph()

    def close(self):
        self.connection.close()

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("plan", self._plan)
        graph.add_node("human_review", self._human_review)
        graph.add_node("research", self._research)
        graph.add_node("verify", self._verify)
        graph.add_node("retry", self._retry)
        graph.add_node("synthesize", self._synthesize)
        graph.add_edge(START, "plan")
        graph.add_conditional_edges("plan", self._route_after_plan, {"human_review": "human_review", "research": "research", "synthesize": "synthesize"})
        graph.add_conditional_edges("human_review", self._route_after_review, {"research": "research", "synthesize": "synthesize"})
        graph.add_edge("research", "verify")
        graph.add_conditional_edges("verify", self._route_after_verify, {"retry": "retry", "synthesize": "synthesize", "human_review": "human_review"})
        graph.add_edge("retry", "research")
        graph.add_edge("synthesize", END)
        return graph.compile(checkpointer=self.checkpointer)

    def _plan(self, state: AgentState):
        language = detect_language(state["original_query"])
        effective = state["original_query"] if language == "english" else translate_query_to_english(state["original_query"], language)
        plan = classify_query(effective)
        return {"detected_language": language, "effective_query": effective, "classification": plan.question_type,
                "execution_plan": plan.model_dump(), "generated_subqueries": decompose_query(effective, plan),
                "selected_tools": [], "retrieved_evidence": [], "verified_evidence": [], "retry_count": 0,
                "regulatory_warnings": [], "human_review_status": "not_required", "execution_metrics": {"nodes": ["plan"], "started_at": time.time()}}

    @staticmethod
    def _route_after_plan(state: AgentState) -> str:
        plan = state["execution_plan"]
        if plan["requires_human_review"]:
            return "human_review"
        return "research" if plan["requires_retrieval"] else "synthesize"

    def _human_review(self, state: AgentState):
        decision = interrupt({"workflow_id": state["workflow_id"], "reason": "Ambiguous or high-risk compliance question requires authorized review.",
                              "allowed_decisions": ["approve", "reject", "research_more"]})
        decision = decision if isinstance(decision, dict) else {"decision": "reject"}
        status = str(decision.get("decision", "reject")).lower()
        return {"human_review_status": status, "execution_metrics": state["execution_metrics"] | {"review_event": status}}

    @staticmethod
    def _route_after_review(state: AgentState) -> str:
        return "research" if state.get("human_review_status") in {"approve", "research_more"} else "synthesize"

    def _research(self, state: AgentState):
        evidence: list[dict[str, Any]] = list(state.get("retrieved_evidence", []))
        selected = list(state.get("selected_tools", []))
        metrics = state["execution_metrics"]
        events = list(metrics.get("tool_events", []))

        def record(result):
            selected.append(result["tool_name"])
            events.append({"tool": result["tool_name"], "duration_ms": result.get("duration_ms"),
                           "error_code": (result.get("error") or {}).get("code")})

        plan = state["execution_plan"]
        # Search all local evidence first: this corpus intentionally retains
        # superseded circulars and does not yet contain every successor text.
        # Current evidence is ranked ahead, while historical-only evidence is
        # retained with a warning rather than silently discarded.
        status_filter = None
        for subquery in state["generated_subqueries"]:
            if state.get("retry_count", 0):
                result = self.tools.retrieve_related_clauses(RelatedClausesInput(query=subquery[:900], related_to="applicable regulatory requirement", top_k=6))
            else:
                result = self.tools.search_regulatory_documents(SearchInput(query=subquery, top_k=6, status=status_filter))
            record(result)
            evidence.extend(result.get("data") or [])
        if plan["requires_metadata_lookup"]:
            for doc in sorted({item["doc_name"] for item in evidence if item.get("doc_name")}):
                result = self.tools.check_regulatory_status(MetadataInput(document=doc))
                record(result)
                metadata = self.tools.get_document_metadata(MetadataInput(document=doc))
                record(metadata)
                if state["classification"] in {"historical", "comparative"}:
                    comparison = self.tools.compare_regulatory_versions(CompareVersionsInput(document=doc))
                    record(comparison)
        deduped = {item.get("chunk_id"): item for item in evidence if item.get("chunk_id") is not None}
        ordered = sorted(deduped.values(), key=lambda item: item.get("status") == "superseded")
        return {"retrieved_evidence": ordered[:12], "selected_tools": selected,
                "execution_metrics": metrics | {"nodes": metrics["nodes"] + ["research"],
                                                "tool_events": events}}

    def _verify(self, state: AgentState):
        evidence = state.get("retrieved_evidence", [])
        eligible = [item for item in evidence if applicable(item, state["classification"] == "historical")]
        verified = []
        sufficient = False
        issues = []
        if eligible:
            try:
                judgment = self.verifier.evidence(state["effective_query"], eligible)
                verified = [item for item in eligible if item["chunk_id"] in judgment.relevant_ids]
                sufficient = bool(verified) and judgment.sufficient and not judgment.contradictions
                issues = judgment.contradictions + judgment.missing_information
            except Exception:
                issues = ["Semantic verification failed. Evidence cannot be released."]
        warnings = [{"doc_name": item.get("doc_name"), "status": "superseded", "superseded_by": item.get("superseded_by")}
                    for item in verified if item.get("status") == "superseded"]
        return {"verified_evidence": verified, "regulatory_warnings": warnings,
                "verification": {"sufficient": sufficient, "clause_count": len(verified), "issues": issues, "reason": "Structured semantic judgment and effective-date checks."},
                "execution_metrics": state["execution_metrics"] | {"nodes": state["execution_metrics"]["nodes"] + ["verify"]}}

    @staticmethod
    def _route_after_verify(state: AgentState) -> str:
        if not state["verification"]["sufficient"] and state.get("retry_count", 0) < 2:
            return "retry"
        return "synthesize"

    def _retry(self, state: AgentState):
        retry_count = state.get("retry_count", 0) + 1
        rewritten = list(state["generated_subqueries"])
        # Bounded, transparent corrective retrieval: add the original wording,
        # rather than inventing a new legal interpretation.
        rewritten.append(f"{state['effective_query']} applicable clause statutory requirement")
        return {"retry_count": retry_count, "generated_subqueries": rewritten[-4:],
                "execution_metrics": state["execution_metrics"] | {"nodes": state["execution_metrics"]["nodes"] + ["retry"]}}

    def _synthesize(self, state: AgentState):
        rejected = state.get("human_review_status") == "reject"
        if rejected or not state.get("verification", {}).get("sufficient"):
            answer = {"answer": EXPLICIT_FALLBACK_PHRASE, "english_answer": EXPLICIT_FALLBACK_PHRASE, "is_fallback": True, "citations": [], "staleness_notices": []}
        else:
            try:
                answer = generate_grounded_answer(query=state["original_query"], context_chunks=state["verified_evidence"], top_k=4, english_query=state["effective_query"])
                validation = validate_answer(answer.get("raw_model_answer", ""), state["verified_evidence"][:4], self.verifier)
                if not validation["valid"]:
                    raise ValueError("Answer failed validation")
                answer["citations"] = validation["citations"]
            except Exception:
                answer = {"answer": EXPLICIT_FALLBACK_PHRASE, "english_answer": EXPLICIT_FALLBACK_PHRASE,
                          "is_fallback": True, "citations": [], "staleness_notices": [],
                          "error": "Generation or claim validation failed"}
        citation_result = self.tools.validate_citations(CitationInput(citations=answer.get("citations", []), evidence=state.get("verified_evidence", [])))
        answer["citations"] = citation_result.get("data", {}).get("validated", []) if not answer.get("is_fallback") else []
        metrics = state["execution_metrics"] | {"nodes": state["execution_metrics"]["nodes"] + ["synthesize"], "finished_at": time.time()}
        metrics["latency_ms"] = round((metrics["finished_at"] - metrics["started_at"]) * 1000, 2)
        return {"final_response": answer, "validated_citations": answer["citations"], "execution_metrics": metrics}

    def run(self, query: str, workflow_id: Optional[str] = None) -> dict[str, Any]:
        workflow_id = workflow_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": workflow_id}}
        if self.graph.get_state(config).values:
            raise ValueError("Workflow ID already exists")
        result = self.graph.invoke({"workflow_id": workflow_id, "original_query": query}, config=config)
        if self.graph.get_state(config).next == ("human_review",):
            return {"workflow_id": workflow_id, "status": "awaiting_human_review"}
        return {"workflow_id": workflow_id, "status": "completed", **result}

    def resume(self, workflow_id: str, decision: dict[str, Any]) -> dict[str, Any]:
        config = {"configurable": {"thread_id": workflow_id}}
        if decision.get("decision") not in {"approve", "reject", "research_more"}:
            raise ValueError("Invalid review decision")
        snapshot = self.graph.get_state(config)
        if snapshot.next != ("human_review",):
            raise ValueError("Workflow is not awaiting review")
        result = self.graph.invoke(Command(resume=decision), config=config)
        return {"workflow_id": workflow_id, "status": "awaiting_human_review" if "__interrupt__" in result else "completed", **result}

    def status(self, workflow_id: str) -> dict[str, Any]:
        snapshot = self.graph.get_state({"configurable": {"thread_id": workflow_id}})
        if not snapshot or not snapshot.values:
            return {"workflow_id": workflow_id, "status": "not_found"}
        values = dict(snapshot.values)
        return {"workflow_id": workflow_id, "status": "awaiting_human_review" if snapshot.next == ("human_review",) else "completed", "state": values}


_workflow: Optional[AgenticWorkflow] = None

def get_agentic_workflow() -> AgenticWorkflow:
    global _workflow
    if _workflow is None:
        if os.getenv("AGENT_WORKFLOW_VERSION", "v1") == "v2":
            from src.agentic_v2 import AgenticWorkflowV2, corpus_tools
            _workflow = AgenticWorkflowV2(
                corpus_tools(os.getenv("AGENT_CORPUS_DIR") or None),
                checkpoint_path=os.getenv("AGENT_CHECKPOINT_PATH", "data/agentic_v2.sqlite"),
            )
        else:
            _workflow = AgenticWorkflow(checkpoint_path=os.getenv("AGENT_CHECKPOINT_PATH", "data/agentic_checkpoints.sqlite"))
    return _workflow
