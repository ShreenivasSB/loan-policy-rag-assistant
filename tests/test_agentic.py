"""Deterministic unit tests for routing and bounded-retry behaviour."""
from src.agentic import classify_query, decompose_query
from src.agent_tools import CitationInput, RegulatoryTools


def test_classifies_comparative_question_for_decomposition():
    plan = classify_query("Compare the FLDG rules and penal charges requirements")
    assert plan.question_type == "comparative"
    assert plan.requires_decomposition is True
    assert len(decompose_query("Compare FLDG and penal charges", plan)) >= 1


def test_out_of_scope_gold_ltv_does_not_retrieve():
    plan = classify_query("What is the LTV for gold crop loans?")
    assert plan.question_type == "out_of_scope"
    assert plan.requires_retrieval is False


def test_ambiguous_question_requires_review():
    plan = classify_query("Which rule?")
    assert plan.question_type == "ambiguous"
    assert plan.requires_human_review is True


def test_compound_subject_is_not_multiple_questions():
    plan = classify_query("Can banks and lenders capitalize penal charges?")
    assert not plan.requires_decomposition


def test_citation_validation_rejects_unretrieved_source():
    tools = object.__new__(RegulatoryTools)
    result = tools.validate_citations(CitationInput(
        citations=[{"doc_name": "a.pdf", "page_number": 1}, {"doc_name": "missing.pdf", "page_number": 4}],
        evidence=[{"doc_name": "a.pdf", "page_number": 1}],
    ))
    assert result["data"]["is_valid"] is False
    assert result["data"]["invalid"] == [{"doc_name": "missing.pdf", "page_number": 4}]
