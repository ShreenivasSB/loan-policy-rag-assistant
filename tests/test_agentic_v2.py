from decimal import Decimal

from src.agent_tools import RegulatoryTools
from src.agentic_v2 import (
    AgenticWorkflowV2, ConsistentJudgment, ExtractiveAnswer, Passage,
    checked_passage, eligible, numeric_values, routing,
)


def clause(chunk_id, text, **kwargs):
    return {"chunk_id": chunk_id, "doc_name": "consumer_credit_2020.pdf", "page_number": 3,
            "section": "Funding", "status": "current", "effective_date": "2020-01-01",
            "text": text} | kwargs


class FixtureTools(RegulatoryTools):
    def __init__(self, chunks):
        self._chunks = chunks
        self.calls = []

    def search_regulatory_documents(self, payload):
        self.calls.append((payload.query, payload.document))
        return {"tool_name": "search_regulatory_documents",
                "data": [c for c in self._chunks if payload.document in (None, c["doc_name"])]}


class ExtractingFixture:
    token_count = 0

    def evidence(self, query, chunks):
        raise AssertionError("The factual path must skip the evidence verifier")

    def passages(self, query, chunks, historical):
        return ExtractiveAnswer(passages=[Passage(chunk_id=2, quote=chunks[0]["text"])])


def test_factual_path_can_recover_direct_clause_below_distractor(tmp_path):
    wrong = clause(1, "Wholesale export financing excludes overnight overdrafts.")
    right = clause(2, "The revolving equipment facility excludes overnight bridge loans and merchant advances.")
    tools = FixtureTools([wrong, right])
    workflow = AgenticWorkflowV2(tools, str(tmp_path / "test.sqlite"), ExtractingFixture())
    try:
        state = workflow.run("What loans are excluded from the revolving equipment facility?")
        assert not state["final_response"]["is_fallback"]
        assert "overnight bridge loans and merchant advances" in state["final_response"]["answer"]
        assert state["verification"]["path"] == "fast"
        assert len(tools.calls) == 1
    finally:
        workflow.close()


def test_claim_cannot_be_chopped_before_exception_or_cite_another_source():
    source = clause(8, "The revolving facility allows refinancing, except for overdue advances.")
    assert checked_passage(Passage(chunk_id=8, quote="The revolving facility allows refinancing."),
                           {8: source}, "Does the revolving facility allow refinancing?") is None
    assert checked_passage(Passage(chunk_id=9, quote=source["text"]),
                           {8: source}, "Does the revolving facility allow refinancing?") is None


def test_cross_topic_question_without_simple_conjunction():
    plan, temporal, _, _ = routing("How does the collateral valuation rule interact with provisioning for delinquent farm advances?")
    assert plan.question_type == "multi_hop"
    assert plan.requires_decomposition
    assert temporal == "current"


def test_named_historical_instrument_survives_current_status_filter():
    archived = clause(1, "Community microloans had a 30-day reporting period.",
                      doc_name="community_microloans_2020.pdf", circular_no="RBI/2020-21/999",
                      withdrawal_date="2023-01-01", status="superseded")
    plan, temporal, day, docs = routing(
        "What was the reporting period under the 2020 community microloans circular?", [archived]
    )
    assert temporal == "historical"
    assert docs == [archived["doc_name"]]
    assert eligible(archived, temporal, day, docs)
    assert not eligible(archived, "current")
    assert eligible(archived, "historical", "2022-04-01")
    assert not eligible(archived, "historical", "2024-04-01")


def test_version_comparison_and_unresolved_time():
    assert routing("Compare the previous and current reporting periods for equipment loans.")[0].question_type == "comparative"
    assert routing("What was the loan disclosure threshold in 2023?")[1] == "ambiguous"


def test_numeric_units_amounts_and_deadlines():
    assert numeric_values("25 percentage points") != numeric_values("25%")
    assert numeric_values("INR 10 lakh") != numeric_values("USD 10 lakh")
    assert numeric_values("INR 10 lakh") == numeric_values("₹1,000,000")
    assert numeric_values("30-day deadline") == numeric_values("30 days")
    assert numeric_values("30 working days") == {(Decimal(30), "working day")}
    assert numeric_values("30 working days") != numeric_values("30 days")


def test_conflicts_cannot_be_sufficient():
    result = ConsistentJudgment(relevant_ids=[1, 2], sufficient=True,
                                contradictions=["Two overlapping ceilings"], missing_information=[])
    assert not result.sufficient


def test_malformed_complex_verdict_escalates_and_does_not_repeat(tmp_path):
    class Failing(ExtractingFixture):
        def evidence(self, query, chunks):
            raise ValueError("malformed")

    source = clause(1, "Equipment collateral is valued monthly and overdue interest is reversed.")
    tools = FixtureTools([source])
    workflow = AgenticWorkflowV2(tools, str(tmp_path / "test.sqlite"), Failing())
    try:
        paused = workflow.run("How does equipment collateral valuation interact with overdue-interest recognition?")
        assert paused["status"] == "awaiting_human_review"
        state = workflow.status(paused["workflow_id"])["state"]
        assert len(state["generated_subqueries"]) == 3
        assert any("overdue-interest recognition" in q and "equipment" not in q
                   for q in state["generated_subqueries"])
        assert state["verification"]["outcome"] == "verifier_error"
        assert state["retry_count"] == 0
        assert len(tools.calls) == len(set(tools.calls))
    finally:
        workflow.close()


def test_no_new_candidates_stops_corrective_retrieval(tmp_path):
    class Insufficient(ExtractingFixture):
        def __init__(self):
            self.calls = 0

        def evidence(self, query, chunks):
            self.calls += 1
            return ConsistentJudgment(relevant_ids=[1], sufficient=False, contradictions=[],
                                      missing_information=["Missing the second regulatory topic"])

    model = Insufficient()
    tools = FixtureTools([clause(1, "Overdue interest is reversed for nonperforming advances.")])
    workflow = AgenticWorkflowV2(tools, str(tmp_path / "test.sqlite"), model)
    try:
        result = workflow.run("How does equipment collateral valuation interact with overdue-interest recognition?")
        assert result["verification"]["outcome"] == "unchanged_candidates"
        assert result["retry_count"] == model.calls == 1
        assert result["final_response"]["is_fallback"]
        assert len(tools.calls) == len(set(tools.calls))
    finally:
        workflow.close()
