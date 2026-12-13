from datetime import date

from src.evidence_verification import ClaimJudgment, applicable, validate_answer


class Judge:
    def claim(self, claim, chunks):
        return ClaimJudgment(supported="allowed" not in claim, reasons=[])


def source():
    return {"chunk_id": 1, "doc_name": "a.pdf", "page_number": 2, "section": "Limit",
            "text": "The limit is 5% for 30 days.", "status": "current", "effective_date": "2024-01-01"}


def test_supported_numeric_claim():
    assert validate_answer("The limit is 5%. [a.pdf, Page 2, Limit]", [source()], Judge())["valid"]


def test_invented_number():
    assert not validate_answer("The limit is 10%. [a.pdf, Page 2, Limit]", [source()], Judge())["valid"]


def test_wrong_unit():
    assert not validate_answer("The limit is 30%. [a.pdf, Page 2, Limit]", [source()], Judge())["valid"]


def test_fabricated_page():
    assert not validate_answer("The limit is 5%. [a.pdf, Page 9, Limit]", [source()], Judge())["valid"]


def test_wrong_clause():
    assert not validate_answer("The limit is 5%. [a.pdf, Page 2, Other]", [source()], Judge())["valid"]


def test_semantically_unsupported():
    assert not validate_answer("This is allowed. [a.pdf, Page 2, Limit]", [source()], Judge())["valid"]


def test_uncited_suffix():
    assert not validate_answer("The limit is 5%. [a.pdf, Page 2, Limit] Everyone is exempt.", [source()], Judge())["valid"]


def test_effective_date():
    assert not applicable(source(), as_of=date(2023, 1, 1))
    assert applicable(source(), as_of=date(2025, 1, 1))


def test_supersession():
    item = source() | {"status": "superseded"}
    assert not applicable(item)
    assert applicable(item, historical=True)
