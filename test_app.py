import csv
from types import SimpleNamespace

from Rag_Char import HospitalReviewBot


def write_reviews(path, rows):
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=["review_id", "review", "hospital_name", "patient_name"],
        )
        writer.writeheader()
        writer.writerows(rows)


def test_retrieval_returns_relevant_evidence_and_honors_hospital_filter(tmp_path):
    data_path = tmp_path / "reviews.csv"
    write_reviews(data_path, [
        {
            "review_id": "wait-1",
            "review": "The wait for test results was frustrating and very long.",
            "hospital_name": "North",
            "patient_name": "Private Name",
        },
        {
            "review_id": "care-1",
            "review": "The nurses were attentive and supportive.",
            "hospital_name": "South",
            "patient_name": "Private Name",
        },
    ])
    bot = HospitalReviewBot(str(data_path), api_key="")

    all_matches = bot.retrieve("wait for test results")
    filtered_matches = bot.retrieve("wait for test results", hospital="South")

    assert all_matches[0]["review_id"] == "wait-1"
    assert filtered_matches == []
    assert "patient_name" not in all_matches[0]


def test_unrelated_question_is_rejected_by_relevance_threshold(tmp_path):
    data_path = tmp_path / "reviews.csv"
    write_reviews(data_path, [{
        "review_id": "1",
        "review": "The nurses were attentive and supportive.",
        "hospital_name": "North",
        "patient_name": "",
    }])
    bot = HospitalReviewBot(str(data_path), api_key="")

    assert bot.retrieve("space travel to mars") == []
    assert "not enough relevant" in bot.get_response("space travel to mars").lower()


def test_topic_insights_are_filterable_and_expose_example_ids(tmp_path):
    data_path = tmp_path / "reviews.csv"
    write_reviews(data_path, [
        {
            "review_id": "billing-1",
            "review": "The billing process was confusing and frustrating.",
            "hospital_name": "North",
            "patient_name": "",
        },
        {
            "review_id": "billing-2",
            "review": "The invoices were confusing, but the staff were kind.",
            "hospital_name": "South",
            "patient_name": "",
        },
    ])
    bot = HospitalReviewBot(str(data_path), api_key="")

    all_hospitals = next(item for item in bot.aspect_insights() if item["aspect"] == "Billing")
    north_only = next(item for item in bot.aspect_insights("North") if item["aspect"] == "Billing")

    assert all_hospitals["count"] == 2
    assert all_hospitals["sentiment"] == "Mostly negative"
    assert all_hospitals["review_ids"] == ["billing-1", "billing-2"]
    assert north_only["count"] == 1


def test_missing_api_key_keeps_retrieval_available_and_discloses_no_summary(tmp_path):
    data_path = tmp_path / "reviews.csv"
    write_reviews(data_path, [{
        "review_id": "care-1",
        "review": "The nurses were attentive and supportive.",
        "hospital_name": "North",
        "patient_name": "",
    }])
    bot = HospitalReviewBot(str(data_path), api_key="")

    response = bot.get_response("How were the nurses?")

    assert "AI synthesis is unavailable" in response
    assert "[Review care-1]" in response
    assert "attentive and supportive" in response


def test_unverified_model_citations_are_not_returned_as_a_summary(tmp_path):
    data_path = tmp_path / "reviews.csv"
    write_reviews(data_path, [{
        "review_id": "care-1",
        "review": "The nurses were attentive and supportive.",
        "hospital_name": "North",
        "patient_name": "",
    }])
    bot = HospitalReviewBot(str(data_path), api_key="")

    class FakeChain:
        def invoke(self, _):
            return SimpleNamespace(content="- Staff were attentive [Review fabricated-id].")

    class FakePrompt:
        def __or__(self, _):
            return FakeChain()

    bot.llm = object()
    bot.prompt = FakePrompt()

    response = bot.get_response("How were the nurses?")

    assert "couldn't verify" in response
    assert "[Review care-1]" in response
    assert "fabricated-id" not in response


def test_missing_or_invalid_dataset_has_clear_status(tmp_path):
    missing = HospitalReviewBot(str(tmp_path / "missing.csv"), api_key="")
    invalid_path = tmp_path / "invalid.csv"
    invalid_path.write_text("review_id,comment\n1,no review column\n", encoding="utf-8")
    invalid = HospitalReviewBot(str(invalid_path), api_key="")

    assert missing.status == "missing_dataset"
    assert invalid.status == "invalid_dataset"
    assert "unavailable" in invalid.get_response("staff").lower()
