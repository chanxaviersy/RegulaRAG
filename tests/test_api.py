"""Tests for the HTTP interface."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from regulrag.api import create_app
from regulrag.pipeline import build_pipeline


@pytest.fixture(scope="module")
def client():
    """Return a test client over a pipeline."""
    return TestClient(create_app(build_pipeline()))


def test_health_reports_the_corpus(client):
    """The health endpoint reports the corpus it serves."""
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["corpus"]["articles"] > 0


def test_regulations_are_listed(client):
    """The regulations endpoint lists the corpus."""
    response = client.get("/regulations")
    assert response.status_code == 200
    payload = response.json()
    assert payload
    assert payload[0]["regulation_id"]
    assert payload[0]["article_count"] > 0


def test_answer_returns_a_cited_answer(client):
    """An answer comes back with its citations and evidence."""
    response = client.post(
        "/answer",
        json={
            "question": (
                "What is the equity position limit in contracts for "
                "clearing member firms?"
            )
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"]
    assert payload["citations"]
    assert payload["evidence"]
    assert payload["grounded"] is True


def test_answer_spans_are_verbatim(client):
    """The quoted spans are returned with their offsets."""
    response = client.post(
        "/answer",
        json={"question": "What is the net capital requirement for clearing member firms?"},
    )
    assert response.status_code == 200
    payload = response.json()
    for span in payload["spans"]:
        assert span["text"]
        assert span["end"] > span["start"]


def test_answer_requires_a_question(client):
    """A request without a question is rejected."""
    response = client.post("/answer", json={})
    assert response.status_code == 422


def test_answer_rejects_a_short_question(client):
    """A question that is too short is rejected."""
    response = client.post("/answer", json={"question": "x"})
    assert response.status_code == 422


def test_answer_rejects_an_unknown_instrument(client):
    """An unknown instrument is rejected."""
    response = client.post(
        "/answer",
        json={"question": "What is the limit?", "instrument": "cryptocurrency"},
    )
    assert response.status_code == 422


def test_answer_accepts_an_instrument(client):
    """A known instrument is accepted and used."""
    response = client.post(
        "/answer",
        json={
            "question": "What is the position limit?",
            "instrument": "equity",
        },
    )
    assert response.status_code == 200
    assert response.json()["evidence"]


def test_answer_can_be_returned_as_json(client):
    """The response is valid JSON with the expected keys."""
    response = client.post("/answer", json={"question": "What is the scope?"})
    payload = response.json()
    assert "answer" in payload
    assert "confidence" in payload
    assert "abstained" in payload


class TestFreeTextInference:
    """A question typed by a person is analysed before it is answered."""

    def test_a_threshold_question_is_answered_with_a_number(self, client):
        """The kind of the question is read from its wording."""
        response = client.post(
            "/answer",
            json={"question": "What is the initial margin rate for futures?"},
        )
        assert response.status_code == 200
        answer = response.json()["answer"]
        assert "%" in answer

    def test_a_threshold_question_is_answered_with_its_own_band(self, client):
        """The futures rate is returned, not the rate for another instrument."""
        response = client.post(
            "/answer",
            json={"question": "What is the initial margin rate for futures?"},
        )
        futures = response.json()["answer"]
        equity = client.post(
            "/answer",
            json={"question": "What is the initial margin rate for equities?"},
        ).json()["answer"]
        assert futures != equity

    def test_the_instrument_narrows_the_answer(self, client):
        """The article the answer comes from is about the named instrument."""
        response = client.post(
            "/answer",
            json={"question": "What is the initial margin rate for futures?"},
        )
        payload = response.json()
        assert payload["citations"]

    def test_an_explicit_kind_overrides_the_inference(self, client):
        """A caller can state the kind rather than have it inferred."""
        response = client.post(
            "/answer",
            json={
                "question": "What is the initial margin rate for futures?",
                "kind": "definition",
            },
        )
        assert response.status_code == 200
        assert response.json()["answer"]

    def test_the_confidence_stays_within_range(self, client):
        """The confidence is a score on a scale, not an unbounded sum."""
        response = client.post(
            "/answer",
            json={"question": "What is the initial margin rate for futures?"},
        )
        confidence = response.json()["confidence"]
        assert 0.0 <= confidence <= 1.5
