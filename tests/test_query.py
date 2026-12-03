"""Tests for the free-text query analysis."""

from __future__ import annotations

import pytest

from regulrag.domain import Authority, Instrument, QueryKind
from regulrag.query import (
    BAND_CUES,
    build_query,
    detect_authority,
    detect_duty,
    detect_focus,
    detect_instrument,
    detect_kind,
    detect_threshold_band_from_text,
)


class TestDetectKind:
    """The kind of a question is read from its wording."""

    @pytest.mark.parametrize(
        "text",
        [
            "What is the initial margin rate for futures?",
            "What is the equity position limit in contracts?",
            "What is the minimum net capital requirement?",
            "What percentage haircut applies to collateral?",
        ],
    )
    def test_threshold_questions_are_detected(self, text: str) -> None:
        assert detect_kind(text) == QueryKind.THRESHOLD

    @pytest.mark.parametrize(
        "text",
        [
            "Which firms are covered by the net capital rule?",
            "Who is subject to the record keeping duty?",
            "Which participants must comply with the reporting rule?",
        ],
    )
    def test_scope_questions_are_detected(self, text: str) -> None:
        assert detect_kind(text) == QueryKind.SCOPE

    @pytest.mark.parametrize(
        "text",
        [
            "What penalty applies for failure to maintain records?",
            "What is the sanction for late reporting?",
        ],
    )
    def test_penalty_questions_are_detected(self, text: str) -> None:
        assert detect_kind(text) == QueryKind.PENALTY

    @pytest.mark.parametrize(
        "text",
        [
            "What exemption applies to bona fide hedges?",
            "When are firms exempt from the notification rule?",
        ],
    )
    def test_exemption_questions_are_detected(self, text: str) -> None:
        assert detect_kind(text) == QueryKind.EXEMPTION

    @pytest.mark.parametrize(
        "text",
        [
            "How must a clearing member submit a trade report?",
            "What is the procedure for obtaining a waiver?",
            "How do swap dealers notify the CFTC?",
        ],
    )
    def test_procedure_questions_are_detected(self, text: str) -> None:
        assert detect_kind(text) == QueryKind.PROCEDURE

    @pytest.mark.parametrize(
        "text",
        [
            "What is the definition of best execution?",
            "What does the duty of care require?",
            "Define a recognised government security.",
        ],
    )
    def test_definition_questions_are_detected(self, text: str) -> None:
        assert detect_kind(text) == QueryKind.DEFINITION

    def test_unmatched_text_falls_back_to_definition(self) -> None:
        assert detect_kind("Tell me about equity.") == QueryKind.DEFINITION

    def test_scope_wins_over_a_threshold_band(self) -> None:
        # The question names a band but asks who is covered, so the answer
        # is a set of firms rather than a number.
        text = "Which firms are covered by the net capital rule?"
        assert detect_kind(text) == QueryKind.SCOPE


class TestDetectInstrument:
    """The instrument is read from the wording."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("What is the equity position limit?", Instrument.EQUITY),
            ("What is the option position limit?", Instrument.OPTION),
            ("What is the futures position limit?", Instrument.FUTURE),
            ("What does a swap dealer have to do?", Instrument.SWAP),
            ("What must a bank maintain?", Instrument.BANK),
        ],
    )
    def test_instrument_is_detected(self, text: str, expected: Instrument) -> None:
        assert detect_instrument(text) == expected

    def test_missing_instrument_is_none(self) -> None:
        assert detect_instrument("What must the firm do?") is None


class TestDetectAuthority:
    """The authority is read from the wording."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("What does the SEC require?", Authority.SEC),
            ("What does FINRA require?", Authority.FINRA),
            ("What does the CFTC require?", Authority.CFTC),
            ("What does the Federal Reserve require?", Authority.FRB),
        ],
    )
    def test_authority_is_detected(self, text: str, expected: Authority) -> None:
        assert detect_authority(text) == expected

    def test_missing_authority_is_none(self) -> None:
        assert detect_authority("What must the firm do?") is None


class TestDetectThresholdBand:
    """The threshold band is read from the wording."""

    @pytest.mark.parametrize("band", sorted(BAND_CUES))
    def test_every_band_is_reachable(self, band: str) -> None:
        cue = BAND_CUES[band][0]
        assert detect_threshold_band_from_text(f"What is the {cue}?") == band

    def test_longest_cue_wins(self) -> None:
        # "initial margin" must not be read as "maintenance margin".
        text = "What is the initial margin rate?"
        assert detect_threshold_band_from_text(text) == "initial_margin_rate"

    def test_missing_band_is_none(self) -> None:
        assert detect_threshold_band_from_text("What must the firm do?") is None


class TestDetectDuty:
    """The duty is read from the wording."""

    def test_duty_is_the_corpus_vocabulary(self) -> None:
        assert detect_duty("What are the record keeping requirements?") == (
            "record keeping"
        )

    def test_longer_cue_wins(self) -> None:
        # "best execution" is more specific than "execution".
        assert detect_duty("What is the best execution standard?") == (
            "best execution"
        )

    def test_missing_duty_is_none(self) -> None:
        assert detect_duty("Tell me about equity.") is None


class TestDetectFocus:
    """The focus points the synthesiser at the right rule."""

    def test_threshold_question_uses_the_band_duty(self) -> None:
        # The question names both a position limit and a clearing member.
        # The band decides what the question is really about.
        text = "What is the equity position limit for clearing member firms?"
        assert detect_focus(text) == "position limit"

    def test_non_threshold_question_uses_the_duty(self) -> None:
        assert detect_focus("What is the definition of best execution?") == (
            "best execution"
        )

    def test_missing_focus_is_empty(self) -> None:
        assert detect_focus("Tell me about equity.") == ""


class TestBuildQuery:
    """Building a query fills in what the caller left out."""

    def test_everything_is_inferred(self) -> None:
        query = build_query("What is the initial margin rate for futures?")
        assert query.kind == QueryKind.THRESHOLD
        assert query.instrument == Instrument.FUTURE
        assert query.threshold_band == "initial_margin_rate"
        assert query.focus == "margin"

    def test_explicit_values_are_kept(self) -> None:
        query = build_query(
            "Tell me about equity.",
            kind=QueryKind.PENALTY,
            instrument=Instrument.OPTION,
            authority=Authority.SEC,
        )
        assert query.kind == QueryKind.PENALTY
        assert query.instrument == Instrument.OPTION
        assert query.authority == Authority.SEC

    def test_the_text_is_preserved(self) -> None:
        text = "What is the equity position limit?"
        assert build_query(text).text == text

    def test_a_threshold_question_gets_a_band(self) -> None:
        query = build_query("What is the leverage ratio?")
        assert query.threshold_band == "leverage_ratio"

    def test_a_non_threshold_question_gets_no_band(self) -> None:
        query = build_query("What is the definition of best execution?")
        assert query.threshold_band == ""
