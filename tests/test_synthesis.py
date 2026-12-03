"""Tests for answer synthesis and grounding."""

from __future__ import annotations

import pytest

from regulrag.corpus import all_articles, build_corpus
from regulrag.domain import Query, QueryKind
from regulrag.retrieval import HybridRetriever
from regulrag.synthesis import (
    OBLIGATION_PHRASES,
    build_idf,
    detect_threshold_band,
    extract_answer_span,
    extract_threshold_value,
    score_sentence,
    split_sentences,
    synthesize,
)


@pytest.fixture(scope="module")
def articles():
    """Return the articles of a generated corpus."""
    return all_articles(build_corpus(seed=20240701))


@pytest.fixture(scope="module")
def retriever(articles):
    """Return a retriever over the corpus."""
    return HybridRetriever(articles)


def test_split_sentences_keeps_offsets(articles):
    """Each sentence's offsets locate it in the article."""
    article = articles[0]
    for text, start, end in split_sentences(article.text):
        assert article.text[start:end] == text


def test_split_sentences_covers_the_article(articles):
    """The sentences cover the article's text."""
    article = articles[0]
    sentences = split_sentences(article.text)
    assert sentences
    assert sentences[0][1] >= 0
    assert sentences[-1][2] <= len(article.text)


def test_score_sentence_prefers_the_matching_sentence():
    """A sentence that contains the query's terms scores higher."""
    matching = score_sentence("The participant must collect initial margin.", {"initial", "margin"})
    other = score_sentence("The notice appears on the website.", {"initial", "margin"})
    assert matching > other


def test_score_sentence_penalises_the_scope_sentence():
    """The boilerplate scope sentence is scored down.

    The scope sentence repeats the segment, so on its own it matches every
    term of a question about that segment. The rule sentence matches none
    of them but states the duty. The penalty is what stops the scope
    sentence from winning on the strength of the segment alone.
    """
    terms = {"clearing", "member", "firms"}
    scope = score_sentence("This article applies to clearing member firms.", terms)
    rule = score_sentence("A covered participant must collect initial margin.", terms)
    assert scope <= rule


def test_score_sentence_prefers_a_rule_over_the_scope_sentence():
    """A rule sentence outscores the scope sentence for a real question."""
    terms = {"margin", "initial"}
    scope = score_sentence("This article applies to clearing member firms.", terms)
    rule = score_sentence(
        "A covered participant must collect initial margin.", terms
    )
    assert rule > scope


def test_detect_threshold_band_finds_the_named_threshold():
    """A question that names a threshold is recognised."""
    query = Query(text="What is the equity initial margin rate?", kind=QueryKind.THRESHOLD)
    assert detect_threshold_band(query) == "initial_margin_rate"


def test_detect_threshold_band_prefers_the_specific_cue():
    """A longer cue wins over a shorter one that it contains."""
    query = Query(text="What is the notification period in business days?", kind=QueryKind.THRESHOLD)
    assert detect_threshold_band(query) == "notification_period_days"


def test_detect_threshold_band_returns_none_without_a_cue():
    """A question that names no threshold is not given one."""
    assert detect_threshold_band(Query(text="What is the policy?")) is None


def test_extract_threshold_value_reads_the_structured_value(articles):
    """The value comes from the article's recorded thresholds."""
    article = next(
        item for item in articles if any(name == "position_limit" for name, _ in item.numeric_thresholds)
    )
    value = extract_threshold_value(article, "position_limit")
    assert value
    assert value in article.text


def test_extract_threshold_value_returns_none_for_an_unknown_band(articles):
    """An unknown threshold band yields no value."""
    assert extract_threshold_value(articles[0], "nonexistent") is None


def test_extract_obligation_finds_the_duty():
    """The duty a sentence states is looked up in the known phrases."""
    from regulrag.synthesis import extract_obligation

    sentence = (
        "A covered participant must apply a haircut of 0.8% to any collateral "
        "that is pledged against a bank obligation."
    )
    assert extract_obligation(sentence) == "must apply a haircut"


def test_every_known_phrase_looks_like_an_obligation():
    """The known phrases all state a duty."""
    for phrase in OBLIGATION_PHRASES:
        assert phrase.startswith(("must", "should", "may")), phrase


def test_extract_answer_span_finds_a_number():
    """A threshold answer is the number in the sentence."""
    assert extract_answer_span("The limit is 6,947,500 contracts.", QueryKind.THRESHOLD) == "6,947,500"


def test_synthesis_abstains_without_evidence():
    """No evidence means no answer."""
    result = synthesize(Query(text="What is the limit?"), [])
    assert result.abstained
    assert result.text == ""


def test_synthesis_answers_a_threshold_question(retriever, articles):
    """A threshold question is answered with its value."""
    query = Query(
        text="What is the equity position limit in contracts for clearing member firms?",
        kind=QueryKind.THRESHOLD,
    )
    evidence = retriever.search(query, top_k=5)
    result = synthesize(query, evidence)

    assert not result.abstained
    assert result.grounded
    assert any(character.isdigit() for character in result.text)


def test_synthesis_quotes_the_article_verbatim(retriever, articles):
    """Every quoted span appears in the article it names."""
    query = Query(
        text="Does the equity article require clearing member firms to comply with the initial margin collection?",
        kind=QueryKind.DEFINITION,
    )
    evidence = retriever.search(query, top_k=5)
    result = synthesize(query, evidence)

    by_id = {article.article_id: article for article in articles}
    for span in result.spans:
        article = by_id[span.article_id]
        assert article.text[span.start : span.end] == span.text


def test_synthesis_cites_the_articles_it_uses(retriever):
    """The answer's citations name articles that were retrieved."""
    query = Query(
        text="What is the equity notification period in business days for clearing member firms?",
        kind=QueryKind.THRESHOLD,
    )
    evidence = retriever.search(query, top_k=5)
    result = synthesize(query, evidence)

    retrieved = {item.article.article_id for item in evidence}
    assert result.citations
    for citation in result.citations:
        assert any(article_id in citation for article_id in retrieved), citation


def test_build_idf_weights_rare_terms_higher(articles):
    """A term that appears in few articles has a higher weight."""
    idf = build_idf(articles)
    assert idf
    common = max(idf, key=lambda term: sum(
        1 for article in articles if term in article.text.lower()
    ))
    rare = min(idf, key=lambda term: sum(
        1 for article in articles if term in article.text.lower()
    ))
    assert idf[rare] > idf[common]
