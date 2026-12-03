"""Tests for the regulation corpus."""

from __future__ import annotations

import pytest

from regulrag.corpus import (
    MARKET_SEGMENTS,
    all_articles,
    build_corpus,
    corpus_stats,
)
from regulrag.domain import ArticleStatus, Authority, Instrument


@pytest.fixture(scope="module")
def regulations():
    """Return a generated corpus of regulations."""
    return build_corpus(seed=20240701)


@pytest.fixture(scope="module")
def articles(regulations):
    """Return the articles of the corpus."""
    return all_articles(regulations)


def test_corpus_is_not_empty(regulations, articles):
    """The corpus holds regulations and articles."""
    assert len(regulations) > 0
    assert len(articles) > 0


def test_article_ids_are_unique(articles):
    """Every article has its own identifier."""
    identifiers = [article.article_id for article in articles]
    assert len(identifiers) == len(set(identifiers))


def test_article_ids_reference_their_regulation(articles, regulations):
    """An article's identifier carries its regulation's identifier."""
    known = {regulation.regulation_id for regulation in regulations}
    for article in articles:
        assert article.regulation_id in known
        assert article.article_id.startswith(article.regulation_id)


def test_every_article_states_a_rule(articles):
    """Every article contains an obligation."""
    for article in articles:
        assert article.obligations, article.article_id
        lowered = article.text.lower()
        assert any(
            word in lowered for word in ("must", "may", "should")
        ), article.article_id


def test_articles_carry_their_market_segment(articles):
    """Every article names the market segment it governs."""
    for article in articles:
        assert article.market_segment
        assert article.market_segment in MARKET_SEGMENTS
        assert article.market_segment in article.text


def test_thresholds_are_within_their_bands(articles):
    """A reported threshold falls inside the band it belongs to."""
    from regulrag.corpus import THRESHOLD_BANDS

    for article in articles:
        for name, value in article.numeric_thresholds:
            low, high = THRESHOLD_BANDS[name]
            assert low <= value <= high, (article.article_id, name, value)


def test_threshold_values_appear_in_the_text(articles):
    """A reported threshold appears verbatim in the article."""
    from regulrag.corpus import _format_number

    for article in articles:
        for name, value in article.numeric_thresholds:
            rendered = _format_number(value, name)
            assert rendered in article.text, (article.article_id, rendered)


def test_statuses_cover_every_kind(articles):
    """The corpus contains articles in each status."""
    statuses = {article.status for article in articles}
    assert ArticleStatus.IN_FORCE in statuses
    assert ArticleStatus.SUPERSEDED in statuses
    assert ArticleStatus.PROPOSED in statuses


def test_only_binding_articles_report_as_binding(articles):
    """Only articles in force report themselves as binding."""
    for article in articles:
        expected = article.status == ArticleStatus.IN_FORCE
        assert article.is_binding is expected


def test_authority_and_instrument_are_set(articles):
    """Every article names the regulator and the instrument it covers."""
    for article in articles:
        assert isinstance(article.authority, Authority)
        assert isinstance(article.instrument, Instrument)


def test_citations_include_the_section_and_authority(articles):
    """A citation names the regulation, the section, and the regulator."""
    for article in articles:
        citation = article.citation
        assert article.regulation_id in citation
        assert article.authority.value in citation


def test_corpus_stats_add_up(regulations, articles):
    """The summary matches the corpus it describes."""
    stats = corpus_stats(regulations)
    assert stats.articles == len(articles)
    assert stats.regulations == len(regulations)
    assert stats.in_force + stats.superseded + stats.proposed == len(articles)


def test_corpus_is_reproducible():
    """The same seed produces the same corpus."""
    first = all_articles(build_corpus(seed=99))
    second = all_articles(build_corpus(seed=99))
    assert [a.text for a in first] == [a.text for a in second]


def test_different_seeds_produce_different_corpora():
    """Different seeds produce different corpora."""
    first = all_articles(build_corpus(seed=1))
    second = all_articles(build_corpus(seed=2))
    assert [a.text for a in first] != [a.text for a in second]
