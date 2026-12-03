"""Tests for the scope adjustment applied to retrieved articles."""

from __future__ import annotations

import pytest

from regulrag.corpus import build_corpus
from regulrag.domain import Authority, Instrument, Query, QueryKind
from regulrag.scoping import (
    MATCH_BOOST,
    MISMATCH_PENALTY,
    apply_scope,
    scope_adjustment,
)


@pytest.fixture(scope="module")
def articles():
    """Return every article in the corpus."""
    return [article for regulation in build_corpus() for article in regulation.articles]


class TestScopeAdjustment:
    """The adjustment reflects how well an article matches the scope."""

    def test_no_scope_means_no_adjustment(self, articles) -> None:
        article = articles[0]
        query = Query(text="anything")
        assert scope_adjustment(article, query) == 0.0

    def test_matching_instrument_is_boosted(self, articles) -> None:
        article = next(a for a in articles if a.instrument == Instrument.EQUITY)
        query = Query(text="equity", kind=QueryKind.DEFINITION, instrument=Instrument.EQUITY)
        assert scope_adjustment(article, query) == MATCH_BOOST

    def test_other_instrument_is_penalised(self, articles) -> None:
        article = next(a for a in articles if a.instrument == Instrument.EQUITY)
        query = Query(text="futures", kind=QueryKind.DEFINITION, instrument=Instrument.FUTURE)
        assert scope_adjustment(article, query) == MISMATCH_PENALTY

    def test_matching_authority_is_boosted(self, articles) -> None:
        article = next(a for a in articles if a.authority == Authority.SEC)
        query = Query(text="sec", kind=QueryKind.DEFINITION, authority=Authority.SEC)
        assert scope_adjustment(article, query) == MATCH_BOOST

    def test_other_authority_is_penalised(self, articles) -> None:
        article = next(a for a in articles if a.authority == Authority.SEC)
        query = Query(text="cftc", kind=QueryKind.DEFINITION, authority=Authority.CFTC)
        assert scope_adjustment(article, query) == MISMATCH_PENALTY

    def test_both_must_match(self, articles) -> None:
        article = next(
            a
            for a in articles
            if a.instrument == Instrument.EQUITY and a.authority == Authority.SEC
        )
        query = Query(
            text="equity sec",
            kind=QueryKind.DEFINITION,
            instrument=Instrument.EQUITY,
            authority=Authority.CFTC,
        )
        assert scope_adjustment(article, query) == MISMATCH_PENALTY

    def test_a_matching_article_outranks_a_mismatching_one(self, articles) -> None:
        # The boost is larger than the penalty in absolute terms, so the
        # ordering does not depend on how close the raw scores were.
        matching = next(a for a in articles if a.instrument == Instrument.EQUITY)
        other = next(a for a in articles if a.instrument == Instrument.FUTURE)
        query = Query(text="equity", kind=QueryKind.DEFINITION, instrument=Instrument.EQUITY)
        assert scope_adjustment(matching, query) > scope_adjustment(other, query)


class TestApplyScope:
    """Applying the scope reorders the evidence."""

    def test_unscoped_evidence_is_unchanged(self, articles) -> None:
        from regulrag.retrieval import build_retriever

        query = Query(text="position limit")
        evidence = build_retriever(articles).search(query, top_k=5)
        assert apply_scope(evidence, query) == evidence

    def test_matching_article_moves_to_the_front(self, articles) -> None:
        from regulrag.retrieval import build_retriever

        query = Query(
            text="position limit",
            kind=QueryKind.DEFINITION,
            instrument=Instrument.EQUITY,
        )
        evidence = build_retriever(articles).search(query, top_k=10)
        ordered = apply_scope(evidence, query)
        assert ordered[0].article.instrument == Instrument.EQUITY

    def test_the_result_has_the_same_length(self, articles) -> None:
        from regulrag.retrieval import build_retriever

        query = Query(
            text="position limit",
            kind=QueryKind.DEFINITION,
            instrument=Instrument.EQUITY,
        )
        evidence = build_retriever(articles).search(query, top_k=5)
        assert len(apply_scope(evidence, query)) == len(evidence)

    def test_the_evidence_objects_are_not_mutated(self, articles) -> None:
        from regulrag.retrieval import build_retriever

        query = Query(
            text="position limit",
            kind=QueryKind.DEFINITION,
            instrument=Instrument.EQUITY,
        )
        evidence = build_retriever(articles).search(query, top_k=5)
        before = [item.article.article_id for item in evidence]
        apply_scope(evidence, query)
        assert [item.article.article_id for item in evidence] == before
