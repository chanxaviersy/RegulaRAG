"""Tests for the retrieval layer."""

from __future__ import annotations

import pytest

from regulrag.corpus import all_articles, build_corpus
from regulrag.domain import Query
from regulrag.retrieval import (
    DenseRetriever,
    HybridRetriever,
    LexicalRetriever,
    build_retriever,
    character_ngrams,
    content_tokens,
    tokenize,
)


@pytest.fixture(scope="module")
def articles():
    """Return the articles of a generated corpus."""
    return all_articles(build_corpus(seed=20240701))


def test_tokenize_splits_on_non_alphanumerics():
    """Text is split into lowercase alphanumeric tokens."""
    assert tokenize("Hello, World! 42") == ["hello", "world", "42"]


def test_content_tokens_drop_stopwords():
    """Stopwords are removed from the content tokens."""
    tokens = content_tokens("The participant must collect the margin")
    assert "the" not in tokens
    assert "participant" in tokens


def test_character_ngrams_have_the_requested_width():
    """The character n-grams are the requested width."""
    grams = character_ngrams("margin", 4)
    assert all(len(gram) == 4 for gram in grams)


def test_bm25_scores_relevant_articles_higher(articles):
    """The lexical retriever ranks a matching article first."""
    retriever = LexicalRetriever(articles)
    query = Query(text="initial margin haircut collateral")
    results = retriever.search(query, top_k=5)
    assert results
    assert results[0].score > 0


def test_bm25_returns_nothing_for_an_unmatched_query(articles):
    """A query that matches nothing returns no articles."""
    retriever = LexicalRetriever(articles)
    results = retriever.search(Query(text="zzzz qqqq xxxx"), top_k=5)
    assert results == []


def test_dense_scores_are_between_zero_and_one(articles):
    """The dense retriever returns cosine similarities."""
    retriever = DenseRetriever(articles)
    results = retriever.search(Query(text="net capital requirement"), top_k=5)
    for item in results:
        assert 0.0 <= item.score <= 1.0


def test_dense_matches_on_character_variants(articles):
    """The dense retriever finds an article through a character variant."""
    retriever = DenseRetriever(articles)
    results = retriever.search(Query(text="hair cuts on collateral"), top_k=5)
    assert results


def test_hybrid_fuses_both_rankings(articles):
    """The hybrid retriever returns fused evidence."""
    retriever = HybridRetriever(articles)
    evidence = retriever.search(Query(text="position limit contracts"), top_k=5)
    assert evidence
    assert evidence[0].rank == 1
    assert evidence[0].score > 0


def test_hybrid_scores_decrease_with_rank(articles):
    """The fused scores are ordered by rank."""
    retriever = HybridRetriever(articles)
    evidence = retriever.search(Query(text="margin requirement"), top_k=5)
    scores = [item.score for item in evidence]
    assert scores == sorted(scores, reverse=True)


def test_hybrid_records_matched_terms(articles):
    """The evidence records which query terms it matched."""
    retriever = HybridRetriever(articles)
    evidence = retriever.search(Query(text="net capital requirement"), top_k=5)
    assert evidence[0].matched_terms


def test_build_retriever_selects_the_strategy(articles):
    """The strategy string selects the retriever."""
    assert isinstance(build_retriever(articles, "bm25"), LexicalRetriever)
    assert isinstance(build_retriever(articles, "dense"), DenseRetriever)
    assert isinstance(build_retriever(articles, "hybrid"), HybridRetriever)


def test_build_retriever_rejects_an_unknown_strategy(articles):
    """An unknown strategy is rejected."""
    with pytest.raises(ValueError):
        build_retriever(articles, "magic")


def test_retrieval_finds_the_article_that_states_the_rule(articles):
    """A specific question retrieves the article that states the rule."""
    from regulrag.qgen import build_dataset

    questions = build_dataset(articles, seed=20240701)
    retriever = HybridRetriever(articles)

    hits = 0
    total = 0
    for question in questions:
        if question.answer_type != "threshold":
            continue
        total += 1
        found = retriever.search(question.to_query(), top_k=5)
        if any(item.article.article_id == question.target_article_id for item in found):
            hits += 1

    assert total > 0
    assert hits / total > 0.9
