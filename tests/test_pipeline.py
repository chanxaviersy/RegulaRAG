"""Tests for the evaluation metrics and the end-to-end pipeline."""

from __future__ import annotations

import pytest

from regulrag.domain import Answer, AnswerSpan, Evidence
from regulrag.evaluation import (
    aggregate,
    answer_contains,
    citation_metrics,
    content_overlap,
    evaluate_answer,
    exact_match,
    faithfulness,
    normalize_answer,
    retrieval_metrics,
    token_f1,
)
from regulrag.pipeline import PipelineConfig, build_pipeline, evaluate_pipeline


@pytest.fixture(scope="module")
def articles():
    """Return the articles of a generated corpus."""
    from regulrag.corpus import all_articles, build_corpus

    return all_articles(build_corpus(seed=20240701))


def test_normalize_answer_removes_punctuation_and_articles():
    """Normalising strips punctuation, case, and articles."""
    assert normalize_answer("The  Limit, in Contracts.") == "limit in contracts"


def test_exact_match_ignores_formatting():
    """Two answers that differ only in formatting match exactly."""
    assert exact_match("The Limit.", "limit") == 1.0
    assert exact_match("limit", "other") == 0.0


def test_token_f1_rewards_partial_overlap():
    """A partly correct answer scores between zero and one."""
    score = token_f1("initial margin requirement", "initial margin collection")
    assert 0.0 < score < 1.0


def test_token_f1_is_zero_when_nothing_overlaps():
    """Two unrelated answers score zero."""
    assert token_f1("alpha beta", "gamma delta") == 0.0


def test_answer_contains_finds_a_substring():
    """An expected answer inside a longer answer counts as found."""
    assert answer_contains("The limit is 6,947,500 contracts", "6,947,500") == 1.0
    assert answer_contains("The limit is 6,947,500 contracts", "12") == 0.0


def test_citation_metrics_measure_precision_and_recall():
    """Precision penalises extra citations, recall penalises missing ones."""
    precision, recall = citation_metrics(["A", "B"], ("A",))
    assert precision == 0.5
    assert recall == 1.0


def test_citation_metrics_with_no_expected_citations():
    """With no expected citations, citing anything is wrong."""
    precision, recall = citation_metrics([], ())
    assert precision == 1.0
    assert recall == 1.0


def test_retrieval_metrics_compute_recall_and_mrr():
    """Recall and mean reciprocal rank describe the retrieval."""
    retrieved = {"q1": ["a", "b", "c"], "q2": ["x", "y"]}
    targets = {"q1": "b", "q2": "z"}
    scores = retrieval_metrics(retrieved, targets, k=3)
    assert scores["recall_at_k"] == 0.5
    assert scores["mrr"] == (1 / 2 + 0) / 2


def test_faithfulness_detects_a_fabricated_span(articles):
    """A span that is not in the article is unfaithful."""
    article = articles[0]
    good = Answer(
        text="x",
        spans=[
            AnswerSpan(
                article_id=article.article_id,
                text=article.text[:20],
                start=0,
                end=20,
            )
        ],
    )
    bad = Answer(
        text="x",
        spans=[
            AnswerSpan(
                article_id=article.article_id,
                text="this text is not in the article",
                start=0,
                end=31,
            )
        ],
    )
    by_id = {item.article_id: item for item in articles}
    assert faithfulness(good, by_id) == 1.0
    assert faithfulness(bad, by_id) == 0.0


def test_evaluate_answer_scores_an_abstention_as_a_failure():
    """Abstaining when an answer is expected scores zero."""
    result = evaluate_answer(
        question_id="q",
        answer=Answer(text="", abstained=True),
        expected_answer="6,947,500",
        expected_citations=("A",),
        articles_by_id={},
    )
    assert result.exact_match == 0.0
    assert result.abstention_correct is False


def test_evaluate_answer_accepts_an_abstention_when_one_is_expected():
    """Abstaining on an unanswerable question is correct."""
    result = evaluate_answer(
        question_id="q",
        answer=Answer(text="", abstained=True),
        expected_answer="",
        expected_citations=(),
        articles_by_id={},
        should_abstain=True,
    )
    assert result.abstention_correct is True
    assert result.exact_match == 1.0


def test_aggregate_averages_the_results():
    """The aggregate is the mean of the per-question scores."""
    results = evaluate_pipeline()[1]
    scores = aggregate(results)
    assert scores["questions"] == len(results)
    assert 0.0 <= scores["exact_match"] <= 1.0
    assert 0.0 <= scores["faithfulness"] <= 1.0


def test_content_overlap_measures_shared_terms():
    """The overlap is the fraction of the reference's terms present."""
    assert content_overlap("the initial margin rule", "initial margin") == 1.0
    assert content_overlap("something else", "initial margin") < 1.0


@pytest.fixture(scope="module")
def pipeline():
    """Return a pipeline over the default corpus."""
    return build_pipeline()


def test_pipeline_answers_a_question(pipeline):
    """The pipeline answers a question with citations."""
    from regulrag.domain import Query

    result = pipeline.answer(
        Query(
            text="What is the equity position limit in contracts for clearing member firms?"
        )
    )
    assert result.text
    assert result.citations
    assert result.grounded


def test_pipeline_retrieves_articles(pipeline):
    """The pipeline retrieves articles for a question."""
    from regulrag.domain import Query

    evidence = pipeline.retrieve(Query(text="net capital requirement"))
    assert evidence
    assert all(item.rank > 0 for item in evidence)


def test_pipeline_reports_the_corpus_summary(pipeline):
    """The pipeline summarises the corpus it serves."""
    summary = pipeline.corpus_summary()
    assert summary["articles"] > 0
    assert summary["regulations"] > 0


def test_evaluation_reports_high_retrieval_recall():
    """The pipeline retrieves the right article for most questions."""
    scores, _, _ = evaluate_pipeline()
    assert scores["recall_at_k"] > 0.85
    assert scores["mrr"] > 0.7


def test_evaluation_reports_perfect_faithfulness():
    """Every quoted span comes from the article it names."""
    scores, _, _ = evaluate_pipeline()
    assert scores["faithfulness"] == 1.0
