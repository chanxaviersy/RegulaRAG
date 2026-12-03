"""Tests for question generation over the regulations."""

from __future__ import annotations

import pytest

from regulrag.corpus import all_articles, build_corpus
from regulrag.domain import QueryKind
from regulrag.qgen import build_dataset, split_questions


@pytest.fixture(scope="module")
def articles():
    """Return the articles of a generated corpus."""
    return all_articles(build_corpus(seed=20240701))


@pytest.fixture(scope="module")
def questions(articles):
    """Return the generated question set."""
    return build_dataset(articles, seed=20240701)


def test_questions_are_generated(questions):
    """The corpus produces questions."""
    assert len(questions) > 0


def test_question_ids_are_unique(questions):
    """Every question has its own identifier."""
    identifiers = [question.question_id for question in questions]
    assert len(identifiers) == len(set(identifiers))


def test_answers_appear_in_their_article(questions, articles):
    """Every answer is a literal span of the article it answers."""
    by_id = {article.article_id: article for article in articles}
    for question in questions:
        article = by_id[question.target_article_id]
        assert question.answer in article.text, question.question_id


def test_answer_offsets_are_correct(questions, articles):
    """The recorded offsets locate the answer exactly."""
    by_id = {article.article_id: article for article in articles}
    for question in questions:
        article = by_id[question.target_article_id]
        actual = article.text[question.answer_start : question.answer_end]
        assert actual == question.answer, question.question_id


def test_questions_name_their_instrument(questions, articles):
    """A question names the instrument its article governs."""
    by_id = {article.article_id: article for article in articles}
    for question in questions:
        article = by_id[question.target_article_id]
        assert article.instrument.value in question.text.lower(), question.question_id


def test_questions_name_their_market_segment(questions, articles):
    """A question names the market segment its article governs."""
    by_id = {article.article_id: article for article in articles}
    for question in questions:
        article = by_id[question.target_article_id]
        assert article.market_segment in question.text.lower(), question.question_id


def test_every_answer_type_is_present(questions):
    """The question set covers each kind of question."""
    kinds = {question.answer_type for question in questions}
    assert "threshold" in kinds
    assert "obligation" in kinds
    assert "scope" in kinds


def test_threshold_questions_name_their_threshold(questions):
    """A threshold question names the threshold it asks about."""
    for question in questions:
        if question.answer_type != "threshold":
            continue
        assert question.threshold_band
        assert question.focus


def test_obligation_questions_focus_on_a_duty(questions):
    """An obligation question focuses on a specific duty."""
    for question in questions:
        if question.answer_type != "obligation":
            continue
        assert question.focus
        assert question.focus.startswith(("must", "should", "may"))


def test_questions_convert_to_queries(questions):
    """A question becomes a query that carries its focus."""
    for question in questions:
        query = question.to_query()
        assert query.text == question.text
        assert query.focus == question.focus


def test_split_keeps_regulations_apart(questions):
    """The split puts no regulation on both sides."""
    train, test = split_questions(questions, test_ratio=0.25, seed=42)
    assert train and test

    def regulation_of(question):
        return question.target_article_id.split("-ART-")[0]

    train_regulations = {regulation_of(q) for q in train}
    test_regulations = {regulation_of(q) for q in test}
    assert not train_regulations & test_regulations


def test_split_covers_every_question(questions):
    """The split loses no questions."""
    train, test = split_questions(questions, test_ratio=0.25, seed=42)
    assert len(train) + len(test) == len(questions)


def test_split_is_deterministic(questions):
    """The same seed produces the same split."""
    first = split_questions(questions, seed=42)
    second = split_questions(questions, seed=42)
    assert [q.question_id for q in first[0]] == [q.question_id for q in second[0]]
    assert [q.question_id for q in first[1]] == [q.question_id for q in second[1]]


def test_question_kinds_are_valid(questions):
    """Every question has a known kind."""
    for question in questions:
        assert isinstance(question.kind, QueryKind)
