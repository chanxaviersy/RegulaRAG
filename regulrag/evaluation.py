"""Evaluation of retrieval, answers, citations, and faithfulness.

Four things are measured, because a retrieval-augmented system can fail in
four distinct ways.

Retrieval is measured with recall at k and mean reciprocal rank, which say
whether the article that holds the answer was retrieved at all.

The answer text is measured with exact match and token F1, which say
whether the answer states the right thing.

Citations are measured with precision and recall, which say whether the
system pointed at the right articles and did not pad the answer with
irrelevant ones.

Faithfulness is measured by checking that every span quoted in the answer
appears verbatim in the cited article. This is the check that distinguishes
a grounded answer from a fluent one, and it is the reason the synthesiser
quotes the corpus rather than paraphrasing it.
"""

from __future__ import annotations

import re
from collections import Counter

from regulrag.domain import Answer, Article, EvaluationResult, content_terms

_ARTICLES_PATTERN = re.compile(r"\b([a-z]+|\d+)\b")


def normalize_answer(text: str) -> str:
    """Normalise an answer for comparison.

    Case, punctuation, and articles are removed, because two answers that
    differ only in those respects mean the same thing.
    """
    lowered = text.lower()
    without_punctuation = re.sub(r"[^\w\s]", " ", lowered)
    tokens = [token for token in without_punctuation.split() if token not in {"a", "an", "the"}]
    return " ".join(tokens)


def exact_match(prediction: str, reference: str) -> float:
    """Return 1.0 when the two answers normalise to the same string."""
    return 1.0 if normalize_answer(prediction) == normalize_answer(reference) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    """Return the token-level F1 of two answers."""
    predicted_tokens = normalize_answer(prediction).split()
    reference_tokens = normalize_answer(reference).split()

    if not predicted_tokens or not reference_tokens:
        return float(predicted_tokens == reference_tokens)

    common = Counter(predicted_tokens) & Counter(reference_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def answer_contains(prediction: str, reference: str) -> float:
    """Return 1.0 when the reference appears inside the prediction.

    A regulatory answer quotes the requirement and adds its context, so the
    expected answer is often a substring rather than the whole response.
    """
    predicted = normalize_answer(prediction)
    expected = normalize_answer(reference)
    if not expected:
        return 0.0
    return 1.0 if expected in predicted else 0.0


def retrieval_metrics(
    retrieved: dict[str, list[str]],
    targets: dict[str, str],
    k: int = 5,
) -> dict[str, float]:
    """Compute recall at k and mean reciprocal rank for a set of queries."""
    recall_total = 0.0
    reciprocal_total = 0.0
    counted = 0

    for query_id, target in targets.items():
        passages = retrieved.get(query_id, [])
        counted += 1

        if target in passages[:k]:
            recall_total += 1.0

        rank = 0
        for position, passage_id in enumerate(passages, start=1):
            if passage_id == target:
                rank = position
                break
        if rank:
            reciprocal_total += 1.0 / rank

    if not counted:
        return {"recall_at_k": 0.0, "mrr": 0.0, "queries": 0}

    return {
        "recall_at_k": recall_total / counted,
        "mrr": reciprocal_total / counted,
        "queries": float(counted),
    }


def citation_metrics(
    cited: list[str], expected: tuple[str, ...]
) -> tuple[float, float]:
    """Return the precision and recall of the citations.

    A citation is correct when it names an article the answer should have
    rested on. Precision penalises citing articles that were not needed;
    recall penalises failing to cite the ones that were.
    """
    if not expected:
        return (1.0 if not cited else 0.0, 1.0)

    cited_set = set(cited)
    expected_set = set(expected)

    precision = len(cited_set & expected_set) / len(cited_set) if cited_set else 0.0
    recall = len(cited_set & expected_set) / len(expected_set)
    return precision, recall


def faithfulness(
    answer: Answer,
    articles_by_id: dict[str, Article],
) -> float:
    """Return the fraction of quoted spans that appear in their source.

    A span is faithful when the article it names contains exactly that
    text. Any span that cannot be found is a fabrication, and the score
    reflects how much of the answer rests on such spans.
    """
    if not answer.spans:
        return 0.0 if answer.text else 1.0

    faithful = 0
    for span in answer.spans:
        article = articles_by_id.get(span.article_id)
        if article is None:
            continue
        if article.text[span.start : span.end] == span.text:
            faithful += 1

    return faithful / len(answer.spans)


def evaluate_answer(
    question_id: str,
    answer: Answer,
    expected_answer: str,
    expected_citations: tuple[str, ...],
    articles_by_id: dict[str, Article],
    should_abstain: bool = False,
) -> EvaluationResult:
    """Score a single answer against its expected answer and citations."""
    if should_abstain:
        # An unanswerable question should produce no answer at all.
        correct = answer.abstained
        return EvaluationResult(
            question_id=question_id,
            exact_match=float(correct),
            f1=float(correct),
            citation_precision=float(correct),
            citation_recall=float(correct),
            faithfulness=faithfulness(answer, articles_by_id),
            abstention_correct=correct,
        )

    if answer.abstained:
        return EvaluationResult(
            question_id=question_id,
            exact_match=0.0,
            f1=0.0,
            citation_precision=0.0,
            citation_recall=0.0,
            faithfulness=faithfulness(answer, articles_by_id),
            abstention_correct=False,
        )

    cited = [item.article.article_id for item in answer.evidence]
    precision, recall = citation_metrics(cited, expected_citations)

    # The expected answer counts as found when it appears either in the
    # concise answer or in the quotation the answer was drawn from. A
    # reviewer looking at the supporting text should see the answer.
    found = max(
        answer_contains(answer.text, expected_answer),
        answer_contains(answer.supporting_text, expected_answer),
    )

    return EvaluationResult(
        question_id=question_id,
        exact_match=found,
        f1=max(
            token_f1(answer.text, expected_answer),
            token_f1(answer.supporting_text, expected_answer),
        ),
        citation_precision=precision,
        citation_recall=recall,
        faithfulness=faithfulness(answer, articles_by_id),
        abstention_correct=False,
    )


def aggregate(results: list[EvaluationResult]) -> dict[str, float]:
    """Average a set of evaluation results."""
    if not results:
        return {
            "exact_match": 0.0,
            "f1": 0.0,
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "faithfulness": 0.0,
            "abstention_accuracy": 0.0,
            "questions": 0.0,
        }

    def mean(attribute: str) -> float:
        return sum(getattr(result, attribute) for result in results) / len(results)

    return {
        "exact_match": mean("exact_match"),
        "f1": mean("f1"),
        "citation_precision": mean("citation_precision"),
        "citation_recall": mean("citation_recall"),
        "faithfulness": mean("faithfulness"),
        "abstention_accuracy": mean("abstention_correct"),
        "questions": float(len(results)),
    }


def content_overlap(prediction: str, reference: str) -> float:
    """Return the fraction of the reference's content terms in the answer.

    This is a softer measure than exact match, used to see whether an
    answer addresses the right topic even when it is not phrased the same
    way.
    """
    expected = set(content_terms(reference))
    if not expected:
        return 0.0
    predicted = set(content_terms(prediction))
    return len(expected & predicted) / len(expected)
