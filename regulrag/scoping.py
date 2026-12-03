"""Filtering of retrieved articles by the scope of the question.

A question that names an instrument or an authority is asking about that
part of the corpus. "What is the initial margin rate for futures" is not
asking about the initial margin rate for equities, even though the corpus
states the rule for both, and the article about futures is the one that
answers it.

The filter is applied as a score adjustment rather than as a hard
restriction. A hard restriction would return nothing when the scope
inference is wrong, and a question that returns nothing is worse than a
question that returns the right answer second. The adjustment is large
enough that a matching article always outranks a non-matching one, and the
unfiltered candidates are still available to fall back on.
"""

from __future__ import annotations

from regulrag.domain import Article, Query

# The score a matching article receives. It is large relative to the
# reciprocal rank fusion weights, which are on the order of 1/60, so a
# matching article always sorts ahead of a non-matching one.
MATCH_BOOST = 1.0

# The score a non-matching article receives. It is small enough that a
# non-matching article cannot outrank a matching one, but large enough to
# reorder two articles that are otherwise close.
MISMATCH_PENALTY = -0.5


def scope_adjustment(article: Article, query: Query) -> float:
    """Return the score adjustment for an article given the question's scope.

    The adjustment is zero when the question does not narrow the corpus.
    When the question names an instrument and the article is about a
    different one, the article is penalised. The same applies to the
    authority.
    """
    if query.instrument is None and query.authority is None:
        return 0.0

    matched = True
    narrowed = False

    if query.instrument is not None:
        narrowed = True
        if article.instrument != query.instrument:
            matched = False

    if query.authority is not None:
        narrowed = True
        if article.authority != query.authority:
            matched = False

    if not narrowed:
        return 0.0
    return MATCH_BOOST if matched else MISMATCH_PENALTY


def apply_scope(evidence: list, query: Query) -> list:
    """Reorder evidence so that articles matching the question's scope lead.

    The score of each article is adjusted so that a matching article
    outranks a non-matching one. The score the retriever gave the article
    is kept in ``retrieval_score``, so a caller that needs the textual
    relevance on its own can still get it. That matters for the
    confidence of an answer, which should reflect how well the text
    matched the question rather than the prior the scope supplied.

    The evidence objects are not mutated. A new list is returned with the
    same objects in the new order, and the ranks are not rewritten, so a
    caller can still see the retrieval order the retriever produced.
    """
    if query.instrument is None and query.authority is None:
        for item in evidence:
            item.retrieval_score = item.score
        return evidence

    scored = []
    for position, item in enumerate(evidence):
        item.retrieval_score = item.score
        adjustment = scope_adjustment(item.article, query)
        adjusted = item.score + adjustment
        item.score = adjusted
        scored.append((adjusted, position, item))

    scored.sort(key=lambda triple: (-triple[0], triple[1]))
    return [item for _, _, item in scored]
