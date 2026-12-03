"""RegulaRAG: retrieval-augmented question answering over financial regulations.

The package answers a compliance question by retrieving the regulatory
articles that bear on it and quoting them as the answer. Every answer
carries the citations it rests on and the spans it quoted, and the system
abstains rather than answering when the evidence does not support a reply.
"""

from __future__ import annotations

from regulrag.domain import (
    Answer,
    AnswerSpan,
    Article,
    ArticleStatus,
    Authority,
    EvaluationResult,
    Evidence,
    Instrument,
    Obligation,
    Query,
    QueryKind,
    Regulation,
)

__version__ = "1.0.0"

__all__ = [
    "Answer",
    "AnswerSpan",
    "Article",
    "ArticleStatus",
    "Authority",
    "EvaluationResult",
    "Evidence",
    "Instrument",
    "Obligation",
    "Query",
    "QueryKind",
    "Regulation",
    "__version__",
]
