"""Core types for the regulatory retrieval-augmented question answering system.

The system answers a question about a financial regulation by retrieving the
relevant regulatory articles, then synthesising an answer that cites them.

The types here separate the three things that are easy to conflate: the
regulatory text itself (:class:`Article`), the evidence retrieved for a
particular question (:class:`Evidence`), and the answer produced from that
evidence (:class:`Answer`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Authority(str, Enum):
    """The body that issued a regulation."""

    SEC = "SEC"
    FINRA = "FINRA"
    CFTC = "CFTC"
    FRB = "FRB"
    OCC = "OCC"
    BASEL = "BASEL"


class Instrument(str, Enum):
    """The financial instrument a regulation applies to."""

    EQUITY = "equity"
    OPTION = "option"
    FUTURE = "future"
    SWAP = "swap"
    BOND = "bond"
    BANK = "bank"
    FUND = "fund"


class ArticleStatus(str, Enum):
    """Whether an article is in force, superseded, or newly proposed."""

    IN_FORCE = "in_force"
    SUPERSEDED = "superseded"
    PROPOSED = "proposed"


class Obligation(str, Enum):
    """The kind of duty an article imposes."""

    MUST = "must"
    MUST_NOT = "must_not"
    SHOULD = "should"
    MAY = "may"


class QueryKind(str, Enum):
    """The shape of a user question, which drives the retrieval strategy."""

    THRESHOLD = "threshold"
    DEFINITION = "definition"
    PROCEDURE = "procedure"
    SCOPE = "scope"
    PENALTY = "penalty"
    EXEMPTION = "exemption"


@dataclass(frozen=True)
class Article:
    """A single article of a regulation.

    An article is the unit of retrieval. It carries its own citation so that
    an answer can point back to the rule it relies on, and it records the
    obligations it imposes so that a question can be matched against the
    kind of duty being asked about.
    """

    article_id: str
    regulation_id: str
    title: str
    section: str
    text: str
    authority: Authority
    instrument: Instrument
    status: ArticleStatus
    obligations: tuple[Obligation, ...] = ()
    tags: tuple[str, ...] = ()
    numeric_thresholds: tuple[tuple[str, float], ...] = ()
    effective_date: str = ""
    market_segment: str = ""

    @property
    def citation(self) -> str:
        """Return the human-readable citation for the article.

        The article identifier is included so that a citation can be
        resolved back to exactly one article. The section alone would not
        be enough, because a regulation has several articles and they can
        share a section name.
        """
        return (
            f"{self.regulation_id} § {self.section} "
            f"[{self.article_id}] ({self.authority.value})"
        )

    @property
    def is_binding(self) -> bool:
        """Whether the article currently imposes requirements."""
        return self.status == ArticleStatus.IN_FORCE

    def token_set(self) -> set[str]:
        """Return the set of lowercase tokens in the article text."""
        return {token for token in _tokenize(self.text) if len(token) > 1}


@dataclass(frozen=True)
class Regulation:
    """A named regulation with its constituent articles."""

    regulation_id: str
    name: str
    authority: Authority
    year: int
    articles: tuple[Article, ...] = ()

    def by_id(self, article_id: str) -> Article | None:
        """Return an article by its identifier."""
        for article in self.articles:
            if article.article_id == article_id:
                return article
        return None


@dataclass
class Query:
    """A user question about the regulations.

    The ``focus`` field names the specific rule the question is about, such
    as a duty or a threshold. When it is set, the synthesiser looks for
    that rule directly instead of choosing a sentence by matching words.
    That is what lets an answer be precise when the article states several
    rules.
    """

    text: str
    kind: QueryKind = QueryKind.DEFINITION
    instrument: Instrument | None = None
    authority: Authority | None = None
    query_id: str = "Q-inference"
    focus: str = ""
    threshold_band: str = ""

    def terms(self) -> list[str]:
        """Return the query's content terms in lowercase."""
        return [token for token in _tokenize(self.text) if len(token) > 1]


@dataclass
class Evidence:
    """An article selected by the retriever, with its relevance score.

    ``score`` is the score the article was ranked by, after any scope
    adjustment. ``retrieval_score`` is the score the retriever gave it
    before the adjustment, so a caller that needs the textual relevance
    on its own can read it there.
    """

    article: Article
    score: float
    lexical_score: float = 0.0
    dense_score: float = 0.0
    rank: int = 0
    matched_terms: tuple[str, ...] = ()
    retrieval_score: float = 0.0

    @property
    def citation(self) -> str:
        """Return the citation of the underlying article."""
        return self.article.citation


@dataclass
class AnswerSpan:
    """A span of text quoted from an article in support of an answer."""

    article_id: str
    text: str
    start: int
    end: int


@dataclass
class Answer:
    """A synthesised answer with the evidence it rests on.

    The answer never asserts anything the evidence does not support. The
    ``grounded`` flag records whether every sentence could be traced back to
    a retrieved article.

    The ``text`` holds the concise answer that answers the question, and
    ``supporting_text`` holds the full quotation it was drawn from. Both are
    verbatim spans of the corpus, so both can be checked against the
    articles.
    """

    text: str
    evidence: list[Evidence] = field(default_factory=list)
    spans: list[AnswerSpan] = field(default_factory=list)
    confidence: float = 0.0
    grounded: bool = True
    abstained: bool = False
    supporting_text: str = ""

    @property
    def citations(self) -> list[str]:
        """Return the citations backing the answer, in order."""
        return [item.citation for item in self.evidence]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable representation."""
        return {
            "text": self.text,
            "supporting_text": self.supporting_text,
            "citations": self.citations,
            "confidence": round(self.confidence, 4),
            "grounded": self.grounded,
            "abstained": self.abstained,
            "evidence": [
                {
                    "article_id": item.article.article_id,
                    "citation": item.citation,
                    "score": round(item.score, 4),
                    "lexical_score": round(item.lexical_score, 4),
                    "dense_score": round(item.dense_score, 4),
                    "rank": item.rank,
                    "matched_terms": list(item.matched_terms),
                    "title": item.article.title,
                    "status": item.article.status.value,
                }
                for item in self.evidence
            ],
            "spans": [
                {
                    "article_id": span.article_id,
                    "text": span.text,
                    "start": span.start,
                    "end": span.end,
                }
                for span in self.spans
            ],
        }


@dataclass
class EvaluationResult:
    """Scores for a set of answers against their expected answers."""

    question_id: str
    exact_match: float
    f1: float
    citation_precision: float
    citation_recall: float
    faithfulness: float
    abstention_correct: bool = False

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable representation."""
        return {
            "question_id": self.question_id,
            "exact_match": self.exact_match,
            "f1": self.f1,
            "citation_precision": self.citation_precision,
            "citation_recall": self.citation_recall,
            "faithfulness": self.faithfulness,
            "abstention_correct": self.abstention_correct,
        }


_STOPWORDS = frozenset(
    {
        "a", "an", "the", "of", "to", "in", "for", "on", "at", "by", "is",
        "are", "be", "as", "and", "or", "any", "all", "it", "that", "this",
        "with", "from", "what", "which", "who", "how", "does", "do", "did",
        "can", "may", "must", "should", "shall", "will", "would", "there",
    }
)


def _tokenize(text: str) -> list[str]:
    """Split text into lowercase word tokens."""
    cleaned = []
    current: list[str] = []
    for character in text.lower():
        if character.isalnum():
            current.append(character)
        else:
            if current:
                cleaned.append("".join(current))
                current = []
    if current:
        cleaned.append("".join(current))
    return cleaned


def content_terms(text: str) -> list[str]:
    """Return the content-bearing tokens of a text."""
    return [token for token in _tokenize(text) if token not in _STOPWORDS]
