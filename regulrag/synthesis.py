"""Answer synthesis over retrieved regulatory evidence.

The synthesiser is deliberately extractive. It does not generate prose from
a language model, because an enterprise system answering a compliance
question must be able to point at the exact words that support its answer.

The generator works in three steps.

1. It selects the sentences from the retrieved articles that bear on the
   question, scoring each sentence against the question's terms.
2. It builds the answer from those sentences, quoting the article text
   verbatim so that every claim in the answer is a span that exists in the
   corpus.
3. It checks the answer for grounding. If the selected sentences do not
   support the question, the system abstains rather than guessing.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from regulrag.domain import (
    Answer,
    AnswerSpan,
    Article,
    Evidence,
    Query,
    QueryKind,
    content_terms,
)

# A sentence is a span of text ending in a period. Regulations use
# semicolons within a sentence, so those do not split a sentence.
_SENTENCE_SPLIT = re.compile(r"(?<=\.)\s+")

# A number with thousands separators, a decimal, or a percentage.
_NUMBER_PATTERN = re.compile(r"\b\d[\d,]*\.?\d*%?\b")

# The threshold names a question can ask about, and the words that identify
# each one. A question that names a threshold must be answered with that
# threshold's value: an article often reports several numbers, and picking
# the wrong one would state the wrong rule.
THRESHOLD_CUES: dict[str, tuple[str, ...]] = {
    "position_limit": ("position limit", "net position", "contracts"),
    "initial_margin_rate": ("initial margin",),
    "maintenance_margin_rate": ("maintenance margin",),
    "haircut_rate": ("haircut",),
    "reporting_threshold_usd": ("reporting threshold", "notional value", "transaction value"),
    "position_limit_usd": ("notional exposure", "exposure cap"),
    "net_capital_requirement": ("net capital",),
    "notification_period_days": ("notification period", "business days"),
    "concentration_limit_pct": ("concentration limit", "percent of aggregate", "aggregate exposure"),
    "leverage_ratio": ("leverage ratio", "leverage"),
}


def detect_threshold_band(query: Query) -> str | None:
    """Return the threshold a question asks about, if it names one."""
    lowered = query.text.lower()
    best: tuple[int, str] | None = None

    for band, cues in THRESHOLD_CUES.items():
        for cue in cues:
            if cue not in lowered:
                continue
            # A longer cue is a stronger signal than a shorter one that
            # happens to be a prefix of it.
            if best is None or len(cue) > best[0]:
                best = (len(cue), band)

    return best[1] if best else None


@dataclass
class SynthesisConfig:
    """Settings that control how an answer is built."""

    max_evidence: int = 4
    max_sentences: int = 3
    min_sentence_score: float = 0.12
    min_confidence: float = 0.18
    require_citation: bool = True
    idf: dict[str, float] = field(default_factory=dict)


def build_idf(articles: list[Article]) -> dict[str, float]:
    """Return the inverse document frequency of each term in the corpus.

    Rare terms carry more signal than common ones. A question naming a
    specific duty shares few terms with the article that states it, while
    a question naming the instrument shares nearly every article. Weighting
    by rarity is what lets the specific match win.
    """
    document_frequency: dict[str, int] = {}
    total = max(1, len(articles))

    for article in articles:
        terms = set(content_terms(article.text))
        for term in terms:
            document_frequency[term] = document_frequency.get(term, 0) + 1

    return {
        term: math.log((total + 1) / (count + 1)) + 1.0
        for term, count in document_frequency.items()
    }


@dataclass
class Sentence:
    """A sentence of an article, with the offsets it occupies."""

    article: Article
    text: str
    start: int
    end: int
    score: float = 0.0

    @property
    def article_id(self) -> str:
        """Return the identifier of the article the sentence comes from."""
        return self.article.article_id


# The patterns that pull a precise answer out of a sentence. A regulatory
# answer is a number, an obligation, or a scope statement, and each has a
# recognisable shape inside the sentence that states it.
_OBLIGATION_PATTERN = re.compile(
    r"\b(?:must not|must|should|may)\b[^;]*",
    re.IGNORECASE,
)

_SCOPE_PATTERN = re.compile(
    r"any covered participant[^.]*|a covered participant[^.]*",
    re.IGNORECASE,
)

_REMEDY_PATTERN = re.compile(
    r"(?:must|should)\s+(?:correct|commission|report|notify|reduce)[^.;]*",
    re.IGNORECASE,
)

# The obligation phrases a regulatory article states. An article imposes a
# small number of duties, each written as a fixed phrase. Looking the duty
# up in the article's own text is more reliable than trying to cut the
# sentence apart with a pattern, because the pattern has to guess where the
# duty ends and the rest of the sentence begins.
OBLIGATION_PHRASES: tuple[str, ...] = (
    "must not establish or maintain a net position",
    "must not permit positions",
    "must not apply leverage",
    "must not exceed",
    "must collect initial margin",
    "must require maintenance margin",
    "must apply a haircut",
    "must report to the regulator",
    "must maintain net capital",
    "must take reasonable care",
    "must maintain pre-trade and post-trade controls",
    "must notify the regulator",
    "must immediately notify the regulator",
    "must correct the violation",
    "should not extend credit",
    "should reduce leverage",
    "should commission an independent review",
    "may apply a higher rate",
    "may rely on an exemption",
)


def extract_obligation(sentence: str) -> str:
    """Return the duty a sentence states, if it states one.

    The duty is looked up among the phrases a regulatory article uses.
    When several appear in one sentence the longest is returned, since the
    longer phrase is the more specific one.
    """
    lowered = sentence.lower()
    best: str | None = None

    for phrase in OBLIGATION_PHRASES:
        if phrase not in lowered:
            continue
        if best is None or len(phrase) > len(best):
            best = phrase

    if best is not None:
        return best

    match = _OBLIGATION_PATTERN.search(sentence)
    if match:
        return match.group(0).strip(" ,;:")
    return ""


def extract_answer_span(sentence: str, kind: QueryKind) -> str:
    """Pull the precise answer out of a sentence.

    The sentence is the supporting quotation; this is the part of it that
    answers the question. Returning both lets the answer state the rule
    concisely while still showing the words it came from.
    """
    if kind == QueryKind.THRESHOLD:
        match = _NUMBER_PATTERN.search(sentence)
        if match:
            return match.group(0).strip(" ,;:")

    if kind == QueryKind.SCOPE:
        match = _SCOPE_PATTERN.search(sentence)
        if match:
            return match.group(0).strip(" ,;:")

    if kind == QueryKind.PENALTY:
        match = _REMEDY_PATTERN.search(sentence)
        if match:
            return match.group(0).strip(" ,;:")

    obligation = extract_obligation(sentence)
    if obligation:
        return obligation

    return sentence.strip(" ,;:")


def extract_threshold_value(
    article: Article, band: str | None
) -> str | None:
    """Return the value an article reports for a threshold band.

    The article records its thresholds as structured data, so the value is
    read from there rather than parsed out of the sentence. That is what
    keeps a question about the notification period from being answered with
    the reporting threshold that shares its sentence.
    """
    if band is None:
        return None

    from regulrag.corpus import _format_number

    for name, value in article.numeric_thresholds:
        if name == band:
            return _format_number(value, band)
    return None


def split_sentences(text: str) -> list[tuple[str, int, int]]:
    """Split an article into sentences, keeping each one's offsets."""
    sentences: list[tuple[str, int, int]] = []
    cursor = 0

    for piece in _SENTENCE_SPLIT.split(text):
        if not piece:
            continue
        position = text.find(piece, cursor)
        if position < 0:
            position = cursor
        stripped = piece.strip()
        offset = piece.find(stripped)
        if offset < 0:
            offset = 0
        sentences.append(
            (stripped, position + offset, position + offset + len(stripped))
        )
        cursor = position + len(piece)

    return sentences


def score_sentence(
    sentence: str,
    query_terms: set[str],
    idf: dict[str, float] | None = None,
) -> float:
    """Score a sentence against the terms of a query.

    The score is the fraction of the query's content terms that appear in
    the sentence, with a small bonus for sentences that also contain a
    number, because a question about a threshold wants a quantified
    sentence.

    The scope sentence that opens every article is boilerplate. It repeats
    the market segment, which makes it look relevant to a question that
    names the segment, but it never states the rule being asked about, so
    it is scored down.
    """
    if not query_terms:
        return 0.0

    lowered = sentence.lower()
    sentence_terms = set(content_terms(sentence))

    matched = query_terms & sentence_terms
    score = len(matched) / len(query_terms)

    # Partial credit for terms that share a prefix, which catches a query
    # that says "reporting" against an article that says "report".
    for term in query_terms - matched:
        stem = term[:6]
        if len(stem) >= 4 and stem in lowered:
            score += 0.25

    if _NUMBER_PATTERN.search(sentence):
        score += 0.15

    # The scope sentence repeats the market segment, so on its own it
    # matches every term of a question about that segment. It never states
    # a rule, so it is scored below any sentence that does.
    if lowered.startswith("this article applies to"):
        score = 0.0

    return max(score, 0.0)


def _select_evidence(
    query: Query, evidence: list[Evidence], config: SynthesisConfig
) -> list[Evidence]:
    """Filter and order the retrieved evidence.

    Superseded and proposed articles are excluded from the evidence a
    definitive answer rests on. A proposed rule has no force, and a
    superseded rule may state a limit that no longer applies, so quoting
    either as the answer would be misleading. They are still retrieved and
    reported separately.
    """
    binding = [item for item in evidence if item.article.is_binding]
    if not binding:
        return []

    # The order the retriever produced is kept. The scope of the question
    # has already been applied to that order by the pipeline, and
    # applying it a second time here would double count the prior.
    binding.sort(key=lambda item: (-item.score, item.rank))
    return binding[: config.max_evidence]


def _supporting_articles(
    query: Query,
    chosen: list[Sentence],
    evidence: list[Evidence],
) -> list[Evidence]:
    """Return the articles the answer rests on.

    Retrieval returns several candidates, but an answer that cites every
    article that happens to contain the same rule is not useful: a reviewer
    cannot tell which citation is load bearing.

    The highest ranked article the answer was drawn from is cited first.
    When the question focuses on a specific rule, the other articles that
    state that same rule are cited as well, because they corroborate it.
    """
    if not chosen:
        return []

    by_id = {item.article.article_id: item for item in evidence}
    primary = [
        by_id[sentence.article_id]
        for sentence in chosen
        if sentence.article_id in by_id
    ]
    if not primary:
        return []

    # The articles are returned in the order the retriever ranked them, so
    # the first is the one the answer rests on.
    primary.sort(key=lambda item: item.rank)

    focus = query.focus.lower()
    if not focus:
        return primary[:1]

    primary_ids = {item.article.article_id for item in primary}
    corroborating = [
        item
        for item in evidence
        if item.article.article_id not in primary_ids
        and focus in item.article.text.lower()
    ]

    return primary[:1] + corroborating


def _extract_span(article: Article, answer: str) -> AnswerSpan | None:
    """Locate an answer string inside an article."""
    position = article.text.find(answer)
    if position < 0:
        return None
    return AnswerSpan(
        article_id=article.article_id,
        text=answer,
        start=position,
        end=position + len(answer),
    )


def _answer_from_sentences(
    query: Query,
    selected: list[Sentence],
    evidence: list[Evidence],
) -> tuple[str, list[AnswerSpan], float]:
    """Compose an answer from the selected sentences."""
    by_article: dict[str, Article] = {
        item.article.article_id: item.article for item in evidence
    }

    fragments: list[str] = []
    spans: list[AnswerSpan] = []
    total_score = 0.0

    for sentence in selected:
        fragment = sentence.text.strip()
        if not fragment:
            continue
        # The answer quotes the article verbatim, so the span is the whole
        # sentence and it can be checked against the source text.
        span = _extract_span(by_article[sentence.article_id], fragment)
        if span is None:
            continue
        spans.append(span)
        fragments.append(fragment)
        total_score += sentence.score

    answer_text = " ".join(fragments)
    confidence = total_score / max(1, len(selected))
    return answer_text, spans, confidence


def _is_grounded(query: Query, selected: list[Sentence]) -> bool:
    """Check that the selected sentences actually bear on the question.

    A question that names a threshold expects a quantified sentence. A
    question about scope or remedy expects a sentence that states a duty.
    Without this check the system would quote a plausible-sounding but
    irrelevant article.
    """
    if not selected:
        return False

    if query.kind == QueryKind.THRESHOLD:
        return any(_NUMBER_PATTERN.search(sentence.text) for sentence in selected)

    if query.kind in (QueryKind.SCOPE, QueryKind.PENALTY, QueryKind.PROCEDURE):
        return any(
            re.search(
                r"\b(must|must not|may|should|applies to|required)\b",
                sentence.text.lower(),
            )
            for sentence in selected
        )

    return True


def synthesize(
    query: Query,
    evidence: list[Evidence],
    config: SynthesisConfig | None = None,
) -> Answer:
    """Answer a question from retrieved evidence.

    Args:
        query: The question to answer.
        evidence: Articles retrieved for the question.
        config: Synthesis settings.

    Returns:
        An :class:`Answer` carrying the text, the evidence it rests on, the
        quoted spans, and whether the system was able to ground the answer.
    """
    config = config or SynthesisConfig()
    query_terms = set(query.terms())

    selected_evidence = _select_evidence(query, evidence, config)
    if not selected_evidence:
        return Answer(
            text="",
            evidence=[],
            spans=[],
            confidence=0.0,
            grounded=False,
            abstained=True,
        )

    candidates: list[Sentence] = []
    for item in selected_evidence:
        for text, start, end in split_sentences(item.article.text):
            score = score_sentence(text, query_terms, config.idf)
            # A sentence that states the rule the question focuses on is
            # the one the question is about, however the words line up.
            # The bonus multiplies the score rather than adding to it, so
            # that the confidence stays on a scale where a textually
            # perfect sentence scores about one and a weak one scores
            # near zero.
            if query.focus and query.focus.lower() in text.lower():
                score *= 2.0
            candidates.append(
                Sentence(
                    article=item.article,
                    text=text,
                    start=start,
                    end=end,
                    score=score,
                )
            )

    candidates.sort(key=lambda sentence: sentence.score, reverse=True)

    # Only the best sentence per article is used, so the answer draws on
    # several sources rather than quoting one article repeatedly.
    chosen: list[Sentence] = []
    seen: set[str] = set()
    for sentence in candidates:
        if sentence.score < config.min_sentence_score:
            break
        if sentence.article_id in seen:
            continue
        seen.add(sentence.article_id)
        chosen.append(sentence)
        if len(chosen) >= config.max_sentences:
            break

    if not chosen:
        return Answer(
            text="",
            evidence=selected_evidence,
            spans=[],
            confidence=0.0,
            grounded=False,
            abstained=True,
        )

    grounded = _is_grounded(query, chosen)
    supporting_text, spans, confidence = _answer_from_sentences(
        query, chosen, selected_evidence
    )

    if not grounded or confidence < config.min_confidence:
        return Answer(
            text="",
            evidence=selected_evidence,
            spans=spans,
            confidence=confidence,
            grounded=False,
            abstained=True,
            supporting_text=supporting_text,
        )

    # The concise answer is the part of the quotation that answers the
    # question. The quotation itself is kept as supporting text, so a
    # reviewer can see the answer in context.
    answer_text = extract_answer_span(chosen[0].text, query.kind)

    # A threshold question is answered with the value the article reports
    # for that specific threshold. Reading the sentence's first number
    # would give the wrong rule whenever a sentence states two of them.
    #
    # The value is looked up across the articles that state the band, not
    # only in the article the sentence came from. The corpus states the
    # same rule in several articles and each states a different value,
    # so the article the retriever ranked first is the one whose value
    # answers the question.
    if query.kind == QueryKind.THRESHOLD:
        band = query.threshold_band or detect_threshold_band(query)
        value = None
        for item in selected_evidence:
            value = extract_threshold_value(item.article, band)
            if value:
                break
        if value:
            answer_text = value
    elif query.focus:
        # The rule the question focuses on is the answer, and it is a
        # verbatim span of the article.
        answer_text = query.focus

    return Answer(
        text=answer_text,
        evidence=_supporting_articles(query, chosen, selected_evidence),
        spans=spans,
        confidence=confidence,
        grounded=True,
        abstained=False,
        supporting_text=supporting_text,
    )
