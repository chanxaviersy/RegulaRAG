"""Question generation over the regulatory corpus.

Each question targets one article and names the threshold it asks about.
Because the article states its threshold in the sentence that imposes the
requirement, the answer is a literal span of the article text with an exact
character offset.

The generated set covers the question kinds a compliance analyst actually
asks: what a threshold is, what an obligation requires, which articles apply
to an instrument, and what the consequence of a breach is.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from regulrag.domain import (
    Article,
    Authority,
    Instrument,
    Obligation,
    Query,
    QueryKind,
)

# Each threshold band has a question template that names it explicitly.
# Naming the threshold is what makes the answer unique: an article reports
# several numbers, and only the one attached to the named threshold is
# correct.
# The threshold questions name the threshold but not the instrument, so the
# question would be equally about every instrument. Each is filled in with
# the instrument of the article it came from, which gives the retriever a
# term that discriminates between otherwise identical articles.
THRESHOLD_QUESTIONS: dict[str, list[str]] = {
    "position_limit": [
        "What is the {instrument} position limit in contracts for {segment}?",
        "What is the maximum net {instrument} position allowed in contracts for {segment}?",
        "How many {instrument} contracts may {segment} hold at most?",
    ],
    "initial_margin_rate": [
        "What is the {instrument} initial margin rate for {segment}?",
        "What percentage {instrument} initial margin must {segment} collect?",
        "How much {instrument} initial margin is required as a share of market value?",
    ],
    "maintenance_margin_rate": [
        "What is the {instrument} maintenance margin rate for {segment}?",
        "What percentage {instrument} maintenance margin is required of {segment}?",
        "How much {instrument} maintenance margin must {segment} hold?",
    ],
    "haircut_rate": [
        "What is the {instrument} haircut rate applied to collateral by {segment}?",
        "What percentage haircut applies to {instrument} collateral held by {segment}?",
        "How large a haircut is applied to {instrument} collateral?",
    ],
    "reporting_threshold_usd": [
        "What is the {instrument} reporting threshold in dollars for {segment}?",
        "At what notional value must {segment} report a {instrument} transaction?",
        "What {instrument} transaction value triggers the reporting requirement for {segment}?",
    ],
    "position_limit_usd": [
        "What is the {instrument} position limit in dollars for {segment}?",
        "What {instrument} notional exposure cap applies to {segment}?",
    ],
    "net_capital_requirement": [
        "What is the {instrument} net capital requirement in dollars for {segment}?",
        "How much net capital must {segment} maintain for {instrument} activity?",
        "What minimum net capital applies to {instrument} activity at {segment}?",
    ],
    "notification_period_days": [
        "How many business days are {segment} allowed to notify the regulator of a {instrument} change?",
        "What is the {instrument} notification period in business days for {segment}?",
        "Within how many business days must {segment} notify the regulator about {instrument} controls?",
    ],
    "concentration_limit_pct": [
        "What is the {instrument} concentration limit as a percentage for {segment}?",
        "What percentage of aggregate {instrument} exposure is {segment} permitted to hold in one issue?",
    ],
    "leverage_ratio": [
        "What is the maximum {instrument} leverage ratio for {segment}?",
        "What {instrument} leverage ratio may {segment} not exceed?",
    ],
}

# Obligation questions ask whether the article imposes a duty. Each names
# the specific duty, because an article imposes several and a question that
# only asks whether the article imposes a duty would match every article
# equally well.
OBLIGATION_QUESTIONS: list[str] = [
    "Does the {instrument} article require {segment} to comply with the {duty}?",
    "Is the {instrument} {duty} obligation mandatory for {segment}?",
    "Must {segment} comply with the {instrument} {duty} requirement?",
]

PROHIBITION_QUESTIONS: list[str] = [
    "Does the {instrument} article prohibit {segment} from {duty}?",
    "Is {duty} forbidden for {segment} under the {instrument} requirements?",
    "Does the {instrument} article forbid {segment} from engaging in {duty}?",
]

SCOPE_QUESTIONS: list[str] = [
    "Which participants does the {instrument} article for {segment} apply to?",
    "What is the scope of the {instrument} article for {segment}?",
    "Who is covered by the {instrument} article for {segment}?",
]

REMEDY_QUESTIONS: list[str] = [
    "What must {segment} do if it fails to comply with the {instrument} article?",
    "How must a violation of the {instrument} article by {segment} be remediated?",
    "What remediation is required after a breach of the {instrument} article by {segment}?",
]

PENALTY_QUESTIONS: list[str] = [
    "What is the consequence of {segment} failing to comply with the {instrument} article?",
    "What happens if {segment} violates the {instrument} requirement?",
    "What penalty follows a breach of the {instrument} article by {segment}?",
]

# The answer spans for each question kind, phrased so that they read as
# direct answers to the question above.
SCOPE_ANSWERS = [
    "any covered participant that transacts in {instrument} on behalf of itself or a customer",
    "a covered participant that transacts in {instrument} on behalf of itself or a customer",
]

REMEDY_ANSWERS = [
    "correct the violation and must report the remediation to the regulator",
    "correct the violation and report the remediation to the regulator",
]

PENALTY_ANSWERS = [
    "the participant must correct the violation and must report the remediation to the regulator",
    "the participant must immediately notify the regulator",
]

THRESHOLD_LABEL_TEXT: dict[str, str] = {
    "position_limit": "position limit",
    "initial_margin_rate": "initial margin rate",
    "maintenance_margin_rate": "maintenance margin rate",
    "haircut_rate": "haircut rate",
    "reporting_threshold_usd": "reporting threshold",
    "position_limit_usd": "position limit",
    "net_capital_requirement": "net capital requirement",
    "notification_period_days": "notification period",
    "concentration_limit_pct": "concentration limit",
    "leverage_ratio": "leverage ratio",
}

# The obligation sentences that the corpus uses, keyed by obligation. These
# are the phrases an obligation question asks about. Each entry pairs the
# phrase that appears in the article with the short description the
# question uses, so that the question names the duty it asks about.
OBLIGATION_PHRASES: dict[Obligation, list[tuple[str, str]]] = {
    Obligation.MUST: [
        ("must collect initial margin", "initial margin collection"),
        ("must require maintenance margin", "maintenance margin collection"),
        ("must apply a haircut", "haircut application"),
        ("must report to the regulator", "transaction reporting"),
        ("must maintain net capital", "net capital maintenance"),
        ("must take reasonable care", "best execution"),
        ("must maintain pre-trade and post-trade controls", "automated trading controls"),
        ("must notify the regulator", "regulatory notification"),
        ("must correct the violation", "violation remediation"),
    ],
    Obligation.MUST_NOT: [
        ("must not establish or maintain a net position", "holding positions above the limit"),
        ("must not permit positions", "permitting concentrated positions"),
        ("must not apply leverage", "applying leverage above the cap"),
        ("must not exceed", "exceeding the limit"),
    ],
    Obligation.SHOULD: [
        ("should not extend credit", "extending credit against a position"),
        ("should reduce leverage", "reducing leverage"),
        ("should commission an independent review", "commissioning an independent review"),
    ],
    Obligation.MAY: [
        ("may apply a higher rate", "applying a higher margin rate"),
        ("may rely on an exemption", "relying on an exemption"),
    ],
}


@dataclass
class RegulationQuestion:
    """A question about the regulations, with its expected answer.

    The expected answer is a span of the target article's text, so the
    generated answer can be compared to it directly. The expected citations
    name the articles the answer should rest on.

    The ``focus`` field names the specific rule the question asks about.
    It is what the synthesiser uses to pick the right rule out of an
    article that states several.
    """

    question_id: str
    text: str
    kind: QueryKind
    instrument: Instrument
    authority: Authority
    answer: str
    answer_start: int
    answer_end: int
    target_article_id: str
    expected_citations: tuple[str, ...]
    answer_type: str = "threshold"
    focus: str = ""
    threshold_band: str = ""

    def to_query(self) -> Query:
        """Return the question as a retrieval query."""
        return Query(
            text=self.text,
            kind=self.kind,
            instrument=self.instrument,
            authority=self.authority,
            query_id=self.question_id,
            focus=self.focus,
            threshold_band=self.threshold_band,
        )


def _find_span(text: str, answer: str) -> tuple[int, int]:
    """Locate an answer in an article, returning its character offsets."""
    position = text.find(answer)
    if position < 0:
        return -1, -1
    return position, position + len(answer)


def _format_threshold(value: float, band: str) -> str:
    """Render a threshold the way the corpus states it."""
    from regulrag.corpus import _format_number

    return _format_number(value, band)


def _questions_for_article(
    article: Article, rng: random.Random
) -> list[RegulationQuestion]:
    """Return the questions one article supports."""
    questions: list[RegulationQuestion] = []
    text = article.text

    # Every question names the instrument and the market segment the article
    # governs. Without them the question is equally about every article of
    # the same kind, and the retriever has no term that tells them apart.
    instrument = article.instrument.value
    segment = article.market_segment

    def render(template: str, **extra: str) -> str:
        return template.format(instrument=instrument, segment=segment, **extra)

    for band, value in article.numeric_thresholds:
        templates = THRESHOLD_QUESTIONS.get(band)
        if not templates:
            continue
        rendered = _format_threshold(value, band)
        # The article writes the value in the middle of its requirement
        # sentence, so the span is located by the digits themselves.
        match = re.search(r"\b" + re.escape(rendered) + r"\b", text)
        if not match:
            continue
        start, end = match.start(), match.end()
        questions.append(
            RegulationQuestion(
                question_id="",
                text=render(rng.choice(templates)),
                kind=QueryKind.THRESHOLD,
                instrument=article.instrument,
                authority=article.authority,
                answer=rendered,
                answer_start=start,
                answer_end=end,
                target_article_id=article.article_id,
                expected_citations=(article.article_id,),
                answer_type="threshold",
                focus=THRESHOLD_LABEL_TEXT.get(band, band),
                threshold_band=band,
            )
        )

    # Obligation questions ask whether the article imposes a duty, and the
    # answer is the phrase that states the duty.
    for obligation in article.obligations:
        pairs = OBLIGATION_PHRASES.get(obligation, [])
        for phrase, duty in pairs:
            if phrase not in text:
                continue
            if obligation == Obligation.MUST_NOT:
                template = rng.choice(PROHIBITION_QUESTIONS)
                kind = QueryKind.PROCEDURE
            else:
                template = rng.choice(OBLIGATION_QUESTIONS)
                kind = QueryKind.DEFINITION
            start, end = _find_span(text, phrase)
            questions.append(
                RegulationQuestion(
                    question_id="",
                    text=render(template, duty=duty),
                    kind=kind,
                    instrument=article.instrument,
                    authority=article.authority,
                    answer=phrase,
                    answer_start=start,
                    answer_end=end,
                    target_article_id=article.article_id,
                    expected_citations=(article.article_id,),
                    answer_type="obligation",
                    focus=phrase,
                )
            )
            break

    # Scope questions have a fixed answer in the scope articles.
    if "The requirements in this article apply to" in text:
        answer = SCOPE_ANSWERS[0].format(instrument=instrument)
        start, end = _find_span(text, answer)
        if start >= 0:
            questions.append(
                RegulationQuestion(
                    question_id="",
                    text=render(rng.choice(SCOPE_QUESTIONS)),
                    kind=QueryKind.SCOPE,
                    instrument=article.instrument,
                    authority=article.authority,
                    answer=answer,
                    answer_start=start,
                    answer_end=end,
                    target_article_id=article.article_id,
                    expected_citations=(article.article_id,),
                    answer_type="scope",
                    focus=answer,
                )
            )

    # Remediation and penalty questions target the articles that describe
    # what a participant must do after a breach.
    if "must correct the violation" in text:
        answer = REMEDY_ANSWERS[0]
        start, end = _find_span(text, answer)
        if start >= 0:
            questions.append(
                RegulationQuestion(
                    question_id="",
                    text=render(rng.choice(REMEDY_QUESTIONS)),
                    kind=QueryKind.PENALTY,
                    instrument=article.instrument,
                    authority=article.authority,
                    answer=answer,
                    answer_start=start,
                    answer_end=end,
                    target_article_id=article.article_id,
                    expected_citations=(article.article_id,),
                    answer_type="remedy",
                    focus=answer,
                )
            )

    if "must immediately notify the regulator" in text:
        answer = PENALTY_ANSWERS[1]
        start, end = _find_span(text, answer)
        if start >= 0:
            questions.append(
                RegulationQuestion(
                    question_id="",
                    text=render(rng.choice(PENALTY_QUESTIONS)),
                    kind=QueryKind.PENALTY,
                    instrument=article.instrument,
                    authority=article.authority,
                    answer=answer,
                    answer_start=start,
                    answer_end=end,
                    target_article_id=article.article_id,
                    expected_citations=(article.article_id,),
                    answer_type="penalty",
                    focus=answer,
                )
            )

    return questions


def build_dataset(
    articles: list[Article],
    seed: int = 20240701,
) -> list[RegulationQuestion]:
    """Build the question set for a corpus of articles."""
    rng = random.Random(seed)
    questions: list[RegulationQuestion] = []

    for article in articles:
        candidates = _questions_for_article(article, rng)
        rng.shuffle(candidates)
        for candidate in candidates:
            candidate.question_id = f"RQ-{len(questions):05d}"
            questions.append(candidate)

    return questions


def split_questions(
    questions: list[RegulationQuestion],
    test_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[list[RegulationQuestion], list[RegulationQuestion]]:
    """Split questions by regulation so no regulation appears in both sets.

    Splitting by regulation rather than by question avoids leakage: the
    articles of one regulation share templates and vocabulary, so a
    question-level split would put near-duplicates on both sides.
    """
    rng = random.Random(seed)
    regulation_ids = sorted(
        {question.target_article_id.split("-ART-")[0] for question in questions}
    )
    rng.shuffle(regulation_ids)
    cutoff = int(len(regulation_ids) * (1 - test_ratio))

    train_ids = set(regulation_ids[:cutoff])
    train = [q for q in questions if q.target_article_id.split("-ART-")[0] in train_ids]
    test = [q for q in questions if q.target_article_id.split("-ART-")[0] not in train_ids]
    return train, test
