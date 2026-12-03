"""A synthetic corpus of financial regulations.

The corpus is generated from structured templates so that every article has
known obligations, numeric thresholds, and status. That structure is what
makes it possible to build questions with exact expected answers and to
evaluate retrieval, citation quality, and faithfulness without an external
dataset.

The regulations are modelled on the shape of real market-conduct rules:
position limits, margin requirements, disclosure obligations, and
supervisory expectations. The article identifiers, thresholds, and figures
are synthetic.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from regulrag.domain import (
    Article,
    ArticleStatus,
    Authority,
    Instrument,
    Obligation,
    Regulation,
)

# The threshold bands that regulatory articles use. Each entry is a label
# and the range the threshold is drawn from, so that generated articles
# report plausible numbers rather than arbitrary ones.
THRESHOLD_BANDS: dict[str, tuple[float, float]] = {
    "position_limit": (100_000, 25_000_000),
    "initial_margin_rate": (0.05, 0.75),
    "maintenance_margin_rate": (0.025, 0.40),
    "haircut_rate": (0.005, 0.25),
    "reporting_threshold_usd": (10_000, 500_000),
    "position_limit_usd": (1_000_000, 200_000_000),
    "net_capital_requirement": (1_000_000, 50_000_000),
    "notification_period_days": (1, 30),
    "concentration_limit_pct": (5.0, 40.0),
    "leverage_ratio": (1.0, 15.0),
}

REGULATION_BLUEPRINTS: list[tuple[str, str, Authority, int, Instrument]] = [
    ("REG-EX-101", "Exchange Act Rule 10b-1 (Insider Trading)", Authority.SEC, 2023, Instrument.EQUITY),
    ("REG-EX-201", "Regulation NMS (Market Structure)", Authority.SEC, 2024, Instrument.EQUITY),
    ("REG-EX-301", "Exchange Act Rule 15c3-1 (Net Capital)", Authority.SEC, 2022, Instrument.BANK),
    ("REG-FR-140", "Regulation T (Credit by Brokers)", Authority.FRB, 2023, Instrument.EQUITY),
    ("REG-FR-250", "Regulation T (Credit by Brokers)", Authority.FRB, 2023, Instrument.EQUITY),
    ("REG-MA-220", "Market Access Rule (Automated Trading)", Authority.SEC, 2024, Instrument.EQUITY),
    ("REG-MA-310", "Market Access Rule (Automated Trading)", Authority.SEC, 2024, Instrument.EQUITY),
    ("REG-FN-150", "FINRA Rule 4210 (Annual Branch Review)", Authority.FINRA, 2022, Instrument.BANK),
    ("REG-FN-260", "FINRA Rule 5190 (Best Execution)", Authority.FINRA, 2024, Instrument.OPTION),
    ("REG-CT-115", "CFTC Regulation 1.1 (Designated Contract Market)", Authority.CFTC, 2023, Instrument.FUTURE),
    ("REG-CT-215", "CFTC Rule 40 (Position Limits)", Authority.CFTC, 2024, Instrument.FUTURE),
    ("REG-CT-305", "CFTC Regulation 1.1 (Designated Contract Market)", Authority.CFTC, 2023, Instrument.FUTURE),
    ("REG-OC-180", "OCC Rule 91 (Clearing Standards)", Authority.OCC, 2023, Instrument.SWAP),
    ("REG-OC-290", "OCC Rule 91 (Clearing Standards)", Authority.OCC, 2023, Instrument.SWAP),
    ("REG-BL-140", "Basel III Leverage Ratio Framework", Authority.BASEL, 2023, Instrument.BANK),
    ("REG-BL-260", "Basel III Liquidity Coverage Ratio", Authority.BASEL, 2022, Instrument.BANK),
    ("REG-BL-370", "Basel III Capital Conservation Buffer", Authority.BASEL, 2024, Instrument.BANK),
]

# The market segment a regulation applies to. Two regulations can govern
# the same instrument and the same kind of requirement, so without a
# segment a question about one would be equally about the other. Naming
# the segment in the article and in the question is what lets the retriever
# tell them apart.
MARKET_SEGMENTS = (
    "clearing member firms",
    "introducing brokers",
    "swap dealers",
    "registered investment advisers",
    "proprietary trading firms",
    "retail intermediaries",
    "electronic trading venues",
    "custody banks",
    "futures commission merchants",
    "commodity pool operators",
)

OBLIGATION_LABELS: dict[Obligation, str] = {
    Obligation.MUST: "must",
    Obligation.MUST_NOT: "must not",
    Obligation.SHOULD: "should",
    Obligation.MAY: "may",
}

# Article templates, each tagged with the obligations it imposes and the
# threshold it reports. The templates are written so that the requirement
# and the number that quantifies it are both in the same sentence, which
# lets a question ask for one and cite the other.
ARTICLE_TEMPLATES: list[dict[str, object]] = [
    {
        "section": "Position Limits",
        "obligations": (Obligation.MUST_NOT,),
        "threshold": "position_limit",
        "title": "Position Limits for {instrument}",
        "text": (
            "A covered participant must not establish or maintain a net position "
            "in {instrument} exceeding {position_limit} contracts on a designated "
            "contract market. Positions in excess of this limit must be reduced "
            "within the same trading session. The limit does not apply to a "
            "position that is part of a bona fide hedging strategy and that has "
            "been approved in advance by the regulator."
        ),
        "tags": ("position limit", "exposure", "hedging exemption"),
    },
    {
        "section": "Initial Margin Requirements",
        "obligations": (Obligation.MUST,),
        "threshold": "initial_margin_rate",
        "title": "Initial Margin Requirements for {instrument}",
        "text": (
            "A covered participant must collect initial margin equal to at least "
            "{initial_margin_rate} of the market value of any {instrument} "
            "position. Margin must be posted before the trade is cleared. The "
            "participant may apply a higher rate where the position carries "
            "concentrated exposure, and the higher rate must be documented in "
            "the firm's risk policy."
        ),
        "tags": ("margin", "collateral", "clearing"),
    },
    {
        "section": "Maintenance Margin Requirements",
        "obligations": (Obligation.MUST,),
        "threshold": "maintenance_margin_rate",
        "title": "Maintenance Margin for {instrument}",
        "text": (
            "A covered participant must require maintenance margin of at least "
            "{maintenance_margin_rate} of the market value of a {instrument} "
            "position. If the margin falls below this level the participant must "
            "call additional margin or reduce the position. The participant "
            "should not extend credit against the position while the call is "
            "outstanding."
        ),
        "tags": ("margin", "liquidity", "variation margin"),
    },
    {
        "section": "Haircut Application",
        "obligations": (Obligation.MUST,),
        "threshold": "haircut_rate",
        "title": "Haircuts on Collateral for {instrument}",
        "text": (
            "A covered participant must apply a haircut of {haircut_rate} to any "
            "collateral that is pledged against a {instrument} obligation and "
            "that is not a recognised government security. The haircut must be "
            "recomputed at the end of every reporting period, and the recomputed "
            "value must be used for the next margin call."
        ),
        "tags": ("collateral", "haircut", "margin"),
    },
    {
        "section": "Reporting and Notification",
        "obligations": (Obligation.MUST,),
        "threshold": "reporting_threshold_usd",
        "title": "Transaction Reporting for {instrument}",
        "text": (
            "A covered participant must report to the regulator every {instrument} "
            "transaction with a notional value of {reporting_threshold_usd} or "
            "more within the time prescribed by the reporting rules. A "
            "participant that cannot report a transaction must notify the "
            "regulator within {notification_period_days} business days and "
            "explain the reason for the failure."
        ),
        "tags": ("reporting", "surveillance", "notification"),
    },
    {
        "section": "Position Concentration",
        "obligations": (Obligation.MUST_NOT,),
        "threshold": "concentration_limit_pct",
        "title": "Concentration Limits for {instrument}",
        "text": (
            "A covered participant must not permit positions in a single "
            "{instrument} issue to exceed {concentration_limit_pct} percent of "
            "the participant's aggregate exposure in that instrument. The "
            "participant must monitor the concentration on a daily basis and "
            "must reduce the exposure when the limit is reached."
        ),
        "tags": ("concentration", "exposure", "monitoring"),
    },
    {
        "section": "Net Capital Requirement",
        "obligations": (Obligation.MUST,),
        "threshold": "net_capital_requirement",
        "title": "Net Capital Requirements for {instrument}",
        "text": (
            "A covered participant must maintain net capital of at least "
            "{net_capital_requirement} in relation to its {instrument} "
            "activities. If net capital falls below this level the participant "
            "must immediately notify the regulator and must not accept new "
            "positions in the affected instrument."
        ),
        "tags": ("net capital", "capital adequacy", "supervision"),
    },
    {
        "section": "Leverage Limit",
        "obligations": (Obligation.MUST_NOT,),
        "threshold": "leverage_ratio",
        "title": "Leverage Limits for {instrument}",
        "text": (
            "A covered participant must not apply leverage above a ratio of "
            "{leverage_ratio} to its {instrument} exposure. Leverage must be "
            "computed on a daily basis using the exposure measure prescribed by "
            "the supervisory framework, and the participant should reduce "
            "leverage before the ratio is reached."
        ),
        "tags": ("leverage", "risk", "exposure"),
    },
    {
        "section": "Best Execution",
        "obligations": (Obligation.MUST,),
        "threshold": None,
        "title": "Best Execution Obligations for {instrument}",
        "text": (
            "A covered participant must take reasonable care to seek the best "
            "price for a {instrument} order when it is executed. The participant "
            "must review the execution quality at least annually and must "
            "document the venues and venues' routing logic used for {instrument} "
            "orders."
        ),
        "tags": ("best execution", "duty of care", "routing"),
    },
    {
        "section": "Automated Trading Controls",
        "obligations": (Obligation.MUST,),
        "threshold": "notification_period_days",
        "title": "Controls over Automated {instrument} Trading",
        "text": (
            "A covered participant must maintain pre-trade and post-trade "
            "controls over any automated system that places orders in "
            "{instrument} markets. The participant must notify the regulator of "
            "a material change to the system within {notification_period_days} "
            "business days, and must not permit the system to operate in "
            "production until the controls have been tested."
        ),
        "tags": ("automated trading", "controls", "governance"),
    },
    {
        "section": "Scope and Application",
        "obligations": (Obligation.MAY,),
        "threshold": None,
        "title": "Scope of the {instrument} Requirements",
        "text": (
            "The requirements in this article apply to any covered participant "
            "that transacts in {instrument} on behalf of itself or a customer. "
            "A participant may rely on an exemption from the requirements in "
            "this article where the participant's aggregate {instrument} "
            "activity falls below the threshold that the regulator has "
            "prescribed, provided the participant reports that activity "
            "annually."
        ),
        "tags": ("scope", "exemption", "applicability"),
    },
    {
        "section": "Penalties and Remediation",
        "obligations": (Obligation.MUST,),
        "threshold": None,
        "title": "Remediation of Violations in {instrument}",
        "text": (
            "A covered participant that fails to comply with a requirement in "
            "this article must correct the violation and must report the "
            "remediation to the regulator. The participant should commission an "
            "independent review of the affected {instrument} controls and must "
            "retain the findings of that review for the period prescribed by the "
            "record-keeping rules."
        ),
        "tags": ("penalties", "remediation", "record keeping"),
    },
]

ARTICLE_STATUSES = (
    ArticleStatus.IN_FORCE,
    ArticleStatus.IN_FORCE,
    ArticleStatus.IN_FORCE,
    ArticleStatus.IN_FORCE,
    ArticleStatus.SUPERSEDED,
    ArticleStatus.PROPOSED,
)

EFFECTIVE_DATES = (
    "2019-03-01",
    "2020-06-30",
    "2021-09-15",
    "2022-01-17",
    "2023-04-03",
    "2024-02-26",
    "2024-11-04",
    "2025-03-10",
)


@dataclass
class CorpusStats:
    """Summary statistics for a generated corpus."""

    regulations: int
    articles: int
    in_force: int
    superseded: int
    proposed: int
    thresholds: int
    average_article_words: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable representation."""
        return {
            "regulations": self.regulations,
            "articles": self.articles,
            "in_force": self.in_force,
            "superseded": self.superseded,
            "proposed": self.proposed,
            "thresholds": self.thresholds,
            "average_article_words": round(self.average_article_words, 2),
        }


def _format_number(value: float, band: str) -> str:
    """Render a threshold value the way a regulation would state it."""
    if band in ("initial_margin_rate", "maintenance_margin_rate", "haircut_rate"):
        return f"{value:.1%}"
    if band == "concentration_limit_pct":
        return f"{value:.0f}"
    if band == "leverage_ratio":
        return f"{value:.1f}"
    if band == "notification_period_days":
        return f"{int(value)}"
    return f"{int(value):,}"


def _sample_threshold(band: str, rng: random.Random) -> float:
    """Draw a value for a threshold band."""
    low, high = THRESHOLD_BANDS[band]
    if band in ("initial_margin_rate", "maintenance_margin_rate", "haircut_rate"):
        return round(rng.uniform(low, high), 3)
    if band == "concentration_limit_pct":
        return float(rng.randrange(int(low), int(high) + 1))
    if band == "leverage_ratio":
        return round(rng.uniform(low, high), 1)
    if band == "notification_period_days":
        return float(rng.randrange(int(low), int(high) + 1))
    step = max(1, (high - low) // 40)
    return float(rng.randrange(int(low), int(high) + 1, step))


def build_corpus(seed: int = 20240701) -> list[Regulation]:
    """Generate the regulatory corpus.

    Each blueprint regulation receives a set of articles drawn from the
    templates. Every article gets its own section number, status, effective
    date, and threshold values, so that retrieval has a genuine set of
    candidates to discriminate between.

    Args:
        seed: Random seed for reproducibility.
    """
    rng = random.Random(seed)
    regulations: list[Regulation] = []

    for index, (regulation_id, name, authority, year, instrument) in enumerate(
        REGULATION_BLUEPRINTS
    ):
        article_count = rng.randint(4, 7)
        articles: list[Article] = []

        # Each regulation governs a distinct market segment. Two regulations
        # can impose the same kind of requirement on the same instrument, so
        # the segment is what tells their articles apart.
        segment = MARKET_SEGMENTS[index % len(MARKET_SEGMENTS)]

        for position in range(article_count):
            template = ARTICLE_TEMPLATES[
                (index * 3 + position) % len(ARTICLE_TEMPLATES)
            ]
            band = template["threshold"]
            thresholds: list[tuple[str, float]] = []
            values: dict[str, str] = {}

            if band is not None:
                value = _sample_threshold(band, rng)
                thresholds.append((band, value))
                values[band] = _format_number(value, band)

            # The reporting template quantifies two thresholds, so the
            # notification period is added alongside the reporting value.
            if band == "reporting_threshold_usd":
                days = _sample_threshold("notification_period_days", rng)
                thresholds.append(("notification_period_days", days))
                values["notification_period_days"] = _format_number(
                    days, "notification_period_days"
                )

            body = str(template["text"]).format(
                instrument=instrument.value, **values
            )
            title = str(template["title"]).format(instrument=instrument.value)

            # The scope sentence names the market segment, so the article
            # says which firms it governs and the question can ask about
            # that same segment.
            scope = (
                f"This article applies to {segment} that conduct "
                f"{instrument.value} business."
            )
            text = f"{scope} {body}"

            section = f"{str(template['section'])} ({position + 1})"
            articles.append(
                Article(
                    article_id=f"{regulation_id}-ART-{position + 1:02d}",
                    regulation_id=regulation_id,
                    title=title,
                    section=section,
                    text=text,
                    authority=authority,
                    instrument=instrument,
                    status=ARTICLE_STATUSES[
                        (index + position) % len(ARTICLE_STATUSES)
                    ],
                    obligations=tuple(template["obligations"]),  # type: ignore[arg-type]
                    tags=tuple(template["tags"]),  # type: ignore[arg-type]
                    numeric_thresholds=tuple(thresholds),
                    effective_date=EFFECTIVE_DATES[
                        (index + position) % len(EFFECTIVE_DATES)
                    ],
                    market_segment=segment,
                )
            )

        regulations.append(
            Regulation(
                regulation_id=regulation_id,
                name=name,
                authority=authority,
                year=year,
                articles=tuple(articles),
            )
        )

    return regulations


def all_articles(regulations: list[Regulation]) -> list[Article]:
    """Flatten a corpus into the list of its articles."""
    articles: list[Article] = []
    for regulation in regulations:
        articles.extend(regulation.articles)
    return articles


def corpus_stats(regulations: list[Regulation]) -> CorpusStats:
    """Summarise a generated corpus."""
    articles = all_articles(regulations)
    word_count = sum(len(article.text.split()) for article in articles)
    return CorpusStats(
        regulations=len(regulations),
        articles=len(articles),
        in_force=sum(1 for a in articles if a.status == ArticleStatus.IN_FORCE),
        superseded=sum(1 for a in articles if a.status == ArticleStatus.SUPERSEDED),
        proposed=sum(1 for a in articles if a.status == ArticleStatus.PROPOSED),
        thresholds=sum(len(a.numeric_thresholds) for a in articles),
        average_article_words=(word_count / len(articles)) if articles else 0.0,
    )
