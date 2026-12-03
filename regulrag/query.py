"""Analysis of a free-text question before it reaches the retriever.

A question typed by a person is not annotated. It does not say whether it
wants a threshold or a duty, and it does not name the rule it is about in
the vocabulary the corpus uses. The generator in ``regulrag.qgen`` produces
annotated questions, so the evaluation set never needed this module, but a
deployed system does: the only question it ever sees is a string.

This module turns that string into the annotations the rest of the system
relies on.

    15|The analysis is deliberately conservative. It only sets a field when
the question contains a cue for it, and it prefers a longer, more specific
cue over a shorter one that happens to be a prefix. A question that
matches nothing is left as a definition question with no focus, which is
the reading that degrades most gracefully: the synthesiser will pick the
most relevant sentence and quote it.
"""

from __future__ import annotations

import re

from regulrag.domain import Authority, Instrument, Query, QueryKind

# Cues for the kind of question being asked. Each entry maps a query kind
# to the phrases that signal it. Longer phrases are matched first, so a
# specific cue always beats a generic one that it contains.
KIND_CUES: dict[QueryKind, tuple[str, ...]] = {
    QueryKind.THRESHOLD: (
        "what is the minimum",
        "what is the maximum",
        "how much",
        "what percentage",
        "what percent",
        "what is the threshold",
        "what is the limit",
        "what is the rate",
        "what is the amount",
        "what is the required",
        "what is the fee",
        "what is the charge",
        "what is the notional",
        "at least",
        "no more than",
        "not exceeding",
        "minimum",
        "maximum",
        "threshold",
        "cap",
        "position limit",
        "position limits",
        "margin rate",
        "margin requirement",
        "haircut rate",
        "haircut",
        "leverage ratio",
        "concentration limit",
        "reporting threshold",
        "notification period",
        "net capital requirement",
    ),
    QueryKind.DEFINITION: (
        "what is",
        "what does",
        "define",
        "definition",
        "meaning of",
        "what counts as",
        "what qualifies as",
    ),
    QueryKind.PROCEDURE: (
        "how do",
        "how does",
        "how must",
        "how is",
        "what steps",
        "what is the process",
        "what are the steps",
        "procedure",
        "process for",
        "how to",
        "within how many days",
        "how soon",
    ),
    QueryKind.SCOPE: (
        "which firms",
        "which members",
        "which participants",
        "which entities",
        "who is subject",
        "who is covered",
        "who must comply",
        "who is required",
        "this article applies to",
        "the rule applies to",
        "scope of",
        "covered by",
    ),
    QueryKind.PENALTY: (
        "what penalty",
        "what sanction",
        "what happens if",
        "consequence",
        "penalt",
        "sanction",
        "fine",
        "enforcement",
        "discipline",
    ),
    QueryKind.EXEMPTION: (
        "what exemption",
        "what exception",
        "exempt",
        "exception",
        "carve out",
        "does not apply",
        "not required to",
        "excluded from",
    ),
}

# Cues that name an instrument. An instrument narrows the corpus to the
# articles about that instrument, which is worth a lot when the same duty
# appears under several instruments.
INSTRUMENT_CUES: dict[Instrument, tuple[str, ...]] = {
    Instrument.EQUITY: ("equity", "equities", "stock", "stocks", "share", "shares"),
    Instrument.OPTION: ("option", "options"),
    Instrument.FUTURE: ("future", "futures"),
    Instrument.SWAP: ("swap", "swaps", "swap dealer", "swaps dealer"),
    Instrument.BANK: ("bank", "banks", "banking", "depository institution", "national bank"),
}

# Cues that name an authority.
AUTHORITY_CUES: dict[Authority, tuple[str, ...]] = {
    Authority.SEC: ("sec", "securities and exchange commission"),
    Authority.FINRA: ("finra", "financial industry regulatory authority"),
    Authority.CFTC: ("cftc", "commodity futures trading commission"),
    Authority.FRB: ("frb", "federal reserve", "federal reserve board"),
    Authority.OCC: ("occ", "office of the comptroller"),
    Authority.BASEL: ("basel", "basel iii", "basel committee"),
}

# Cue phrases for the duty a question focuses on. These map onto the
# ``duty`` descriptors the corpus uses to distinguish articles that impose
# the same obligation on different things.
DUTY_CUES: dict[str, tuple[str, ...]] = {
    "position limit": (
        "position limit",
        "position limits",
        "net position",
        "exposure cap",
        "speculative position",
    ),
    "margin": ("margin", "initial margin", "variation margin", "margin requirement"),
    "record keeping": (
        "recordkeeping",
        "record keeping",
        "books and records",
        "records",
        "retain",
        "retention",
    ),
    "reporting": (
        "reporting",
        "report",
        "reports",
        "notify",
        "notification",
        "filing",
        "submit",
        "disclose",
    ),
    "capital adequacy": (
        "capital",
        "net capital",
        "capital requirement",
        "capital adequacy",
        "liquidity",
    ),
    "surveillance": (
        "surveillance",
        "monitor",
        "monitoring",
        "supervise",
        "supervision",
        "inspect",
        "examination",
    ),
    "best execution": (
        "best execution",
        "best price",
        "execution quality",
        "reasonable diligence",
    ),
    "suitability": ("suitability", "recommendation", "recommended"),
    "registration": ("register", "registration", "membership", "member firm", "enrol"),
    "clearing": ("clearing", "clear", "clearing member", "clearance"),
    "settlement": ("settlement", "settle", "delivery", "payment"),
    "concentration": ("concentration", "aggregate exposure"),
    "leverage": ("leverage",),
    "haircut": ("haircut", "collateral haircut"),
    "exemption": ("exemption", "exempt", "waiver", "exception"),
    "penalties": ("penalt", "sanction", "fine"),
    "scope": ("scope", "applicability"),
    "applicability": ("applicability", "applies to", "apply to"),
    "reporting_threshold": ("reporting threshold", "notional value", "transaction value"),
    "net capital": ("net capital",),
    "monitoring": ("monitoring", "monitor"),
    "notification": ("notification", "notify"),
    "routing": ("routing", "route"),
    "automated trading": ("automated trading", "algorithm", "algorithmic"),
    "hedging exemption": ("hedging exemption", "bona fide hedge"),
    "controls": ("controls", "internal control"),
    "governance": ("governance",),
    "exposure": ("exposure",),
    "risk": ("risk",),
    "remediation": ("remediation",),
    "collateral": ("collateral",),
    "variation margin": ("variation margin",),
}


def _match_cue(lowered: str, cues: tuple[str, ...]) -> str | None:
    """Return the longest cue in ``cues`` that appears in ``lowered``.

    The cue must match on word boundaries. Without that rule a cue for
    "fine" matches the word "define", and the question is read as asking
    about a penalty.
    """
    best: str | None = None
    for cue in cues:
        if not _contains_phrase(lowered, cue):
            continue
        if best is None or len(cue) > len(best):
            best = cue
    return best


def _contains_phrase(lowered: str, phrase: str) -> bool:
    """Return whether ``lowered`` contains ``phrase`` on word boundaries."""
    start = lowered.find(phrase)
    while start != -1:
        before = lowered[start - 1] if start > 0 else " "
        after_index = start + len(phrase)
        after = lowered[after_index] if after_index < len(lowered) else " "
        if not before.isalnum() and not after.isalnum():
            return True
        start = lowered.find(phrase, start + 1)
    return False


def detect_kind(text: str) -> QueryKind:
    """Return the kind of question ``text`` appears to be asking.

    The order the kinds are tested in matters, because a single question
    often carries cues for more than one kind. "Which firms are covered by
    the net capital rule" names a threshold band and asks about scope at
    the same time, and the answer it wants is the list of firms, not the
    number.

    A question that asks for a number wins over the others, because the
    number is the whole answer: "what is the initial margin rate" names a
    band but is a threshold question, not a definition question.
    """
    lowered = text.lower()

    # A question that explicitly asks who is covered is a scope question,
    # whatever else it mentions. The answer is a set of firms, not a value.
    if _match_cue(lowered, KIND_CUES[QueryKind.SCOPE]):
        return QueryKind.SCOPE

    if _match_cue(lowered, KIND_CUES[QueryKind.EXEMPTION]):
        return QueryKind.EXEMPTION

    if _match_cue(lowered, KIND_CUES[QueryKind.PENALTY]):
        return QueryKind.PENALTY

    # An explicit mention of a threshold word wins over the remaining
    # kinds.
    if _match_cue(lowered, KIND_CUES[QueryKind.THRESHOLD]):
        return QueryKind.THRESHOLD

    for kind in (QueryKind.PROCEDURE, QueryKind.DEFINITION):
        if _match_cue(lowered, KIND_CUES[kind]):
            return kind

    return QueryKind.DEFINITION


def detect_instrument(text: str) -> Instrument | None:
    """Return the instrument the question names, if it names one."""
    lowered = text.lower()
    for instrument, cues in INSTRUMENT_CUES.items():
        if _match_cue(lowered, cues):
            return instrument
    return None


def detect_authority(text: str) -> Authority | None:
    """Return the authority the question names, if it names one."""
    lowered = text.lower()
    for authority, cues in AUTHORITY_CUES.items():
        if _match_cue(lowered, cues):
            return authority
    return None


# The duty that goes with each threshold band. The corpus stores the band
# on the article, so knowing the band tells us which duty the question is
# really about even when the wording names something else too.
BAND_DUTIES: dict[str, str] = {
    "position_limit": "position limit",
    "initial_margin_rate": "margin",
    "maintenance_margin_rate": "margin",
    "haircut_rate": "haircut",
    "leverage_ratio": "leverage",
    "concentration_limit_pct": "concentration",
    "reporting_threshold_usd": "reporting",
    "notification_period_days": "notification",
    "net_capital_requirement": "net capital",
}

# Cue phrases for each threshold band. These mirror the bands the corpus
# stores on its articles, so a question naming one of them can be answered
# with the value the article reports.
BAND_CUES: dict[str, tuple[str, ...]] = {
    "position_limit": ("position limit", "position limits", "net position limit"),
    "initial_margin_rate": ("initial margin", "initial margin rate"),
    "maintenance_margin_rate": ("maintenance margin", "maintenance margin rate"),
    "haircut_rate": ("haircut", "haircut rate"),
    "leverage_ratio": ("leverage ratio",),
    "concentration_limit_pct": ("concentration limit",),
    "reporting_threshold_usd": ("reporting threshold",),
    "notification_period_days": ("notification period", "business days"),
    "net_capital_requirement": ("net capital requirement", "net capital"),
}


def detect_threshold_band_from_text(text: str) -> str | None:
    """Return the threshold band the question names, if it names one.

    The longest matching cue wins, so a question that says "initial margin
    rate" is not read as a question about margin in general.
    """
    lowered = text.lower()
    best: tuple[int, str] | None = None
    for band, cues in BAND_CUES.items():
        for cue in cues:
            if not _contains_phrase(lowered, cue):
                continue
            if best is None or len(cue) > best[0]:
                best = (len(cue), band)
    return best[1] if best else None


def detect_duty(text: str) -> str | None:
    """Return the duty descriptor the question focuses on, if any."""
    lowered = text.lower()
    best: tuple[int, str] | None = None
    for duty, cues in DUTY_CUES.items():
        for cue in cues:
            if not _contains_phrase(lowered, cue):
                continue
            if best is None or len(cue) > best[0]:
                best = (len(cue), duty)
    return best[1] if best else None


def detect_focus(text: str) -> str:
    """Return the rule the question focuses on, in the corpus's vocabulary.

    The focus is used by the synthesiser to look for a rule directly
    instead of choosing a sentence by word overlap. It is only set when the
    question names a duty the corpus knows about, because a wrong focus is
    worse than no focus: it would make the synthesiser look for the wrong
    rule with confidence.

    A threshold question is the case where the general rule would pick the
    wrong duty. "What is the equity position limit for clearing member
    firms" names both a position limit and a clearing member, and the
    longer cue wins, which points the synthesiser at the clearing duty
    rather than the limit. For a threshold question the band is the thing
    being asked about, so the duty that goes with the band is used
    instead.
    """
    kind = detect_kind(text)
    if kind == QueryKind.THRESHOLD:
        band = detect_threshold_band_from_text(text)
        duty = BAND_DUTIES.get(band or "")
        if duty:
            return duty

    duty = detect_duty(text)
    if duty is None:
        return ""
    return duty


def build_query(
    text: str,
    kind: QueryKind | None = None,
    instrument: Instrument | None = None,
    authority: Authority | None = None,
    focus: str = "",
    threshold_band: str = "",
) -> Query:
    """Build a query from free text, inferring what was not supplied.

    Args:
        text: The question.
        kind: The kind of question. When not given, it is inferred from
            the wording.
        instrument: The instrument the question is about. When not given,
            it is inferred when the question names one.
        authority: The authority the question is about. When not given, it
            is inferred when the question names one.
        focus: The rule the question focuses on. When not given, it is
            inferred when the question names a known duty.
        threshold_band: The threshold the question asks about. When not
            given, it is inferred when the question names one.

    Returns:
        The annotated query.
    """
    resolved_kind = kind if kind is not None else detect_kind(text)
    resolved_instrument = instrument if instrument is not None else detect_instrument(text)
    resolved_authority = authority if authority is not None else detect_authority(text)
    resolved_focus = focus if focus else detect_focus(text)
    resolved_band = threshold_band
    if not resolved_band and resolved_kind == QueryKind.THRESHOLD:
        resolved_band = detect_threshold_band_from_text(text) or ""

    return Query(
        text=text,
        kind=resolved_kind,
        instrument=resolved_instrument,
        authority=resolved_authority,
        focus=resolved_focus,
        threshold_band=resolved_band,
    )
