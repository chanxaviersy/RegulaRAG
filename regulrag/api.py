"""HTTP interface for the regulation question answering service.

The service exposes three endpoints.

``POST /answer`` answers a question and returns the answer with its
citations and the evidence it rests on.
``GET /regulations`` lists the regulations in the corpus.
``GET /health`` reports whether the service is ready.

Every answer the service returns carries its citations, and the response
includes the quoted spans so that a caller can verify that the answer
comes from the regulation text.
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from regulrag.domain import Authority, Instrument, Query, QueryKind
from regulrag.pipeline import Pipeline, PipelineConfig
from regulrag.query import build_query


class AnswerRequest(BaseModel):
    """A request to answer a question."""

    question: str = Field(..., min_length=3, description="The question to answer.")
    kind: Optional[QueryKind] = Field(
        None,
        description=(
            "The kind of question being asked. Inferred from the wording "
            "when not given."
        ),
    )
    instrument: Optional[Instrument] = None
    authority: Optional[Authority] = None
    top_k: int = Field(5, ge=1, le=20)


class EvidenceModel(BaseModel):
    """One retrieved article."""

    article_id: str
    citation: str
    title: str
    status: str
    score: float
    rank: int


class SpanModel(BaseModel):
    """A span of regulation text quoted in the answer."""

    article_id: str
    text: str
    start: int
    end: int


class AnswerResponse(BaseModel):
    """The answer to a question."""

    question: str
    answer: str
    supporting_text: str
    citations: list[str]
    evidence: list[EvidenceModel]
    spans: list[SpanModel]
    confidence: float
    grounded: bool
    abstained: bool


class RegulationModel(BaseModel):
    """A regulation in the corpus."""

    regulation_id: str
    name: str
    authority: str
    year: int
    article_count: int


class HealthResponse(BaseModel):
    """The service's readiness."""

    status: str
    corpus: dict[str, Any]
    version: str


def create_app(pipeline: Pipeline | None = None) -> FastAPI:
    """Build the FastAPI application.

    Args:
        pipeline: The pipeline to serve. When none is given, one is built
            from the default corpus, so the application can be run directly.
    """
    app = FastAPI(
        title="RegulaRAG",
        description=(
            "Retrieval-augmented question answering over financial "
            "regulations, with citations and faithfulness checking."
        ),
        version="1.0.0",
    )

    state: dict[str, Pipeline] = {"pipeline": pipeline or Pipeline(regulations=[], config=PipelineConfig())}
    if pipeline is None:
        from regulrag.pipeline import build_pipeline

        state["pipeline"] = build_pipeline()

    def active_pipeline() -> Pipeline:
        """Return the pipeline the service is serving."""
        return state["pipeline"]

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Report whether the service is ready to answer questions."""
        current = active_pipeline()
        return HealthResponse(
            status="ok",
            corpus=current.corpus_summary(),
            version="1.0.0",
        )

    @app.get("/regulations", response_model=list[RegulationModel])
    def regulations() -> list[RegulationModel]:
        """List the regulations the service can answer about."""
        return [
            RegulationModel(
                regulation_id=regulation.regulation_id,
                name=regulation.name,
                authority=regulation.authority.value,
                year=regulation.year,
                article_count=len(regulation.articles),
            )
            for regulation in active_pipeline().regulations
        ]

    @app.post("/answer", response_model=AnswerResponse)
    def answer(request: AnswerRequest) -> AnswerResponse:
        """Answer a question about the regulations."""
        current = active_pipeline()
        if not current.articles:
            raise HTTPException(
                status_code=503, detail="The regulation corpus is not loaded."
            )

        query = build_query(
            request.question,
            kind=request.kind,
            instrument=request.instrument,
            authority=request.authority,
        )
        evidence = current.retrieve(query, top_k=request.top_k)
        result = current.answer(query)

        return AnswerResponse(
            question=request.question,
            answer=result.text,
            supporting_text=result.supporting_text,
            citations=result.citations,
            evidence=[
                EvidenceModel(
                    article_id=item.article.article_id,
                    citation=item.citation,
                    title=item.article.title,
                    status=item.article.status.value,
                    score=round(item.score, 4),
                    rank=item.rank,
                )
                for item in result.evidence
            ],
            spans=[
                SpanModel(
                    article_id=span.article_id,
                    text=span.text,
                    start=span.start,
                    end=span.end,
                )
                for span in result.spans
            ],
            confidence=round(result.confidence, 4),
            grounded=result.grounded,
            abstained=result.abstained,
        )

    return app
