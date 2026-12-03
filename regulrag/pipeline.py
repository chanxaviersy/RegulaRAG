"""The end-to-end retrieval-augmented question answering pipeline.

The pipeline ties retrieval and synthesis together and evaluates the
result. It is the layer the API server and the command line interface both
call, so that the behaviour they expose is the same behaviour the tests
measure.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from regulrag.corpus import all_articles, build_corpus, corpus_stats
from regulrag.domain import (
    Answer,
    Article,
    EvaluationResult,
    Query,
    QueryKind,
    Regulation,
)
from regulrag.evaluation import (
    aggregate,
    evaluate_answer,
    retrieval_metrics,
)
from regulrag.qgen import RegulationQuestion, build_dataset, split_questions
from regulrag.retrieval import build_retriever
from regulrag.scoping import apply_scope
from regulrag.synthesis import SynthesisConfig, build_idf, synthesize

ARTIFACT_DIR = Path("artifacts")


@dataclass
class PipelineConfig:
    """Settings for the question answering pipeline."""

    retrieval_strategy: str = "hybrid"
    top_k: int = 5
    max_evidence: int = 4
    max_sentences: int = 3
    min_confidence: float = 0.18
    min_sentence_score: float = 0.12

    def synthesis_config(self) -> SynthesisConfig:
        """Return the matching synthesis settings."""
        return SynthesisConfig(
            max_evidence=self.max_evidence,
            max_sentences=self.max_sentences,
            min_confidence=self.min_confidence,
            min_sentence_score=self.min_sentence_score,
        )


@dataclass
class Pipeline:
    """A question answering pipeline over a regulatory corpus.

    The retriever is built once and reused, because building the dense
    index is the expensive part of serving.
    """

    regulations: list[Regulation]
    config: PipelineConfig = field(default_factory=PipelineConfig)

    def __post_init__(self) -> None:
        self.articles: list[Article] = all_articles(self.regulations)
        self.articles_by_id: dict[str, Article] = {
            article.article_id: article for article in self.articles
        }
        self.retriever = build_retriever(self.articles, self.config.retrieval_strategy)
        # The term weights are built once, because they depend only on the
        # corpus and are used on every query.
        self._idf = build_idf(self.articles)
        self.config.synthesis_config().idf = self._idf

    def retrieve(self, query: Query, top_k: int | None = None):
        """Return the articles retrieved for a query."""
        evidence = self.retriever.search(query, top_k=top_k or self.config.top_k)
        return apply_scope(evidence, query)

    def answer(self, query: Query) -> Answer:
        """Answer a question from the corpus."""
        evidence = self.retrieve(query)
        synthesis = self.config.synthesis_config()
        synthesis.idf = self._idf
        return synthesize(query, evidence, synthesis)

    def answer_question(self, question: RegulationQuestion) -> Answer:
        """Answer one of the generated questions."""
        return self.answer(question.to_query())

    def evaluate(
        self,
        questions: list[RegulationQuestion],
    ) -> tuple[dict[str, float], list[EvaluationResult]]:
        """Evaluate the pipeline over a set of questions.

        Returns the aggregate scores and the per-question results.
        """
        retrieved: dict[str, list[str]] = {}
        targets: dict[str, str] = {}
        results: list[EvaluationResult] = []
        synthesis = self.config.synthesis_config()
        synthesis.idf = self._idf

        for question in questions:
            query = question.to_query()
            evidence = self.retrieve(query)
            retrieved[question.question_id] = [
                item.article.article_id for item in evidence
            ]
            targets[question.question_id] = question.target_article_id

            answer = synthesize(query, evidence, synthesis)
            results.append(
                evaluate_answer(
                    question_id=question.question_id,
                    answer=answer,
                    expected_answer=question.answer,
                    expected_citations=question.expected_citations,
                    articles_by_id=self.articles_by_id,
                )
            )

        scores = aggregate(results)
        scores.update(retrieval_metrics(retrieved, targets, k=self.config.top_k))
        return scores, results

    def corpus_summary(self) -> dict[str, object]:
        """Return a summary of the corpus the pipeline serves."""
        return corpus_stats(self.regulations).to_dict()


def build_pipeline(
    seed: int = 20240701,
    config: PipelineConfig | None = None,
) -> Pipeline:
    """Build a pipeline over a freshly generated corpus."""
    return Pipeline(
        regulations=build_corpus(seed=seed),
        config=config or PipelineConfig(),
    )


def evaluate_pipeline(
    seed: int = 20240701,
    config: PipelineConfig | None = None,
    test_ratio: float = 0.25,
) -> tuple[dict[str, float], list[EvaluationResult], Pipeline]:
    """Build a pipeline and evaluate it on the held-out split.

    The split is by regulation, so that the articles of one regulation
    never appear on both sides of it.
    """
    config = config or PipelineConfig()
    pipeline = build_pipeline(seed=seed, config=config)

    questions = build_dataset(pipeline.articles, seed=seed)
    _, test_questions = split_questions(questions, test_ratio=test_ratio, seed=42)

    scores, results = pipeline.evaluate(test_questions)
    return scores, results, pipeline


def save_artifacts(
    pipeline: Pipeline,
    scores: dict[str, float],
    output_dir: Path = ARTIFACT_DIR,
) -> None:
    """Persist the corpus summary and the evaluation scores."""
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "corpus": pipeline.corpus_summary(),
        "scores": {key: round(value, 4) for key, value in scores.items()},
        "config": {
            "retrieval_strategy": pipeline.config.retrieval_strategy,
            "top_k": pipeline.config.top_k,
            "max_evidence": pipeline.config.max_evidence,
            "max_sentences": pipeline.config.max_sentences,
            "min_confidence": pipeline.config.min_confidence,
        },
    }
    (output_dir / "evaluation.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )

    articles = [
        {
            "article_id": article.article_id,
            "regulation_id": article.regulation_id,
            "title": article.title,
            "section": article.section,
            "text": article.text,
            "authority": article.authority.value,
            "instrument": article.instrument.value,
            "status": article.status.value,
            "obligations": [item.value for item in article.obligations],
            "tags": list(article.tags),
            "numeric_thresholds": [
                {"name": name, "value": value}
                for name, value in article.numeric_thresholds
            ],
            "effective_date": article.effective_date,
        }
        for article in pipeline.articles
    ]
    (output_dir / "corpus.json").write_text(
        json.dumps(articles, indent=2, sort_keys=True), encoding="utf-8"
    )


__all__ = [
    "Pipeline",
    "PipelineConfig",
    "build_pipeline",
    "evaluate_pipeline",
    "save_artifacts",
    "QueryKind",
]
