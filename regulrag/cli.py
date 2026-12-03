"""Command line interface for the regulation question answering service.

Four commands are available.

``ask`` answers a question and prints the answer with its citations.
``search`` shows which articles a question retrieves, without answering.
``regulations`` lists the corpus.
``evaluate`` scores the pipeline on the held-out split and writes the
results to the artifacts directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from regulrag.domain import Authority, Instrument, Query, QueryKind
from regulrag.pipeline import (
    ARTIFACT_DIR,
    PipelineConfig,
    build_pipeline,
    evaluate_pipeline,
    save_artifacts,
)
from regulrag.query import build_query


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog="regulrag",
        description="Retrieval-augmented question answering over financial regulations.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask = subparsers.add_parser("ask", help="Answer a question.")
    ask.add_argument("question", help="The question to answer.")
    ask.add_argument(
        "--kind",
        choices=[item.value for item in QueryKind],
        default=None,
        help=(
            "The kind of question being asked. Inferred from the wording "
            "when not given."
        ),
    )
    ask.add_argument(
        "--instrument",
        choices=[item.value for item in Instrument],
        default=None,
        help="The instrument the question concerns.",
    )
    ask.add_argument(
        "--authority",
        choices=[item.value for item in Authority],
        default=None,
        help="The regulator the question concerns.",
    )
    ask.add_argument("--top-k", type=int, default=5, help="How many articles to retrieve.")
    ask.add_argument("--json", action="store_true", help="Print the answer as JSON.")

    search = subparsers.add_parser(
        "search", help="Show which articles a question retrieves."
    )
    search.add_argument("question", help="The question to search for.")
    search.add_argument("--top-k", type=int, default=5)

    subparsers.add_parser("regulations", help="List the regulations in the corpus.")

    evaluate = subparsers.add_parser(
        "evaluate", help="Score the pipeline on the held-out split."
    )
    evaluate.add_argument(
        "--strategy",
        choices=["bm25", "dense", "hybrid"],
        default="hybrid",
        help="The retrieval strategy to evaluate.",
    )
    evaluate.add_argument(
        "--output",
        type=Path,
        default=ARTIFACT_DIR,
        help="Where to write the evaluation artifacts.",
    )
    evaluate.add_argument(
        "--show-cases",
        action="store_true",
        help="Print the questions the pipeline answered incorrectly.",
    )

    return parser


def _command_ask(args: argparse.Namespace) -> int:
    """Answer a question."""
    pipeline = build_pipeline()
    query = build_query(
        args.question,
        kind=QueryKind(args.kind) if args.kind else None,
        instrument=Instrument(args.instrument) if args.instrument else None,
        authority=Authority(args.authority) if args.authority else None,
    )

    evidence = pipeline.retrieve(query, top_k=args.top_k)
    result = pipeline.answer(query)

    if args.json:
        payload = result.to_dict()
        payload["question"] = args.question
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if result.abstained:
        print("No answer could be grounded in the retrieved articles.")
        print()
        print("Retrieved:")
        for item in evidence:
            print(f"  {item.citation}  {item.article.title}")
        return 0

    print(result.text)
    print()
    print(f"Support: {result.supporting_text}")
    print()
    print("Citations:")
    for citation in result.citations:
        print(f"  {citation}")
    print()
    print(f"Confidence: {result.confidence:.3f}   Grounded: {result.grounded}")
    return 0


def _command_search(args: argparse.Namespace) -> int:
    """Show the articles a question retrieves."""
    pipeline = build_pipeline()
    query = build_query(args.question)
    evidence = pipeline.retrieve(query, top_k=args.top_k)

    for item in evidence:
        print(f"{item.rank}. {item.citation}")
        print(f"   {item.article.title}")
        print(f"   score {item.score:.4f}  (lexical {item.lexical_score:.4f}, dense {item.dense_score:.4f})")
        if item.matched_terms:
            print(f"   matched: {', '.join(item.matched_terms)}")
        print(f"   {item.article.text[:160]}...")
        print()
    return 0


def _command_regulations(args: argparse.Namespace) -> int:
    """List the corpus."""
    pipeline = build_pipeline()
    for regulation in pipeline.regulations:
        print(
            f"{regulation.regulation_id}  {regulation.name} "
            f"({regulation.authority.value}, {regulation.year}) "
            f"({len(regulation.articles)} articles)"
        )
    print()
    summary = pipeline.corpus_summary()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _command_evaluate(args: argparse.Namespace) -> int:
    """Score the pipeline on the held-out split."""
    config = PipelineConfig(retrieval_strategy=args.strategy)
    scores, results, pipeline = evaluate_pipeline(config=config)

    print(f"Retrieval strategy: {args.strategy}")
    print()
    for key, value in scores.items():
        if isinstance(value, float):
            print(f"  {key:24s} {value:.4f}")
        else:
            print(f"  {key:24s} {value}")
    print()

    if args.show_cases:
        from regulrag.qgen import build_dataset, split_questions

        questions = build_dataset(pipeline.articles)
        _, test_questions = split_questions(questions)
        by_id = {question.question_id: question for question in test_questions}

        print("Incorrect answers:")
        for result in results:
            if result.exact_match >= 1.0:
                continue
            question = by_id.get(result.question_id)
            if question is None:
                continue
            print(f"  [{question.answer_type}] {question.text}")
            print(f"     expected: {question.answer!r}")
        print()

    save_artifacts(pipeline, scores, args.output)
    print(f"Artifacts written to {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    handlers = {
        "ask": _command_ask,
        "search": _command_search,
        "regulations": _command_regulations,
        "evaluate": _command_evaluate,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
