"""Benchmark dense, BM25, and hybrid retrieval on eval/questions.jsonl.

Run from ultralytics_agent:

    PYTHONPATH=src bot_env/bin/python -m eval.benchmark

A short check:

    PYTHONPATH=src bot_env/bin/python -m eval.benchmark --limit 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from eval.config import EVAL_KS, QUESTIONS_PATH, RESULTS_DIR
from eval.indexes import Indexes
from eval.metrics import score_ranking
from eval.questions import gold_files, load_questions
from eval.report import print_table, summarize, write_run
from eval.retrieve import embed_all, method_catalog, retrieve_for_question


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark retrieval on the labelled questions.")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N questions.")
    parser.add_argument(
        "--methods",
        default="all",
        help="Comma-separated method names, or 'all'.",
    )
    args = parser.parse_args()

    questions = load_questions(args.questions, args.limit)
    catalog = method_catalog()
    if args.methods != "all":
        wanted = {name.strip() for name in args.methods.split(",") if name.strip()}
        catalog = [method for method in catalog if method["name"] in wanted]
        missing = wanted - {method["name"] for method in catalog}
        if missing:
            known = ", ".join(method["name"] for method in method_catalog())
            raise SystemExit(f"Unknown methods: {', '.join(sorted(missing))}\nKnown: {known}")

    print(f"Questions: {len(questions)}")
    print(f"Methods: {len(catalog)}")
    print("Loading indexes...")
    indexes = Indexes()

    needs_small = any(method.get("size") == "small" for method in catalog)
    needs_large = any(method.get("size") == "large" for method in catalog)
    openai_vectors: dict[str, dict[str, list[float]]] = {}
    if needs_small:
        print("Embedding questions with text-embedding-3-small...")
        openai_vectors["small"] = embed_all(indexes, questions, "small")
    if needs_large:
        print("Embedding questions with text-embedding-3-large...")
        openai_vectors["large"] = embed_all(indexes, questions, "large")

    comparison = []
    for method in catalog:
        started = time.perf_counter()
        per_question = []
        for question in questions:
            query_started = time.perf_counter()
            ranking = retrieve_for_question(indexes, method, question, openai_vectors)
            latency_ms = (time.perf_counter() - query_started) * 1000
            metrics = score_ranking(ranking, gold_files(question), EVAL_KS)
            per_question.append(
                {
                    "id": question["id"],
                    "query_type": question["query_type"],
                    "latency_ms": latency_ms,
                    "top": [
                        {"path": row["path"], "score": round(row["score"], 4)}
                        for row in ranking[: EVAL_KS[-1]]
                    ],
                    **metrics,
                }
            )
        summary = summarize(per_question)
        summary["method"] = method["name"]
        summary["config"] = method
        summary["seconds"] = time.perf_counter() - started
        write_run(args.out, method["name"], per_question, summary)
        comparison.append(summary)
        print(f"finished {method['name']}  MRR={summary['overall']['mrr']:.3f}")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(comparison, indent=2),
        encoding="utf-8",
    )
    print()
    print_table(comparison)
    print(f"\nWrote {args.out / 'summary.json'}")
    from eval.plots import plot_results

    plot_results(args.out / "summary.json", args.out / "plots")


if __name__ == "__main__":
    main()