from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from eval.config import EVAL_KS
from eval.metrics import average_metrics


def metric_keys() -> list[str]:
    keys = ["mrr"]
    for k in EVAL_KS:
        keys.extend([f"recall@{k}", f"precision@{k}", f"ndcg@{k}"])
    return keys


def summarize(per_question: list[dict]) -> dict:
    keys = metric_keys()
    summary = {
        "n": len(per_question),
        "latency_ms_mean": (
            sum(row["latency_ms"] for row in per_question) / len(per_question)
            if per_question
            else 0.0
        ),
        "overall": average_metrics(per_question, keys),
        "by_query_type": {},
    }
    grouped = defaultdict(list)
    for row in per_question:
        grouped[row["query_type"]].append(row)
    for query_type, rows in sorted(grouped.items()):
        summary["by_query_type"][query_type] = {
            "n": len(rows),
            **average_metrics(rows, keys),
        }
    return summary


def write_run(out_dir: Path, method_name: str, per_question: list[dict], summary: dict) -> None:
    directory = out_dir / method_name
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "per_question.jsonl").open("w", encoding="utf-8") as file:
        for row in per_question:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    (directory / "metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


def print_table(runs: list[dict]) -> None:
    header = f"{'method':<32} {'n':>4} {'MRR':>7} {'R@5':>7} {'nDCG@5':>8} {'P@5':>7} {'ms':>8}"
    print(header)
    print("-" * len(header))
    for run in runs:
        overall = run["overall"]
        print(
            f"{run['method']:<32} {run['n']:>4} "
            f"{overall['mrr']:>7.3f} {overall['recall@5']:>7.3f} "
            f"{overall['ndcg@5']:>8.3f} {overall['precision@5']:>7.3f} "
            f"{run['latency_ms_mean']:>8.1f}"
        )