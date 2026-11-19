"""Comparison plots for a finished benchmark.

    PYTHONPATH=src bot_env/bin/python -m eval.plots
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agent.settings import PROJECT_ROOT


RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
HYBRID_NAME = re.compile(r"hybrid_(chroma|small|large)_d(\d+)_b(\d+)")
BACKEND_COLOR = {
    "chroma": "#d97706",
    "small": "#2563eb",
    "large": "#059669",
    "bm25": "#b91c1c",
    "other": "#57534e",
}


def load_summary(path: Path) -> list[dict]:
    runs = json.loads(path.read_text(encoding="utf-8"))
    return sorted(runs, key=lambda run: run["overall"]["mrr"])


def short_label(name: str) -> str:
    match = HYBRID_NAME.fullmatch(name)
    if match:
        backend, dense, bm25 = match.groups()
        return f"{backend} {int(dense)}/{int(bm25)}"
    return name.replace("_", " ")


def backend_of(name: str) -> str:
    match = HYBRID_NAME.fullmatch(name)
    if match:
        return match.group(1)
    if name == "bm25":
        return "bm25"
    if "chroma" in name:
        return "chroma"
    if "small" in name:
        return "small"
    if "large" in name:
        return "large"
    return "other"


def _save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
    print(f"wrote {path}")


def plot_overall(runs: list[dict], out_dir: Path) -> None:
    metrics = [("mrr", "MRR"), ("recall@5", "Recall@5"), ("ndcg@5", "nDCG@5"), ("precision@5", "Precision@5")]
    labels = [short_label(run["method"]) for run in runs]
    colors = [BACKEND_COLOR[backend_of(run["method"])] for run in runs]
    figure, axes = plt.subplots(1, 4, figsize=(16, max(4.5, 0.38 * len(runs) + 1.5)), sharey=True)
    for axis, (key, title) in zip(axes, metrics):
        values = [run["overall"][key] for run in runs]
        axis.barh(labels, values, color=colors)
        axis.set_xlim(0, 1)
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.3)
    figure.suptitle("Retrieval comparison")
    _save(figure, out_dir / "overall_metrics.png")


def plot_hybrid_weights(runs: list[dict], out_dir: Path) -> None:
    series: dict[str, list[tuple[float, dict]]] = {}
    for run in runs:
        match = HYBRID_NAME.fullmatch(run["method"])
        if not match:
            continue
        backend, dense, _bm25 = match.groups()
        series.setdefault(backend, []).append((int(dense) / 100, run["overall"]))
    if not series:
        return

    metrics = [("mrr", "MRR"), ("recall@5", "Recall@5"), ("ndcg@5", "nDCG@5")]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True)
    for axis, (key, title) in zip(axes, metrics):
        for backend, points in series.items():
            points = sorted(points, key=lambda item: item[0])
            axis.plot(
                [point[0] for point in points],
                [point[1][key] for point in points],
                marker="o",
                color=BACKEND_COLOR[backend],
                label=backend,
            )
        axis.set_title(title)
        axis.set_xlabel("Dense weight")
        axis.set_ylim(0, 1)
        axis.set_xlim(0, 1)
        axis.grid(alpha=0.3)
    axes[0].legend(title="Dense side")
    figure.suptitle("Hybrid weight sweep (BM25 weight = 1 - dense weight)")
    _save(figure, out_dir / "hybrid_weights.png")


def plot_by_query_type(runs: list[dict], out_dir: Path) -> None:
    chosen = [
        run for run in runs
        if run["method"] in {"dense_chroma", "dense_openai_small", "dense_openai_large", "bm25"}
        or run["method"].endswith("_d50_b50")
    ]
    if not chosen:
        chosen = runs
    query_types = sorted({name for run in chosen for name in run["by_query_type"]})
    if not query_types:
        return

    figure, axis = plt.subplots(figsize=(max(8, 1.4 * len(query_types) + 3), 5))
    width = 0.8 / len(chosen)
    positions = list(range(len(query_types)))
    for index, run in enumerate(chosen):
        values = [
            run["by_query_type"].get(query_type, {}).get("recall@5", 0.0)
            for query_type in query_types
        ]
        offset = (index - (len(chosen) - 1) / 2) * width
        axis.bar(
            [position + offset for position in positions],
            values,
            width=width,
            label=short_label(run["method"]),
            color=BACKEND_COLOR[backend_of(run["method"])],
            alpha=0.85 if "hybrid" not in run["method"] else 0.55,
        )
    axis.set_xticks(positions, [name.replace("_", "\n") for name in query_types])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Recall@5")
    axis.set_title("Recall@5 by question type")
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize=8)
    _save(figure, out_dir / "recall_by_query_type.png")


def plot_latency(runs: list[dict], out_dir: Path) -> None:
    ordered = sorted(runs, key=lambda run: run["latency_ms_mean"])
    labels = [short_label(run["method"]) for run in ordered]
    values = [run["latency_ms_mean"] for run in ordered]
    colors = [BACKEND_COLOR[backend_of(run["method"])] for run in ordered]
    figure, axis = plt.subplots(figsize=(8, max(4.2, 0.38 * len(runs) + 1.2)))
    axis.barh(labels, values, color=colors)
    axis.set_xlabel("Mean query time (ms)")
    axis.set_title("Retrieval latency")
    axis.grid(axis="x", alpha=0.3)
    _save(figure, out_dir / "latency.png")


def plot_results(summary_path: Path, out_dir: Path | None = None) -> Path:
    runs = load_summary(summary_path)
    destination = out_dir or summary_path.parent / "plots"
    plot_overall(runs, destination)
    plot_hybrid_weights(runs, destination)
    plot_by_query_type(runs, destination)
    plot_latency(runs, destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot a benchmark summary.json.")
    parser.add_argument("--summary", type=Path, default=RESULTS_DIR / "summary.json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if not args.summary.is_file():
        raise SystemExit(f"No summary at {args.summary}. Run python -m eval.benchmark first.")
    plot_results(args.summary, args.out)


if __name__ == "__main__":
    main()
