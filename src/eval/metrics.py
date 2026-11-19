from __future__ import annotations

import math


def normalize_path(path: str) -> str:
    path = (path or "").replace("\\", "/").strip()
    while path.startswith("./"):
        path = path[2:]
    prefix = "ultralytics-8.4.7/"
    if path.startswith(prefix):
        path = path[len(prefix):]
    return path


def match_gold_file(path: str, gold_files: list[str]) -> str | None:
    candidate = normalize_path(path)
    if not candidate:
        return None
    for gold in gold_files:
        target = normalize_path(gold)
        if candidate == target or candidate.endswith("/" + target) or target.endswith("/" + candidate):
            return target
    return None


def _dcg(gains: list[float]) -> float:
    return sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))


def score_ranking(ranking: list[dict], gold_files: list[str], ks: list[int]) -> dict:
    """File-level metrics. A chunk counts when its path is one of the gold files."""
    gold = [normalize_path(path) for path in gold_files]
    gold = [path for path in gold if path]
    unique_gold = list(dict.fromkeys(gold))
    metrics = {}
    first_rank = None
    for index, row in enumerate(ranking, start=1):
        if match_gold_file(row.get("path", ""), unique_gold):
            first_rank = index
            break
    metrics["mrr"] = 0.0 if first_rank is None else 1.0 / first_rank

    for k in ks:
        window = ranking[:k]
        found = []
        relevant_chunks = 0
        gains = []
        for row in window:
            matched = match_gold_file(row.get("path", ""), unique_gold)
            if matched:
                relevant_chunks += 1
                if matched not in found:
                    found.append(matched)
                    gains.append(1.0)
                else:
                    gains.append(0.0)
            else:
                gains.append(0.0)
        ideal_hits = min(k, len(unique_gold))
        ideal = _dcg([1.0] * ideal_hits) if ideal_hits else 0.0
        metrics[f"recall@{k}"] = (len(found) / len(unique_gold)) if unique_gold else 0.0
        metrics[f"precision@{k}"] = relevant_chunks / k if k else 0.0
        metrics[f"ndcg@{k}"] = (_dcg(gains) / ideal) if ideal else 0.0
    return metrics


def average_metrics(rows: list[dict], keys: list[str]) -> dict:
    if not rows:
        return {key: 0.0 for key in keys}
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}
