"""Score normalization and hybrid / RRF fusion shared by search and eval."""

from __future__ import annotations


def minmax(scores: list[float]) -> list[float]:
    if not scores:
        return []
    low = min(scores)
    high = max(scores)
    if high - low < 1e-12:
        return [1.0 for _ in scores]
    return [(score - low) / (high - low) for score in scores]


def weighted_hybrid_scores(
    dense_by_id: dict[str, float],
    bm25_by_id: dict[str, float],
    dense_weight: float,
    bm25_weight: float,
) -> dict[str, float]:
    """Min-max each channel, then fuse per chunk id."""
    dense_norm = dict(
        zip(dense_by_id.keys(), minmax(list(dense_by_id.values())))
    )
    bm25_norm = dict(
        zip(bm25_by_id.keys(), minmax(list(bm25_by_id.values())))
    )
    ids = set(dense_by_id) | set(bm25_by_id)
    fused: dict[str, float] = {}
    for chunk_id in ids:
        fused[chunk_id] = (
            dense_weight * dense_norm.get(chunk_id, 0.0)
            + bm25_weight * bm25_norm.get(chunk_id, 0.0)
        )
    return fused


def rrf_merge(rankings: list[list[dict]], limit: int, constant: int = 60) -> list[dict]:
    """Merge one ranking per source. Used when a question names more than one source."""
    if len(rankings) == 1:
        return rankings[0][:limit]
    pooled: dict[str, dict] = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking, start=1):
            item = pooled.setdefault(
                row["chunk_id"],
                {"chunk_id": row["chunk_id"], "path": row.get("path", ""), "score": 0.0},
            )
            item["score"] += 1.0 / (constant + rank)
            if not item["path"]:
                item["path"] = row.get("path", "")
    merged = list(pooled.values())
    merged.sort(key=lambda row: -row["score"])
    return merged[:limit]