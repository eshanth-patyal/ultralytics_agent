from __future__ import annotations

import json
from pathlib import Path

from eval.config import CACHE_DIR, FETCH_K, HYBRID_WEIGHTS, OPENAI_MODELS
from eval.indexes import Indexes
from eval.questions import question_sources
from retrieval.fusion import rrf_merge, weighted_hybrid_scores


def _rows_from_chroma(response) -> list[dict]:
    rows = []
    for chunk_id, document, metadata, distance in zip(
        response["ids"][0],
        response["documents"][0],
        response["metadatas"][0],
        response["distances"][0],
    ):
        if distance is None:
            continue
        meta = dict(metadata or {})
        rows.append(
            {
                "chunk_id": str(chunk_id),
                "path": str(meta.get("relative_path") or ""),
                "score": -float(distance),
                "content": document or "",
            }
        )
    rows.sort(key=lambda row: -row["score"])
    return rows


def dense_chroma(indexes: Indexes, source: str, query: str, limit: int) -> list[dict]:
    collection = indexes.chroma_collections[source]
    count = collection.count()
    if not query.strip() or count == 0:
        return []
    response = collection.query(
        query_texts=[query],
        n_results=min(limit, count),
        include=["documents", "metadatas", "distances"],
    )
    return _rows_from_chroma(response)


def dense_openai(
    indexes: Indexes,
    source: str,
    size: str,
    vector: list[float],
    limit: int,
) -> list[dict]:
    collection = indexes.openai_collections[source][size]
    count = collection.count()
    if count == 0:
        return []
    response = collection.query(
        query_embeddings=[vector],
        n_results=min(limit, count),
        include=["documents", "metadatas", "distances"],
    )
    return _rows_from_chroma(response)


def bm25_rows(indexes: Indexes, source: str, query: str, limit: int) -> list[dict]:
    results = indexes.bm25[source].search(query, top_k=limit)
    return [
        {
            "chunk_id": result.chunk_id,
            "path": result.relative_path,
            "score": float(result.score),
            "content": result.content or "",
        }
        for result in results
    ]


def hybrid_rows(
    dense: list[dict],
    lexical: list[dict],
    dense_weight: float,
    bm25_weight: float,
    limit: int,
) -> list[dict]:
    dense_by_id = {row["chunk_id"]: row["score"] for row in dense}
    bm25_by_id = {row["chunk_id"]: row["score"] for row in lexical}
    payloads: dict[str, dict] = {}
    for row in dense:
        payloads[row["chunk_id"]] = dict(row)
    for row in lexical:
        item = payloads.setdefault(row["chunk_id"], dict(row))
        if not item.get("path"):
            item["path"] = row["path"]

    fused_scores = weighted_hybrid_scores(dense_by_id, bm25_by_id, dense_weight, bm25_weight)
    fused = [
        {
            "chunk_id": chunk_id,
            "path": payloads[chunk_id].get("path", ""),
            "score": score,
        }
        for chunk_id, score in fused_scores.items()
    ]
    fused.sort(key=lambda row: -row["score"])
    return fused[:limit]


def embed_all(indexes: Indexes, questions: list[dict], size: str) -> dict[str, list[float]]:
    model, dimensions = OPENAI_MODELS[size]
    cache_path = CACHE_DIR / f"{model}_{dimensions}.json"
    cached = {}
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))

    missing = []
    for question in questions:
        text = question["question"]
        if text not in cached:
            missing.append(text)
    missing = list(dict.fromkeys(missing))

    embedder = indexes.embedder(size)
    batch_size = 64
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        vectors = embedder(batch)
        for text, vector in zip(batch, vectors):
            cached[text] = [float(value) for value in vector]
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cached), encoding="utf-8")
    return {question["question"]: cached[question["question"]] for question in questions}


def method_catalog() -> list[dict]:
    methods = [
        {"name": "dense_chroma", "kind": "dense_chroma"},
        {"name": "dense_openai_small", "kind": "dense_openai", "size": "small"},
        {"name": "dense_openai_large", "kind": "dense_openai", "size": "large"},
        {"name": "bm25", "kind": "bm25"},
    ]
    for size, label in (("chroma", None), ("small", "small"), ("large", "large")):
        for dense_weight, bm25_weight in HYBRID_WEIGHTS:
            name = f"hybrid_{size}_d{int(dense_weight * 100):02d}_b{int(bm25_weight * 100):02d}"
            methods.append(
                {
                    "name": name,
                    "kind": "hybrid",
                    "backend": size,
                    "size": label,
                    "dense_weight": dense_weight,
                    "bm25_weight": bm25_weight,
                }
            )
    return methods


def retrieve_for_question(
    indexes: Indexes,
    method: dict,
    question: dict,
    openai_vectors: dict[str, dict[str, list[float]]],
) -> list[dict]:
    rankings = []
    query = question["question"]
    for source in question_sources(question):
        lexical = bm25_rows(indexes, source, query, FETCH_K)
        if method["kind"] == "bm25":
            rankings.append(lexical[:FETCH_K])
            continue
        if method["kind"] == "dense_chroma" or method.get("backend") == "chroma":
            dense = dense_chroma(indexes, source, query, FETCH_K)
        else:
            size = method["size"]
            dense = dense_openai(
                indexes,
                source,
                size,
                openai_vectors[size][query],
                FETCH_K,
            )
        if method["kind"] == "hybrid":
            rankings.append(
                hybrid_rows(
                    dense,
                    lexical,
                    method["dense_weight"],
                    method["bm25_weight"],
                    FETCH_K,
                )
            )
        else:
            rankings.append(dense[:FETCH_K])
    return rrf_merge(rankings, FETCH_K)