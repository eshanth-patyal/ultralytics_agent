from __future__ import annotations

import chromadb

from agent.embeddings import OpenAIEmbeddingFunction
from agent.settings import SourceSettings
from retrieval.bm25.retriever import BM25Retriever
from retrieval.result_schema import RetrievalResult


def _embedding_from_metadata(metadata: dict) -> OpenAIEmbeddingFunction:
    model = metadata.get("embedding_model")
    dimensions = metadata.get("embedding_dimensions")

    if not model or model == "your_embedding_model" or not dimensions:
        raise RuntimeError(
            "This collection has no usable embedding_model / "
            "embedding_dimensions in its metadata. Pick one of the "
            "OpenAI collections instead."
        )

    return OpenAIEmbeddingFunction(model=str(model), dimensions=int(dimensions))


class SourceSearch:
    def __init__(
        self,
        source: SourceSettings,
        top_k: int,
        dense_weight: float = 0.5,
        bm25_weight: float = 0.5,
    ) -> None:
        self.source = source
        self.top_k = top_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.bm25 = BM25Retriever(source.bm25_index)

        client = chromadb.PersistentClient(path=str(source.persist_directory))
        try:
            probe = client.get_collection(name=source.collection_name)
        except Exception as exc:
            raise RuntimeError(
                f"Collection '{source.collection_name}' was not found in "
                f"{source.persist_directory}"
            ) from exc

        metadata = dict(probe.metadata or {})
        self.embedding_model = str(metadata.get("embedding_model", ""))
        self.embedding_dimensions = metadata.get("embedding_dimensions")
        self.embedder = _embedding_from_metadata(metadata)
        self.collection = probe
        self.count = probe.count()

    def search(
        self,
        query: str,
        method: str = "hybrid",
        top_k: int | None = None,
    ) -> tuple[str, list[dict], list[str]]:
        limit = self.top_k if top_k is None else max(1, int(top_k))
        method = (method or "hybrid").strip().lower()
        if method == "dense":
            rows = self._dense_rows(query, limit)
        elif method == "bm25":
            rows = self._bm25_rows(query, limit)
        elif method == "hybrid":
            rows = self._hybrid_rows(query, limit)
        else:
            return "method must be dense, bm25, or hybrid.", [], []

        rows = rows[:limit]
        hits = [_hit(self.source, method, *row) for row in rows]
        blocks = [_block(*row, hit) for row, hit in zip(rows, hits)]
        if not hits:
            return "No matching chunks.", [], []
        return "\n\n".join(blocks), hits, blocks

    def _dense_rows(self, query: str, limit: int) -> list[tuple]:
        query = (query or "").strip()
        if not query or self.count == 0:
            return []

        vector = self.embedder([query])
        response = self.collection.query(
            query_embeddings=vector,
            n_results=min(limit, self.count),
            include=["documents", "metadatas", "distances"],
        )

        rows = []
        for chunk_id, document, raw_metadata, distance in zip(
            response["ids"][0],
            response["documents"][0],
            response["metadatas"][0],
            response["distances"][0],
        ):
            if distance is None:
                continue
            meta = dict(raw_metadata or {})
            # Chroma distance is lower-is-better. Negate it so a higher score is better.
            rows.append((-float(distance), str(chunk_id), document or "", meta))

        rows.sort(key=lambda item: -item[0])
        return rows

    def _bm25_rows(self, query: str, limit: int) -> list[tuple]:
        results = self.bm25.search(query, top_k=limit)
        return [_from_result(result) for result in results]

    def _hybrid_rows(self, query: str, limit: int) -> list[tuple]:
        dense_rows = self._dense_rows(query, limit)
        bm25_rows = self._bm25_rows(query, limit)
        dense_norm = _minmax([row[0] for row in dense_rows])
        bm25_norm = _minmax([row[0] for row in bm25_rows])

        merged: dict[str, dict] = {}
        for (score, chunk_id, content, meta), norm in zip(dense_rows, dense_norm):
            merged[chunk_id] = {
                "dense": norm,
                "bm25": 0.0,
                "content": content,
                "meta": meta,
            }
        for (score, chunk_id, content, meta), norm in zip(bm25_rows, bm25_norm):
            item = merged.setdefault(
                chunk_id,
                {"dense": 0.0, "bm25": 0.0, "content": content, "meta": meta},
            )
            item["bm25"] = norm
            if not item["content"]:
                item["content"] = content
                item["meta"] = meta

        fused = []
        for chunk_id, item in merged.items():
            score = (
                self.dense_weight * item["dense"]
                + self.bm25_weight * item["bm25"]
            )
            fused.append((score, chunk_id, item["content"], item["meta"]))

        fused.sort(key=lambda item: -item[0])
        return fused


def _minmax(scores: list[float]) -> list[float]:
    if not scores:
        return []
    low = min(scores)
    high = max(scores)
    if high - low < 1e-12:
        return [1.0 for _ in scores]
    return [(score - low) / (high - low) for score in scores]


def _from_result(result: RetrievalResult) -> tuple:
    return (
        float(result.score),
        result.chunk_id,
        result.content or "",
        dict(result.metadata or {}),
    )


def _hit(
    source: SourceSettings,
    method: str,
    score: float,
    chunk_id: str,
    content: str,
    meta: dict,
) -> dict:
    location = str(
        meta.get("relative_path")
        or meta.get("file_path")
        or meta.get("path")
        or ""
    )
    line_start = meta.get("line_start")
    line_end = meta.get("line_end")
    if line_start and line_end:
        location = f"{location}:{line_start}-{line_end}"

    return {
        "source": source.key,
        "method": method,
        "label": source.label,
        "path": location,
        "chunk_id": chunk_id,
        "score": round(score, 4),
        "preview": content[:280],
    }


def _block(score, chunk_id, content, meta, hit) -> str:
    extra = []
    for key in ("header_1", "header_2", "header_3", "class_name", "function_name", "signature"):
        value = meta.get(key)
        if value:
            extra.append(f"{key}: {value}")

    header = f"[{hit['label']} | {hit['method']}] {hit['path']} (score {hit['score']})"
    if extra:
        header += "\n" + "\n".join(extra)
    content = (content or "").strip()
    if len(content) > 1600:
        content = content[:1600] + "\n..."
    return f"{header}\n{content}"
