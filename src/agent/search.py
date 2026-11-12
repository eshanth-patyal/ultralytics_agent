from __future__ import annotations

import chromadb

from agent.embeddings import OpenAIEmbeddingFunction
from agent.settings import SourceSettings


def list_collection_names(persist_directory) -> list[str]:
    client = chromadb.PersistentClient(path=str(persist_directory))
    names = []
    for collection in client.list_collections():
        name = collection if isinstance(collection, str) else collection.name
        names.append(name)
    return sorted(names)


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
    def __init__(self, source: SourceSettings, top_k: int) -> None:
        self.source = source
        self.top_k = top_k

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

    def search(self, query: str) -> tuple[str, list[dict]]:
        query = (query or "").strip()
        if not query or self.count == 0:
            return "No matching chunks.", []

        vector = self.embedder([query])
        response = self.collection.query(
            query_embeddings=vector,
            n_results=min(self.top_k, self.count),
            include=["documents", "metadatas", "distances"],
        )

        ids = response["ids"][0]
        documents = response["documents"][0]
        metadatas = response["metadatas"][0]
        distances = response["distances"][0]

        rows = []
        for chunk_id, document, raw_metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            if distance is None:
                continue
            meta = dict(raw_metadata or {})
            content = document or ""
            # Chroma distance is lower-is-better. Negate it so a higher score is better.
            score = -float(distance)
            rows.append((score, str(chunk_id), content, meta))

        rows.sort(key=lambda item: -item[0])
        hits = [_hit(self.source, *row) for row in rows]
        if not hits:
            return "No matching chunks.", []
        text = "\n\n".join(_block(*row, hit) for row, hit in zip(rows, hits))
        return text, hits


def _hit(source: SourceSettings, score: float, chunk_id: str, content: str, meta: dict) -> dict:
    location = str(meta.get("relative_path", ""))
    line_start = meta.get("line_start")
    line_end = meta.get("line_end")
    if line_start and line_end:
        location = f"{location}:{line_start}-{line_end}"

    return {
        "source": source.key,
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

    header = f"[{hit['label']}] {hit['path']} (score {hit['score']})"
    if extra:
        header += "\n" + "\n".join(extra)
    content = (content or "").strip()
    if len(content) > 1600:
        content = content[:1600] + "\n..."
    return f"{header}\n{content}"
