
import pickle
from pathlib import Path
from typing import Any

from retrieval.result_schema import RetrievalResult
from retrieval.bm25.bm25_index import (
    INDEX_SCHEMA_VERSION,
    get_searchable_text,
    load_jsonl,
    make_chunk_id,
    sha256_file,
    tokenize,
)


class BM25Retriever:
    def __init__(
        self,
        index_path: Path,
        source_jsonl: Path | None = None,
    ):
        self.index_path = Path(index_path)

        if not self.index_path.is_file():
            raise FileNotFoundError(
                f"BM25 index not found: {self.index_path}"
            )

        with self.index_path.open("rb") as file:
            payload = pickle.load(file)

        if payload.get("index_schema_version") != INDEX_SCHEMA_VERSION:
            raise ValueError(
                "Unsupported BM25 index schema version. "
                "Rebuild the index."
            )

        self.index = payload["index"]
        self.records = payload["records"]
        self.chunk_ids = payload["chunk_ids"]
        self.source_type = payload["source_type"]

        if payload.get("record_count") != len(self.records):
            raise ValueError("Index record count mismatch.")

        if len(self.chunk_ids) != len(self.records):
            raise ValueError("Chunk IDs and records are misaligned.")

        if len(set(self.chunk_ids)) != len(self.chunk_ids):
            raise ValueError("Duplicate chunk IDs in persisted index.")

        if self.index is not None:
            corpus_size = getattr(self.index, "corpus_size", None)
            if corpus_size != len(self.records):
                raise ValueError(
                    "BM25 corpus size does not match record count."
                )

        self.corpus_sha256 = payload["corpus_sha256"]
        self.source_jsonl = (
            Path(source_jsonl)
            if source_jsonl is not None
            else None
        )

        if self.source_jsonl is not None:
            self.validate_source()

    def validate_source(self) -> None:
        if not self.source_jsonl.is_file():
            raise FileNotFoundError(
                f"Source JSONL not found: {self.source_jsonl}"
            )

        source_records = load_jsonl(self.source_jsonl)

        if len(source_records) != len(self.records):
            raise ValueError(
                "Source JSONL and index record counts differ."
            )

        actual_hash = sha256_file(self.source_jsonl)

        if actual_hash != self.corpus_sha256:
            raise ValueError(
                "Source JSONL changed after indexing. "
                "Rebuild the index."
            )

        source_ids = [
            make_chunk_id(record, self.source_type)
            for record in source_records
        ]

        if source_ids != self.chunk_ids:
            raise ValueError(
                "Source records and indexed chunk IDs are misaligned."
            )

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")

        if not query or not query.strip() or not self.records:
            return []

        query_tokens = tokenize(query)

        if not query_tokens or self.index is None:
            return []

        scores = self.index.get_scores(query_tokens)

        if len(scores) != len(self.records):
            raise ValueError(
                "BM25 scores and indexed records are misaligned."
            )

        # Stable sorting: preserve original corpus order for ties.
        ranked_indices = [
            (i, float(score))
            for i, score in enumerate(scores)
            if abs(float(score)) > 1e-12
        ]

        ranked_indices.sort(key=lambda item: (-item[1], item[0]))

        results = []

        for index, score in ranked_indices[:top_k]:
            record = self.records[index]
            # No lexical match produces no useful result.
            # if score <= 0.0:
            #     break

            record = self.records[index]
            relative_path = str(
                record.get("relative_path")
                or record.get("file_path")
                or record.get("path")
                or ""
            )

            metadata = {
                key: value
                for key, value in record.items()
                if key not in {
                    "content",
                    "code",
                    "text",
                    "chunk_text",
                }
            }

            content = (
                record.get("content")
                or record.get("code")
                or record.get("chunk_text")
                or record.get("text")
                or get_searchable_text(record)
            )

            results.append(
                RetrievalResult(
                    rank=len(results) + 1,
                    score=score,
                    chunk_id=self.chunk_ids[index],
                    source_type=self.source_type,
                    relative_path=relative_path,
                    content=str(content),
                    metadata=metadata,
                )
            )

            if len(results) >= top_k:
                break

        return results
