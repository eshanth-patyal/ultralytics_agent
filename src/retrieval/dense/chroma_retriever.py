
from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb

from retrieval.result_schema import RetrievalResult


PROJECT_ROOT = Path(
    "/home/eshanth/ultralytics_bot/ultralytics_agent"
)

DEFAULT_CHROMA_PATH = (
    PROJECT_ROOT
    / "data"
    / "chroma"
    / "documentation"
    / "docs_v1"
)

DEFAULT_COLLECTION_NAME = "chunkV1_embedA"


class ChromaDenseRetriever:
    """
    Dense retriever backed by a persisted ChromaDB collection.

    Uses the collection's configured embedding function to embed
    query text, ensuring the query follows the collection's embedding
    configuration.

    Result scores are negative Chroma distances, so higher scores
    indicate better matches. These scores are not directly comparable
    with BM25 scores.
    """

    def __init__(
        self,
        persist_directory: str | Path = DEFAULT_CHROMA_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_function=None,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name

        if not self.persist_directory.exists():
            raise FileNotFoundError(
                f"Chroma persistence directory not found: "
                f"{self.persist_directory}"
            )

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        try:
            self.collection = self.client.get_collection(
                name=self.collection_name,
                embedding_function=embedding_function,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Chroma collection '{self.collection_name}' "
                f"not found in {self.persist_directory}"
            ) from exc

        self._validate_collection()
    def _validate_collection(self) -> None:
        """Perform inexpensive structural checks on the collection."""
        count = self.collection.count()

        if count < 0:
            raise ValueError(
                f"Invalid collection count: {count}"
            )

        metadata = self.collection.metadata or {}

        print(
            f"Loaded Chroma collection: "
            f"{self.collection_name}"
        )
        print(f"Persist directory: {self.persist_directory}")
        print(f"Collection count: {count}")
        print(f"Collection metadata: {metadata}")

    @property
    def count(self) -> int:
        """Number of records in the collection."""
        return self.collection.count()

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """
        Search the collection and return the common result schema.

        Empty queries and empty collections return an empty list.
        Results retain their original chunk IDs, source paths,
        content, and metadata.
        """
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")

        if not query or not query.strip():
            return []

        collection_count = self.collection.count()

        if collection_count == 0:
            return []

        response = self.collection.query(
            query_texts=[query.strip()],
            n_results=min(top_k, collection_count),
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        ids = response["ids"][0]
        documents = response["documents"][0]
        metadatas = response["metadatas"][0]
        distances = response["distances"][0]

        if not (
            len(ids)
            == len(documents)
            == len(metadatas)
            == len(distances)
        ):
            raise ValueError(
                "Chroma returned misaligned IDs, documents, "
                "metadata, or distances."
            )

        candidates: list[
            tuple[int, float, str, str, dict[str, Any]]
        ] = []

        for position, (
            chunk_id,
            document,
            raw_metadata,
            distance,
        ) in enumerate(
            zip(ids, documents, metadatas, distances)
        ):
            if distance is None:
                continue

            metadata = dict(raw_metadata or {})
            content = document or ""

            # Chroma distances are lower-is-better. Negating the
            # distance gives us a higher-is-better score, matching
            # the direction of the common retrieval interface.
            score = -float(distance)

            candidates.append(
                (
                    position,
                    score,
                    str(chunk_id),
                    content,
                    metadata,
                )
            )

        # Deterministic order: best score first, original Chroma
        # position breaks ties.
        candidates.sort(
            key=lambda item: (-item[1], item[0])
        )

        results: list[RetrievalResult] = []

        for rank, (
            _position,
            score,
            chunk_id,
            content,
            metadata,
        ) in enumerate(candidates, start=1):
            results.append(
                RetrievalResult(
                    rank=rank,
                    score=score,
                    chunk_id=chunk_id,
                    source_type=str(
                        metadata.get("source_type", "unknown")
                    ),
                    relative_path=str(
                        metadata.get("relative_path", "")
                    ),
                    content=content,
                    metadata=metadata,
                )
            )

        return results
