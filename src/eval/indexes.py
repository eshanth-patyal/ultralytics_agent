from __future__ import annotations

import chromadb

from agent.embeddings import OpenAIEmbeddingFunction
from eval.config import OPENAI_MODELS, SOURCES
from retrieval.bm25.retriever import BM25Retriever


class Indexes:
    def __init__(self) -> None:
        self.chroma_collections = {}
        self.openai_collections = {}
        self.bm25 = {}
        self._embedders = {}
        for name, spec in SOURCES.items():
            client = chromadb.PersistentClient(path=str(spec["persist_directory"]))
            self.chroma_collections[name] = client.get_collection(spec["chroma_collection"])
            self.openai_collections[name] = {
                size: client.get_collection(collection_name)
                for size, collection_name in spec["openai_collections"].items()
            }
            self.bm25[name] = BM25Retriever(spec["bm25_index"])

    def embedder(self, size: str) -> OpenAIEmbeddingFunction:
        if size not in self._embedders:
            model, dimensions = OPENAI_MODELS[size]
            self._embedders[size] = OpenAIEmbeddingFunction(model=model, dimensions=dimensions)
        return self._embedders[size]