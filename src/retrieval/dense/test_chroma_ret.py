
import chromadb
import pytest
from chromadb.api.types import EmbeddingFunction
from retrieval.dense.chroma_retriever import ChromaDenseRetriever
from retrieval.result_schema import RetrievalResult


@pytest.fixture
def retriever(tmp_path):
    persist_dir = tmp_path / "chroma"
    client = chromadb.PersistentClient(path=str(persist_dir))

    # Explicit test embedding function avoids depending on the
    # real corpus or its embedding model for the fixture.




    class TestEmbeddingFunction(EmbeddingFunction):
        """Deterministic embedding function for ChromaDB tests."""

        def __init__(self):
            pass

        @staticmethod
        def _embed_texts(input):
            vectors = []

            for text in input:
                text = text.lower()
                vectors.append([
                    float("yolo" in text),
                    float("train" in text),
                    float("dataset" in text),
                    float("prediction" in text),
                ])

            return vectors

        def __call__(self, input):
            return self._embed_texts(input)

        @staticmethod
        def name():
            return "test_embedding_function"

        @staticmethod
        def build_from_config(config):
            return TestEmbeddingFunction()

        def get_config(self):
            return {}


    embedding_function = TestEmbeddingFunction()

    collection = client.create_collection(
        name="test_collection",
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=["chunk-1", "chunk-2"],
        documents=[
            "Train a YOLO model using the dataset.",
            "Run prediction on input images.",
        ],
        metadatas=[
            {
                "source_type": "python",
                "relative_path": "ultralytics/engine/model.py",
                "start_line": 100,
                "end_line": 120,
            },
            {
                "source_type": "python",
                "relative_path": "ultralytics/nn/tasks.py",
                "start_line": 50,
                "end_line": 70,
            },
        ],
    )

    return ChromaDenseRetriever(
        persist_directory=persist_dir,
        collection_name="test_collection",
        embedding_function=embedding_function,
    )

def test_collection_count(retriever):
    assert retriever.count == 2


def test_empty_query_returns_no_results(retriever):
    assert retriever.search("") == []
    assert retriever.search("   ") == []


def test_common_result_schema(retriever):
    results = retriever.search("YOLO train dataset")

    assert results
    assert all(isinstance(r, RetrievalResult) for r in results)

    result = results[0]
    assert result.rank == 1
    assert result.chunk_id
    assert result.source_type == "python"
    assert result.relative_path
    assert result.content
    assert isinstance(result.metadata, dict)


def test_result_contains_traceable_metadata(retriever):
    results = retriever.search("YOLO train dataset")
    first = results[0]

    assert first.chunk_id == "chunk-1"
    assert first.relative_path == "ultralytics/engine/model.py"
    assert first.metadata["start_line"] == 100
    assert first.metadata["end_line"] == 120


def test_top_k(retriever):
    results = retriever.search("YOLO train dataset", top_k=1)

    assert len(results) <= 1
    assert results[0].rank == 1


def test_invalid_top_k(retriever):
    with pytest.raises(ValueError):
        retriever.search("YOLO", top_k=0)


def test_missing_collection_raises_error(tmp_path):
    persist_dir = tmp_path / "chroma"
    client = chromadb.PersistentClient(path=str(persist_dir))
    client.create_collection(name="some_other_collection")

    with pytest.raises(RuntimeError, match="not found"):
        ChromaDenseRetriever(
            persist_directory=persist_dir,
            collection_name="missing_collection",
        )
