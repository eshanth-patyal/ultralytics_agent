
import json
import pickle

import pytest
from rank_bm25 import BM25Plus

from retrieval.bm25.bm25_index import build_index, load_jsonl, tokenize
from retrieval.bm25.retriever import BM25Retriever
from retrieval.result_schema import RetrievalResult

@pytest.fixture
def corpus(tmp_path):
    source = tmp_path / "python.jsonl"
    index_path = tmp_path / "python_v1.pkl"

    records = [
        {
            "chunk_id": "chunk-1",
            "relative_path": "ultralytics/engine/model.py",
            "qualified_name": "Model.train",
            "signature": "train(self, data)",
            "start_line": 10,
            "end_line": 40,
            "content": "Train a YOLO model using the dataset.",
        },
        {
            "chunk_id": "chunk-2",
            "relative_path": "ultralytics/nn/tasks.py",
            "qualified_name": "DetectionModel.predict",
            "start_line": 50,
            "end_line": 75,
            "content": "Run prediction on input images.",
        },
    ]

    source.write_text(
        "".join(
            json.dumps(record) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )

    build_index(source, index_path, source_type="code")
    return source, index_path, records


def test_index_count_matches_source(corpus):
    source, index_path, records = corpus

    payload = pickle.loads(index_path.read_bytes())

    assert payload["record_count"] == len(load_jsonl(source))
    assert payload["record_count"] == len(records)
    assert len(payload["chunk_ids"]) == len(records)


def test_score_positions_map_to_correct_records(corpus):
    source, index_path, records = corpus
    retriever = BM25Retriever(index_path, source)

    results = retriever.search("YOLO model train dataset")
    from retrieval.bm25.bm25_index import tokenize, get_searchable_text

    query = "YOLO model train dataset"
    query_tokens = tokenize(query)

    print("QUERY TOKENS:", query_tokens)

    for i, record in enumerate(retriever.records):
        text = get_searchable_text(record)
        print(f"\nRECORD {i}: {record.get('chunk_id')}")
        print("SEARCHABLE TEXT:", text)
        print("TOKENS:", tokenize(text))

    print("BM25 SCORES:", retriever.index.get_scores(query_tokens))
    print("RANKED CHUNKS:", [(r.chunk_id, r.score) for r in results])
    assert results
    assert results[0].chunk_id == "chunk-1"
    assert results[0].relative_path == "ultralytics/engine/model.py"
    assert results[0].metadata["start_line"] == 10


def test_empty_query_returns_no_results(corpus):
    _, index_path, _ = corpus
    retriever = BM25Retriever(index_path)

    assert retriever.search("") == []
    assert retriever.search("   ") == []


def test_unmatched_query_returns_no_results(corpus):
    _, index_path, _ = corpus
    retriever = BM25Retriever(index_path)

    assert retriever.search("xyznonexistenttoken") == []


def test_missing_index_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        BM25Retriever(tmp_path / "missing.pkl")


def test_missing_source_raises_error(corpus, tmp_path):
    _, index_path, _ = corpus

    with pytest.raises(FileNotFoundError):
        BM25Retriever(index_path, tmp_path / "missing.jsonl")


def test_changed_source_is_detected(corpus):
    source, index_path, _ = corpus

    with source.open("a", encoding="utf-8") as file:
        file.write(json.dumps({
            "chunk_id": "chunk-3",
            "content": "New chunk",
        }) + "\n")

    with pytest.raises(ValueError, match="count|changed"):
        BM25Retriever(index_path, source)


def test_repeated_queries_are_deterministic(corpus):
    _, index_path, _ = corpus
    retriever = BM25Retriever(index_path)

    first = retriever.search("model train", top_k=2)
    second = retriever.search("model train", top_k=2)

    assert [r.to_dict() for r in first] == [
        r.to_dict() for r in second
    ]


def test_common_result_schema(corpus):
    _, index_path, _ = corpus
    retriever = BM25Retriever(index_path)

    results = retriever.search("train model")

    assert results
    assert all(isinstance(r, RetrievalResult) for r in results)

    result = results[0].to_dict()
    assert {
        "rank",
        "score",
        "chunk_id",
        "source_type",
        "relative_path",
        "content",
        "metadata",
    } == set(result)


def test_top_k_and_rank_order(corpus):
    _, index_path, _ = corpus
    retriever = BM25Retriever(index_path)

    results = retriever.search("model", top_k=1)

    assert len(results) <= 1
    assert all(r.rank == i for i, r in enumerate(results, start=1))


def test_empty_persisted_corpus(tmp_path):
    source = tmp_path / "empty.jsonl"
    index_path = tmp_path / "empty.pkl"
    source.write_text("", encoding="utf-8")

    build_index(source, index_path, source_type="code")
    retriever = BM25Retriever(index_path, source)

    assert retriever.search("anything") == []
