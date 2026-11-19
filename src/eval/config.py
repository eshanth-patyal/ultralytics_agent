from __future__ import annotations

from pathlib import Path

from agent.settings import PROJECT_ROOT

QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.jsonl"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
CACHE_DIR = PROJECT_ROOT / "eval" / "cache"

FETCH_K = 20
EVAL_KS = [1, 3, 5, 10]

HYBRID_WEIGHTS = [
    (0.05, 0.95),
    (0.10, 0.90),
    (0.25, 0.75),
    (0.40, 0.60),
    (0.50, 0.50),
    (0.60, 0.40),
    (0.75, 0.25),
    (0.90, 0.10),
    (0.95, 0.05),
]

OPENAI_MODELS = {
    "small": ("text-embedding-3-small", 1536),
    "large": ("text-embedding-3-large", 3072),
}

SOURCES = {
    "documentation": {
        "persist_directory": PROJECT_ROOT / "data/chroma/documentation/docs_v1",
        "chroma_collection": "chunkV1_embedA",
        "openai_collections": {
            "small": "chunk1embedOpenAI-3-small",
            "large": "chunk1embed-OpenAI-text-embedding-3-large",
        },
        "bm25_index": PROJECT_ROOT / "data/indexes/bm25/documentation_v1.pkl",
    },
    "code": {
        "persist_directory": PROJECT_ROOT / "data/chroma/code/python_v1",
        "chroma_collection": "chunkV1_embedA",
        "openai_collections": {
            "small": "chunkV1_embed-OpenAI-text-embedding-3-small",
            "large": "chunkV1_embed-OpenAI-text-embedding-3-large",
        },
        "bm25_index": PROJECT_ROOT / "data/indexes/bm25/code_v1.pkl",
    },
    "yaml": {
        "persist_directory": PROJECT_ROOT / "data/chroma/config/yaml_v1",
        "chroma_collection": "yamlV1_embedA",
        "openai_collections": {
            "small": "yamlV1_embed-OpenAI-text-embedding-3-small",
            "large": "yamlV1_embed-OpenAI-text-embedding-3-large",
        },
        "bm25_index": PROJECT_ROOT / "data/indexes/bm25/yaml_v1.pkl",
    },
}