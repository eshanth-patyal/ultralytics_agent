
from pathlib import Path
import os
import json
import yaml
import chromadb

from dotenv import load_dotenv
from openai import OpenAI


PROJECT_ROOT = Path(
    "/home/eshanth/ultralytics_bot/ultralytics_agent"
)

CHUNKS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunks"
    / "documentation"
    / "docs_v1.jsonl"
)

CHROMA_PATH = (
    PROJECT_ROOT
    / "data"
    / "chroma"
    / "documentation"
    / "docs_v1"
)

CONFIG_PATH = (
    PROJECT_ROOT / "config" / "chunking.yaml"
)

ENV_PATH = PROJECT_ROOT / ".env"


load_dotenv(ENV_PATH)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

EMBEDDING_MODEL = "text-embedding-3-large"
EMBEDDING_DIMENSIONS = 3072  # Can change for embedding-3 models

COLLECTION_NAME = f"chunk1embed-OpenAI-{EMBEDDING_MODEL}"

BATCH_SIZE = 100



with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

splitter_config = config["chunking"]["recursive_splitter"]



RUN_METADATA = {
    "index_version": "docs_v1",
    "chunking_strategy": "markdown_headers_recursive",
    "chunk_size": splitter_config["chunk_size"],
    "chunk_overlap": splitter_config["chunk_overlap"],
    "length_function": splitter_config["length_function"],
    "embedding_model": EMBEDDING_MODEL,
    "embedding_dimensions": EMBEDDING_DIMENSIONS,
    "repo_version": "8.4.7",
}



chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata=RUN_METADATA,
)


def load_chunks(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def chunk_to_metadata(chunk: dict):

    metadata = {
        "doc_id": chunk["doc_id"],
        "relative_path": chunk["relative_path"],
        "file_name": chunk["file_name"],
        "file_size": chunk["file_size"],
        "source_type": chunk["source_type"],
        "modified_time": chunk["modified_time"],
        "content_hash": chunk["content_hash"],
        "repo_version": chunk["repo_version"],
        "chunk_index": chunk["chunk_index"],
        "char_count": chunk["char_count"],
    }

    for key in (
        "header_1",
        "header_2",
        "header_3",
        "header_4",
    ):
        value = chunk.get(key)

        if value is not None:
            metadata[key] = value

    return metadata



def generate_embeddings(texts: list[str]):

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
        dimensions=EMBEDDING_DIMENSIONS,
    )

    return [
        item.embedding
        for item in sorted(response.data, key=lambda x: x.index)
    ]



if __name__ == "__main__":

    batch_ids = []
    batch_documents = []
    batch_metadatas = []

    total = 0

    for chunk in load_chunks(CHUNKS_PATH):

        batch_ids.append(chunk["chunk_id"])
        batch_documents.append(chunk["content"])
        batch_metadatas.append(chunk_to_metadata(chunk))

        if len(batch_ids) >= BATCH_SIZE:

            embeddings = generate_embeddings(batch_documents)

            collection.upsert(
                ids=batch_ids,
                documents=batch_documents,
                metadatas=batch_metadatas,
                embeddings=embeddings,
            )

            total += len(batch_ids)

            print(f"Inserted: {total}")

            batch_ids.clear()
            batch_documents.clear()
            batch_metadatas.clear()


    if batch_ids:

        embeddings = generate_embeddings(batch_documents)

        collection.upsert(
            ids=batch_ids,
            documents=batch_documents,
            metadatas=batch_metadatas,
            embeddings=embeddings,
        )

        total += len(batch_ids)

    print("\nFinished ingestion.")
    print("Collection:", COLLECTION_NAME)
    print("Embedding model:", EMBEDDING_MODEL)
    print("Embedding dimensions:", EMBEDDING_DIMENSIONS)
    print("Inserted:", total)
    print("Collection count:", collection.count())
