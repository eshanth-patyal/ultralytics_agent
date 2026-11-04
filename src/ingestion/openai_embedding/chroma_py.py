
from pathlib import Path
import os
import json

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
    / "python.jsonl"
)

CHROMA_PATH = (
    PROJECT_ROOT
    / "data"
    / "chroma"
    / "code"
    / "python_v1"
)

ENV_PATH = PROJECT_ROOT / ".env"



load_dotenv(ENV_PATH)

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

EMBEDDING_MODEL = "text-embedding-3-large"
EMBEDDING_DIMENSIONS = 1536

COLLECTION_NAME = f"chunkV1_embed-OpenAI-{EMBEDDING_MODEL}"

BATCH_SIZE = 100



chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={
        "index_version": "python_v1",
        "chunking_strategy": "python_code_chunks",
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "repo_version": "8.4.7",
    },
)


def load_chunks(path: Path):

    with open(path, "r", encoding="utf-8") as f:

        for line in f:

            if line.strip():
                yield json.loads(line)



def chunk_to_metadata(chunk: dict):

    return {

        # File identity
        "doc_id": chunk["doc_id"],
        "relative_path": chunk["relative_path"],
        "file_name": chunk["file_name"],

        # File metadata
        "file_size": chunk["file_size"],
        "source_type": chunk["source_type"],
        "modified_time": chunk["modified_time"],
        "content_hash": chunk["content_hash"],
        "repo_version": chunk["repo_version"],

        # Chunk metadata
        "chunk_index": chunk["chunk_index"],
        "chunk_type": chunk["chunk_type"],
        "char_count": chunk["char_count"],

        # Python structure
        "module_name": chunk.get("module_name") or "",
        "class_name": chunk.get("class_name") or "",
        "function_name": chunk.get("function_name") or "",
        "signature": chunk.get("signature") or "",

        # Exact source location
        "line_start": chunk.get("line_start") or 0,
        "line_end": chunk.get("line_end") or 0,
    }


def generate_embeddings(texts: list[str]):

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
        dimensions=EMBEDDING_DIMENSIONS,
    )

    return [
        item.embedding
        for item in sorted(
            response.data,
            key=lambda x: x.index
        )
    ]



if __name__ == "__main__":

    BATCH_SIZE = 100

    batch_ids = []
    batch_documents = []
    batch_metadatas = []

    total = 0

    print("=" * 70)
    print("PYTHON → CHROMA OPENAI EMBEDDING INGESTION")
    print("=" * 70)

    print(f"\nChunks:\n  {CHUNKS_PATH}")
    print(f"\nChroma:\n  {CHROMA_PATH}")
    print(f"\nCollection:\n  {COLLECTION_NAME}")

    print(f"\nEmbedding model: {EMBEDDING_MODEL}")
    print(f"Embedding dimensions: {EMBEDDING_DIMENSIONS}")

    print(
        f"\nExisting collection count: "
        f"{collection.count()}"
    )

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

            print(f"Inserted/upserted: {total}")

            batch_ids.clear()
            batch_documents.clear()
            batch_metadatas.clear()

    # Remaining chunks
    if batch_ids:

        embeddings = generate_embeddings(batch_documents)

        collection.upsert(
            ids=batch_ids,
            documents=batch_documents,
            metadatas=batch_metadatas,
            embeddings=embeddings,
        )

        total += len(batch_ids)

    print("\n" + "=" * 70)
    print("Finished")
    print("=" * 70)

    print(f"Records processed: {total}")
    print(f"Collection count: {collection.count()}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Chroma path: {CHROMA_PATH}")
