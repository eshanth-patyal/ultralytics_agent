
from pathlib import Path
import os
import json

import chromadb
import tiktoken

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
    / "yaml.jsonl"
)

CHROMA_PATH = (
    PROJECT_ROOT
    / "data"
    / "chroma"
    / "config"
    / "yaml_v1"
)

ENV_PATH = PROJECT_ROOT / ".env"

# --------------------------------------------------

load_dotenv(ENV_PATH)

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

EMBEDDING_MODEL = "text-embedding-3-large"
EMBEDDING_DIMENSIONS = 1536*2

COLLECTION_NAME = f"yamlV1_embed-OpenAI-{EMBEDDING_MODEL}"

MAX_TOKENS = 7500
OVERLAP_TOKENS = 400

BATCH_SIZE = 32



encoding = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str):
    return len(encoding.encode(text))


def split_by_tokens(text: str):

    tokens = encoding.encode(text)

    if len(tokens) <= MAX_TOKENS:
        return [text]

    chunks = []

    start = 0

    while start < len(tokens):

        end = min(
            start + MAX_TOKENS,
            len(tokens)
        )

        chunk_tokens = tokens[start:end]

        chunks.append(
            encoding.decode(chunk_tokens)
        )

        if end >= len(tokens):
            break

        start = end - OVERLAP_TOKENS

    return chunks



chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={
        "index_version": "yaml_v1",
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

    batch_ids = []
    batch_documents = []
    batch_metadatas = []

    total = 0
    original_chunks = 0
    split_chunks = 0

    print("=" * 70)
    print("YAML → CHROMA OPENAI EMBEDDING INGESTION")
    print("=" * 70)

    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Maximum tokens: {MAX_TOKENS}")
    print(f"Overlap: {OVERLAP_TOKENS}")
    print(f"Collection: {COLLECTION_NAME}")

    def flush_batch():

        nonlocal_placeholder = None

        global total

        if not batch_ids:
            return

        embeddings = generate_embeddings(
            batch_documents
        )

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


    for chunk in load_chunks(CHUNKS_PATH):

        original_chunks += 1

        original_id = chunk["chunk_id"]
        content = chunk["content"]

        parts = split_by_tokens(content)

        base_metadata = chunk_to_metadata(chunk)

        if len(parts) > 1:

            split_chunks += 1

            print(
                f"Splitting: {chunk['file_name']} "
                f"({count_tokens(content)} tokens)"
            )

        for idx, part in enumerate(parts):

            if len(parts) == 1:
                chunk_id = original_id
            else:
                chunk_id = f"{original_id}__part_{idx:04d}"

            metadata = {
                **base_metadata,
                "parent_chunk_id": original_id,
                "subchunk_index": idx,
                "subchunk_count": len(parts),
                "is_subchunk": len(parts) > 1,
                "subchunk_token_count": count_tokens(part),
            }

            batch_ids.append(chunk_id)
            batch_documents.append(part)
            batch_metadatas.append(metadata)

            if len(batch_ids) >= BATCH_SIZE:
                flush_batch()

    # Remaining records
    flush_batch()

    print("\n" + "=" * 70)
    print("FINISHED")
    print("=" * 70)

    print(f"Original chunks: {original_chunks}")
    print(f"Oversized chunks split: {split_chunks}")
    print(f"Total embedded chunks: {total}")
    print(f"Collection count: {collection.count()}")
