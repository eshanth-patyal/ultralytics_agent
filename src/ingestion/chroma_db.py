from pathlib import Path
import json
import yaml
import chromadb

PROJECT_ROOT = Path("/home/eshanth/ultralytics_bot/ultralytics_agent")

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

CONFIG_PATH = '/home/eshanth/ultralytics_bot/ultralytics_agent/config/chunking.yaml'

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

chunking_config = config["chunking"]
splitter_config = chunking_config["recursive_splitter"]


COLLECTION_NAME = "chunkV1_embedA"

RUN_METADATA = {
    "index_version": "docs_v1",
    "chunking_strategy": "markdown_headers_recursive",
    "chunk_size": splitter_config['chunk_size'],       # Replace with your actual YAML value
    "chunk_overlap": splitter_config['chunk_overlap'],     # Replace with your actual YAML value
    "length_function": splitter_config['length_function'],
    "embedding_model": "your_embedding_model",  # Replace with actual model
    "repo_version": "8.4.7",
}
RUN_METADATA["chunk_size"] = splitter_config["chunk_size"]
RUN_METADATA["chunk_overlap"] = splitter_config["chunk_overlap"]
RUN_METADATA["chunking_strategy"] = "markdown_headers_recursive"


client = chromadb.PersistentClient(path=str(CHROMA_PATH))

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)

# Preserve existing collection metadata, if any.
existing_metadata = collection.metadata or {}

collection.modify(
    metadata={**existing_metadata, **RUN_METADATA}
)

print("Collection metadata:", collection.metadata)


def load_chunks(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)



def chunk_to_chroma_record(chunk: dict):

    metadata = {

        "doc_id": chunk["doc_id"],
        "relative_path": chunk["relative_path"],
        "file_name": chunk["file_name"],
        # "extension": chunk["extension"],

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

    return {
        "id": chunk["chunk_id"],
        "document": chunk["content"],
        "metadata": metadata,
    }


if __name__ == "__main__":
    BATCH_SIZE = 256
    batch_ids = []
    batch_documents = []
    batch_metadatas = []

    total = 0

    for chunk in load_chunks(CHUNKS_PATH):

        record = chunk_to_chroma_record(chunk)

        batch_ids.append(record["id"])
        batch_documents.append(record["document"])
        batch_metadatas.append(record["metadata"])

        if len(batch_ids) >= BATCH_SIZE:

            collection.upsert(
                ids=batch_ids,
                documents=batch_documents,
                metadatas=batch_metadatas,
            )

            total += len(batch_ids)

            print(f"Inserted: {total}")

            batch_ids.clear()
            batch_documents.clear()
            batch_metadatas.clear()

    # Remaining records
    if batch_ids:

        collection.upsert(
            ids=batch_ids,
            documents=batch_documents,
            metadatas=batch_metadatas,
        )

        total += len(batch_ids)

    print(f"\nFinished.")
    print(f"Inserted: {total}")
    print(f"Collection count: {collection.count()}")