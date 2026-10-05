from pathlib import Path
import json

import chromadb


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

COLLECTION_NAME = "chunkV1_embedA"



client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


def load_chunks(path: Path):

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:

            if line.strip():
                yield json.loads(line)



def chunk_to_chroma_record(chunk: dict):

    metadata = {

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

    print("=" * 70)
    print("PYTHON → CHROMA INGESTION")
    print("=" * 70)

    print(f"\nChunks:")
    print(f"  {CHUNKS_PATH}")

    print(f"\nChroma:")
    print(f"  {CHROMA_PATH}")

    print(f"\nCollection:")
    print(f"  {COLLECTION_NAME}")

    print(
        f"\nExisting collection count: "
        f"{collection.count()}"
    )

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

            print(
                f"Inserted/upserted: {total}"
            )

            batch_ids.clear()
            batch_documents.clear()
            batch_metadatas.clear()


    if batch_ids:

        collection.upsert(
            ids=batch_ids,
            documents=batch_documents,
            metadatas=batch_metadatas,
        )

        total += len(batch_ids)


    print("\n" + "=" * 70)
    print("Finished")
    print("=" * 70)

    print(f"Records processed: {total}")
    print(
        f"Collection count: {collection.count()}"
    )
    print(
        f"Chroma path: {CHROMA_PATH}"
    )