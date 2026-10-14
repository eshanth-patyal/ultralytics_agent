
from pathlib import Path
import tiktoken
import chromadb

PROJECT_ROOT = Path(
    "/home/eshanth/ultralytics_bot/ultralytics_agent"
)

CHROMA_ROOT = PROJECT_ROOT / "data" / "chroma"

DATABASES = {
    "python": CHROMA_ROOT / "code" / "python_v1",
    "yaml": CHROMA_ROOT / "config" / "yaml_v1",
    "markdown": CHROMA_ROOT / "documentation" / "docs_v1",
}

MODEL = "text-embedding-3-small"

PRICE_PER_MILLION = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
}

encoding = tiktoken.get_encoding("cl100k_base")


def main():
    grand_total_tokens = 0
    grand_total_chunks = 0

    for source_type, db_path in DATABASES.items():
        print(f"\n{'=' * 75}")
        print(f"Source: {source_type}")
        print(f"Database: {db_path}")

        if not (db_path / "chroma.sqlite3").exists():
            print("WARNING: No chroma.sqlite3 found; skipping.")
            continue

        client = chromadb.PersistentClient(
            path=str(db_path)
        )

        collections = client.list_collections()

        if not collections:
            print("No collections found.")
            continue

        source_tokens = 0
        source_chunks = 0

        for info in collections:
            name = info.name if hasattr(info, "name") else info
            collection = client.get_collection(name=name)

            count = collection.count()
            collection_tokens = 0
            batch_size = 500

            print(f"\nCollection: {name}")
            print(f"Stored records: {count:,}")

            for offset in range(0, count, batch_size):
                result = collection.get(
                    limit=batch_size,
                    offset=offset,
                    include=["documents"],
                )

                documents = result["documents"] or []

                for document in documents:
                    if document:
                        collection_tokens += len(
                            encoding.encode(document)
                        )

            print(f"Tokens: {collection_tokens:,}")

            source_tokens += collection_tokens
            source_chunks += count

        cost = (
            source_tokens
            / 1_000_000
            * PRICE_PER_MILLION[MODEL]
        )

        print(f"\n{source_type} total chunks: {source_chunks:,}")
        print(f"{source_type} total tokens: {source_tokens:,}")
        print(f"Estimated cost: ${cost:.6f}")

        grand_total_tokens += source_tokens
        grand_total_chunks += source_chunks

    total_cost = (
        grand_total_tokens
        / 1_000_000
        * PRICE_PER_MILLION[MODEL]
    )

    print(f"\n{'=' * 75}")
    print("GRAND TOTAL")
    print(f"Chunks: {grand_total_chunks:,}")
    print(f"Tokens: {grand_total_tokens:,}")
    print(f"Model: {MODEL}")
    print(f"Estimated embedding cost: ${total_cost:.6f}")


if __name__ == "__main__":
    main()
