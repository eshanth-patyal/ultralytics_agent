
from __future__ import annotations

import json
import re
import pickle
from pathlib import Path

from rank_bm25 import BM25Plus

import hashlib

INDEX_SCHEMA_VERSION = 2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object in {path}, "
                    f"line {line_number}"
                )

            records.append(record)

    return records


def make_chunk_id(record: dict, source_type: str) -> str:
    # Prefer an existing corpus identifier if available.
    for key in ("chunk_id", "id"):
        value = record.get(key)
        if value is not None and str(value).strip():
            return str(value)

    # Deterministic fallback for records without IDs.
    identity = {
        "source_type": source_type,
        "relative_path": record.get("relative_path", ""),
        "qualified_name": record.get("qualified_name", ""),
        "name": record.get("name", ""),
        "content": record.get("content", ""),
    }

    serialized = json.dumps(
        identity,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )

    digest = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()[:24]

    return f"{source_type}:{digest}"


PROJECT_ROOT = Path(
    "/home/eshanth/ultralytics_bot/ultralytics_agent"
)

DEFAULT_DOCS_PATH = (
    PROJECT_ROOT
    / "data/processed/chunks/documentation/docs_v1.jsonl"
)

DEFAULT_CODE_PATH = (
    PROJECT_ROOT
    / "data/processed/chunks/python.jsonl"
)
DEFAULT_YAML_PATH = (
        PROJECT_ROOT
    / "data/processed/chunks/yaml.jsonl"
)




TOKEN_PATTERN = re.compile(
    r"[a-zA-Z_][a-zA-Z0-9_]*"
    r"(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*"
    r"|[0-9]+(?:\.[0-9]+)*"
)

CAMEL_CASE_PATTERN = re.compile(
    r"[A-Z]+(?=[A-Z][a-z]|\b)|"
    r"[A-Z]?[a-z]+|"
    r"[A-Z]+|"
    r"[0-9]+"
)


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []

    for match in TOKEN_PATTERN.finditer(text):
        original_token = match.group(0)
        tokens.append(original_token.lower())

        # Split on separators, preserving repeated components.
        original_components = re.split(r"[._]+", original_token)

        for component in original_components:
            if not component:
                continue

            # Add individual components only when the original
            # identifier contains separators.
            if re.search(r"[._]", original_token):
                tokens.append(component.lower())

            # Extract CamelCase subterms.
            camel_parts = CAMEL_CASE_PATTERN.findall(component)
            if len(camel_parts) > 1:
                tokens.extend(part.lower() for part in camel_parts)

    return tokens


def get_searchable_text(record: dict) -> str:
    """
    Combine content with relevant metadata.

    This is useful for code footprints, where the function name,
    signature, docstring, and file path all aid retrieval.
    """
    fields = [
        "relative_path",
        "file_name",
        "name",
        "class_name",
        "function_name",
        "qualified_name",
        "signature",
        "parameters",
        "returns",
        "return_annotation",
        "decorators",
        "docstring",
        "header_1",
        "header_2",
        "header_3",
        "header_4",
        "header_5",
        "header_6",
        "content",
    ]

    parts = []

    for field in fields:
        value = record.get(field)

        if value is None:
            continue

        if isinstance(value, (list, dict)):
            value = json.dumps(value, ensure_ascii=False)
        else:
            value = str(value)

        if value.strip():
            parts.append(value)

    return "\n".join(parts)


def build_index(
    jsonl_path: Path,
    index_path: Path,
    source_type: str,
) -> None:
    records = load_jsonl(jsonl_path)

    chunk_ids = [
        make_chunk_id(record, source_type)
        for record in records
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError(
            f"Duplicate chunk IDs in {jsonl_path}. "
            "Ensure source chunk IDs are unique."
        )

    texts = [get_searchable_text(record) for record in records]
    tokenized = [tokenize(text) for text in texts]

    # rank_bm25 requires a non-empty corpus.
    # Persist empty corpora explicitly so loading can handle them.
    bm25_index = BM25Plus(tokenized) if tokenized else None

    payload = {
        "index": bm25_index,
        "records": records,
        "chunk_ids": chunk_ids,
        "record_count": len(records),
        "source_type": source_type,
        "source_jsonl": str(jsonl_path),
        "corpus_sha256": sha256_file(jsonl_path),
        "index_schema_version": INDEX_SCHEMA_VERSION,
    }

    index_path.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temporary file before replacing the old index.
    temp_path = index_path.with_suffix(index_path.suffix + ".tmp")

    try:
        with temp_path.open("wb") as file:
            pickle.dump(payload, file, protocol=pickle.HIGHEST_PROTOCOL)

        temp_path.replace(index_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    print(f"Indexed {len(records)} chunks")
    print(f"Source SHA-256: {payload['corpus_sha256']}")
    print(f"Saved index to: {index_path}")


INDEX_DIR = PROJECT_ROOT / "data" / "indexes" / "bm25"


def main():
    datasets = {
        "documentation": DEFAULT_DOCS_PATH,
        "code": DEFAULT_CODE_PATH,
        "yaml": DEFAULT_YAML_PATH,
    }

    for name, jsonl_path in datasets.items():
        if not jsonl_path.exists():
            print(f"\nSkipping {name}: file not found")
            print(f"  {jsonl_path}")
            continue

        index_path = INDEX_DIR / f"{name}_v1.pkl"

        print(f"\n{'=' * 70}")
        print(f"Building BM25 index: {name}")
        print(f"Input:  {jsonl_path}")
        print(f"Output: {index_path}")
        print("=" * 70)

        build_index(jsonl_path, index_path, source_type=name)


if __name__ == "__main__":
    main()
