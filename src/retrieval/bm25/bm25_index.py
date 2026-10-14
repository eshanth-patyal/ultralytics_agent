
from __future__ import annotations

import json
import re
import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi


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

# Preserve identifiers such as:
# YOLO.train, load_state_dict, model.py, 8.4.7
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
    """
    Tokenize natural language and technical identifiers.

    Retains full identifiers and adds useful subterms.

    Example:
        load_state_dict
        -> load_state_dict, load, state, dict

        YOLO.train
        -> yolo.train, yolo, train
    """
    tokens = []

    for match in TOKEN_PATTERN.findall(text):
        token = match.lower()
        tokens.append(token)

        # Split dotted names and underscore-separated identifiers.
        components = re.split(r"[._]+", token)

        for component in components:
            if not component:
                continue

            tokens.append(component)

            # Split CamelCase if present in the original identifier.
            original_components = re.split(r"[._]+", match)
            original_index = components.index(component)

            if original_index < len(original_components):
                original = original_components[original_index]

                if original.lower() == component:
                    camel_parts = CAMEL_CASE_PATTERN.findall(original)
                    if len(camel_parts) > 1:
                        tokens.extend(
                            part.lower() for part in camel_parts
                        )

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


def build_index(jsonl_path: Path, index_path: Path):
    records = []

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    texts = [get_searchable_text(r) for r in records]
    tokenized = [tokenize(text) for text in texts]

    index = BM25Okapi(tokenized)

    index_path.parent.mkdir(parents=True, exist_ok=True)

    with index_path.open("wb") as f:
        pickle.dump(
            {
                "index": index,
                "records": records,
                "schema_version": 1,
            },
            f,
        )

    print(f"Indexed {len(records)} chunks")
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

        build_index(jsonl_path, index_path)


if __name__ == "__main__":
    main()
