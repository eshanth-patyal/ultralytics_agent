
from pathlib import Path
import json

PROJECT_ROOT = Path("/home/eshanth/ultralytics_bot/ultralytics_agent")
REPO_ROOT = Path("/home/eshanth/ultralytics_bot/ultralytics-8.4.7")

METADATA_PATH = (
    PROJECT_ROOT / "metas_extension_wise" / "metas_YAML.json"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"
OUTPUT_PATH = OUTPUT_DIR / "yaml.jsonl"

SOURCE_TYPE = "yaml"


def chunk_yaml(metadata: dict) -> dict:
    file_path = REPO_ROOT / metadata["relative_path"]

    print(f"Processing: {file_path}")

    # Preserve the original YAML text, including comments and formatting.
    content = file_path.read_text(encoding="utf-8")

    chunk = {
        "doc_id": metadata["doc_id"],
        "chunk_id": f'{metadata["doc_id"]}_0000',

        "relative_path": metadata["relative_path"],
        "file_name": metadata["file_name"],
        "source_type": SOURCE_TYPE,

        "chunk_index": 0,
        "content": content,
        "char_count": len(content),

        # File metadata
        "file_size": metadata["file_size"],
        "modified_time": metadata["modified_time"],
        "content_hash": metadata["content_hash"],
        "repo_version": metadata["repo_version"],
    }

    return chunk


def save_chunks(chunks: list[dict], output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(chunks)} YAML chunks")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        yaml_metadata = json.load(f)

    all_chunks = []

    for metadata in yaml_metadata:
        all_chunks.append(chunk_yaml(metadata))

    save_chunks(all_chunks, OUTPUT_PATH)
