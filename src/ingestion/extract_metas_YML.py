
from pathlib import Path
from collections import Counter
import hashlib
from datetime import datetime
import json


if __name__ == "__main__":
    yaml_file_paths = []

    PROJECT_ROOT = Path(
        "/home/eshanth/ultralytics_bot/ultralytics_agent"
    )

    METADATA_PATH = (
        PROJECT_ROOT
        / "metas_extension_wise"
        / "metas_YAML.json"
    )

    REPO_ROOT = Path(
        "/home/eshanth/ultralytics_bot/ultralytics-8.4.7"
    )

    extension_counts = Counter()

    for file in REPO_ROOT.rglob("*"):
        if file.is_file():
            extension = file.suffix.lower() or "[no extension]"
            extension_counts[extension] += 1

            if extension in {".yaml", ".yml"}:
                yaml_file_paths.append(file)

    def get_file_metadata(file_path: Path, repo_root: Path):
        content = file_path.read_bytes()
        relative_path = file_path.relative_to(repo_root)

        return {
            "file_path": str(file_path),
            "relative_path": str(relative_path),
            "file_name": file_path.name,
            "extension": file_path.suffix.lower(),
            "file_size": file_path.stat().st_size,
            "source_type": "config",
            "modified_time": datetime.fromtimestamp(
                file_path.stat().st_mtime
            ).isoformat(),
            "doc_id": hashlib.sha256(
                f"ultralytics-8.4.7:{relative_path}".encode()
            ).hexdigest(),
            "content_hash": hashlib.sha256(content).hexdigest(),
            "repo_version": "8.4.7",
        }

    yaml_metadata = [
        get_file_metadata(file_path, REPO_ROOT)
        for file_path in yaml_file_paths
    ]

    print(f"Found {len(yaml_metadata)} YAML files")

    for metadata in yaml_metadata[:5]:
        print(metadata)

    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(yaml_metadata, f, indent=4, ensure_ascii=False)

    print(f"Saved metadata for YAML files at {METADATA_PATH}")
