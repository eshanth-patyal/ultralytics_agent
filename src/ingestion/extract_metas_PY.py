from pathlib import Path
from collections import Counter
import hashlib
from datetime import datetime
import json


PROJECT_ROOT = Path(
    "/home/eshanth/ultralytics_bot/ultralytics_agent"
)

REPO_ROOT = Path(
    "/home/eshanth/ultralytics_bot/ultralytics-8.4.7"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "metas_extension_wise"
    / "metas_PY.json"
)


REPO_VERSION = "8.4.7"


EXCLUDED_DIRECTORIES = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "build",
    "dist",
}


def get_python_files(repo_root: Path):

    python_files = []

    for file_path in repo_root.rglob("*.py"):

        if any(
            part in EXCLUDED_DIRECTORIES
            for part in file_path.parts
        ):
            continue

        python_files.append(file_path)

    return sorted(python_files)


def get_file_metadata(
    file_path: Path,
    repo_root: Path,
):

    content = file_path.read_bytes()

    relative_path = file_path.relative_to(
        repo_root
    )

    return {
        "file_path": str(file_path),

        "relative_path": str(relative_path),

        "file_name": file_path.name,

        "extension": file_path.suffix.lower(),

        "file_size": file_path.stat().st_size,

        "source_type": "python",

        "modified_time": datetime.fromtimestamp(
            file_path.stat().st_mtime
        ).isoformat(),

        "doc_id": hashlib.sha256(
            f"{REPO_VERSION}:{relative_path}".encode()
        ).hexdigest(),

        "content_hash": hashlib.sha256(
            content
        ).hexdigest(),

        "repo_version": REPO_VERSION,
    }


if __name__ == "__main__":

    python_file_paths = get_python_files(
        REPO_ROOT
    )

    print(
        f"Found {len(python_file_paths)} Python files"
    )

    py_metadata = [
        get_file_metadata(
            file_path,
            REPO_ROOT,
        )
        for file_path in python_file_paths
    ]

    print("\nFirst 5 metadata entries:")

    for metadata in py_metadata[:5]:
        print(json.dumps(
            metadata,
            indent=2,
        ))

    METADATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            py_metadata,
            f,
            indent=4,
        )

    print(
        f"\nSaved metadata for Python files at:"
    )

    print(METADATA_PATH)