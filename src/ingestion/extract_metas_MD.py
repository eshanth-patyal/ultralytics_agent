from pathlib import Path
from collections import Counter
import hashlib
from datetime import datetime
import json


if __name__ == '__main__':
    md_file_paths  = []

    PROJECT_ROOT = Path("/home/eshanth/ultralytics_bot/ultralytics_agent")
    METADATA_PATH = PROJECT_ROOT / "metas_extension_wise" / "metas_MD.json"

    directory = "/home/eshanth/ultralytics_bot/ultralytics-8.4.7"
    directory = Path(directory)
    extension_counts = Counter()

    for file in directory.rglob("*"):
        if file.is_file():
            extension = file.suffix.lower() or "[no extension]"
            if extension == '.md':
                md_file_paths.append(file)


    def get_file_metadata(file_path: Path, repo_root: Path):
        content = file_path.read_bytes()

        return {
            "file_path": str(file_path),
            "relative_path": str(file_path.relative_to(repo_root)),
            "file_name": file_path.name,
            "extension": file_path.suffix.lower(),
            "file_size": file_path.stat().st_size,
            "source_type": "documentation",
            "modified_time": datetime.fromtimestamp(
                file_path.stat().st_mtime
            ).isoformat(),
            "doc_id" : hashlib.sha256(
                    f"ultralytics-8.4.7:{file_path.relative_to(repo_root)}".encode()
                ).hexdigest(),
            "content_hash": hashlib.sha256(content).hexdigest(),
            "repo_version": '8.4.7',
        }



    md_metadata = [
        get_file_metadata(file_path, directory)
        for file_path in md_file_paths
    ]

    print(f"Found {len(md_metadata)} markdown files")

    for metadata in md_metadata[:5]:
        print(metadata)

    with open (METADATA_PATH,'w') as f:
        json.dump(md_metadata,f, indent=4)

    print(f"Saved Metadata for MD files at METADATA_PATH")

    