import ast
import json
from pathlib import Path

from agent.settings import PROJECT_ROOT
from ingestion.chunking_py.builders import create_class_chunk, create_function_chunk
from ingestion.chunking_py.settings import CONFIG, METADATA_PATH, REPO_ROOT


def chunk_python(metadata: dict) -> list[dict]:
    file_path = REPO_ROOT / metadata["relative_path"]
    print(f"Processing: {file_path}")

    content = file_path.read_text(encoding="utf-8")
    source_lines = content.splitlines(keepends=True)

    try:
        tree = ast.parse(content)
    except SyntaxError as exc:
        print(f"  WARNING: Could not parse {file_path}: {exc}")
        return []

    relative_path = Path(metadata["relative_path"])
    module_name = ".".join(relative_path.with_suffix("").parts)
    output = []
    chunk_index = 0

    module_docstring = ast.get_docstring(tree)
    if module_docstring:
        content_parts = [
            "Python Code",
            f"File: {metadata['relative_path']}",
            f"Module: {module_name}",
            "Module description:",
            module_docstring,
        ]
        content_text = "\n\n".join(content_parts)
        output.append(
            {
                "doc_id": metadata["doc_id"],
                "chunk_id": f"{metadata['doc_id']}_module_{chunk_index:04d}",
                "relative_path": metadata["relative_path"],
                "file_name": metadata["file_name"],
                "source_type": "python",
                "chunk_type": "module",
                "chunk_index": chunk_index,
                "content": content_text,
                "char_count": len(content_text),
                "module_name": module_name,
                "class_name": None,
                "function_name": None,
                "signature": None,
                "parameters": [],
                "return_annotation": None,
                "decorators": [],
                "docstring": module_docstring,
                "line_start": 1,
                "line_end": (
                    tree.body[0].end_lineno
                    if tree.body and isinstance(tree.body[0], ast.Expr)
                    else None
                ),
                "file_size": metadata["file_size"],
                "modified_time": metadata["modified_time"],
                "content_hash": metadata["content_hash"],
                "repo_version": metadata["repo_version"],
            }
        )
        chunk_index += 1

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            output.append(
                create_function_chunk(
                    metadata=metadata,
                    source_lines=source_lines,
                    node=node,
                    class_name=None,
                    module_name=module_name,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1
        elif isinstance(node, ast.ClassDef):
            output.append(
                create_class_chunk(
                    metadata=metadata,
                    source_lines=source_lines,
                    node=node,
                    module_name=module_name,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    output.append(
                        create_function_chunk(
                            metadata=metadata,
                            source_lines=source_lines,
                            node=child,
                            class_name=node.name,
                            module_name=module_name,
                            chunk_index=chunk_index,
                        )
                    )
                    chunk_index += 1

    print(f"  Created {len(output)} code footprints")
    return output


def save_chunks(chunks: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(chunks)} chunks")
    print(f"Output: {output_path}")


def run_chunking_pipeline() -> None:
    with METADATA_PATH.open("r", encoding="utf-8") as file:
        py_metadata = json.load(file)

    output_dir = PROJECT_ROOT / CONFIG["output"]["directory"]
    output_path = output_dir / CONFIG["output"]["filename"]
    all_chunks = []
    for metadata in py_metadata:
        all_chunks.extend(chunk_python(metadata))
    save_chunks(all_chunks, output_path)