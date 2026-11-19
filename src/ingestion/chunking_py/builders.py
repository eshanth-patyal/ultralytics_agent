import ast

from ingestion.chunking_py.ast_utils import get_decorators, get_function_signature, get_parameters


def create_function_chunk(
    metadata,
    source_lines,
    node,
    class_name=None,
    module_name=None,
    chunk_index=0,
):
    """Create a semantic retrieval footprint for a function/method."""
    function_name = node.name
    signature = get_function_signature(node)
    docstring = ast.get_docstring(node) or ""
    parameters = get_parameters(node)
    decorators = get_decorators(node)
    line_start = node.lineno
    line_end = getattr(node, "end_lineno", node.lineno)

    content_parts = [
        "Python Code",
        f"File: {metadata['relative_path']}",
    ]
    if module_name:
        content_parts.append(f"Module: {module_name}")
    if class_name:
        content_parts.append(f"Class: {class_name}")
    content_parts.extend(
        [
            f"Function: {function_name}",
            f"Signature: {signature}",
        ]
    )
    if decorators:
        content_parts.append("Decorators: " + ", ".join(decorators))
    if parameters:
        content_parts.append(
            "Parameters:\n" + "\n".join(f"- {parameter}" for parameter in parameters)
        )
    if docstring:
        content_parts.append("Description:\n" + docstring)

    content = "\n\n".join(content_parts)
    return {
        "doc_id": metadata["doc_id"],
        "chunk_id": f"{metadata['doc_id']}_function_{chunk_index:04d}",
        "relative_path": metadata["relative_path"],
        "file_name": metadata["file_name"],
        "source_type": "python",
        "chunk_type": "method" if class_name else "function",
        "chunk_index": chunk_index,
        "content": content,
        "char_count": len(content),
        "module_name": module_name,
        "class_name": class_name,
        "function_name": function_name,
        "signature": signature,
        "parameters": parameters,
        "return_annotation": ast.unparse(node.returns) if node.returns else None,
        "decorators": decorators,
        "docstring": docstring,
        "line_start": line_start,
        "line_end": line_end,
        "file_size": metadata["file_size"],
        "modified_time": metadata["modified_time"],
        "content_hash": metadata["content_hash"],
        "repo_version": metadata["repo_version"],
    }


def create_class_chunk(metadata, source_lines, node, module_name=None, chunk_index=0):
    """Create a semantic retrieval footprint for a class."""
    class_name = node.name
    docstring = ast.get_docstring(node) or ""
    decorators = get_decorators(node)
    line_start = node.lineno
    line_end = getattr(node, "end_lineno", node.lineno)

    content_parts = [
        "Python Code",
        f"File: {metadata['relative_path']}",
    ]
    if module_name:
        content_parts.append(f"Module: {module_name}")
    content_parts.append(f"Class: {class_name}")
    if decorators:
        content_parts.append("Decorators: " + ", ".join(decorators))
    if node.bases:
        bases = [ast.unparse(base) for base in node.bases]
        content_parts.append("Base classes:\n" + "\n".join(f"- {base}" for base in bases))
    if docstring:
        content_parts.append("Description:\n" + docstring)

    methods = []
    for child in node.body:
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            methods.append(child.name)
    if methods:
        content_parts.append("Methods:\n" + "\n".join(f"- {method}" for method in methods))

    content = "\n\n".join(content_parts)
    return {
        "doc_id": metadata["doc_id"],
        "chunk_id": f"{metadata['doc_id']}_class_{chunk_index:04d}",
        "relative_path": metadata["relative_path"],
        "file_name": metadata["file_name"],
        "source_type": "python",
        "chunk_type": "class",
        "chunk_index": chunk_index,
        "content": content,
        "char_count": len(content),
        "module_name": module_name,
        "class_name": class_name,
        "function_name": None,
        "signature": None,
        "parameters": [],
        "return_annotation": None,
        "decorators": decorators,
        "docstring": docstring,
        "line_start": line_start,
        "line_end": line_end,
        "file_size": metadata["file_size"],
        "modified_time": metadata["modified_time"],
        "content_hash": metadata["content_hash"],
        "repo_version": metadata["repo_version"],
    }