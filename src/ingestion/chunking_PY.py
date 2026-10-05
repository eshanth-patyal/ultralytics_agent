from pathlib import Path
import ast
import json
import yaml


PROJECT_ROOT = Path(
    "/home/eshanth/ultralytics_bot/ultralytics_agent"
)

REPO_ROOT = Path(
    "/home/eshanth/ultralytics_bot/ultralytics-8.4.7"
)

CONFIG_PATH = PROJECT_ROOT / "config" / "chunking_py.yaml"

METADATA_PATH = (
    PROJECT_ROOT
    / "metas_extension_wise"
    / "metas_PY.json"
)


with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)


chunking_config = config["chunking"]


def get_source_segment(source_lines, start_line, end_line):
    """
    Return the original source code for the given 1-indexed line range.
    """
    return "".join(
        source_lines[start_line - 1:end_line]
    )


def get_function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef):
    """
    Reconstruct a readable function signature from the AST.
    """

    args = node.args

    parameters = []

    positional_only = getattr(args, "posonlyargs", [])

    for arg in positional_only:
        parameters.append(
            ast.unparse(arg)
        )

    if positional_only:
        parameters.append("/")

    normal_args = args.args

    defaults = [None] * (
        len(normal_args) - len(args.defaults)
    ) + list(args.defaults)

    for arg, default in zip(normal_args, defaults):

        arg_text = ast.unparse(arg)

        if default is not None:
            arg_text += f"={ast.unparse(default)}"

        parameters.append(arg_text)

    if args.vararg:
        parameters.append(
            f"*{ast.unparse(args.vararg)}"
        )
    elif args.kwonlyargs:
        parameters.append("*")

    
    for arg, default in zip(
        args.kwonlyargs,
        args.kw_defaults,
    ):

        arg_text = ast.unparse(arg)

        if default is not None:
            arg_text += f"={ast.unparse(default)}"

        parameters.append(arg_text)

    
    if args.kwarg:
        parameters.append(
            f"**{ast.unparse(args.kwarg)}"
        )

    signature = ", ".join(parameters)

    return_annotation = ""

    if node.returns:
        return_annotation = (
            f" -> {ast.unparse(node.returns)}"
        )

    return (
        f"{node.name}({signature})"
        f"{return_annotation}"
    )


def get_parameters(
    node: ast.FunctionDef | ast.AsyncFunctionDef
):
    """
    Return function parameters as readable strings.
    """

    args = node.args

    parameters = []

    positional_only = getattr(args, "posonlyargs", [])

    for arg in positional_only:
        parameters.append(ast.unparse(arg))

    for arg in args.args:
        parameters.append(ast.unparse(arg))

    if args.vararg:
        parameters.append(
            f"*{ast.unparse(args.vararg)}"
        )

    for arg in args.kwonlyargs:
        parameters.append(ast.unparse(arg))

    if args.kwarg:
        parameters.append(
            f"**{ast.unparse(args.kwarg)}"
        )

    return parameters


def get_decorators(node):
    """
    Return decorators applied to a class/function/method.
    """

    return [
        ast.unparse(decorator)
        for decorator in node.decorator_list
    ]




def create_function_chunk(
    metadata,
    source_lines,
    node,
    class_name=None,
    module_name=None,
    chunk_index=0,
):
    """
    Create a semantic retrieval footprint for a function/method.
    """

    function_name = node.name

    signature = get_function_signature(node)

    docstring = ast.get_docstring(node) or ""

    parameters = get_parameters(node)

    decorators = get_decorators(node)

    line_start = node.lineno
    line_end = getattr(
        node,
        "end_lineno",
        node.lineno,
    )


    content_parts = [
        "Python Code",
        f"File: {metadata['relative_path']}",
    ]

    if module_name:
        content_parts.append(
            f"Module: {module_name}"
        )

    if class_name:
        content_parts.append(
            f"Class: {class_name}"
        )

    content_parts.extend(
        [
            f"Function: {function_name}",
            f"Signature: {signature}",
        ]
    )

    if decorators:
        content_parts.append(
            "Decorators: "
            + ", ".join(decorators)
        )

    if parameters:
        content_parts.append(
            "Parameters:\n"
            + "\n".join(
                f"- {parameter}"
                for parameter in parameters
            )
        )

    if docstring:
        content_parts.append(
            "Description:\n"
            + docstring
        )

    content = "\n\n".join(content_parts)

    return {
        "doc_id": metadata["doc_id"],

        "chunk_id": (
            f"{metadata['doc_id']}_"
            f"function_{chunk_index:04d}"
        ),

        "relative_path": metadata["relative_path"],
        "file_name": metadata["file_name"],

        "source_type": "python",
        "chunk_type": (
            "method"
            if class_name
            else "function"
        ),

        "chunk_index": chunk_index,

        "content": content,

        "char_count": len(content),

        "module_name": module_name,
        "class_name": class_name,
        "function_name": function_name,

        "signature": signature,

        "parameters": parameters,

        "return_annotation": (
            ast.unparse(node.returns)
            if node.returns
            else None
        ),

        "decorators": decorators,

        "docstring": docstring,

        "line_start": line_start,
        "line_end": line_end,

        "file_size": metadata["file_size"],
        "modified_time": metadata["modified_time"],
        "content_hash": metadata["content_hash"],
        "repo_version": metadata["repo_version"],
    }


def create_class_chunk(
    metadata,
    source_lines,
    node,
    module_name=None,
    chunk_index=0,
):
    """
    Create a semantic retrieval footprint for a class.

    The class chunk describes the class itself.
    Individual methods are stored as separate chunks.
    """

    class_name = node.name

    docstring = ast.get_docstring(node) or ""

    decorators = get_decorators(node)

    line_start = node.lineno
    line_end = getattr(
        node,
        "end_lineno",
        node.lineno,
    )

    content_parts = [
        "Python Code",
        f"File: {metadata['relative_path']}",
    ]

    if module_name:
        content_parts.append(
            f"Module: {module_name}"
        )

    content_parts.append(
        f"Class: {class_name}"
    )

    if decorators:
        content_parts.append(
            "Decorators: "
            + ", ".join(decorators)
        )

    if node.bases:

        bases = [
            ast.unparse(base)
            for base in node.bases
        ]

        content_parts.append(
            "Base classes:\n"
            + "\n".join(
                f"- {base}"
                for base in bases
            )
        )

    if docstring:
        content_parts.append(
            "Description:\n"
            + docstring
        )

    methods = []

    for child in node.body:

        if isinstance(
            child,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        ):
            methods.append(child.name)

    if methods:
        content_parts.append(
            "Methods:\n"
            + "\n".join(
                f"- {method}"
                for method in methods
            )
        )

    content = "\n\n".join(content_parts)

    return {
        "doc_id": metadata["doc_id"],

        "chunk_id": (
            f"{metadata['doc_id']}_"
            f"class_{chunk_index:04d}"
        ),

        "relative_path": metadata["relative_path"],
        "file_name": metadata["file_name"],

        "source_type": "python",
        "chunk_type": "class",

        "chunk_index": chunk_index,

        "content": content,

        "char_count": len(content),

        # Code structure
        "module_name": module_name,
        "class_name": class_name,
        "function_name": None,

        "signature": None,
        "parameters": [],
        "return_annotation": None,

        "decorators": decorators,

        "docstring": docstring,

        # Source location
        "line_start": line_start,
        "line_end": line_end,

        # File metadata
        "file_size": metadata["file_size"],
        "modified_time": metadata["modified_time"],
        "content_hash": metadata["content_hash"],
        "repo_version": metadata["repo_version"],
    }


def chunk_python(metadata: dict) -> list[dict]:

    file_path = REPO_ROOT / metadata["relative_path"]

    print(f"Processing: {file_path}")

    content = file_path.read_text(
        encoding="utf-8"
    )

    source_lines = content.splitlines(
        keepends=True
    )

    try:
        tree = ast.parse(content)

    except SyntaxError as e:

        print(
            f"  WARNING: Could not parse "
            f"{file_path}: {e}"
        )

        return []

    # Module name derived from relative path
    relative_path = Path(
        metadata["relative_path"]
    )

    module_name = ".".join(
        relative_path.with_suffix("").parts
    )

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

        content_text = "\n\n".join(
            content_parts
        )

        output.append(
            {
                "doc_id": metadata["doc_id"],

                "chunk_id": (
                    f"{metadata['doc_id']}_"
                    f"module_{chunk_index:04d}"
                ),

                "relative_path": metadata[
                    "relative_path"
                ],

                "file_name": metadata[
                    "file_name"
                ],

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
                    if tree.body
                    and isinstance(
                        tree.body[0],
                        ast.Expr,
                    )
                    else None
                ),

                "file_size": metadata["file_size"],
                "modified_time": metadata[
                    "modified_time"
                ],
                "content_hash": metadata[
                    "content_hash"
                ],
                "repo_version": metadata[
                    "repo_version"
                ],
            }
        )

        chunk_index += 1


    for node in tree.body:


        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        ):

            chunk = create_function_chunk(
                metadata=metadata,
                source_lines=source_lines,
                node=node,
                class_name=None,
                module_name=module_name,
                chunk_index=chunk_index,
            )

            output.append(chunk)

            chunk_index += 1

        

        elif isinstance(
            node,
            ast.ClassDef,
        ):

            class_chunk = create_class_chunk(
                metadata=metadata,
                source_lines=source_lines,
                node=node,
                module_name=module_name,
                chunk_index=chunk_index,
            )

            output.append(class_chunk)

            chunk_index += 1

            for child in node.body:

                if isinstance(
                    child,
                    (
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                    ),
                ):

                    method_chunk = create_function_chunk(
                        metadata=metadata,
                        source_lines=source_lines,
                        node=child,
                        class_name=node.name,
                        module_name=module_name,
                        chunk_index=chunk_index,
                    )

                    output.append(method_chunk)

                    chunk_index += 1

    print(
        f"  Created {len(output)} code footprints"
    )

    return output



def save_chunks(
    chunks: list[dict],
    output_path: Path,
):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:

        for chunk in chunks:

            f.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(
        f"\nSaved {len(chunks)} chunks"
    )

    print(
        f"Output: {output_path}"
    )


if __name__ == "__main__":

    # Load Python metadata
    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8",
    ) as f:

        py_metadata = json.load(f)

    output_dir = (
        PROJECT_ROOT
        / config["output"]["directory"]
    )

    output_path = (
        output_dir
        / config["output"]["filename"]
    )

    all_chunks = []

    for metadata in py_metadata:

        chunks = chunk_python(metadata)

        all_chunks.extend(chunks)

    save_chunks(
        all_chunks,
        output_path,
    )