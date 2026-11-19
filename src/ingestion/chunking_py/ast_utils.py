import ast


def get_source_segment(source_lines, start_line, end_line):
    """Return the original source code for the given 1-indexed line range."""
    return "".join(source_lines[start_line - 1 : end_line])


def get_function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef):
    """Reconstruct a readable function signature from the AST."""
    args = node.args
    parameters = []

    positional_only = getattr(args, "posonlyargs", [])
    for arg in positional_only:
        parameters.append(ast.unparse(arg))
    if positional_only:
        parameters.append("/")

    normal_args = args.args
    defaults = [None] * (len(normal_args) - len(args.defaults)) + list(args.defaults)
    for arg, default in zip(normal_args, defaults):
        arg_text = ast.unparse(arg)
        if default is not None:
            arg_text += f"={ast.unparse(default)}"
        parameters.append(arg_text)

    if args.vararg:
        parameters.append(f"*{ast.unparse(args.vararg)}")
    elif args.kwonlyargs:
        parameters.append("*")

    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        arg_text = ast.unparse(arg)
        if default is not None:
            arg_text += f"={ast.unparse(default)}"
        parameters.append(arg_text)

    if args.kwarg:
        parameters.append(f"**{ast.unparse(args.kwarg)}")

    signature = ", ".join(parameters)
    return_annotation = ""
    if node.returns:
        return_annotation = f" -> {ast.unparse(node.returns)}"

    return f"{node.name}({signature}){return_annotation}"


def get_parameters(node: ast.FunctionDef | ast.AsyncFunctionDef):
    """Return function parameters as readable strings."""
    args = node.args
    parameters = []

    positional_only = getattr(args, "posonlyargs", [])
    for arg in positional_only:
        parameters.append(ast.unparse(arg))
    for arg in args.args:
        parameters.append(ast.unparse(arg))
    if args.vararg:
        parameters.append(f"*{ast.unparse(args.vararg)}")
    for arg in args.kwonlyargs:
        parameters.append(ast.unparse(arg))
    if args.kwarg:
        parameters.append(f"**{ast.unparse(args.kwarg)}")

    return parameters


def get_decorators(node):
    """Return decorators applied to a class/function/method."""
    return [ast.unparse(decorator) for decorator in node.decorator_list]