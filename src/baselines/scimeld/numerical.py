"""Nonexecuting preflight delegated to a caller's numerical tool validator."""
import ast
from scimeld.execution import CODE_VALIDATOR


def validate_code(code, input_names=()):
    validate = CODE_VALIDATOR.get()
    if validate is None:
        raise ValueError("Numerical code bindings require a caller-provided code validator")

    try:
        tree = validate(code)
    except SyntaxError as error:
        raise ValueError(
            f"Invalid numerical Python syntax at line {error.lineno}: {error.msg}. "
            "Use real newlines in the decoded code string, not double-escaped separators. "
            "No code was executed."
        ) from error
    defined = set(input_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            defined.update(alias.asname or (alias.name.split('.')[0] if isinstance(node, ast.Import)
                                           else alias.name) for alias in node.names)
    imports = {'np': 'import numpy as np', 'math': 'import math',
               'plt': 'import matplotlib.pyplot as plt', 'statistics': 'import statistics'}
    missing = sorted({node.id for node in ast.walk(tree)
                      if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                      and node.id in imports and node.id not in defined})
    if missing:
        raise ValueError("Numerical code uses unbound module names: " + ', '.join(missing)
                         + ". Import explicitly in this node: "
                         + '; '.join(imports[name] for name in missing)
                         + ". Imports in other nodes are not shared. No code was executed.")
    return tree
