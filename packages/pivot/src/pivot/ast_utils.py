from __future__ import annotations

import ast
import contextlib
import textwrap
import weakref
from typing import TYPE_CHECKING, Any

from pivot import loaded_source

if TYPE_CHECKING:
    import types
    from collections.abc import Callable

# Cache for extract_module_attr_usage results using weak references.
# This avoids repeated AST parsing for the same function when processing module dependencies.
# Note: WeakKeyDictionary has no lock, and two threads of one process can fingerprint at once
# (an engine that serves RPC; see the comment on `fingerprint._hash_function_ast_cache`).
# Workers are separate processes and share none of it.
_module_attr_cache: weakref.WeakKeyDictionary[
    Callable[..., Any] | types.CodeType,
    dict[bool, loaded_source.CacheEntry[list[tuple[str, str]]]],
] = weakref.WeakKeyDictionary()


def extract_module_attr_usage(
    func: Callable[..., Any] | types.CodeType, *, follow_wrapped: bool = True
) -> list[tuple[str, str]]:
    """Extract module.attr patterns (e.g., 'np.array') from function AST.

    Default source reads follow a functools.wraps chain. An own-source read retains the actual
    function and its globals with ``follow_wrapped=False``.
    """
    target = loaded_source.source_target(func, follow_wrapped=follow_wrapped)
    revision = loaded_source.source_revision()
    observation = loaded_source.observe_source(target)
    witness, check = observation.witness, observation.check
    cacheable = witness is not None and witness.loaded.data is not None and check is not None
    admission = observation.token if cacheable else None
    with contextlib.suppress(TypeError):
        cached = _module_attr_cache.get(func, {}).get(follow_wrapped)
        if (
            cacheable
            and cached is not None
            and loaded_source.entry_current(cached, target, admission)
        ):
            return cached.value
    result = _extract_module_attr_usage_impl(func, follow_wrapped=follow_wrapped)
    if cacheable and loaded_source.source_revision() is revision:
        assert check is not None
        if (
            loaded_source.checks_current({id(target): check})
            and loaded_source.source_revision() is revision
        ):
            with contextlib.suppress(TypeError):
                modes = dict(_module_attr_cache.get(func, {}))
                modes[follow_wrapped] = loaded_source.cache_entry(
                    target, result, admission, revision=revision
                )
                _module_attr_cache[func] = modes
    return result


def _extract_module_attr_usage_impl(
    func: Callable[..., Any] | types.CodeType, *, follow_wrapped: bool = True
) -> list[tuple[str, str]]:
    """Internal implementation of extract_module_attr_usage."""
    try:
        source = loaded_source.getsource(func, follow_wrapped=follow_wrapped)
    except (OSError, TypeError):
        return []

    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return []

    attrs = list[tuple[str, str]]()

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            chain = [node.attr]
            current = node.value

            while isinstance(current, ast.Attribute):
                chain.append(current.attr)
                current = current.value

            if isinstance(current, ast.Name):
                module_name = current.id
                # Reverse chain to get correct order (module.sub.attr)
                attr_path = ".".join(reversed(chain))
                attrs.append((module_name, attr_path))

    return list(dict.fromkeys(attrs))


def get_function_ast(func: Callable[..., Any]) -> ast.FunctionDef | ast.AsyncFunctionDef:
    """Parse function to AST node."""
    try:
        source = loaded_source.getsource(func)
    except (OSError, TypeError) as e:
        raise ValueError(f"Cannot get source for {func}") from e

    tree = ast.parse(textwrap.dedent(source))

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node

    raise ValueError(f"No FunctionDef found in source for {func}")


def normalize_ast(node: ast.AST) -> ast.AST:
    """Remove docstrings and metadata for stable AST comparison."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and (
        node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    ):
        node.body = node.body[1:]
        # Add Pass() if body becomes empty (functions must have non-empty body)
        if not node.body:
            node.body = [ast.Pass()]

    for child in ast.iter_child_nodes(node):
        normalize_ast(child)

    return node
