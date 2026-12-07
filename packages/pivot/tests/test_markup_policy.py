r"""No module of pivot's source uses ``display.escape_markup``.

The escape writes a text for Rich's markup, and Rich reads the escaped text by what stands after
it in the markup line: a run of backslashes at the end of the text prints another number of
backslashes before a closing tag, or makes the closing tag print as text. ``\[`` loses its
backslash, and ``:smile:`` prints an emoji. Each text must reach Rich as styled text that Rich
does not parse,
or as plain text in a line printed with ``markup=False``.
"""

from __future__ import annotations

import ast
import pathlib

import pivot

# The imported pivot package, whose modules the test reads
_PACKAGE = pathlib.Path(pivot.__file__).parent


def _helper_uses(path: pathlib.Path) -> list[int]:
    """The line of each use of ``escape_markup`` in the module at ``path``.

    A use is the name ``escape_markup``, an attribute of that name on any value
    (``display.escape_markup``, ``pivot.display.escape_markup``, or the attribute of a module
    imported under another name), a name it is imported under
    (``from pivot.display import escape_markup as em``), and the string ``"escape_markup"``, as
    ``getattr`` takes it. A use need not be a call: the function given as a value, then called
    under another name, shows where it is given. Its definition is no use.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = {"escape_markup"} | {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name == "escape_markup" and alias.asname is not None
    }
    lines = list[int]()
    for node in ast.walk(tree):
        match node:
            case ast.Attribute(attr="escape_markup") | ast.Constant(value="escape_markup"):
                lines.append(node.lineno)
            case ast.Name(id=name) if name in names:
                lines.append(node.lineno)
            case _:
                pass
    return sorted(lines)


def test_no_source_module_of_pivot_calls_escape_markup() -> None:
    """Each use of ``escape_markup`` in pivot's source, as ``file:line``: none."""
    paths = sorted(_PACKAGE.rglob("*.py"))
    assert _PACKAGE / "display.py" in paths, f"no pivot source under {_PACKAGE}"

    uses = [
        f"{path.relative_to(_PACKAGE.parent)}:{line}"
        for path in paths
        for line in _helper_uses(path)
    ]

    assert uses == [], (
        "give each text to display.rich_text, or to display.escape_control in a line printed "
        + f"with markup=False, and not to escape_markup: {uses}"
    )
