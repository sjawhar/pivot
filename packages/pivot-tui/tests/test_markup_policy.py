"""No module of pivot-tui's source uses ``display.escape_markup``, and no notification reads a
text it builds as markup.

The escape writes a text for Rich's markup, and none of the TUI's three readers shows every
escaped text as given: Rich reads a run of backslashes at the end of the text by what stands
after it (another number of backslashes prints before a closing tag, or the tag shows as text),
Textual's markup has a rule of its own (a ``[`` after a backslash is never a tag, and ``[A]`` is
one), and the window title reads no markup, so the escape's backslashes show. Each text must
reach its reader as text the reader does not parse: a ``rich.text.Text``, a Textual markup
variable, or the text itself.

A notification reads its text as Textual's markup unless it passes ``markup=False``, so a
notification whose text is not a ``str`` constant, and holds a stage name, a count or a
server's error text, must pass it.
"""

from __future__ import annotations

import ast
import pathlib

import pivot_tui

# The imported pivot_tui package, whose modules the tests read
_PACKAGE = pathlib.Path(pivot_tui.__file__).parent


def _helper_paths() -> list[pathlib.Path]:
    """Each module of pivot-tui's source."""
    paths = sorted(_PACKAGE.rglob("*.py"))
    assert _PACKAGE / "run.py" in paths, f"no pivot-tui source under {_PACKAGE}"
    return paths


def _helper_escape_markup_uses(path: pathlib.Path) -> list[int]:
    """The line of each use of ``escape_markup`` in the module at ``path``.

    A use is the name ``escape_markup``, an attribute of that name on any value
    (``display.escape_markup``, ``pivot.display.escape_markup``, or the attribute of a module
    imported under another name), a name it is imported under
    (``from pivot.display import escape_markup as em``), and the string ``"escape_markup"``, as
    ``getattr`` takes it. A use need not be a call: the function given as a value, then called
    under another name, shows where it is given. A docstring that names it is no use.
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


def _helper_reads_markup(call: ast.Call) -> bool:
    """Whether the notification ``call`` reads a text it builds as markup: its text, the first
    positional argument or ``message=``, is not a ``str`` constant, and it does not pass
    ``markup=False``. A text the call does not name (``*args``) is not a constant."""
    message = (
        call.args[0]
        if call.args
        else next((keyword.value for keyword in call.keywords if keyword.arg == "message"), None)
    )
    is_constant = isinstance(message, ast.Constant) and isinstance(message.value, str)
    reads_no_markup = any(
        keyword.arg == "markup"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is False
        for keyword in call.keywords
    )
    return not is_constant and not reads_no_markup


def _helper_markup_notifications(path: pathlib.Path) -> list[int]:
    """The line of each notification in the module at ``path`` that reads a text it builds as
    markup.

    A notification is a call of an attribute or a name ``notify`` (``self.notify``,
    ``self.app.notify``). Each other use of ``notify`` (the method given as a value, then called
    under another name, or the string ``"notify"``, as ``getattr`` takes it) is listed too: the
    test cannot read the call that follows it.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute | ast.Name)
        and (node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id) == "notify"
    ]
    called = {id(call.func) for call in calls}
    lines = [call.lineno for call in calls if _helper_reads_markup(call)]
    for node in ast.walk(tree):
        match node:
            case ast.Attribute(attr="notify") | ast.Name(id="notify") if id(node) not in called:
                lines.append(node.lineno)
            case ast.Constant(value="notify"):
                lines.append(node.lineno)
            case _:
                pass
    return sorted(lines)


def test_no_source_module_of_pivot_tui_calls_escape_markup() -> None:
    """Each use of ``escape_markup`` in pivot-tui's source, as ``file:line``: none."""
    uses = [
        f"{path.relative_to(_PACKAGE.parent)}:{line}"
        for path in _helper_paths()
        for line in _helper_escape_markup_uses(path)
    ]

    assert uses == [], (
        "give each text to display.rich_text for Rich's markup, to pivot_tui.markup.content for "
        + f"Textual's, or to display.escape_control, and not to escape_markup: {uses}"
    )


def test_each_notification_of_a_built_text_reads_no_markup() -> None:
    """Each notification of a text that is not a ``str`` constant, and that reads it as markup,
    as ``file:line``: none."""
    notifications = [
        f"{path.relative_to(_PACKAGE.parent)}:{line}"
        for path in _helper_paths()
        for line in _helper_markup_notifications(path)
    ]

    assert notifications == [], (
        f"pass markup=False to each notify whose text is not a str constant: {notifications}"
    )
