"""Reading one config file: the YAML parser, its comment lines, dotted keys, and the global config
path.

A leaf outside the ``pivot.config`` package: it imports nothing from pivot but ``exceptions`` and
``display``, so ``pivot.state_dir`` reads config files without loading ``pivot.config``, and the
merged config in ``pivot.config.io`` imports ``pivot.state_dir`` without an import cycle.
"""

import contextlib
import itertools
import pathlib
from collections.abc import Generator, Iterator
from typing import Any, TextIO, TypeIs, cast, override

import ruamel.yaml
import ruamel.yaml.comments
import ruamel.yaml.constructor
import ruamel.yaml.nodes

from pivot import display, exceptions

NOT_FOUND: object = object()

# YAML's tags for text, the tag `!!str` writes, and for a merge key (`<<`)
_STR_TAG = "tag:yaml.org,2002:str"
_MERGE_TAG = "tag:yaml.org,2002:merge"


class _ConfigConstructor(ruamel.yaml.constructor.RoundTripConstructor):
    """ruamel's round-trip constructor, building each mapping key and set member tagged ``!!str``,
    at any depth, as its text.

    ruamel builds such a key as a ``TaggedScalar``, which equals no text: ``!!str remotes`` would
    be another key than ``remotes``, and ``a`` and ``!!str a`` two keys of one mapping. Built as
    text, they are one key, which ruamel's duplicate check refuses."""

    @override
    def construct_mapping(
        self, node: ruamel.yaml.nodes.MappingNode, maptyp: Any, deep: bool = False
    ) -> Any:
        _untag_text_keys(node)
        return super().construct_mapping(node, maptyp, deep=deep)

    @override
    def construct_setting(
        self, node: ruamel.yaml.nodes.MappingNode, typ: Any, deep: bool = False
    ) -> Any:
        _untag_text_keys(node)
        return super().construct_setting(node, typ, deep=deep)


def _is_tagged_text(node: ruamel.yaml.nodes.Node) -> TypeIs[ruamel.yaml.nodes.ScalarNode]:
    """Whether ``node`` is a scalar under an explicit text tag (``!!str``), which ruamel builds as
    a ``TaggedScalar``."""
    return (
        isinstance(node, ruamel.yaml.nodes.ScalarNode)
        and bool(node.ctag.handle)
        and node.tag == _STR_TAG
    )


def _untag_text_keys(node: ruamel.yaml.nodes.MappingNode) -> None:
    """Give each key of ``node`` under an explicit text tag a copy with YAML's text tag implied,
    which ruamel builds as text. The key node itself stays as it is, as an alias can name it as
    a value."""
    node.value = [
        (
            ruamel.yaml.nodes.ScalarNode(
                _STR_TAG,
                key.value,
                key.start_mark,
                key.end_mark,
                style=key.style,
                comment=key.comment,
            )
            if _is_tagged_text(key)
            else key,
            value,
        )
        for key, value in node.value
    ]


def _config_yaml() -> ruamel.yaml.YAML:
    """The YAML 1.2 round-trip parser a config file is read with, building keys as
    ``_ConfigConstructor`` does."""
    yaml = ruamel.yaml.YAML(typ="rt")
    yaml.Constructor = _ConfigConstructor
    return yaml


def get_global_config_path() -> pathlib.Path:
    """Get user-level config path (~/.config/pivot/config.yaml)."""
    return pathlib.Path.home() / ".config" / "pivot" / "config.yaml"


def require_mapping(data: object, source: object) -> dict[str, Any]:
    """Return the config document ``data`` parsed from ``source`` when its top level is a
    mapping; refuse any other document (a list, a scalar) with a ConfigError naming ``source``."""
    if not isinstance(data, dict):
        raise exceptions.ConfigError(f"Invalid config in {source}: its top level is not a mapping")
    return cast("dict[str, Any]", data)


def parse_yaml(stream: Any, source: object, *, as_dict: bool) -> Any:
    """Parse config YAML as ``config set`` writes it (YAML 1.2), with 0.5.2's error message.

    A key tagged ``!!str`` is read as its text (``_ConfigConstructor``). A key a mapping or a set
    holds twice is refused in the words of ``_duplicate_key_words``, which show no value; any
    other YAML error in the parser's words. ``stream`` is text, bytes or a text file, which a
    duplicate key reads again from its start.

    ``as_dict`` returns a plain dict (``{}`` for an empty document) and raises a ConfigError for
    a document whose top level is not a mapping; otherwise the document is returned as parsed.
    """
    try:
        data = _config_yaml().load(stream)
    except ruamel.yaml.constructor.DuplicateKeyError as e:
        duplicate = e
    except ruamel.yaml.YAMLError as e:
        raise exceptions.ConfigError(f"Invalid YAML in {source}: {e}") from e
    else:
        if as_dict:
            return {} if data is None else dict(require_mapping(data, source))
        return data
    # Worded and raised after the `try` statement, so ruamel's error, whose text shows the values
    # of both entries, is neither the cause nor the context of the config error
    if not isinstance(stream, (str, bytes)):
        stream.seek(0)
    raise exceptions.ConfigError(
        f"Invalid YAML in {source}: {_duplicate_key_words(stream, duplicate)}"
    )


def _duplicate_key_words(stream: Any, error: ruamel.yaml.constructor.DuplicateKeyError) -> str:
    """``duplicate key "<key>" at lines <a> and <b>`` for the key ``error`` finds twice in the
    YAML ``stream``: ``<a>`` the line of the first entry with that key and ``<b>`` the
    duplicate's, counted from 1, or ``at line <a>`` when both are one line.

    The entries come from ``stream`` composed again, which checks no duplicate: the mapping (or
    set) node that starts at the error's context mark, and in it the pair ``_first_entry`` finds
    for the key at the error's problem mark. An alias key stands at its anchor. The key shows as
    a ``config list`` row shows it: directly under the top-level ``remotes``, by
    ``display.redact_remote_name``; anywhere else, by ``display.redact_config_key``, control
    characters escaped.
    """
    yaml = _config_yaml()
    root = yaml.compose(stream)
    for node in _mapping_nodes(root):
        if node.start_mark.index != error.context_mark.index:
            continue
        found = _first_entry(yaml.constructor, node, error.problem_mark.index)
        if found is None:
            continue
        first, key = found
        if _is_remotes(yaml.constructor, root, node):
            shown = display.redact_remote_name(str(key))
        else:
            shown = display.escape_control(display.redact_config_key(str(key)))
        first_line, line = first.start_mark.line + 1, error.problem_mark.line + 1
        where = f"line {line}" if first_line == line else f"lines {first_line} and {line}"
        return f'duplicate key "{shown}" at {where}'
    raise AssertionError("ruamel reported a duplicate key the composed document does not hold")


def _mapping_nodes(
    root: ruamel.yaml.nodes.Node | None,
) -> Iterator[ruamel.yaml.nodes.MappingNode]:
    """Each mapping node (a set's included) of the document ``root``, once, though an alias
    names it again."""
    seen = set[int]()
    pending = list[ruamel.yaml.nodes.Node]() if root is None else [root]
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, ruamel.yaml.nodes.MappingNode):
            yield node
            for key, value in node.value:
                pending.extend((key, value))
        elif isinstance(node, ruamel.yaml.nodes.SequenceNode):
            pending.extend(node.value)


def _first_entry(
    constructor: ruamel.yaml.constructor.RoundTripConstructor,
    node: ruamel.yaml.nodes.MappingNode,
    index: int,
) -> tuple[ruamel.yaml.nodes.Node, object] | None:
    """The key node of the first entry of ``node`` that holds the key the entry starting at
    ``index`` holds again, and that key; None when no such pair starts there.

    A merge key (``<<``) equals another merge key: ruamel finds a second one before it builds
    any key of the mapping. Any other key is built as ``_built_key`` builds it, in order up to
    the duplicate, as the load that reported it built them."""
    if any(
        key_node.start_mark.index == index and key_node.tag == _MERGE_TAG
        for key_node, _ in node.value
    ):
        first = next(key_node for key_node, _ in node.value if key_node.tag == _MERGE_TAG)
        return first, "<<"
    keys = list[object]()
    for key_node, _ in node.value:
        key = _built_key(constructor, key_node)
        if key_node.start_mark.index == index and key in keys:
            return node.value[keys.index(key)][0], key
        keys.append(key)
    return None


def _built_key(
    constructor: ruamel.yaml.constructor.RoundTripConstructor, node: ruamel.yaml.nodes.Node
) -> object:
    """The key ``node`` holds as ``_ConfigConstructor`` builds a mapping key: a key tagged
    ``!!str`` as its text, a list as a ``CommentedKeySeq`` and a mapping as a
    ``CommentedKeyMap``, as ruamel makes them hashable."""
    if _is_tagged_text(node):
        return node.value
    key = constructor.construct_object(node, deep=True)
    if isinstance(key, list):
        return ruamel.yaml.comments.CommentedKeySeq(cast("list[object]", key))
    if isinstance(key, dict):
        return ruamel.yaml.comments.CommentedKeyMap(key)
    return key


def _is_remotes(
    constructor: ruamel.yaml.constructor.RoundTripConstructor,
    root: ruamel.yaml.nodes.Node | None,
    node: ruamel.yaml.nodes.MappingNode,
) -> bool:
    """Whether ``node`` is the value of the top-level key ``remotes`` of the document ``root``."""
    return isinstance(root, ruamel.yaml.nodes.MappingNode) and any(
        value is node and _built_key(constructor, key) == "remotes" for key, value in root.value
    )


@contextlib.contextmanager
def _opened(path: pathlib.Path) -> Generator[TextIO]:
    """The config file at ``path`` open for reading as UTF-8, whatever the locale's codec; an
    OSError opening it or reading it in the block is a ConfigError naming ``path``."""
    try:
        with path.open(encoding="utf-8") as f:
            yield f
    except PermissionError:
        raise exceptions.ConfigError(f"Permission denied reading {path}") from None
    except OSError as e:
        raise exceptions.ConfigError(f"Error reading {path}: {e}") from e


def load_yaml(path: pathlib.Path, *, as_dict: bool) -> Any:
    """Load YAML config with error handling."""
    if not path.exists():
        return {} if as_dict else None

    with _opened(path) as f:
        return parse_yaml(f, path, as_dict=as_dict)


def not_utf8_error(path: pathlib.Path) -> exceptions.ConfigError:
    """The error for the config file at ``path`` that holds a byte that is not UTF-8.

    ``load_yaml`` lets the ``UnicodeDecodeError`` through, because ``pivot.state_dir`` reports it
    as its own case (a warning that names the codec's message). The reads of ``pivot.config.io``
    and ``state_dir.global_state_dir_refusal`` raise this error in its place.
    """
    return exceptions.ConfigError(f"{path} is not valid UTF-8")


def comment_lines(path: pathlib.Path) -> str:
    """The comment lines of the config file at ``path``, which parses to no document: its blank
    lines and the lines whose first non-blank character is ``#``, in order, the last ending in a
    newline; "" for an absent file or one with no such line.

    Every other line such a file can hold (``---``, ``...``, a ``%`` directive, a bare null) is
    dropped, so the YAML an edit writes can follow the kept lines.

    A byte order mark (U+FEFF) at the very start of the file is dropped before its first line is
    judged.
    """
    if not path.exists():
        return ""

    with _opened(path) as f:
        lines = itertools.chain((f.readline().removeprefix("\ufeff"),), f)
        kept = "".join(line for line in lines if not line.strip() or line.lstrip().startswith("#"))
    return kept if not kept or kept.endswith("\n") else kept + "\n"


def parse_dotted_key(key: str) -> list[str]:
    """Parse 'cache.checkout_mode' into ['cache', 'checkout_mode']."""
    return key.split(".")


def get_nested(data: dict[str, Any], keys: list[str]) -> Any:
    """Traverse nested dict by key path, returns the NOT_FOUND sentinel if not found."""
    current: Any = data
    for k in keys:
        if not isinstance(current, dict) or k not in current:
            return NOT_FOUND
        current_dict = cast("dict[str, Any]", current)
        current = current_dict[k]
    return current


def read_config_file_value(path: pathlib.Path, key: str) -> tuple[bool, Any]:
    """Read one dotted key from one config file: (present, value).

    The file is parsed as YAML 1.2, as ``load_config_file`` parses it; a file that is not a
    mapping, which ``load_config_file`` refuses, holds no key here.
    """
    data = load_yaml(path, as_dict=False)
    if not isinstance(data, dict):
        return False, None
    value = get_nested(cast("dict[str, Any]", data), parse_dotted_key(key))
    if value is NOT_FOUND:
        return False, None
    return True, value
