"""Reading one config file: the YAML parser, its comment lines, dotted keys, and the global config
path.

A leaf outside the ``pivot.config`` package: it imports nothing from pivot but ``exceptions`` and
``display``, so ``pivot.state_dir`` reads config files without loading ``pivot.config``, and the
merged config in ``pivot.config.io`` imports ``pivot.state_dir`` without an import cycle.
"""

import contextlib
import itertools
import pathlib
from collections.abc import Generator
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


class _DuplicateKeyError(Exception):
    """A key a mapping or set of a config file holds twice, in the words ``parse_yaml`` shows:
    ``duplicate key "<key>" at lines <a> and <b>``, no value."""


class _ConfigConstructor(ruamel.yaml.constructor.RoundTripConstructor):
    """ruamel's round-trip constructor, building each mapping key and set member tagged ``!!str``,
    at any depth, as its text, and refusing a key a mapping or set holds twice with a
    ``_DuplicateKeyError``.

    ruamel builds a key tagged ``!!str`` as a ``TaggedScalar``, which equals no text: ``!!str
    remotes`` would be another key than ``remotes``, and ``a`` and ``!!str a`` two keys of one
    mapping. Built as text, they are one key, which the duplicate check refuses.

    The duplicate check stands where ruamel's does, in its order: a second merge key (``<<``)
    before any key of its mapping is built, then each key as built (``=`` and a key tagged
    ``!!value`` as their text). Its words name the line of the key's first entry and of the
    duplicate, and show the key as a ``config list`` row shows it: directly under the top-level
    key whose text (``key_text``) is ``remotes``, by ``display.redact_remote_name``; anywhere
    else, by ``display.redact_config_key``, control characters escaped.
    """

    def __init__(self, preserve_quotes: bool | None = None, loader: Any = None) -> None:
        super().__init__(preserve_quotes=preserve_quotes, loader=loader)
        # The document being built, and the key node of each key's first entry, by mapping or set
        self._root: ruamel.yaml.nodes.Node | None = None
        self._first_keys: dict[ruamel.yaml.nodes.Node, dict[object, ruamel.yaml.nodes.Node]] = {}

    @override
    def construct_document(self, node: ruamel.yaml.nodes.Node) -> Any:
        self._root = node
        self._first_keys.clear()
        return super().construct_document(node)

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

    @override
    def flatten_mapping(self, node: ruamel.yaml.nodes.MappingNode) -> Any:
        merge_keys = [key_node for key_node, _ in node.value if key_node.tag == _MERGE_TAG]
        if len(merge_keys) > 1:
            words = self._duplicate_words(node, "<<", merge_keys[0], merge_keys[1])
            raise _DuplicateKeyError(words)
        return super().flatten_mapping(node)

    @override
    def check_mapping_key(
        self,
        node: ruamel.yaml.nodes.MappingNode,
        key_node: ruamel.yaml.nodes.Node,
        mapping: Any,
        key: Any,
        value: Any,
    ) -> bool:
        self._check_key(node, key_node, key, held=key in mapping)
        return True

    @override
    def check_set_key(
        self,
        node: ruamel.yaml.nodes.MappingNode,
        key_node: ruamel.yaml.nodes.Node,
        setting: Any,
        key: Any,
    ) -> None:
        self._check_key(node, key_node, key, held=key in setting)

    def _check_key(
        self,
        node: ruamel.yaml.nodes.MappingNode,
        key_node: ruamel.yaml.nodes.Node,
        key: object,
        *,
        held: bool,
    ) -> None:
        """Refuse ``key`` at ``key_node`` when the mapping or set ``node`` ``held`` it already;
        else record ``key_node`` as the key's first entry there."""
        first_keys = self._first_keys.setdefault(node, {})
        if held:
            raise _DuplicateKeyError(
                self._duplicate_words(node, key, first_keys.get(key), key_node)
            )
        first_keys[key] = key_node

    def _duplicate_words(
        self,
        node: ruamel.yaml.nodes.MappingNode,
        key: object,
        first: ruamel.yaml.nodes.Node | None,
        duplicate: ruamel.yaml.nodes.Node,
    ) -> str:
        """``duplicate key "<key>" at lines <a> and <b>`` for ``key``, which the mapping or set
        ``node`` holds at ``first`` and again at ``duplicate``: the lines from 1, or
        ``at line <b>`` when both are on one line or no first entry is known."""
        if self._holds_remotes(node):
            shown = display.redact_remote_name(str(key))
        else:
            shown = display.escape_control(display.redact_config_key(str(key)))
        line = duplicate.start_mark.line + 1
        first_line = line if first is None else first.start_mark.line + 1
        where = f"line {line}" if first_line == line else f"lines {first_line} and {line}"
        return f'duplicate key "{shown}" at {where}'

    def _holds_remotes(self, node: ruamel.yaml.nodes.MappingNode) -> bool:
        """Whether ``node`` is the value of a top-level key whose text is ``remotes``."""
        root = self._root
        return isinstance(root, ruamel.yaml.nodes.MappingNode) and any(
            value is node
            and isinstance(key, ruamel.yaml.nodes.ScalarNode)
            and key_text(self.construct_object(key, deep=True)) == "remotes"
            for key, value in root.value
        )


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


def key_text(key: object) -> str | None:
    """The text a mapping key is matched by: a text key as it is, a key under a tag YAML does not
    define (a ``TaggedScalar``, such as ``!custom remotes``) as its text, None for any other key."""
    if isinstance(key, str):
        return key
    if isinstance(key, ruamel.yaml.comments.TaggedScalar):
        return str(key)
    return None


def parse_yaml(stream: Any, source: object, *, as_dict: bool) -> Any:
    """Parse config YAML as ``config set`` writes it (YAML 1.2), with 0.5.2's error message.

    A key tagged ``!!str`` is read as its text (``_ConfigConstructor``). A key a mapping or a set
    holds twice is refused in the words ``_ConfigConstructor`` gives, which show no value; any
    other YAML error in the parser's words. ``stream`` is text, bytes or a text file.

    ``as_dict`` returns a plain dict (``{}`` for an empty document) and raises a ConfigError for
    a document whose top level is not a mapping; otherwise the document is returned as parsed.
    """
    try:
        data = _config_yaml().load(stream)
    except _DuplicateKeyError as e:
        words = str(e)
    except ruamel.yaml.YAMLError as e:
        raise exceptions.ConfigError(f"Invalid YAML in {source}: {e}") from e
    else:
        if as_dict:
            return {} if data is None else dict(require_mapping(data, source))
        return data
    # Raised after the `try` statement, so the constructor's error is neither the cause nor the
    # context of the config error
    raise exceptions.ConfigError(f"Invalid YAML in {source}: {words}")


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
