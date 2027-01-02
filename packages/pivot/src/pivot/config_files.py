import contextlib
import contextvars
import functools
import io
import itertools
import logging
import os
import pathlib
from collections.abc import Callable, Generator, Iterator
from typing import Any, BinaryIO, TextIO, TypeIs, cast, override

import ruamel.yaml
import ruamel.yaml.comments
import ruamel.yaml.composer
import ruamel.yaml.constructor
import ruamel.yaml.events
import ruamel.yaml.nodes

# A leaf outside the `pivot.config` package: of pivot it imports only modules that import no config
# module, so `pivot.state_dir` reads config files without loading `pivot.config`, and the merged
# config in `pivot.config.io` imports `pivot.state_dir` without an import cycle.
from pivot import depth_bound, display, exceptions, gc_guard, read_warnings

logger = logging.getLogger(__name__)

NOT_FOUND: object = object()


def _warn_reused_anchor(message: str) -> None:
    logger.warning("%s", message)


# How the parse under way names an anchor its stream gives again (``parse_yaml``); None names
# none. The composer that finds one is built by ruamel, which passes it nothing of the caller's.
_name_reused_anchor: contextvars.ContextVar[Callable[[str], None] | None] = contextvars.ContextVar(
    "config_files_name_reused_anchor", default=None
)

# YAML's tags for text, the tag `!!str` writes, for a merge key (`<<`), for an ordered map
# (`!!omap`) and for pairs (`!!pairs`)
_STR_TAG = "tag:yaml.org,2002:str"
_MERGE_TAG = "tag:yaml.org,2002:merge"
_OMAP_TAG = "tag:yaml.org,2002:omap"
_PAIRS_TAG = "tag:yaml.org,2002:pairs"


class Pairs(list[tuple[Any, Any]]):
    """A YAML pairs value (``!!pairs``): its pairs in order, each a (key, value) tuple. ruamel
    builds pairs as a plain ``list``, which an empty one shares with an empty list; built as this
    class, pairs keep the kind YAML reads, with no pair or with many (``round_trip``)."""

    def __init__(self, *, source_line: int) -> None:
        super().__init__()
        # Not ruamel's `lc`: its constructor reads `lc` on a list used as a mapping key, so with
        # it a `!!pairs` key would be built instead of refused.
        self.source_line: int = source_line


class _DuplicateKeyError(ruamel.yaml.YAMLError):
    """A key a mapping or set of a config file holds twice, in the words ``parse_yaml`` shows:
    ``duplicate key "<key>" at lines <a> and <b>``, or ``duplicate key (a list) …`` and
    ``(a mapping)`` for a key written as a list or a mapping, no value."""


class _BuildError(ruamel.yaml.YAMLError):
    """A node of a config file that YAML cannot build, or a file nested too deep to read, in the
    words ``parse_yaml`` shows: ``cannot build the value at line <line>``, ``line`` from 1 (the
    node's start, or where the read stopped), with no value and no text of the failure, which
    can show one."""

    def __init__(self, line: int) -> None:
        super().__init__(f"cannot build the value at line {line}")


class _HoldsItselfError(ruamel.yaml.YAMLError):
    """A mapping or list of a config file that holds itself through an alias, in the words
    ``parse_yaml`` shows: ``a mapping holds itself``, for a list too."""

    def __init__(self) -> None:
        super().__init__("a mapping holds itself")


def _shown_key(key: str) -> str:
    """``key`` as a config key shows: through ``display.redact_config_key``, control characters
    escaped."""
    return display.escape_control(display.redact_config_key(key))


class _ConfigComposer(ruamel.yaml.composer.Composer):
    """ruamel's composer, showing an anchor's name by the config key rule
    (``display.config_key_repr``) where ruamel shows it as written, in the error for an
    undefined alias and in the warning for an anchor given twice: a person can name an anchor
    with a URL and its password.

    An alias to a mapping or list it is inside is refused with a ``_HoldsItselfError``, as no
    reader of a config file can walk such a node to its end. ruamel gives such a node no end
    mark until every node in it is composed, so each alias is checked at once, and aliases that
    share a node stay linear.

    ruamel composes a node inside the node that holds it, so a file nested deeper than the
    stack holds (block mappings about 400 levels deep) overflows it. Such a file is refused with
    a ``_BuildError`` at the parser's last event, where the read stopped, raised once the stack
    has unwound to the document.
    """

    def __init__(self, loader: Any = None) -> None:
        super().__init__(loader=loader)
        # `compose_node` gives the duplicate-anchor warning in ruamel's place
        self.warn_double_anchors: bool = False

    @override
    def compose_document(self) -> Any:
        try:
            with gc_guard.pause_gc():
                return super().compose_document()
        except RecursionError:
            depth_bound.reached()
            raise _BuildError(self.parser.last_event.start_mark.line + 1) from None

    @override
    def compose_node(self, parent: Any, index: Any) -> Any:
        event = self.parser.peek_event()
        if isinstance(event, ruamel.yaml.events.AliasEvent):
            target = self.anchors.get(event.anchor)
            if target is None:
                raise ruamel.yaml.composer.ComposerError(
                    None,
                    None,
                    f"found undefined alias {display.config_key_repr(event.anchor)}",
                    event.start_mark,
                )
            if target.end_mark is None:
                raise _HoldsItselfError
        elif (
            event.anchor is not None
            and event.anchor in self.anchors
            and (name_reused_anchor := _name_reused_anchor.get()) is not None
        ):
            name_reused_anchor(
                f"\nfound duplicate anchor {display.config_key_repr(event.anchor)}\n"
                + f"first occurrence {self.anchors[event.anchor].start_mark}\n"
                + f"second occurrence {event.start_mark}"
            )
        return super().compose_node(parent, index)


class _ConfigConstructor(ruamel.yaml.constructor.RoundTripConstructor):
    """ruamel's round-trip constructor, building each key tagged ``!!str`` of a mapping, of an
    ordered map (``!!omap``) and of pairs (``!!pairs``), and each set member tagged ``!!str``, at
    any depth, as its text, refusing a key a mapping, set or ordered map holds twice with a
    ``_DuplicateKeyError``, and refusing a node it cannot build with a ``_BuildError``. Pairs may
    hold a key more than once.

    ruamel builds a key tagged ``!!str`` as a ``TaggedScalar``, which equals no text: ``!!str
    remotes`` would be another key than ``remotes``, and ``a`` and ``!!str a`` two keys of one
    mapping. Built as text, they are one key, which the duplicate check refuses.

    A key of a mapping written as a mapping or a list, which ruamel builds as a
    ``CommentedKeyMap`` or a ``CommentedKeySeq`` just before ``check_mapping_key``, is given
    ``display``'s subclass of its class there, before anything hashes or compares it. It keeps
    its native hash and memoizes nested key comparisons (``display.CommentedKeyMap``), for the
    duplicate check and ruamel's later insert alike. A pair's key, an ordered map's entry key and
    a set member keep the class ruamel builds.

    The duplicate check refuses a second merge key (``<<``) of a mapping before any key of it is
    built, whatever the first one merges (ruamel refuses one only after a first that merged a
    mapping), then each key as it is built (``=`` and a key tagged ``!!value`` as their text); an
    ordered map's entries are built here in ruamel's order, each key checked before the entry's
    value is built, up to the first entry ruamel refuses. Its words name the line of the key's
    first entry and of the duplicate. A key written as a list or a mapping shows by its kind
    alone, ``(a list)`` or ``(a mapping)``. Other keys show by ``display.redact_remote_name`` for
    keys of the remote-name containers ``_top_level_remotes`` identifies, and by ``_shown_key``
    elsewhere.

    Every node is built inside ``construct_object``, so any other failure of a node's build, a
    ``ConstructorError`` included, is a ``_BuildError`` at that node's line, unless a refusal
    was raised while the node was built (``_refusal_of``).

    ruamel's registry of builders by tag holds the base classes' functions, so the builders of an
    ordered map and of pairs are registered for this class after it.
    """

    def __init__(self, preserve_quotes: bool | None = None, loader: Any = None) -> None:
        super().__init__(preserve_quotes=preserve_quotes, loader=loader)
        # The value node of each top-level key that is `remotes`, and the key node of each key's
        # first entry, by mapping, set or ordered map
        self._remotes: set[ruamel.yaml.nodes.Node] = set()
        self._first_keys: dict[ruamel.yaml.nodes.Node, dict[object, ruamel.yaml.nodes.Node]] = {}
        # The first refusal raised while the document is built
        self._refusal: _DuplicateKeyError | _BuildError | None = None

    @override
    def construct_document(self, node: ruamel.yaml.nodes.Node) -> Any:
        self._remotes = self._top_level_remotes(node)
        self._first_keys.clear()
        self._refusal = None
        # Build each node's contents before `construct_object` returns, never later from a
        # generator `construct_document` runs; ruamel resets this after each document
        self.deep_construct: bool = True
        # Paused once per document, not in `construct_object`, which runs once per node.
        with gc_guard.pause_gc():
            return super().construct_document(node)

    @override
    def construct_object(self, node: ruamel.yaml.nodes.Node, deep: bool = False) -> Any:
        try:
            return super().construct_object(node, deep=deep)
        except Exception as error:
            depth_bound.reached_if(error)
            raise self._refusal_of(_BuildError(node.start_mark.line + 1)) from None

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
    def construct_yaml_omap(self, node: ruamel.yaml.nodes.Node) -> Iterator[Any]:
        if isinstance(node, ruamel.yaml.nodes.SequenceNode):
            _untag_entry_keys(node)
            # Build the entries in ruamel's order, each key, its check, then its value, up to the
            # first entry ruamel's builder refuses; that builder then reuses each object built here
            for entry in node.value:
                if not isinstance(entry, ruamel.yaml.nodes.MappingNode) or len(entry.value) != 1:
                    break
                key_node, value_node = entry.value[0]
                self._check_key(node, key_node, self.construct_object(key_node))
                self.construct_object(value_node)
        return super().construct_yaml_omap(node)

    @override
    def construct_yaml_pairs(self, node: ruamel.yaml.nodes.Node) -> Iterator[Any]:
        if isinstance(node, ruamel.yaml.nodes.SequenceNode):
            _untag_entry_keys(node)
        # ruamel's builder yields its list, then fills it; `Pairs` stands in its place, so each
        # alias of the node gets it, and takes its pairs once the builder has filled it
        builder = super().construct_yaml_pairs(node)
        built = next(builder)
        pairs = Pairs(source_line=node.start_mark.line + 1)
        yield pairs
        for _ in builder:
            pass
        pairs.extend(built)

    @override
    def flatten_mapping(self, node: ruamel.yaml.nodes.MappingNode) -> Any:
        merge_keys = [key_node for key_node, _ in node.value if key_node.tag == _MERGE_TAG]
        if len(merge_keys) > 1:
            words = self._duplicate_words(node, "<<", merge_keys[0], merge_keys[1])
            raise self._refusal_of(_DuplicateKeyError(words))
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
        # ruamel builds a key written as a mapping or a list as its own class just before this
        # check, which hashes it first; as `display`'s subclass, the key keeps that hash
        if type(key) is ruamel.yaml.comments.CommentedKeyMap:
            key.__class__ = display.CommentedKeyMap
        elif type(key) is ruamel.yaml.comments.CommentedKeySeq:
            key.__class__ = display.CommentedKeySeq
        self._check_key(node, key_node, key)
        return True

    @override
    def check_set_key(
        self,
        node: ruamel.yaml.nodes.MappingNode,
        key_node: ruamel.yaml.nodes.Node,
        setting: Any,
        key: Any,
    ) -> None:
        self._check_key(node, key_node, key)

    def _check_key(
        self,
        node: ruamel.yaml.nodes.CollectionNode,
        key_node: ruamel.yaml.nodes.Node,
        key: object,
    ) -> None:
        """Refuse ``key`` at ``key_node`` when the mapping, set or ordered map ``node`` holds it
        already; else record ``key_node`` as the key's first entry there."""
        first_keys = self._first_keys.setdefault(node, {})
        if key in first_keys:
            words = self._duplicate_words(node, key, first_keys[key], key_node)
            raise self._refusal_of(_DuplicateKeyError(words))
        first_keys[key] = key_node

    def _duplicate_words(
        self,
        node: ruamel.yaml.nodes.CollectionNode,
        key: object,
        first: ruamel.yaml.nodes.Node,
        duplicate: ruamel.yaml.nodes.Node,
    ) -> str:
        """``duplicate key <key> at lines <a> and <b>`` for ``key``, which the mapping, set or
        ordered map ``node`` holds at ``first`` and again at ``duplicate``: the lines from 1, or
        ``at line <b>`` when both are on one line.

        A key written as a list or a mapping (a sequence or mapping node) shows by its kind
        alone, ``(a list)`` or ``(a mapping)``: ruamel builds such a key whole, each alias in it
        expanded, so its text can be many times the file's size. Any other key shows in double
        quotes, as a row shows it (``display.config_scalar_for_display``: an anchored boolean as
        the unanchored one)."""
        if isinstance(duplicate, ruamel.yaml.nodes.SequenceNode):
            shown = "(a list)"
        elif isinstance(duplicate, ruamel.yaml.nodes.MappingNode):
            shown = "(a mapping)"
        elif node in self._remotes:
            shown = f'"{display.redact_remote_name(key)}"'
        else:
            shown = f'"{_shown_key(str(display.config_scalar_for_display(key)))}"'
        line = duplicate.start_mark.line + 1
        first_line = first.start_mark.line + 1
        where = f"line {line}" if first_line == line else f"lines {first_line} and {line}"
        return f"duplicate key {shown} at {where}"

    def _top_level_remotes(self, root: ruamel.yaml.nodes.Node) -> set[ruamel.yaml.nodes.Node]:
        """The nodes whose keys are remote names: the value node of each top-level key of the
        document ``root`` that is ``remotes`` (``_names_remotes``) when it is a mapping or a list
        (an ordered map included), and each mapping or list it merges or holds through lists
        (``_merged_collections``); read from the nodes before any is built, as a key can fail to
        build and ruamel deletes a merge key's entry from its mapping before it builds the merge.
        The top-level keys are those of a mapping ``root`` and of each mapping it merges, read by
        the same walk; or those of each one-entry mapping of a sequence ``root``, as an ordered
        map (``!!omap``) is written."""
        entries = list[tuple[ruamel.yaml.nodes.Node, ruamel.yaml.nodes.Node]]()
        if isinstance(root, ruamel.yaml.nodes.SequenceNode):
            for item in root.value:
                if isinstance(item, ruamel.yaml.nodes.MappingNode) and len(item.value) == 1:
                    entries += item.value
        elif isinstance(root, ruamel.yaml.nodes.MappingNode):
            for mapping in _merged_collections(root):
                if isinstance(mapping, ruamel.yaml.nodes.MappingNode):
                    entries += [
                        (key, value) for key, value in mapping.value if key.tag != _MERGE_TAG
                    ]
        remotes = set[ruamel.yaml.nodes.Node]()
        for key, value in entries:
            if self._names_remotes(key):
                remotes |= _merged_collections(value)
        return remotes

    def _names_remotes(self, node: ruamel.yaml.nodes.Node) -> bool:
        """Whether the key node ``node`` is ``remotes`` as ``key_text`` matches a built key: the
        scalar ``remotes`` under YAML's text tag, which a plain or quoted scalar resolves to and
        ``!!str`` writes, or under a tag this constructor has no constructor of its own for
        (``!custom remotes``, ``!!foo remotes``), which it builds as a ``TaggedScalar``."""
        return (
            isinstance(node, ruamel.yaml.nodes.ScalarNode)
            and node.value == "remotes"
            and (node.tag == _STR_TAG or node.tag not in self.yaml_constructors)
        )

    def _refusal_of(
        self, error: _DuplicateKeyError | _BuildError
    ) -> _DuplicateKeyError | _BuildError:
        """The refusal to raise for ``error``: the first refusal raised while the document is
        built, ``error`` when it is that one. ruamel's constructor for a node under a tag it has
        no constructor for (``!custom``) swallows any failure inside the node, a refusal
        included, and raises its own error in its place, with no ``__context__``."""
        if self._refusal is None:
            self._refusal = error
        return self._refusal


_ConfigConstructor.add_constructor(_OMAP_TAG, _ConfigConstructor.construct_yaml_omap)
_ConfigConstructor.add_constructor(_PAIRS_TAG, _ConfigConstructor.construct_yaml_pairs)


def _merged_collections(node: ruamel.yaml.nodes.Node) -> set[ruamel.yaml.nodes.CollectionNode]:
    """``node``, when it is a mapping or a list, and each mapping or list it merges or holds
    through lists, at any depth: the value of each merge key (``<<``) of a mapping among them, and
    each item of a list among them, as ruamel builds the whole of a merge list before it refuses
    one that holds other than mappings. Each is read once however many merge keys name it; no
    other value of a mapping is read."""
    read = set[ruamel.yaml.nodes.CollectionNode]()
    pending: list[ruamel.yaml.nodes.Node] = [node]
    while pending:
        collection = pending.pop()
        if collection in read or not isinstance(collection, ruamel.yaml.nodes.CollectionNode):
            continue
        read.add(collection)
        if isinstance(collection, ruamel.yaml.nodes.MappingNode):
            pending += [value for key, value in collection.value if key.tag == _MERGE_TAG]
        elif isinstance(collection, ruamel.yaml.nodes.SequenceNode):
            pending += collection.value
    return read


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


def _untag_entry_keys(node: ruamel.yaml.nodes.SequenceNode) -> None:
    """Give the key of each entry of the ordered map or pairs ``node``, a list of one-entry
    mappings, under an explicit text tag a copy that ruamel builds as text (``_untag_text_keys``).
    An entry that is not a mapping, or that holds more than one entry or none, stays for ruamel to
    refuse as it builds the entries in turn."""
    for entry in node.value:
        if isinstance(entry, ruamel.yaml.nodes.MappingNode):
            _untag_text_keys(entry)


def _config_yaml() -> ruamel.yaml.YAML:
    """The YAML 1.2 round-trip parser a config file is read with, composing nodes as
    ``_ConfigComposer`` does and building them as ``_ConfigConstructor`` does."""
    yaml = ruamel.yaml.YAML(typ="rt")
    yaml.Composer = _ConfigComposer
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


def parse_yaml(
    stream: str | bytes | TextIO,
    source: object,
    *,
    as_dict: bool,
    name_reused_anchor: Callable[[str], None] | None = _warn_reused_anchor,
) -> Any:
    """Parse config YAML as ``config set`` writes it (YAML 1.2), with 0.5.2's error message.

    A key tagged ``!!str`` is read as its text (``_ConfigConstructor``). A key a mapping, a set or
    an ordered map holds twice, and a value or key YAML cannot build, are refused in the words
    ``_ConfigConstructor`` gives, which show no value, and so is a file nested too deep to
    read, at the line where the read stopped; an undefined alias in the composer's words with
    its name by the config key rule (``_ConfigComposer``); a mapping or list that holds itself
    through an alias, directly or through other mappings and lists, as
    ``Invalid config in <source>: a mapping holds itself`` (for a list too), for every reader;
    any other YAML error in the parser's words. The document is composed before it is built,
    so a mapping or list that holds itself is refused before a key held twice or a value that
    cannot be built, wherever they stand, and before a parser error after its alias.
    ``stream`` is text, bytes or a text file. Text and bytes are read through a file object, as
    a config file is: ruamel shows the line of the stream each mark of an error or warning
    points at for text and bytes, which can show a value or a hidden part of a name, and only
    the line and column for a file.

    Each anchor the stream gives again is named, in ruamel's words, to ``name_reused_anchor``:
    a warning each parse gives by default; once per process for each state of a config file
    (``load_yaml``), and for a file at a git commit (``reused_anchors_named_at_commit``); never
    with None, as for a read-back of the text a write is about to put in a file whose own read
    named them.

    ``as_dict`` returns a plain dict (``{}`` for an empty document) and raises a ConfigError for
    a document whose top level is not a mapping; otherwise the document is returned as parsed.
    """
    readable: TextIO | BinaryIO
    if isinstance(stream, bytes):
        readable = io.BytesIO(stream)
    elif isinstance(stream, str):
        readable = io.StringIO(stream)
    else:
        readable = stream
    token = _name_reused_anchor.set(name_reused_anchor)
    try:
        data = _config_yaml().load(readable)
    except _HoldsItselfError as e:
        raise exceptions.ConfigError(f"Invalid config in {source}: {e}") from e
    except ruamel.yaml.YAMLError as e:
        raise exceptions.ConfigError(f"Invalid YAML in {source}: {e}") from e
    finally:
        _name_reused_anchor.reset(token)
    if as_dict:
        return {} if data is None else dict(require_mapping(data, source))
    return data


@contextlib.contextmanager
def _opened(path: pathlib.Path) -> Generator[TextIO | None]:
    """The config file at ``path`` open for reading as UTF-8, whatever the locale's codec; None
    only if opening it raises FileNotFoundError or NotADirectoryError. Any other OSError from
    opening it, or any OSError in the block, is a ``ConfigReadError`` naming ``path``.
    UnicodeDecodeError passes through."""
    try:
        try:
            f = path.open(encoding="utf-8")
        except (FileNotFoundError, NotADirectoryError):
            yield None
            return
        with f:
            yield f
    except PermissionError:
        raise exceptions.ConfigReadError(f"Permission denied reading {path}") from None
    except OSError as e:
        raise exceptions.ConfigReadError(f"Error reading {path}: {e}") from e


def reused_anchors_named_at_commit(path: str, commit: str) -> Callable[[str], None]:
    """``parse_yaml``'s ``name_reused_anchor`` for the file at ``path`` at git commit ``commit``:
    each anchor it gives again is named once per process
    (``read_warnings.warn_once_at_commit``)."""
    return functools.partial(read_warnings.warn_once_at_commit, logger, path, commit)


def load_yaml(path: pathlib.Path, *, as_dict: bool) -> Any:
    """Load YAML config with error handling; each anchor the file gives again is named once per
    process while the file is unchanged on disk (``read_warnings.warn_once``), and a read that
    names none shows those named before gone, so an anchor given again later is named again."""
    with _opened(path) as f:
        if f is None:
            return {} if as_dict else None
        mtime_ns = os.fstat(f.fileno()).st_mtime_ns
        named = False

        def name_reused_anchor(message: str) -> None:
            nonlocal named
            named = True
            read_warnings.warn_once(logger, path, mtime_ns, message)

        data = parse_yaml(f, path, as_dict=as_dict, name_reused_anchor=name_reused_anchor)
        if not named:
            read_warnings.forget(logger, path)
        return data


def not_utf8_error(path: pathlib.Path) -> exceptions.ConfigError:
    """The error for the config file at ``path`` that holds a byte that is not UTF-8.

    ``load_yaml`` lets the ``UnicodeDecodeError`` through, because ``pivot.state_dir`` reports it
    as its own case (a warning that names the codec's message). The reads of ``pivot.config.io``
    and ``state_dir.global_state_dir_refusal`` raise this error in its place.
    """
    return exceptions.ConfigError(f"{path} is not valid UTF-8")


@contextlib.contextmanager
def refusing_too_deep(file: pathlib.Path | None, line: int) -> Generator[None]:
    """Refuse a walk in the block that passes Python's recursion limit, of a value of the config
    file ``file`` that starts at ``line`` from 1 (``value_line``) or of a key of the entry whose
    value starts there, in the words ``parse_yaml`` refuses a node YAML cannot build with:
    ``Invalid YAML in <file>: cannot build the value at line <line>``. Each walk that shows,
    writes, merges or compares a value or a key takes a frame for each level, and lists or keys
    that aliases nest about 1,000 levels deep pass the limit. With no file to name the error goes
    on, for the caller to refuse or let through."""
    try:
        # Automatic GC must not run finalizers in the deepest frames of the caller's walk, which
        # leave them too little stack to finish.
        with gc_guard.pause_gc():
            yield
    except RecursionError:
        depth_bound.reached()
        if file is None:
            raise
        raise exceptions.ConfigError(f"Invalid YAML in {file}: {_BuildError(line)}") from None


def value_line(value: object, *, fallback: object = None) -> int:
    """The line from 1 where ``value`` starts, or ``fallback`` when the value has no record.

    ruamel records the starting line on its containers; Pairs records its YAML node's start.
    Aliases keep their node's line. A merge can create a plain dict with no record, so its
    original source value supplies the fallback. If neither value has a recorded line, return 1.
    """
    for item in (value, fallback):
        if isinstance(item, Pairs):
            return item.source_line
        if isinstance(item, ruamel.yaml.comments.CommentedBase) and item.lc.line is not None:
            return item.lc.line + 1
    return 1


def comment_lines(path: pathlib.Path) -> str:
    """The comment lines of the config file at ``path``, which parses to no document: its blank
    lines and the lines whose first non-blank character is ``#``, in order, the last ending in a
    newline; "" for an absent file or one with no such line.

    Every other line such a file can hold (``---``, ``...``, a ``%`` directive, a bare null) is
    dropped, so the YAML an edit writes can follow the kept lines.

    A byte order mark (U+FEFF) at the very start of the file is dropped before its first line is
    judged.
    """
    with _opened(path) as f:
        if f is None:
            return ""
        lines = itertools.chain((f.readline().removeprefix("\ufeff"),), f)
        kept = "".join(line for line in lines if not line.strip() or line.lstrip().startswith("#"))
    return kept if not kept or kept.endswith("\n") else kept + "\n"


EXCUSED_PREFIX = "excused."


def parse_dotted_key(key: str) -> list[str]:
    """Parse 'cache.checkout_mode' into ['cache', 'checkout_mode']. What follows ``excused.`` is
    one name: a path holds periods."""
    return key.split(".", 1 if key.startswith(EXCUSED_PREFIX) else -1)


def get_nested(data: dict[str, Any], keys: list[str] | tuple[str, ...]) -> Any:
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
