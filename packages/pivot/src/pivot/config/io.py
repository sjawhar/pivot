import collections.abc
import contextlib
import errno
import fcntl
import io
import logging
import os
import pathlib
import secrets
import stat
from collections.abc import Callable, Generator, Iterable
from typing import TYPE_CHECKING, Any, NamedTuple, cast, get_origin, override

import pydantic
import ruamel.yaml
import ruamel.yaml.comments
import ruamel.yaml.emitter
import ruamel.yaml.events
import ruamel.yaml.nodes
import ruamel.yaml.representer

from pivot import config_files, display, exceptions, gc_guard, project
from pivot import state_dir as state_dir_mod
from pivot.config import models, round_trip

if TYPE_CHECKING:
    import pydantic_core

    from pivot.storage.store import InstancePlacement

logger = logging.getLogger(__name__)

# Module-level cache for merged config to avoid repeated disk I/O
_merged_config_cache: models.PivotConfig | None = None

DEFAULT_CHECKOUT_MODE_ORDER: list[models.CheckoutMode] = list(models.CheckoutMode)

_CACHE_GITIGNORE_CONTENT = "# Pivot cache; never commit it\n*\n"

# The mode of a config file a write creates: a config can hold a remote URL's credentials.
_NEW_CONFIG_MODE = 0o600

# The model's mapping fields (each field a `dict`), in field order; the formatter validates each
# entry of one alone to locate a refusal
_MAPPING_FIELDS = tuple(
    name
    for name, info in models.PivotConfig.model_fields.items()
    if get_origin(info.annotation) is dict
)


class _ConfigRepresenter(ruamel.yaml.representer.RoundTripRepresenter):
    """Preserve set members and aliases; write pairs as lists for the read-back kind check."""

    @override
    def represent_set(self, setting: Any) -> ruamel.yaml.nodes.MappingNode:
        flow_style = setting.fa.flow_style(False)
        try:
            anchor = setting.yaml_anchor()
        except AttributeError:
            anchor = None
        value = list[tuple[ruamel.yaml.nodes.Node, ruamel.yaml.nodes.Node]]()
        node = ruamel.yaml.nodes.MappingNode(
            "tag:yaml.org,2002:set", value, flow_style=flow_style, anchor=anchor
        )
        if self.alias_key is not None:
            self.represented_objects[self.alias_key] = node
        try:
            comment = getattr(setting, ruamel.yaml.comments.comment_attrib)
            node.comment = comment.comment
            if node.comment and node.comment[1]:
                for token in node.comment[1]:
                    token.reset()
            item_comments = comment.items
            for item_comment in item_comments.values():
                if item_comment and item_comment[1]:
                    for token in item_comment[1]:
                        token.reset()
            with contextlib.suppress(AttributeError):
                node.comment.append(comment.end)
        except AttributeError:
            item_comments = dict[Any, Any]()
        for item_key in setting.odict:
            node_key = self.represent_key(item_key)
            node_value = self.represent_data(None)
            item_comment = item_comments[item_key] if item_key in item_comments else None
            if item_comment:
                assert node_key.comment is None
                node_key.comment = item_comment[:2]
            # ruamel 0.19.1 assigns style to SequenceNode, which has no style slot.
            # Probe: uv run pytest packages/pivot/tests/cli/test_config_list_set_members.py
            if isinstance(node_key, ruamel.yaml.nodes.ScalarNode):
                node_key.style = "?"
            node_value.style = "-" if flow_style else "?"
            value.append((node_key, node_value))
        return node


_ConfigRepresenter.add_representer(config_files.Pairs, _ConfigRepresenter.represent_list)
_ConfigRepresenter.add_representer(
    ruamel.yaml.comments.CommentedSet, _ConfigRepresenter.represent_set
)


class _ExplicitKeyEmitter(ruamel.yaml.emitter.RoundTripEmitter):
    """YAML implicit keys must occupy one line of at most 1,024 characters.

    ruamel treats flow collections as implicit keys regardless of their length and moves a
    commented collection key's value colon outside its mapping. Explicit collection keys permit
    wrapping and keep the colon inside the mapping."""

    @override
    def check_simple_key(self) -> bool:
        return (
            not isinstance(self.event, ruamel.yaml.events.CollectionStartEvent)
            and super().check_simple_key()
        )


def get_local_config_path(root: pathlib.Path | None = None) -> pathlib.Path:
    """The supplied or current project's config path (.pivot/config.yaml)."""
    return (project.get_project_root() if root is None else root) / ".pivot" / "config.yaml"


def get_config_path(scope: models.ConfigScope) -> pathlib.Path:
    """Get config path for the specified scope."""
    match scope:
        case models.ConfigScope.GLOBAL:
            return config_files.get_global_config_path()
        case models.ConfigScope.LOCAL:
            return get_local_config_path()


def _config_lock_path(path: pathlib.Path) -> pathlib.Path:
    """Lock file guarding a config file: ``config.yaml`` -> ``config.yaml.lock``."""
    return path.with_name(f"{path.name}.lock")


def control_paths(root: pathlib.Path) -> tuple[pathlib.Path, ...]:
    """The project marker's configuration and its lock, even when state lives elsewhere."""
    path = get_local_config_path(root)
    return path, _config_lock_path(path)


def _read_config_file(path: pathlib.Path, *, as_dict: bool) -> Any:
    """``config_files.load_yaml(path, as_dict=as_dict)``; a file that holds a byte that is not
    UTF-8 is refused in one line naming it (``config_files.not_utf8_error``)."""
    try:
        return config_files.load_yaml(path, as_dict=as_dict)
    except UnicodeDecodeError as e:
        raise config_files.not_utf8_error(path) from e


def _load_config_preserving_structure(path: pathlib.Path) -> dict[str, Any] | None:
    """Load YAML config preserving ruamel structure for comments; None for an absent or empty
    file. A file whose top level is not a mapping is refused, so no edit rewrites it."""
    data: object = _read_config_file(path, as_dict=False)
    return None if data is None else config_files.require_mapping(data, path)


def parse_config_yaml(raw: bytes, source: str, *, path: str, commit: str) -> object:
    """Parse config file contents with the YAML 1.2 parser that reads config files: the bytes
    of the file at ``path`` at the git commit ``commit``, which never changes, so each anchor
    they give again is named once per process (``config_files.reused_anchors_named_at_commit``).

    Returns the document as parsed, which may be a mapping or not.
    """
    return config_files.parse_yaml(
        raw,
        source,
        as_dict=False,
        name_reused_anchor=config_files.reused_anchors_named_at_commit(path, commit),
    )


def _yaml_text(
    data: dict[str, Any], header: str, emitter: type[ruamel.yaml.emitter.RoundTripEmitter]
) -> str:
    yaml = ruamel.yaml.YAML(typ="rt")
    yaml.Representer = _ConfigRepresenter
    yaml.Emitter = emitter
    yaml.default_flow_style = False
    stream = io.StringIO()
    stream.write(header)
    yaml.dump(data, stream)
    return stream.getvalue()


def _read_back(text: str, path: pathlib.Path) -> object:
    """The file's original read already named each anchor it gives again."""
    return config_files.parse_yaml(text, path, as_dict=False, name_reused_anchor=None)


def _written_text(path: pathlib.Path, data: dict[str, Any], header: str) -> str:
    """Serialize config data only when its YAML meaning survives a read-back.

    ruamel spells an alias used as a flow-mapping key as another alias name (``{*k: 2}`` uses
    alias ``k:``), even with explicit collection keys. Its representer expands aliases inside
    collection keys, so key chains can exceed Python's recursion limit. Pairs (``!!pairs``,
    ``config_files.Pairs``) are written as lists with aliases intact, so the read-back check
    refuses their changed YAML kind, even when empty, without expanding a shared graph into
    ruamel's error text."""
    # Serializer, reader and comparator failures can expose config values. At this boundary,
    # every Exception becomes the same value-free refusal, before any file is written.
    with contextlib.suppress(Exception), gc_guard.pause_gc():
        for emitter in (ruamel.yaml.emitter.RoundTripEmitter, _ExplicitKeyEmitter):
            text = _yaml_text(data, header, emitter)
            try:
                written = _read_back(text, path)
            except exceptions.ConfigError:
                continue
            if round_trip.same_meaning(data, written):
                return text
    # Raised after the `with` statement, so no failure becomes the refusal's cause or context.
    raise exceptions.ConfigError(
        f"Cannot write {path} without changing what it means; the file is unchanged"
    )


def _save_config(path: pathlib.Path, data: dict[str, Any], *, header: str = "") -> None:
    """Save ``header`` then ``data`` as YAML, in UTF-8 whatever the locale's codec, atomically:
    write a new file beside the file ``path`` resolves to, then rename it over that file.

    The text is written only once it reads back as ``data`` means (``_written_text``), so a save
    that would change what the file means makes no file and leaves ``path`` as it was.
    ``path`` is resolved through its links (a chain of them, or one to a file not made yet), so a
    link at ``path`` stays a link and the file it names gets the contents. The rename gives the
    file the new file's mode, so the new file takes the mode of the file it replaces, or 0o600
    for a file the save creates: a config can hold a remote URL's credentials, so a new one is
    readable by its owner alone. The new file is created with that mode, not with 0o666 under the
    umask, which can be wider, so a private config is never readable through it; the mode is set
    again once the file is open, since the umask may have taken bits from it at creation.
    """
    text = _written_text(path, data, header)
    target = pathlib.Path(os.path.realpath(path))
    tmp_path = target.parent / f".{target.name}.{secrets.token_hex(8)}.tmp"

    try:
        try:
            mode = stat.S_IMODE(target.stat().st_mode)
        except FileNotFoundError:
            mode = _NEW_CONFIG_MODE
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                os.fchmod(fd, mode)
                f.write(text)
            os.rename(tmp_path, target)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            raise
    except PermissionError:
        raise exceptions.ConfigError(f"Permission denied writing {path}") from None
    except OSError as e:
        raise exceptions.ConfigError(f"Error writing {path}: {e}") from e


@contextlib.contextmanager
def edit_config(
    scope: models.ConfigScope = models.ConfigScope.LOCAL,
) -> Generator[dict[str, Any]]:
    """Context manager for atomic config edits with file locking.

    Usage:
        with edit_config(ConfigScope.LOCAL) as config:
            config["cache"]["dir"] = "/new/path"
        # File is automatically saved on context exit, then the merged-config cache is cleared

    A block that raises saves nothing and clears nothing. A file that holds only comments keeps
    them, above the YAML the edit writes. When the text the save would write does not read back
    as the edited document (``_written_text``), the save raises ``ConfigError`` (``Cannot write
    <file> without changing what it means; the file is unchanged``) and leaves the file as it
    was.
    """
    path = get_config_path(scope)
    lock_path = _config_lock_path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            data: dict[str, Any] | None = _load_config_preserving_structure(path)
            header = ""
            if data is None:
                data, header = {}, config_files.comment_lines(path)

            yield data

            _save_config(path, data, header=header)
            clear_config_cache()
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def load_config_file(path: pathlib.Path) -> dict[str, Any]:
    """Load YAML config, returns empty dict if missing."""
    return _read_config_file(path, as_dict=True)


def set_nested(data: dict[str, Any], keys: list[str], value: Any) -> None:
    """Set a nested value, replacing non-dict intermediates with empty dicts as needed.

    Then each mapping that merges others is formed again (``_form_merge``), its sources before
    it, so a mapping that merges an edited mapping holds the entries a reader gets.
    """
    if not keys:
        raise ValueError("keys cannot be empty")

    current: dict[str, Any] = data
    for k in keys[:-1]:
        if k not in current or not isinstance(current[k], dict):
            current[k] = {}
        current = current[k]
    current[keys[-1]] = value
    for container in _children_first(data):
        if isinstance(container, ruamel.yaml.comments.CommentedMap):
            _form_merge(container, ())


def unset_nested(data: dict[str, Any], keys: list[str], *extra: list[str]) -> bool:
    """Remove a nested key and each parent it leaves empty, returning whether the key was
    present. When it was, each key path of ``extra`` that ``data`` holds is removed with it in
    the same way, and an empty or absent one is skipped; a key that several paths reach is
    removed once. Then each mapping that merges others is formed again (``_form_merge``) once,
    its sources before it, so a mapping that merges an edited mapping gets its edited entries,
    and no path's removal gives back another's.

    Removing an own key reveals any inherited value. A key the mapping only inherits stays
    removed, so the read-back check refuses text that would restore it, unless the mapping is
    left empty: then its merge key goes too, so the mapping, and every alias of it, holds no
    entry. A parent left empty is removed only from a mapping that holds it as its own entry: a
    mapping that only inherits it keeps it, as its merge source gives it.
    """
    first = _held_path(data, keys)
    if first is None:
        return False

    # The keys to remove from each mapping that holds a path's last key, and the keys of the
    # paths below each parent on them, by the mapping's id
    target_keys = dict[int, set[str]]()
    parent_keys = dict[int, set[str]]()
    for path in (first, *(_held_path(data, more) for more in extra)):
        if path is None:
            continue
        *parents, (target, key) = path
        target_keys.setdefault(id(target), set()).add(key)
        for parent, below in parents:
            parent_keys.setdefault(id(parent), set()).add(below)

    for container in _children_first(data):
        if not isinstance(container, dict):
            continue
        mapping = cast("dict[str, Any]", container)
        excluded = set[str]()
        for key in target_keys.get(id(mapping), ()):
            if _remove_entry(mapping, key):
                excluded.add(key)
        for key in parent_keys.get(id(mapping), ()):
            # A key another path removed from this mapping is gone already
            if key in mapping and not mapping[key] and not _inherited_only(mapping, key):
                _remove_entry(mapping, key)
        if isinstance(mapping, ruamel.yaml.comments.CommentedMap):
            _form_merge(mapping, excluded)
            if excluded and not mapping:
                delattr(mapping, ruamel.yaml.comments.merge_attrib)
    return True


def _held_path(data: dict[str, Any], keys: list[str]) -> list[tuple[dict[str, Any], str]] | None:
    """Each mapping of ``data`` the key path ``keys`` passes, from ``data`` on, with the key of
    the path it holds, the last the mapping that holds the last key; None for an empty path or
    one ``data`` does not hold."""
    if not keys:
        return None
    path = list[tuple[dict[str, Any], str]]()
    current = data
    for key in keys[:-1]:
        if key not in current or not isinstance(current[key], dict):
            return None
        path.append((current, key))
        current = current[key]
    if keys[-1] not in current:
        return None
    path.append((current, keys[-1]))
    return path


def _children_first(data: object) -> Generator[object]:
    """Each mapping, list and tuple of ``data``, ``data`` included, once however many aliases
    share it, after each one it holds: a mapping's keys, values and merge sources, and a list's
    or a tuple's items. That order holds for a config file as ``config_files.parse_yaml`` reads
    it, which refuses a mapping or list that holds itself, so its graph has no cycle. The walk
    keeps a stack of its own, so it stays linear in a graph that aliases share, and no depth of
    nesting overflows Python's stack."""
    visited = set[int]()
    pending: list[tuple[object, bool]] = [(data, False)]
    while pending:
        value, held_done = pending.pop()
        value_id = id(value)
        if not isinstance(value, (collections.abc.Mapping, list, tuple)):
            continue
        if held_done:
            yield value
            continue
        if value_id in visited:
            continue
        visited.add(value_id)
        pending.append((cast("object", value), True))
        if isinstance(value, collections.abc.Mapping):
            mapping = cast("collections.abc.Mapping[object, object]", value)
            pending.extend((item, False) for pair in mapping.items() for item in pair)
            if isinstance(value, ruamel.yaml.comments.CommentedMap):
                pending.extend((source, False) for source in _merge_sources(value))
        else:
            pending.extend(
                (item, False) for item in cast("list[object] | tuple[object, ...]", value)
            )


# The ruamel.yaml 0.19 internals this module's config edits read: the merge key's attribute
# (``merge_attrib``, a ``MergeValue`` of the merged mappings with their position and written
# list, which the representer reads with a default, so deleting it drops the merge key), each
# mapping's private ``_ref`` (``_remove_entry``) and the ``OrderedDict`` base (``_ORDERED_BASE``).
# ``packages/pivot/pyproject.toml`` caps ruamel.yaml below 0.20 for them.
def _merge_sources(
    mapping: ruamel.yaml.comments.CommentedMap,
) -> collections.abc.Sequence[ruamel.yaml.comments.CommentedMap]:
    """The mappings ``mapping``'s merge key (``<<``) gives, in its order; none without one. Read
    from ruamel's attribute, not its ``merge`` property, which sets an empty list on each mapping
    it reads that has no merge key."""
    return getattr(mapping, ruamel.yaml.comments.merge_attrib, ())


def _inherited_only(mapping: dict[str, Any], key: str) -> bool:
    """Whether ``mapping`` holds ``key`` only from a merge key (``<<``), as no entry of its own."""
    return isinstance(mapping, ruamel.yaml.comments.CommentedMap) and not any(
        own_key == key for own_key, _ in mapping.non_merged_items()
    )


def _remove_entry(mapping: dict[str, Any], key: str) -> bool:
    """Delete ``key`` from ``mapping``, returning whether the mapping only inherited it
    (``_inherited_only``): a key the mapping's merge must not give back (``_form_merge``)."""
    if not isinstance(mapping, ruamel.yaml.comments.CommentedMap):
        del mapping[key]
        return False
    inherited = _inherited_only(mapping, key)
    # ruamel's `CommentedMap.__delitem__` calls `update_key_value` on each mapping that merges
    # this one, which it lists in its private `_ref`, and `update_key_value` still indexes each
    # merge source as a tuple. Keep the delete's own bookkeeping, clear `_ref` around it, and leave
    # those mappings to `_form_merge`. The stub leaves ruamel's private `_ref` out, because
    # pyright reads a protected member that a stub declares as public.
    referents = cast(
        "list[ruamel.yaml.comments.CommentedMap]",
        mapping._ref,  # pyright: ignore[reportAttributeAccessIssue] - private ruamel member
    )
    saved = referents[:]
    referents.clear()
    try:
        del mapping[key]
    finally:
        referents.extend(saved)
    return inherited


# The ordered dict ruamel's CommentedMap is built on: its methods change the entries alone,
# without the CommentedMap's own-key bookkeeping
_ORDERED_BASE = collections.OrderedDict[Any, Any]


def _form_merge(
    mapping: ruamel.yaml.comments.CommentedMap, excluded: collections.abc.Container[object]
) -> None:
    """Form ``mapping``'s entries as the reader forms a mapping with a merge key (``<<``): its
    own entries first, in their order, then the entries of its merge sources, source by source
    in the merge key's order, each whose key the mapping does not hold yet, so the first source
    that holds a key gives it. ``excluded`` holds the keys an unset removed from ``mapping``,
    which only inherited them: no source gives them back.

    Each source must be formed before ``mapping``, so a source that merges others gives its own
    formed entries. A mapping without a merge key is left as it is.
    """
    sources = _merge_sources(mapping)
    if not sources:
        return
    own = list(mapping.non_merged_items())
    # ruamel's `add_yaml_merge` fills inherited entries through the ordered base, not through
    # `CommentedMap.__setitem__`, which would make them own keys. The base clear also leaves merge
    # positions, comments, anchors and own-key bookkeeping intact.
    _ORDERED_BASE.clear(mapping)
    for key, item in own:
        _ORDERED_BASE.__setitem__(mapping, key, item)
    for source in sources:
        for key, item in source.items():
            if key not in mapping and key not in excluded:
                _ORDERED_BASE.__setitem__(mapping, key, item)


def deep_merge(
    base: dict[str, Any], override: dict[str, Any], *, source: pathlib.Path | None = None
) -> dict[str, Any]:
    """``base`` with ``override`` merged into it, as a new dict; neither changes. A mapping both
    hold is merged key by key, recursively, into a new dict; every other value of ``override``
    replaces ``base``'s. Each pair of mappings both hold, ``base``'s then ``override``'s, is
    merged once per call, into one new dict that each place of the pair holds, so mappings whose
    aliases double at each level cost one merge per pair, not one per path. Every value not
    merged (a list, a scalar, a mapping one side holds) is shared as it is, not copied: nothing
    changes the merged config, which the model validates into values of its own, and a copy of a
    value that aliases nest hundreds of levels deep would pass Python's recursion limit. Mappings
    both hold that nest too deep to merge pass it too: given ``source``, the config file
    ``override`` was read from, they are refused by ``config_files.refusing_too_deep`` at the
    line where ``override``'s top-level value that holds them starts
    (``config_files.value_line``), and so are top-level keys of both too deep to compare, at the
    line where ``override`` starts; with no file the error goes on."""
    # `_merged` refuses a nested merge's overflow itself; this one is of the top-level keys
    with config_files.refusing_too_deep(source, config_files.value_line(override)):
        return _merged(base, override, dict[tuple[int, int], dict[str, Any]](), source)


def _merged(
    base: dict[str, Any],
    override: dict[str, Any],
    merged: dict[tuple[int, int], dict[str, Any]],
    source: pathlib.Path | None,
) -> dict[str, Any]:
    """The merge ``deep_merge(base, override, source=source)`` makes, with ``merged``, the new
    dict of each pair of mappings both hold that this merge has merged, keyed by the ids of the
    pair's mapping of ``base``, then of ``override``. Each id stays unique while the merge runs,
    as both inputs keep their mappings alive. An overflow in comparing the two's own keys goes on
    to the caller, which refuses it (``deep_merge`` for the top-level call)."""
    result = dict(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            nested_base = result[key]
            nested_override = cast("dict[str, Any]", val)
            pair = (id(nested_base), id(nested_override))
            if pair not in merged:
                # Only the top-level call has the file, where the stack has unwound to word it
                with config_files.refusing_too_deep(
                    source, config_files.value_line(nested_override)
                ):
                    merged[pair] = _merged(nested_base, nested_override, merged, None)
            result[key] = merged[pair]
        else:
            result[key] = val
    return result


def _default_cache_dir() -> str:
    """Return the default cache display path without resolving or warning about project state."""
    root = project.get_project_root()
    cache_dir = state_dir_mod.state_dir_or_default(root, warn=False) / "cache"
    try:
        return cache_dir.relative_to(root).as_posix()
    except ValueError:
        return str(cache_dir)


class _Refusal(NamedTuple):
    """A value the model refuses: its location (an entry of a mapping field at the entry's own
    key object, else as pydantic gives it), the value refused, the rule, and whether the value
    refused is the entry's key, which the model refuses when it is not text."""

    location: tuple[object, ...]
    value: object
    rule: str
    is_key: bool = False


def _model_rule(detail: "pydantic_core.ErrorDetails") -> str:
    """The rule a pydantic error gives: a message one of Pivot's validators raises (pydantic type
    ``value_error``) as ``models.error_message`` gives it; pydantic's own message
    (``Input should be …``) after ``expected``."""
    if detail["type"] == "value_error":
        return models.error_message(detail)
    return f"expected {detail['msg']}"


def _shown_remote(value: object) -> str:
    """A refused value under ``remotes`` as its clause shows it. Text shows as
    ``display.redact_remote_url`` gives it, and bytes the same after a surrogateescape decode,
    as bytes. Any other value shows by its kind alone (``display.remote_value_kind``): a list,
    mapping or tagged value can hold a URL whose credentials no redaction of its text finds."""
    match value:
        case str():
            return repr(display.redact_remote_url(value))
        case bytes():
            shown = display.redact_remote_url(value.decode("utf-8", errors="surrogateescape"))
            return repr(shown.encode())
        case _:
            return display.remote_value_kind(value)


def _invalid_entries(
    field: str, mapping: dict[object, object], root: pathlib.Path
) -> list[_Refusal]:
    """Each refusal of an entry of the mapping field ``field`` the model validates alone, in
    mapping order, located at ``(field, <key>)`` with the entry's own key object; empty when the
    model refuses no entry alone (a rule over several entries, such as a resource declared twice).

    The value refused is the error's input, except for a field validator's error (located at
    ``(field,)``), whose value refused is the entry's value. An error of the entry's key, which
    pydantic locates at ``(field, <the key's text>, "[key]")``, refuses the entry's original
    key, not the validation token ``PivotConfig.bound_key_locations`` supplies. The rule is
    ``_model_rule``'s.
    """
    invalid = list[_Refusal]()
    for key, value in mapping.items():
        try:
            with gc_guard.pause_gc():
                models.PivotConfig.model_validate({field: {key: value}}, context={"root": root})
        except pydantic.ValidationError as error:
            for detail in error.errors():
                location = detail["loc"]
                is_key = location[2:] == ("[key]",)
                # A field validator's error refuses the entry's value; a key error restores
                # the original key rather than the model's bounded validation token.
                refused = key if is_key else value if location == (field,) else detail["input"]
                invalid.append(_Refusal((field, key), refused, _model_rule(detail), is_key))
    return invalid


def _held_value(data: object, location: tuple[object, ...]) -> object:
    """The value ``data`` holds at ``location``: each part is a key of the mapping reached so far,
    and a value that is not a mapping (a list, whose item the location goes on to name) ends the
    walk at that value; ``config_files.NOT_FOUND`` when a mapping reached lacks a part."""
    current = data
    for part in location:
        if not isinstance(current, dict):
            return current
        mapping = cast("dict[object, object]", current)
        if part not in mapping:
            return config_files.NOT_FOUND
        current = mapping[part]
    return current


def _config_key(location: tuple[object, ...]) -> str:
    """The dotted key up to its first non-string part as a refusal names it: a remote's name
    through ``display.redact_remote_name``, every other part through
    ``display.redact_config_key``, then control characters escaped."""
    key_parts = list[str]()
    for index, part in enumerate(location):
        if not isinstance(part, str):
            break
        if index == 1 and location[0] == "remotes":
            key_parts.append(display.redact_remote_name(part))
        else:
            key_parts.append(display.redact_config_key(part))
    return display.escape_control(".".join(key_parts))


def _format_config_validation_error(
    error: pydantic.ValidationError,
    merged: dict[str, Any],
    project_path: pathlib.Path,
    project_data: dict[str, Any],
    global_path: pathlib.Path,
    global_data: dict[str, Any],
) -> str:
    """The words of the merged config ``merged`` the model refuses: one clause per error, in the
    model's order, joined by ``". "``.

    Each clause is ``Invalid config <key> in <file>: <value>; <rule>``, the rule
    ``_model_rule``'s. The errors of a mapping field (one of ``_MAPPING_FIELDS``) whose merged
    value is a mapping give way, at the field's first error, to the refusals of its entries
    validated alone, in mapping order, each located at its entry's own key object; a field
    validator's refusal of an entry shows the entry's value. When the model refuses no entry
    alone (a rule over several entries), the field's own errors stand. The key is a
    location's parts up to the first that is not a string, so a list item is named by its list's
    key and an entry at a key that is not a string by its mapping's key; ``_config_key`` shows
    it. The project file is named when ``project_data`` (the project file's data as its read
    returned it) holds the location, else the global file. Control characters in a key or a
    rule are escaped, so the words stay on one line. A value under ``remotes``, the whole field
    or one entry, shows as ``_shown_remote`` gives it; a value at ``default_remote``, which the
    model refuses only when it is not text, shows by its kind alone
    (``display.remote_value_kind``): a list or a mapping can hold a URL whose credentials no
    redaction of its text finds. A refused key of any other entry, one that is not text, shows
    as ``display.config_key_repr`` gives it, by the rule a key inside a value shows by. Any
    other value that is a tagged scalar, one tagged ``!!str`` included, or holds one at any depth
    (``display.holds_a_tagged_value``), shows by its kind alone (``display.remote_value_kind``):
    its text can hold a password the free-text rule misses, and its tag can be a URL. So does
    any other value whose text writes one list or mapping more than once, as aliases share one
    (``display.holds_a_container_twice`` with ``as_shown``): its values and items count, and each
    key in it that shows in full; a key holding a list or mapping twice shows by its kind
    (``display.config_key_kind``), so nothing in it counts. A value
    that repeats only a scalar does not, and shows it at each alias. Any
    other value shows as ``display.config_value_repr`` gives it. A refused value or key too deep
    to show on Python's stack is refused by ``config_files.refusing_too_deep``, naming the
    selected file and its own recorded start line. If merging lost that record, the selected
    file's value supplies the line (``_held_value``, ``config_files.value_line``). A remote's
    rule shows a refused URL as ``display.redact_remote_url`` gives it
    (``remote.config.validate_remote_url``). Other URLs follow
    ``display.redact_url_credentials``'s policy. These apply to library callers too.
    """
    refusals = list[_Refusal]()
    # Each mapping field met, and whether the refusals of its entries stand for its errors
    entries_stand = dict[str, bool]()
    for detail in error.errors():
        location = detail["loc"]
        # An error located at the model itself (a model validator) names no field
        field = location[0] if location else None
        if field in _MAPPING_FIELDS and isinstance(mapping := merged[field], dict):
            if field not in entries_stand:
                invalid = _invalid_entries(
                    field, cast("dict[object, object]", mapping), _root_of(project_path)
                )
                entries_stand[field] = bool(invalid)
                refusals.extend(invalid)
            if entries_stand[field]:
                continue
        refusals.append(_Refusal(location, detail["input"], _model_rule(detail)))
    clauses = list[str]()
    for location, value, rule, is_key in refusals:
        path, held = project_path, _held_value(project_data, location)
        if held is config_files.NOT_FOUND:
            path, held = global_path, _held_value(global_data, location)
        with config_files.refusing_too_deep(path, config_files.value_line(value, fallback=held)):
            if location[:1] == ("remotes",):
                shown = _shown_remote(value)
            elif location == ("default_remote",):
                shown = display.remote_value_kind(value)
            elif is_key:
                shown = display.config_key_repr(value)
            elif display.holds_a_tagged_value(value) or display.holds_a_container_twice(
                value, as_shown=True
            ):
                shown = display.remote_value_kind(value)
            else:
                shown = display.config_value_repr(value)
        clauses.append(
            f"Invalid config {_config_key(location)} in {path}: {shown}; "
            + display.escape_control(rule)
        )
    return display.redact_url_credentials(". ".join(clauses))


class ConfigFile(NamedTuple):
    """A config file as one read returned it: its path and its data (``load_config_file``),
    which nothing changes."""

    path: pathlib.Path
    data: dict[str, Any]


class ConfigFiles(NamedTuple):
    """The global and the project config file of one project as a merged listing reads them,
    each read once, and, for each of the model's mapping fields (``_MAPPING_FIELDS``), each name
    the model gives a key of it with the value and the source of the entry the model keeps under
    that name (``_kept_entries``), as ``get_path_value`` gives them."""

    global_file: ConfigFile
    project_file: ConfigFile
    entries: dict[str, dict[str, tuple[object, models.ConfigSource]]]


def _kept_entries(
    global_file: ConfigFile, project_file: ConfigFile
) -> dict[str, dict[str, tuple[object, models.ConfigSource]]]:
    """For each of the model's mapping fields, each name the model gives a key of the field's
    merged mapping, with the value of the entry the model keeps under it, as the file holds it,
    and the file that holds that entry.

    The merge (``deep_merge``) places each key of the field where the global file holds it, then
    each key only the project file holds, in its order, and the project file's value replaces the
    global file's under a key both hold; a value that is not a mapping replaces the field whole.
    The model gives each key its name (``models.entry_name``) in that order, and the last entry of
    a name stands, so a global key after the key the project file overrides keeps its name.

    Placing a key compares it with each key already placed whose hash is equal, so the project
    file's keys are compared with the global file's. Keys too deep to compare within Python's
    recursion limit are refused as ``deep_merge`` refuses mappings too deep to merge
    (``config_files.refusing_too_deep``), naming the file of the key placed and the line
    where that file's value of the field starts."""
    entries = dict[str, dict[str, tuple[object, models.ConfigSource]]]()
    for field in _MAPPING_FIELDS:
        merged = dict[object, tuple[object, models.ConfigSource]]()
        for source, file in (
            (models.ConfigSource.GLOBAL, global_file),
            (models.ConfigSource.LOCAL, project_file),
        ):
            if field not in file.data:
                continue
            mapping = file.data[field]
            if not isinstance(mapping, dict):
                merged.clear()
                continue
            held = cast("dict[object, object]", mapping)
            # Assigning a key the merged mapping holds keeps its place, as the merge's does
            with config_files.refusing_too_deep(file.path, config_files.value_line(held)):
                for key, value in held.items():
                    merged[key] = (value, source)
        named = dict[str, tuple[object, models.ConfigSource]]()
        for key, entry in merged.items():
            name = models.entry_name(field, key)
            if name is not None:
                named[name] = entry
        entries[field] = named
    return entries


def _read_config_files(root: pathlib.Path) -> tuple[ConfigFile, ConfigFile]:
    """The global, then the project config file of the project at ``root``, each read once."""
    global_path = config_files.get_global_config_path()
    global_file = ConfigFile(global_path, load_config_file(global_path))
    project_path = get_local_config_path(root)
    return global_file, ConfigFile(project_path, load_config_file(project_path))


def read_config_files() -> ConfigFiles:
    """The current project's config files as a merged listing reads them, each read once, the
    global file first, as ``get_merged_config`` reads them: one read for the listing's model
    (``merged_config``) and the value and source of each of its rows (``get_path_value``). The
    state directory's resolution and notices read the files on their own. Nothing caches them:
    they last while the caller holds them. Keys of a mapping field of the model that both files
    hold too deep to compare are refused (``_kept_entries``)."""
    global_file, project_file = _read_config_files(project.get_project_root())
    return ConfigFiles(global_file, project_file, _kept_entries(global_file, project_file))


def _root_of(project_path: pathlib.Path) -> pathlib.Path:
    """The root of the project whose config file ``project_path`` is (``get_local_config_path``)."""
    return project_path.parent.parent


def _without_state_dir(data: dict[str, Any]) -> dict[str, Any]:
    """A global config file's ``data`` as the merge reads it: without ``core.state_dir``, which
    has no effect there, in a new dict sharing every other value, or ``data`` itself when it holds
    none. ``data`` does not change, so a source lookup still finds the value."""
    core = data.get("core")
    if not isinstance(core, dict) or "state_dir" not in core:
        return data
    rest = dict(cast("dict[str, Any]", core))
    del rest["state_dir"]
    return {**data, "core": rest}


def merged_config(global_file: ConfigFile, project_file: ConfigFile) -> models.PivotConfig:
    """The merged config of the two files: defaults < global < project, with the global file's
    ``core.state_dir`` left out, so the merged config is the one in effect; neither file's data
    changes. A value the model refuses raises ``ConfigValidationError``
    (``_format_config_validation_error``), and mappings or top-level keys both files hold too
    deep to merge a ``ConfigError`` (``deep_merge``). Nothing caches it (``get_merged_config``
    caches its own)."""
    defaults = models.PivotConfig.get_default().model_dump()
    del defaults["cache"]["dir"]
    global_path, global_data = global_file.path, _without_state_dir(global_file.data)
    merged = deep_merge(defaults, global_data, source=global_path)
    project_path, project_data = project_file.path, project_file.data
    merged = deep_merge(merged, project_data, source=project_path)
    try:
        with gc_guard.pause_gc():
            return models.PivotConfig.model_validate(
                merged, context={"root": _root_of(project_path)}
            )
    except pydantic.ValidationError as e:
        error = e
    # Worded and raised after the `try` statement, so pydantic's error, whose text holds every URL
    # as written, is neither the cause nor the context of the config error, nor of an error the
    # wording raises
    raise exceptions.ConfigValidationError(
        _format_config_validation_error(
            error, merged, project_path, project_data, global_path, global_data
        )
    )


def _load_merged_config(root: pathlib.Path) -> models.PivotConfig:
    return merged_config(*_read_config_files(root))


def get_merged_config() -> models.PivotConfig:
    """Load and merge configs: defaults < global < local.

    A global ``core.state_dir`` is left out, so the merged config is the one in effect. A value
    the config model refuses raises ``ConfigValidationError`` naming its key, its file and the
    rule (``_format_config_validation_error``), a config file that is not UTF-8 raises a
    ``ConfigError`` naming the file, and so do a refused value too deep to show and mappings
    both files hold too deep to merge (``deep_merge``).
    Results are cached to avoid repeated disk I/O within a single command. Call
    clear_config_cache() to reset (e.g., in tests). The cache is process-wide, so it holds
    nothing derived from the state directory: an unset ``cache.dir`` keeps the model default and
    stays out of ``cache.model_fields_set``, and the cache in effect is then
    ``<state dir>/cache``, derived from the current state-directory record where it is used
    (``locate_cache_dir``).
    """
    global _merged_config_cache
    if _merged_config_cache is not None:
        return _merged_config_cache

    _merged_config_cache = _load_merged_config(project.get_project_root())
    return _merged_config_cache


def reload_config() -> None:
    """Read fresh configuration and state resolution, keeping both caches on refusal."""
    global _merged_config_cache
    root = project.get_project_root()
    merged = _load_merged_config(root)
    resolution = state_dir_mod.current_resolution(root)
    if isinstance(resolution, UnicodeDecodeError):
        raise config_files.not_utf8_error(get_local_config_path(root)) from resolution
    if isinstance(resolution, exceptions.StateDirTargetError):
        if not resolution.fallback:
            raise resolution
    elif isinstance(resolution, exceptions.ConfigError) and not isinstance(
        resolution, exceptions.EmptyStateDirError
    ):
        raise resolution

    _merged_config_cache = merged
    state_dir_mod.install_resolution(root, resolution)


def _configured_cache_dir(root: pathlib.Path) -> str | None:
    """The given project's configured cache; do not borrow another cwd's cached config."""
    try:
        current_root = project.get_project_root()
    except exceptions.ProjectNotInitializedError:
        current_root = None
    model = get_merged_config() if root == current_root else _load_merged_config(root)
    cache = model.cache
    return cache.dir if "dir" in cache.model_fields_set else None


def clear_config_cache() -> None:
    """Clear cached configuration and its project state directory."""
    global _merged_config_cache
    _merged_config_cache = None
    state_dir_mod.clear_state_dir_cache()


@contextlib.contextmanager
def project_bound(root: pathlib.Path) -> Generator[None]:
    """Read the project at ``root`` inside the block: its root (``project.bound_root``) and its
    merged configuration, whatever this process read before. The root and the merged
    configuration read before come back when the block ends, however it ends."""
    global _merged_config_cache
    previous = _merged_config_cache
    with project.bound_root(root):
        _merged_config_cache = None
        try:
            yield
        finally:
            _merged_config_cache = previous


def get_path_value(
    path: tuple[str, ...], files: ConfigFiles | None = None
) -> tuple[Any, models.ConfigSource]:
    """The value at the key path ``path`` and its source: the project file's, else the global
    file's (the merge takes the project file's value over the global file's), else the default.

    Each key is looked up whole, never split at a period.
    Without ``files`` each file is read when the lookup reaches it, so a value the project file
    holds reads no global file. ``files`` are the files a merged listing read once for its model
    and its rows (``read_config_files``), and the lookup of a value they hold reads no file. The
    default ``cache.dir`` still resolves the state directory (``_default_cache_dir``), and a
    ``core.state_dir`` still issues the ignored-value warning, each reading config files of its
    own. A resource or remote name there (a ``path`` of two keys, under ``resources`` or
    ``remotes``) gives the value and the file of the entry the model keeps under the name the
    model gives it (``models.entry_name``, which reads a ``!!binary`` key as its text), whichever
    file holds another key of that name; a name the model keeps no entry under is unknown. A
    global ``core.state_dir`` is reported with source ``global, ignored``.
    """
    if path == ("core", "state_dir"):
        state_dir_mod.report_ignored_global_state_dir()

    if files is not None and len(path) == 2 and path[0] in files.entries:
        name = models.entry_name(path[0], path[1])
        kept = None if name is None else files.entries[path[0]].get(name)
        return (None, models.ConfigSource.UNKNOWN) if kept is None else kept

    project_data = (
        load_config_file(get_local_config_path()) if files is None else files.project_file.data
    )
    local_value = config_files.get_nested(project_data, path)
    if local_value is not config_files.NOT_FOUND:
        return local_value, models.ConfigSource.LOCAL

    global_data = (
        load_config_file(config_files.get_global_config_path())
        if files is None
        else files.global_file.data
    )
    global_value = config_files.get_nested(global_data, path)
    if global_value is not config_files.NOT_FOUND:
        if path == ("core", "state_dir"):
            return global_value, models.ConfigSource.GLOBAL_IGNORED
        return global_value, models.ConfigSource.GLOBAL

    if path == ("cache", "dir"):
        return _default_cache_dir(), models.ConfigSource.DEFAULT
    key = ".".join(path)
    if key in models.CONFIG_KEY_DESCRIPTIONS:
        return models.get_config_default(key), models.ConfigSource.DEFAULT

    return None, models.ConfigSource.UNKNOWN


def get_config_value(key: str) -> tuple[Any, models.ConfigSource]:
    """``get_path_value`` of the dotted key ``key``, split at each period."""
    return get_path_value(tuple(config_files.parse_dotted_key(key)))


def _changes_local_state_dir(key: str, scope: models.ConfigScope) -> bool:
    return key == "core.state_dir" and scope is models.ConfigScope.LOCAL


def set_config_value(
    key: str, value: Any, scope: models.ConfigScope = models.ConfigScope.LOCAL
) -> list[str]:
    """Set a configuration value and return any state-transition notices.

    A global ``core.state_dir`` is refused: it would have no effect.
    """
    if key == "core.state_dir" and scope is models.ConfigScope.GLOBAL:
        raise exceptions.ConfigValidationError(state_dir_mod.global_state_dir_refusal())
    changes_state_dir = _changes_local_state_dir(key, scope)
    old_state_dir: pathlib.Path | None = None
    if changes_state_dir:
        state_dir_mod.validate_state_dir_target(cast("str", value))
        old_state_dir = state_dir_mod.current_state_dir()
    keys = config_files.parse_dotted_key(key)
    with edit_config(scope) as data:
        set_nested(data, keys, value)
    if not changes_state_dir:
        return []
    return state_dir_mod.transition_local_state_dir(old_state_dir)


def unset_config_value(
    key: str, scope: models.ConfigScope = models.ConfigScope.LOCAL
) -> tuple[bool, list[str]]:
    """Remove config value from specified scope.

    Returns whether it was removed, and any state-transition notices.
    """
    keys = config_files.parse_dotted_key(key)
    path = get_config_path(scope)

    if not path.exists():
        return False, []

    changes_state_dir = _changes_local_state_dir(key, scope)
    old_state_dir: pathlib.Path | None = None
    if changes_state_dir:
        old_state_dir = state_dir_mod.current_state_dir()
    lock_path = _config_lock_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            data = _load_config_preserving_structure(path)
            if data is None:
                return False, []

            removed = unset_nested(data, keys)
            if removed:
                _save_config(path, data)
                clear_config_cache()
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    if not removed or not changes_state_dir:
        return removed, []
    return removed, state_dir_mod.transition_local_state_dir(old_state_dir)


def get_checkout_mode_order() -> list[models.CheckoutMode]:
    """Get checkout mode fallback order from merged config."""
    merged = get_merged_config()
    checkout_modes = list(merged.cache.checkout_mode)
    return checkout_modes if checkout_modes else DEFAULT_CHECKOUT_MODE_ORDER.copy()


def get_run_history_retention() -> int:
    """Get run history retention limit from merged config."""
    merged = get_merged_config()
    return merged.core.run_history_retention


def _effective_cache_dir(
    root: pathlib.Path | None = None, state_dir: pathlib.Path | None = None
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Resolve the effective cache without creating state or cache directories.

    ``PIVOT_CACHE_DIR``, then a configured ``cache.dir``, each as given. Unset, the cache is
    ``<state dir>/cache`` of the state directory this record resolved, derived here at each use
    and never stored, so a pipeline loaded after an edit of ``core.state_dir`` keeps its cache
    objects beside its locks. A caller that has ``state_dir_or_default(root)`` passes it.
    """
    root = project.get_project_root() if root is None else root
    configured = os.environ.get("PIVOT_CACHE_DIR", "").strip() or _configured_cache_dir(root)
    if state_dir is None:
        state_dir = state_dir_mod.state_dir_or_default(root)
    fallback_cache_dir = state_dir / "cache"
    if configured is None:
        cache_dir = fallback_cache_dir
    else:
        cache_dir = pathlib.Path(configured)
        if not cache_dir.is_absolute():
            cache_dir = root / cache_dir
    cache_dir = pathlib.Path(os.path.realpath(cache_dir))
    # Both sides of the overlap test are resolved, as the cache is: through a linked state
    # directory a cache inside its stages directory would otherwise slip past the test.
    stages_dir = pathlib.Path(os.path.realpath(state_dir / "stages"))
    cache_name = os.fspath(cache_dir)
    stages_name = os.fspath(stages_dir)
    # Keep POSIX component and anchor boundaries without allocating each path's ancestors.
    if cache_dir.anchor == stages_dir.anchor and (
        cache_name == stages_name
        or cache_name.startswith(os.path.join(stages_name, ""))
        or stages_name.startswith(os.path.join(cache_name, ""))
    ):
        state_dir_mod.report_cache_stage_overlap(cache_dir, stages_dir, fallback_cache_dir)
        cache_dir = pathlib.Path(os.path.realpath(fallback_cache_dir))
    return root, state_dir, cache_dir


def locate_cache_dir(root: pathlib.Path | None = None) -> pathlib.Path:
    """Return the supplied or current project's cache without creating project state."""
    _, _, cache_dir = _effective_cache_dir(root)
    return cache_dir


def _gets_ignore_file(root: pathlib.Path, state_dir: pathlib.Path, cache_dir: pathlib.Path) -> bool:
    """Whether the cache ``cache_dir`` gets its own ignore file: it lies below the project root
    (never the root itself) and is not ``<state dir>/cache``, which the state directory's own
    ignore file covers. Every path is compared resolved, as ``_effective_cache_dir`` resolves the
    cache, so the state directory's cache is ``realpath(state_dir) / "cache"``: a ``cache`` that
    links elsewhere in the project is not covered by the state template, which ignores only the
    directory ``/cache/``."""
    return (
        cache_dir != root
        and cache_dir.is_relative_to(root)
        and cache_dir != pathlib.Path(os.path.realpath(state_dir)) / "cache"
    )


def _create_cache_root(
    root: pathlib.Path, state_dir: pathlib.Path, cache_dir: pathlib.Path
) -> None:
    """Create the missing cache root ``cache_dir`` and give it the cache's own ignore file when
    it gets one (``_gets_ignore_file``).

    The file is written only by the call whose ``mkdir`` created the cache root, so Pivot never
    writes it into a directory it did not make: one that exists, a person's or another process's,
    is left as it is. Writing it is best effort; a cache root this call cannot create is left to
    the caller's own ``mkdir``, which reports why.
    """
    try:
        cache_dir.mkdir(parents=True)
    except OSError:
        return
    if not _gets_ignore_file(root, state_dir, cache_dir):
        return
    gitignore = cache_dir / ".gitignore"
    try:
        state_dir_mod.create_gitignore_if_absent(gitignore, _CACHE_GITIGNORE_CONTENT)
    except OSError as e:
        logger.debug("Could not write the cache's ignore file %s: %s", gitignore, e)


def get_cache_dir() -> pathlib.Path:
    """Return the effective writer-facing cache location, after the configured state directory
    it lies in is created.

    Every writer command calls this before it writes into the cache. It writes nothing into the
    cache: a cache inside the project that has no ignore file (``_gets_ignore_file``; made by
    hand, or by an older Pivot) gets a warning, once per command, naming the directory and the
    line that adds the file (``state_dir.report_cache_without_ignore_file``). Pivot gives the
    file only to a cache root it creates (``make_dirs``). Read-only commands call
    ``locate_cache_dir`` instead.
    """
    root, state_dir, cache_dir = _effective_cache_dir()
    if state_dir != root / ".pivot" and cache_dir.is_relative_to(state_dir):
        state_dir_mod.ensure_state_dir(root)
    if (
        _gets_ignore_file(root, state_dir, cache_dir)
        and os.path.isdir(cache_dir)
        and not os.path.lexists(cache_dir / ".gitignore")
    ):
        state_dir_mod.report_cache_without_ignore_file(cache_dir)
    return cache_dir


def _located_cache_or_none(root: pathlib.Path, state_dir: pathlib.Path) -> pathlib.Path | None:
    """``locate_cache_dir(root)``, or None when the config names no cache this can use: it cannot
    be read or holds a value Pivot refuses (a ``ConfigError``, as are a config that is not UTF-8
    and a ``cache.dir`` that holds a NUL byte), or a path in it cannot be resolved (a
    ``ValueError`` or an ``OSError``). A command that needs the cache reports why where it reads
    the config."""
    try:
        return _effective_cache_dir(root, state_dir)[2]
    except (exceptions.ConfigError, ValueError, OSError):
        return None


def _missing_cache_root(
    root: pathlib.Path, state_dir: pathlib.Path, resolved: pathlib.Path
) -> pathlib.Path | None:
    """The effective cache root when it is missing and ``resolved`` is it or lies inside it.

    Within a record the root is resolved once, and once it is seen to exist no later call
    looks again (``state_dir.recorded_cache_roots``), so a shard below an existing cache costs
    one dictionary lookup and one string comparison more than any other directory.
    """
    recorded = state_dir_mod.recorded_cache_roots()
    known = None if recorded is None else recorded.get(root)
    cache_dir, exists = (_located_cache_or_none(root, state_dir), False) if known is None else known
    missing = None
    if cache_dir is not None and not exists:
        cache_name = os.fspath(cache_dir)
        target = os.fspath(resolved)
        # Component boundaries kept without allocating each path's ancestors.
        if target == cache_name or target.startswith(os.path.join(cache_name, "")):
            exists = os.path.lexists(cache_dir)
            if not exists:
                missing = cache_dir
    if recorded is not None:
        recorded[root] = (cache_dir, exists)
    return missing


def make_dirs(path: str | os.PathLike[str]) -> None:
    """``pathlib.Path(path).mkdir(parents=True, exist_ok=True)`` for every directory Pivot creates
    for state or for the cache, made by name (``_mkdir``).

    When the current project's effective cache root is missing and ``path`` is it or lies inside
    it, the cache root is created first, by itself (``_create_cache_root``): a cache in the
    project then gets its ignore file whichever writer creates it, and a directory below a cache
    root that exists never does. This function does not tell a workspace directory below a
    missing cache root from a cache directory: it creates the root with its file either way. The
    callers keep workspace paths out of it (``refuse_workspace_paths_in_cache``): a pipeline is
    refused, when it is loaded and when a run starts, for a stage output, a pipeline input, or a
    path the instance outputs of a mapped stage can take, each judged by where it stands; and
    ``pivot track``, ``pivot import`` and ``pivot get`` refuse a destination inside the cache. No
    other path is checked: a ``pivot plots show -o`` or ``--tui-log`` path below a missing cache
    root creates that root with its file. A missing directory inside the configured
    state directory is created after that directory, through ``ensure_state_dir``, so it gets its
    ``.gitignore`` before anything is written inside it; that takes only the local
    ``core.state_dir``, so it holds when the rest of the config names no cache
    (``_located_cache_or_none``). Each decision is made on the path the kernel will open
    (``os.path.realpath``), which is how the configured values themselves are resolved
    (``state_dir.resolve_state_dir_value``, ``_effective_cache_dir``), so one destination gets one
    answer however it is spelled: a ``..`` segment, a relative path from a subdirectory of the
    project, or a path through a symbolic link to the project. Outside a project this only
    creates ``path``; a directory that exists skips every lookup.

    A run remembers each directory this makes or finds, by ``os.fspath(path)``, and makes it no
    more (``forget_made_dirs``): each open, create or listing of the run's in one makes it again
    where it finds it missing (``again_in_made_dir``), so it ends as a make here would leave it.
    """
    name = os.fspath(path)
    made = state_dir_mod.recorded_made_dirs()
    if made is not None and name in made:
        return
    if not _is_dir(name):
        try:
            root = project.get_project_root()
            state_dir = state_dir_mod.state_dir_or_default(root)
            resolved = pathlib.Path(os.path.realpath(name))
        except (exceptions.ProjectNotInitializedError, OSError):
            pass
        else:
            cache_dir = _missing_cache_root(root, state_dir, resolved)
            if state_dir != root / ".pivot" and resolved.is_relative_to(state_dir):
                state_dir_mod.ensure_state_dir(root)
            if cache_dir is not None:
                _create_cache_root(root, state_dir, cache_dir)
    _mkdir(name)
    if made is not None:
        made.add(name)


def forget_made_dirs() -> None:
    """Forget every directory ``make_dirs`` remembers, and remember from now on in this
    state-directory record (``state_dir.recorded_made_dirs``): once the run's start is planned,
    inside the ``try`` whose ``finally`` stops remembering (``stop_remembering_made_dirs``), and
    once the outputs of an instance no plan holds are removed
    (``orphans.RemovalWrites.remove_outputs``), which can take one. Each other removal of the run,
    such as a restore's replacement of an output, can take a remembered directory only behind a
    user's link into the output, and each open, create or listing of the run in such a directory
    makes it again where it finds it gone (``again_in_made_dir``). A record that never calls this
    remembers nothing (a worker's stage, a command that runs no stage); outside a record this
    does nothing."""
    state_dir_mod.remember_made_dirs()


def stop_remembering_made_dirs() -> None:
    """Forget every directory ``make_dirs`` remembers, and remember none from now on in this
    state-directory record (``state_dir.stop_remembering_made_dirs``): at the end of every run,
    since only the run forgets what a removal may take (``forget_made_dirs``), so a make after it
    checks the disk. Outside a record this does nothing."""
    state_dir_mod.stop_remembering_made_dirs()


def _make_dirs_again(path: str | os.PathLike[str]) -> None:
    """Forget ``path`` and each remembered directory under it, then make it as ``make_dirs``
    does: for an open, create or listing in ``path`` that found it missing, which another
    process removed after this one made or found it."""
    name = os.fspath(path)
    made = state_dir_mod.recorded_made_dirs()
    if made is not None:
        below = os.path.join(name, "")
        made.difference_update(
            [
                directory
                for directory in tuple(made)
                if directory == name or directory.startswith(below)
            ]
        )
    make_dirs(name)


# How an open, create or listing in a directory that is gone fails: nothing there, a file in its
# place, or a symlink loop in its place, for which make_dirs raises FileExistsError
_GONE_DIRECTORY_ERRNO = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP})


def again_in_made_dir[T](directory: str | os.PathLike[str], operation: Callable[[], T]) -> T:
    """``operation()``, an open, create or listing in ``directory``, which the caller made with
    ``make_dirs`` (or calls it first, as ``operation`` does). Where the run remembers
    ``directory`` (so ``make_dirs`` made nothing) and ``operation`` finds it gone (``ENOENT``,
    ``ENOTDIR``, ``ELOOP``), it is made again (``_make_dirs_again``) and ``operation()`` runs once
    more: the outcome is the one a ``make_dirs`` before the first attempt would give, its error
    included, when another process removed the directory."""
    made = state_dir_mod.recorded_made_dirs()
    if made is None or os.fspath(directory) not in made:
        return operation()
    try:
        return operation()
    except OSError as error:
        if error.errno not in _GONE_DIRECTORY_ERRNO:
            raise
    _make_dirs_again(directory)
    return operation()


def _is_dir(name: str) -> bool:
    """``pathlib.Path(name).is_dir()`` on Python 3.13: False where ``stat`` meets no file
    (``state_dir.NO_FILE_ERRNO``) or the path cannot be encoded, any other error raised."""
    try:
        return stat.S_ISDIR(os.stat(name).st_mode)
    except OSError as error:
        if error.errno not in state_dir_mod.NO_FILE_ERRNO:
            raise
        return False
    except ValueError:
        return False


def _mkdir(name: str) -> None:
    """``pathlib.Path(name).mkdir(parents=True, exist_ok=True)``, its calls made in its order: a
    directory that exists, each lock and state write's case, costs no path object."""
    try:
        os.mkdir(name)
    except FileNotFoundError:
        directory = pathlib.Path(name)
        if directory.parent == directory:
            raise
        directory.parent.mkdir(parents=True, exist_ok=True)
        directory.mkdir(exist_ok=True)
    except OSError:
        # As Path.mkdir: EEXIST is not relied on, an OS can give EACCES or EROFS first
        if not _is_dir(name):
            raise


def refuse_workspace_paths_in_cache(
    paths: Iterable[tuple[str, pathlib.Path]],
    root: pathlib.Path,
    *,
    instances: Iterable[tuple[str, "InstancePlacement"]] = (),
) -> None:
    """Refuse workspace paths that a cache in the project would hide, when that cache gets its
    own ignore file (``_gets_ignore_file``): the ``*`` file would hide them from git, and
    creating one of them would create the cache root around it (``make_dirs``).

    Each of ``paths`` (a stage output, a pipeline input, a ``pivot track``, ``pivot import`` or
    ``pivot get`` destination, with what it is) is refused when it lies inside the cache root.
    Each of ``instances`` (where the instance outputs of a mapped stage are placed,
    ``store.InstancePlacement``, whose instances are not known until a run expands them) is
    refused when the cache root is the placement's ``directory`` or holds it, or lies inside it
    in an entry whose name starts with its ``name_prefix``; a key holds no ``/``, so no instance
    output lies anywhere else. The directory is resolved whole, its own link followed. Each
    other path is judged by where it stands, its own name kept and its parent resolved
    (``_workspace_location``), as the cache is resolved: an output that a symlink checkout made
    a link into the cache stands where it was declared, not where it links. A relative path is
    taken from the project root. A config that names no usable cache refuses nothing here
    (``_located_cache_or_none``).

    Raises:
        exceptions.ConfigError: Naming the cache root and each path it overlaps.
    """
    state_dir = state_dir_mod.state_dir_or_default(root)
    cache_dir = _located_cache_or_none(root, state_dir)
    if cache_dir is None or not _gets_ignore_file(root, state_dir, cache_dir):
        return
    refused = [
        f"  - {what} {path}"
        for what, path in paths
        if _workspace_location(root, path).is_relative_to(cache_dir)
    ]
    for what, placement in instances:
        directory = placement["directory"]
        name_prefix = placement["name_prefix"]
        # Resolved whole, its own link followed: no output sits at an instance directory's own
        # path, and a link there would carry every instance output into the cache.
        located = pathlib.Path(os.path.realpath(root / directory))
        if located.is_relative_to(cache_dir) or (
            cache_dir.is_relative_to(located)
            and cache_dir.relative_to(located).parts[0].startswith(name_prefix)
        ):
            refused.append(
                f"  - {what} {directory.as_posix()}/{name_prefix}<key>{placement['tail']}"
            )
    if refused:
        raise exceptions.ConfigError(
            display.compose(
                "The cache directory {cache_dir} holds paths Pivot reads or writes in the "
                + "workspace:\n{refused}\n"
                + "A cache directory in the project is kept out of git as a whole, so these would "
                + "be hidden too. Give the cache a directory of its own (cache.dir, or "
                + "PIVOT_CACHE_DIR).",
                cache_dir=cache_dir,
                refused=display.join("\n", refused),
            )
        )


def _workspace_location(root: pathlib.Path, path: pathlib.Path) -> pathlib.Path:
    """Where the workspace path ``path`` (relative paths from ``root``) stands: its parent
    resolved and its own name kept, as ``cache._restore_target_token`` names a restore target,
    so a link the path itself is (a symlink checkout's output) is not followed. A last component
    ``..`` is resolved with the rest, since it names no entry of its own."""
    full = root / path
    if full.name == "..":
        return pathlib.Path(os.path.realpath(full))
    return pathlib.Path(os.path.realpath(full.parent)) / full.name


def register_cache_use() -> None:
    """Register this project in a naming unit before a command links cache objects.

    `checkout` and `pull` restore workspace links from records already on disk, outside the
    naming units that publish objects; they call this first, so a collection reads those
    records. (`repro` and `run` register once in the engine, before any stage runs or restores.)
    Read-only commands never call it. It creates neither the cache nor the state directory: a
    cache that does not exist holds nothing to collect, and a state directory that cannot be
    written gives an entry without a project id, which a collection refuses.
    """
    from pivot.storage import naming

    try:
        root = project.get_project_root()
    except exceptions.ProjectNotInitializedError:
        return
    naming.register_use(locate_cache_dir(), root, locate_state_dir())


def locate_state_dir() -> pathlib.Path:
    """Return the current project's configured state directory without creating it.

    The merged config is loaded first, so an invalid config fails here with its own message.
    A reader that opens the state database still creates the directory there (``StateDB``).
    """
    get_merged_config()
    return state_dir_mod.locate_state_dir(project.get_project_root())


def get_state_dir() -> pathlib.Path:
    """``locate_state_dir``, created when absent, for a command that writes state."""
    get_merged_config()
    return state_dir_mod.ensure_state_dir(project.get_project_root())


def project_state_dir(root: pathlib.Path) -> pathlib.Path:
    """Return ``root``'s state directory through the shared state-directory resolver.

    This compatibility helper is for a collector reading another project's records. It creates
    nothing, and resolves the project's own ``core.state_dir`` rather than this process's
    configuration.
    """
    return state_dir_mod.locate_state_dir(root)


def get_max_workers() -> int:
    """Get max workers from merged config."""
    merged = get_merged_config()
    return merged.core.max_workers


def get_watch_undeclared() -> bool:
    """Whether Pivot records what each stage uses without declaring it, and runs the stage again
    when that changed (``core.watch_undeclared``)."""
    return get_merged_config().core.watch_undeclared


def get_excused() -> dict[str, str]:
    """The variables, and the files outside the project by absolute path, whose change runs no
    stage again under ``core.watch_undeclared``, each with the reason (``excused``)."""
    return dict(get_merged_config().excused)


def get_keyed_index_distributions() -> frozenset[str]:
    """The PEP 503 names whose package-index installs get installed-file keys."""
    return frozenset(get_merged_config().core.keyed_index_distributions)


def get_resource_capacities() -> dict[str, int]:
    """Get configured scheduler resource capacities."""
    return dict(get_merged_config().resources)


def get_remote_jobs() -> int:
    """Get remote transfer parallel jobs from merged config."""
    merged = get_merged_config()
    return merged.remote.jobs


def get_remote_retries() -> int:
    """Get remote transfer retry count from merged config."""
    merged = get_merged_config()
    return merged.remote.retries


def get_remote_connect_timeout() -> int:
    """Get remote transfer connection timeout from merged config."""
    merged = get_merged_config()
    return merged.remote.connect_timeout


def get_remote_run_cache() -> bool:
    """Whether commands read and send run-cache rows when no flag says (``remote.run_cache``)."""
    merged = get_merged_config()
    return merged.remote.run_cache


def get_remote_push_on_repro() -> bool:
    """Whether `pivot repro` pushes each stage it finishes when no flag says
    (``remote.push_on_repro``)."""
    merged = get_merged_config()
    return merged.remote.push_on_repro


def get_watch_debounce() -> int:
    """Get watch mode debounce delay in milliseconds from merged config."""
    merged = get_merged_config()
    return merged.watch.debounce


def get_display_precision() -> int:
    """Get display precision for floating point numbers from merged config."""
    merged = get_merged_config()
    return merged.display.precision


def get_diff_max_rows() -> int:
    """Get max rows for data diff operations from merged config."""
    merged = get_merged_config()
    return merged.diff.max_rows
