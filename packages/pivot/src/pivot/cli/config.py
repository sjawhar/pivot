import collections.abc
import pathlib
from typing import Any, cast

import click
import ruamel.yaml.comments

from pivot import config, config_files, display, exceptions, project
from pivot import state_dir as state_dir_mod
from pivot.cli import completion
from pivot.cli import decorators as cli_decorators
from pivot.remote import config as remote_config

# The key path of `core.state_dir` in a config file.
_STATE_DIR_PATH = ("core", "state_dir")


def _value_for_display(value: Any, originals: dict[int, tuple[Any, Any]]) -> Any:
    """A whole displayed value by kind when its text writes one list or mapping more than once
    (``display.holds_a_container_twice`` with ``as_shown``: through its values and items and each
    key that shows in full), else itself.

    A scoped read's copy is judged by its original (``originals``, from ``_keys_as_text``): the
    copy keeps a ``!!pairs`` pair's value as the file read it, so a list or mapping held both
    there and through mappings and lists is two objects in the copy and one in the original."""
    judged = originals[id(value)][1] if id(value) in originals else value
    if display.holds_a_container_twice(judged, as_shown=True):
        return display.remote_value_kind(value)
    return value


def _format_value(value: Any) -> str:
    """Format a config value for display: None (no value) as ``(not set)``, a list as its items'
    ``_plain_text`` joined by ``, ``, any other value as its ``_plain_text``; then control
    characters escaped and URL credentials hidden."""
    if value is None:
        return "(not set)"
    if isinstance(value, list):
        items = cast("list[Any]", value)
        text = ", ".join(_plain_text(item) for item in items)
    else:
        text = _plain_text(value)
    return display.safe_line(text)


def _plain_text(value: Any) -> str:
    """A mapping, list, tuple (a ``!!pairs`` pair) or set as ``display.config_value_repr``
    writes it (each key, set member and pair key through the config key rule); any other
    value's ``str()``, with an anchored boolean shown as a boolean."""
    if isinstance(value, (dict, list, tuple, collections.abc.Set)):
        return display.config_value_repr(cast("object", value))
    return str(display.config_scalar_for_display(value))


def _json_scalar_key(key: object) -> str | None:
    """A null, boolean, integer or float key as JSON writes it as a key; None for another key."""
    if key is None or isinstance(key, (int, float)):
        return display.to_json(display.config_scalar_for_display(key)).strip('"')
    return None


def _json_key_text(key: object) -> str:
    """A mapping key's text before the ``:<n>`` rule, through ``display.redact_config_key``: a
    text key as it is, a null, boolean, integer or float key as JSON writes it as a key, any
    other key as the plain form shows it. A doubled key shows by kind, unquoted."""
    if (kind := display.config_key_kind(key)) is not None:
        return kind
    if isinstance(key, str):
        text = key
    else:
        text = _json_scalar_key(key)
        if text is None:
            text = _format_value(key)
    return display.redact_config_key(text)


def _json_entries(texts: list[tuple[str, object, Any]]) -> list[tuple[str, object, Any]]:
    """Each entry of a mapping, given in order in ``texts`` as (its key's text, the key, the
    value), as (the key JSON writes, the key, the value).

    A key's text is ``_json_key_text``'s. A text key equal to its text is written as it is. Any
    other key (a text key ``display.redact_config_key`` changes, or a key that is not text) is
    written as its text, or, when a text key written as it is or a key already written holds
    that text, as the text followed by ``:<n>``: the smallest ``n`` from 1 that gives a key none
    of them holds.
    """
    # Each entry's text, and whether it is a text key written as it is: such a key holds its
    # text wherever it stands in the mapping
    marked = [
        (text, isinstance(key, str) and text == key, key, value) for text, key, value in texts
    ]
    taken = {text for text, as_written, _, _ in marked if as_written}
    # Per text, where its last search stopped: every `n` below it is taken, and a key once taken
    # stays taken, so the next search for that text starts there and the work stays linear.
    next_number = dict[str, int]()
    entries = list[tuple[str, object, Any]]()
    for base, as_written, key, value in marked:
        if as_written:
            entries.append((base, key, value))
            continue
        shown, number = base, next_number.get(base, 1)
        while shown in taken:
            shown = f"{base}:{number}"
            number += 1
        next_number[base] = number
        taken.add(shown)
        entries.append((shown, key, value))
    return entries


def _scoped_config(
    path: pathlib.Path,
) -> tuple[dict[str, Any], dict[int, int], dict[int, tuple[Any, Any]]]:
    """The config file at ``path`` as ``--local`` and ``--global`` read it: every key under a tag
    (a ``TaggedScalar``) of every mapping reached through mappings and lists, as its text,
    unhidden (a key is hidden where it is shown). A tagged key whose text its mapping already
    holds keeps its object, so no entry is lost; it shows as that text, and
    ``config_files.key_text`` matches it by it. Also the line from 1 where each mapping and list
    of it starts in the file, and each read mapping and list with its original, by the ``id`` of
    the read one (``_keys_as_text``)."""
    lines = dict[int, int]()
    originals = dict[int, tuple[Any, Any]]()
    data = _keys_as_text(config.load_config_file(path), lines, originals)
    return cast("dict[str, Any]", data), lines, originals


def _keys_as_text(value: Any, lines: dict[int, int], originals: dict[int, tuple[Any, Any]]) -> Any:
    """``value`` with the keys of each mapping reached through mappings and lists as
    ``_scoped_config`` reads them; any other value, a ``!!pairs`` pair's tuple included, as it is.

    The walk keeps a stack of its own, so a file's mappings and lists, nested to any depth, never
    pass Python's recursion limit. It reads each mapping and list once, by the ``id`` of the
    original: one that several keys share through aliases gets one copy, shared as the original
    is, so the read stays linear in the file's size however many aliases name one node. The walk
    ends, as ``config_files.parse_yaml`` refuses a mapping or list that holds itself. ``lines``
    gets the line where each original starts (``config_files.value_line``), and ``originals`` the
    copy with its original, by the ``id`` of the copy: holding both keeps each recorded ``id``
    that of its object while the map lives."""
    copies = dict[int, Any]()
    pending = list[tuple[Any, Any]]()
    read = _empty_copy(value, copies, lines, originals, pending)
    while pending:
        original, copy = pending.pop()
        if isinstance(original, list):
            items = cast("list[Any]", original)
            cast("list[Any]", copy).extend(
                _empty_copy(item, copies, lines, originals, pending) for item in items
            )
            continue
        mapping = cast("dict[object, Any]", original)
        held = {key for key in mapping if isinstance(key, str)}
        for key, item in mapping.items():
            as_text = isinstance(key, ruamel.yaml.comments.TaggedScalar) and str(key) not in held
            if as_text:
                held.add(str(key))
            copied = _empty_copy(item, copies, lines, originals, pending)
            cast("dict[object, Any]", copy)[str(key) if as_text else key] = copied
    return read


def _empty_copy(
    value: Any,
    copies: dict[int, Any],
    lines: dict[int, int],
    originals: dict[int, tuple[Any, Any]],
    pending: list[tuple[Any, Any]],
) -> Any:
    if not isinstance(value, (dict, list)):
        return value
    original = cast("dict[object, Any] | list[Any]", value)
    if id(original) in copies:
        return copies[id(original)]
    copy = list[Any]() if isinstance(original, list) else dict[object, Any]()
    copies[id(original)] = copy
    lines[id(copy)] = config_files.value_line(original)
    originals[id(copy)] = (copy, original)
    pending.append((original, copy))
    return copy


def _merged_value_file(source: config.ConfigSource) -> pathlib.Path | None:
    """The config file a value ``config.get_config_value`` gives with ``source`` comes from;
    None for a default, which no file holds."""
    match source:
        case config.ConfigSource.LOCAL:
            return config.get_local_config_path()
        case config.ConfigSource.GLOBAL | config.ConfigSource.GLOBAL_IGNORED:
            return config_files.get_global_config_path()
        case _:
            return None


def _starts_at_state_dir(path: tuple[Any, ...]) -> bool:
    """Whether the key path ``path`` starts with ``core.state_dir``, each key matched by its
    text (``config_files.key_text``)."""
    return tuple(config_files.key_text(key) for key in path[:2]) == _STATE_DIR_PATH


def _json_value(value: Any) -> Any:
    """``value`` for JSON: text with URL credentials hidden; null, booleans, numbers, lists and
    mappings (keys from ``_json_entries``) as JSON; a ``!!pairs`` pair, a (key, value) tuple, as
    a two-item array of its key's ``_json_key_text``, never numbered, as pairs may repeat a key,
    and its value for JSON; any other value as the plain form's text."""
    value = display.config_scalar_for_display(value)
    if isinstance(value, str):
        return display.redact_url_credentials(value)
    if value is None or isinstance(value, (int, float)):
        return value
    if isinstance(value, list):
        items = cast("list[Any]", value)
        return [_json_value(item) for item in items]
    if isinstance(value, dict):
        mapping = cast("dict[object, Any]", value)
        entries = _json_entries([(_json_key_text(key), key, item) for key, item in mapping.items()])
        return {shown: _json_value(item) for shown, _, item in entries}
    if isinstance(value, tuple):
        key, item = cast("tuple[object, object]", value)
        return [_json_key_text(key), _json_value(item)]
    return _format_value(value)


def _json_listed_value(key: object, value: Any, originals: dict[int, tuple[Any, Any]]) -> Any:
    """``value``, the value of ``key``, for a JSON listing: a mapping the listing expands
    (``_listing_expands``) as an object of its entries, any other value judged alone as a plain
    row judges it (``_value_for_display``)."""
    if not _listing_expands(key, value):
        return _json_value(_value_for_display(value, originals))
    mapping = cast("dict[object, Any]", value)
    entries = _json_entries([(_json_key_text(name), name, item) for name, item in mapping.items()])
    return {shown: _json_listed_value(name, item, originals) for shown, name, item in entries}


def _redact_remote_value(value: Any) -> Any:
    """Mask a raw remote value without changing whether the stored config can be read."""
    if isinstance(value, (list, dict, collections.abc.Set)):
        return display.remote_value_kind(
            cast("list[Any] | dict[Any, Any] | collections.abc.Set[Any]", value)
        )
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="surrogateescape")
    elif isinstance(value, (str, ruamel.yaml.comments.TaggedScalar)):
        text = str(value)
    else:
        return value

    try:
        remote_config.validate_remote_url(text)
    except exceptions.InvalidRemoteURLError:
        text = display.redact_remote_url(text)
        if isinstance(value, bytes):
            return text.encode()
        return text

    return value


def _redact_default_remote(value: object) -> str | None:
    """Show a `default_remote` value as one value: text as `display.redact_remote_name` gives
    it, any other value by its kind alone (`display.remote_value_kind`), and None (absent) as
    None."""
    if value is None:
        return None
    if isinstance(value, str):
        return display.redact_remote_name(value)
    return display.remote_value_kind(value)


def _redact_remotes(value: Any, *, raw_listing: bool) -> Any:
    """Prepare remote JSON, numbering unsafe names only when listing a raw file.

    Each name becomes text: an integer, a float, a boolean or null as `display.to_json` writes
    it as a key; any other name as the text form shows it, after the remote name rule. A name
    whose text an earlier entry already holds shows as `***:<n>`, its place among the entries,
    so every entry keeps a key of its own.
    """
    if not isinstance(value, dict):
        return _json_value(_redact_remote_value(value))
    remotes = cast("dict[object, Any]", value)
    shown = dict[str, Any]()
    for position, (name, url) in enumerate(remotes.items(), start=1):
        key = _json_scalar_key(name)
        if key is None:
            key = display.redact_remote_name(name, position=position if raw_listing else None)
        if key in shown:
            key = display.remote_name_placeholder(position)
        shown[key] = _json_value(_redact_remote_value(url))
    return shown


def _listing_expands(key: object, value: object) -> bool:
    return isinstance(value, dict) and config_files.key_text(key) != "remotes"


def _listing_expands_a_mapping_twice(key: object, value: object) -> bool:
    """Whether a listing of ``value``, the value of ``key``, expands one mapping more than once
    (``_listing_expands``), as aliases share one. The walk keeps a stack of its own and reads each
    mapping once, stopping at the first met again, so it takes time that grows with the file and
    cannot pass Python's recursion limit."""
    seen = set[int]()
    pending: list[tuple[object, object]] = [(key, value)]
    while pending:
        name, item = pending.pop()
        if not _listing_expands(name, item):
            continue
        if id(item) in seen:
            return True
        seen.add(id(item))
        pending += cast("dict[object, object]", item).items()
    return False


def _listing_has_state_dir_row(data: dict[str, Any]) -> bool:
    """Whether the original listing has a ``core.state_dir``-prefixed row, without rendering it.

    Empty mapping-only branches contribute no rows. Both walks memoize mappings by identity,
    so aliases do not multiply the work and the walk never uses Python's call stack.
    """
    seen_cores = set[int]()
    pending = list[tuple[object, object]]()
    for key, core in data.items():
        if (
            config_files.key_text(key) != _STATE_DIR_PATH[0]
            or not _listing_expands(key, core)
            or id(core) in seen_cores
        ):
            continue
        seen_cores.add(id(core))
        pending.extend(
            (name, item)
            for name, item in cast("dict[object, object]", core).items()
            if _starts_at_state_dir((key, name))
        )

    seen = set[int]()
    while pending:
        key, value = pending.pop()
        if not _listing_expands(key, value):
            return True
        if id(value) in seen:
            continue
        seen.add(id(value))
        pending += cast("dict[object, object]", value).items()
    return False


def _flatten_config(data: dict[str, Any], path: tuple[Any, ...] = ()) -> dict[tuple[Any, ...], Any]:
    """Flatten a nested config dict to the key path of each value, as the file nests them,
    expanding each mapping a listing expands (``_listing_expands``).

    A segment keeps the value YAML read: a mapping key can be an integer, a boolean, null, a date
    or a complex key, and the path stays a tuple so a row still says which entry it comes from.
    `_render_key` renders each segment for display.
    """
    result = dict[tuple[Any, ...], Any]()
    for key, value in data.items():
        full_path = (*path, key)
        if _listing_expands(key, value):
            nested = cast("dict[str, Any]", value)
            result.update(_flatten_config(nested, full_path))
        else:
            result[full_path] = value
    return result


def _render_key(path: tuple[Any, ...]) -> str:
    """Render a key path as the dotted key a reader sees: each segment as text, through
    ``display.redact_config_key``; a doubled key by its kind, without expanding its aliases."""
    return ".".join(
        display.config_key_kind(segment)
        or display.redact_config_key(str(display.config_scalar_for_display(segment)))
        for segment in path
    )


def _redact_key(key: str) -> str:
    """A dotted key a person typed as an error shows it: an unsafe remote name masked, then the
    whole text through ``display.redact_config_key``."""
    if key.startswith("remotes."):
        name = key[len("remotes.") :]
        key = f"remotes.{display.redact_remote_name(name)}"
    return display.redact_config_key(key)


@click.group()
def config_cmd() -> None:
    """View and modify Pivot configuration."""


@config_cmd.command("list")
@click.option("--global", "use_global", is_flag=True, help="Show only global config")
@click.option("--local", "use_local", is_flag=True, help="Show only local config")
@click.option("--json", "output_json", is_flag=True, help="Output as JSON")
@cli_decorators.with_error_handling
def config_list(use_global: bool, use_local: bool, output_json: bool) -> None:
    """Display all configuration values."""
    data: dict[str, Any]
    # The file a scoped listing reads, the line where each of its mappings and lists starts, and
    # each with its original; the merged listing reads the validated model
    file: pathlib.Path | None = None
    lines = dict[int, int]()
    originals = dict[int, tuple[Any, Any]]()
    # The merged listing's one read of each config file, for its model and each row's value and
    # label; the state directory's resolution and notices read the files on their own
    files: config.ConfigFiles | None = None
    if use_global:
        file = config_files.get_global_config_path()
        data, lines, originals = _scoped_config(file)
    elif use_local:
        file = config.get_local_config_path()
        data, lines, originals = _scoped_config(file)
    else:
        files = config.read_config_files()
        data = config.merged_config(files.global_file, files.project_file).model_dump()
        # As `config get cache.dir` shows it: an unset value is this invocation's
        # `<state dir>/cache`, which the merged config does not hold.
        data["cache"]["dir"], _ = config.get_path_value(("cache", "dir"), files)

    # Remember original state-directory rows that abbreviation can hide.
    has_global_state_dir_row = use_global and not output_json and _listing_has_state_dir_row(data)

    # The line where each top-level entry's value starts, in entry order: the loop below can
    # replace a value with text that starts at no line, and a later walk of the entry, its key's
    # included, is still refused at the line of the value the file holds.
    entry_lines = [lines.get(id(value), 1) for value in data.values()]
    # Masked as one value before the listing flattens it, so no key of a `default_remote` mapping
    # becomes part of a shown key; a scoped read's tagged twin of the key (`key_text`) too.
    for name in data:
        if config_files.key_text(name) == "default_remote":
            data[name] = _redact_default_remote(data[name])
        elif _listing_expands_a_mapping_twice(name, data[name]):
            # Listings expand mappings into rows, but each list/other leaf is displayed alone.
            # Stop repeated mapping branches before flattening can multiply those rows.
            data[name] = display.remote_value_kind(data[name])

    if output_json:
        # Encode each top-level entry alone: its key's text, the value conversion and the JSON
        # encoder walk it, and each can pass Python's recursion limit. Keep the line of that
        # entry's value for each failure, then join the entries without walking them again.
        texts = list[tuple[str, object, Any]]()
        for (key, value), line in zip(data.items(), entry_lines, strict=True):
            with config_files.refusing_too_deep(file, line):
                texts.append((_json_key_text(key), key, value))
        shown = list[str]()
        for (written, key, value), line in zip(_json_entries(texts), entry_lines, strict=True):
            with config_files.refusing_too_deep(file, line):
                converted = (
                    _redact_remotes(value, raw_listing=files is None)
                    if config_files.key_text(key) == "remotes"
                    else _json_listed_value(key, value, originals)
                )
                entry = display.to_json({written: converted}, indent=2)
            # The single-entry document's outer "{\n" and "\n}" belong to the full document.
            shown.append(entry[2:-2])
        click.echo("{\n" + ",\n".join(shown) + "\n}" if shown else "{}")
        return

    # Each row as (the key text it shows, its key path, its value): the flattening of a top-level
    # entry and the rendering of each of its key paths walk it, and either can pass Python's
    # recursion limit, refused at the line where that entry's value starts.
    flat = list[tuple[str, tuple[Any, ...], Any]]()
    for (key, value), line in zip(data.items(), entry_lines, strict=True):
        with config_files.refusing_too_deep(file, line):
            flat += [
                (_render_key(path), path, item)
                for path, item in _flatten_config({key: value}).items()
            ]

    if not flat:
        click.echo("No configuration set")
        return

    # A scoped listing (`--global`, `--local`) reads one file unvalidated: it labels every row
    # with that file and numbers a masked remote name by its place there. The merged listing
    # (`files`, its one read of each file) has passed the model, which refuses such a name; it
    # labels each row with the file in effect for the row's key path and marks a value the state
    # directory cannot use.
    scope_source = config.ConfigSource.GLOBAL if use_global else config.ConfigSource.LOCAL
    # Visible state-directory rows keep their warning before a later value-format refusal.
    has_visible_global_state_dir_row = use_global and any(
        _starts_at_state_dir(path) for _, path, _ in flat
    )
    # Inside a project, every visible global state-directory row keeps its ignored-source label.
    global_state_dir_ignored = (
        has_visible_global_state_dir_row and state_dir_mod.report_ignored_global_state_dir()
    )
    # Rows sort by the key text they show, so their order tells nothing of a hidden part, and
    # rows that show one text keep their file order (the sort is stable). Each is written before
    # any is printed, so a key or value too deep to show leaves no row printed.
    rows = list[str]()
    for key, path, value in sorted(flat, key=lambda row: row[0]):
        if key == "remotes" and isinstance(value, dict):
            # YAML can read a remote's key as an integer, a boolean, null, a date or a complex key;
            # the row renders it as text, as `_render_key` renders every other segment, and the
            # remote name rule hides it in place of the config key rule. A complex key nested too
            # deep to render is refused at the line where the `remotes` value starts.
            remotes_dict = cast("dict[object, Any]", value)
            for position, (remote_name, remote_url) in enumerate(remotes_dict.items(), start=1):
                if files is not None:
                    # The model accepts only text remote names; the label names the file of the
                    # entry the model keeps under the name
                    _, source = config.get_path_value(("remotes", cast("str", remote_name)), files)
                else:
                    source = scope_source
                with config_files.refusing_too_deep(file, lines.get(id(remotes_dict), 1)):
                    name = display.redact_remote_name(
                        remote_name, position=position if files is None else None
                    )
                shown_value = _format_value(_redact_remote_value(remote_url))
                rows.append(f"remotes.{name} = {shown_value} ({source})")
        else:
            value_file = file
            if files is not None:
                # The source lookup reads the key path unhidden; the merged listing's path holds
                # the model's resource names, labeled with the file of the entry the model keeps
                configured_value, source = config.get_path_value(path, files)
                if source == config.ConfigSource.GLOBAL_IGNORED:
                    value = configured_value
                    value_file = config_files.get_global_config_path()
            else:
                source = scope_source
                if global_state_dir_ignored and _starts_at_state_dir(path):
                    source = config.ConfigSource.GLOBAL_IGNORED
            if key == "remotes":
                value = _redact_remote_value(value)
            with config_files.refusing_too_deep(
                value_file, lines.get(id(value), config_files.value_line(value))
            ):
                shown_value = _format_value(_value_for_display(value, originals))
            row = f"{display.escape_control(key)} = {shown_value} ({source})"
            if (
                files is not None
                and key == "core.state_dir"
                and not state_dir_mod.is_valid_state_dir_value(value)
            ):
                row += " invalid: core.state_dir must be a path"
            rows.append(row)
    # Only a warning recovered from hidden rows waits for every output row to format.
    if has_global_state_dir_row and not has_visible_global_state_dir_row:
        state_dir_mod.report_ignored_global_state_dir()
    for row in rows:
        click.echo(row)


def _get_nested_value(data: dict[str, Any], key: str) -> Any:
    """The value at the dotted key ``key`` in ``data`` as ``_find_value`` finds it; None when no
    key path leads to it."""
    found = _find_value(data, config_files.parse_dotted_key(key))
    return None if found is config_files.NOT_FOUND else found


def _find_value(value: Any, parts: list[str]) -> Any:
    """The value at the key path ``parts`` below ``value``, or ``config_files.NOT_FOUND``.

    Each part is tried against each key of its mapping whose text it is: the text key first,
    then each tagged key whose text (``config_files.key_text``) it is, in file order. The first
    whose value holds the rest of the path wins, so a part missing below one key sends the
    search to the next; a null value is a value found.
    """
    if not parts:
        return value
    if not isinstance(value, dict):
        return config_files.NOT_FOUND
    mapping = cast("dict[object, Any]", value)
    part, rest = parts[0], parts[1:]
    candidates = [mapping[part]] if part in mapping else []
    candidates += [
        item
        for name, item in mapping.items()
        if not isinstance(name, str) and config_files.key_text(name) == part
    ]
    for candidate in candidates:
        found = _find_value(candidate, rest)
        if found is not config_files.NOT_FOUND:
            return found
    return config_files.NOT_FOUND


@config_cmd.command("get")
@click.argument("key", shell_complete=completion.complete_config_keys)
@click.option("--global", "use_global", is_flag=True, help="Get from global config only")
@click.option("--local", "use_local", is_flag=True, help="Get from local config only")
@click.option("--json", "output_json", is_flag=True, help="Output as JSON")
@cli_decorators.with_error_handling
def config_get(key: str, use_global: bool, use_local: bool, output_json: bool) -> None:
    """Get a configuration value by dotted key."""
    if use_global and use_local:
        raise click.ClickException("Cannot use both --global and --local")

    if not config.is_valid_key(key):
        raise click.ClickException(f"Unknown config key: '{_redact_key(key)}'")

    file: pathlib.Path | None
    # A scoped read's mappings and lists with their originals; a merged read gives the file's own
    originals = dict[int, tuple[Any, Any]]()
    if use_global:
        file = config_files.get_global_config_path()
        data, lines, originals = _scoped_config(file)
        value = _get_nested_value(data, key)
        line = lines.get(id(value), 1)
        source = config.ConfigScope.GLOBAL
        # Outside a project nothing ignores the value. An unreadable local config only drops
        # the warning: labeling a global value never needs the local file.
        global_state_dir = key == "core.state_dir" and value is not None
        if global_state_dir and state_dir_mod.report_ignored_global_state_dir():
            source = config.ConfigSource.GLOBAL_IGNORED
    elif use_local:
        file = config.get_local_config_path()
        data, lines, originals = _scoped_config(file)
        value = _get_nested_value(data, key)
        line = lines.get(id(value), 1)
        source = config.ConfigScope.LOCAL
    else:
        value, source = config.get_config_value(key)
        file = _merged_value_file(source)
        line = config_files.value_line(value)

    if key.startswith("remotes."):
        value = _redact_remote_value(value)
    elif key == "default_remote":
        value = _redact_default_remote(value)
    with config_files.refusing_too_deep(file, line):
        value = _value_for_display(value, originals)
        if output_json:
            text = display.to_json({"key": key, "value": _json_value(value), "source": str(source)})
        else:
            text = f"{key} = {_format_value(value)} ({source})"
    click.echo(text)


@config_cmd.command("set")
@click.argument("key", shell_complete=completion.complete_config_keys)
@click.argument("value")
@click.option("--global", "use_global", is_flag=True, help="Set in global config")
@cli_decorators.with_error_handling
def config_set(key: str, value: str, use_global: bool) -> None:
    """Set a configuration value."""
    try:
        validated = config.validate_config_value(key, value, root=project.project_root_if_any())
    except exceptions.ConfigValidationError as e:
        raise click.ClickException(display.text_of(e)) from e

    scope = config.ConfigScope.GLOBAL if use_global else config.ConfigScope.LOCAL
    try:
        notices = config.set_config_value(key, validated, scope)
    except exceptions.ConfigValidationError as e:
        raise click.ClickException(display.text_of(e)) from e
    for notice in notices:
        click.echo(display.terminal_message(notice))
    shown = _redact_default_remote(validated) if key == "default_remote" else validated
    click.echo(f"Set {key} = {_format_value(shown)} in {scope} config")


@config_cmd.command("unset")
@click.argument("key", shell_complete=completion.complete_config_keys)
@click.option("--global", "use_global", is_flag=True, help="Unset from global config")
@cli_decorators.with_error_handling
def config_unset(key: str, use_global: bool) -> None:
    """Remove a configuration value (reverts to default or inherited value)."""
    if not config.is_valid_key(key):
        raise click.ClickException(f"Unknown config key: '{_redact_key(key)}'")

    scope = config.ConfigScope.GLOBAL if use_global else config.ConfigScope.LOCAL
    removed, notices = config.unset_config_value(key, scope)
    for notice in notices:
        click.echo(display.terminal_message(notice))

    if removed:
        click.echo(f"Removed {key} from {scope} config")
    else:
        click.echo(f"Key {key} not set in {scope} config")
