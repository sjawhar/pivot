import collections.abc
from typing import Any, cast

import click
import ruamel.yaml.comments

from pivot import config, config_files, display, exceptions
from pivot import state_dir as state_dir_mod
from pivot.cli import completion
from pivot.cli import decorators as cli_decorators
from pivot.remote import config as remote_config

# The key path of `core.state_dir` in a config file.
_STATE_DIR_PATH = ("core", "state_dir")


def _format_value(value: Any) -> str:
    """Format a config value for display: URL credentials hidden, control characters escaped."""
    if value is None:
        return "(not set)"
    if isinstance(value, list):
        items = cast("list[Any]", value)
        text = ", ".join(str(v) for v in items)
    else:
        text = str(value)
    return display.redact_url_credentials(display.escape_control(text))


def _redact(value: Any) -> Any:
    """Redact text for JSON, formatting bytes and tagged scalars as ordinary text output does."""
    if isinstance(value, str):
        return display.redact_url_credentials(value)
    if isinstance(value, (bytes, ruamel.yaml.comments.TaggedScalar)):
        return _format_value(value)
    if isinstance(value, dict):
        mapping = cast("dict[Any, Any]", value)
        return {key: _redact(item) for key, item in mapping.items()}
    if isinstance(value, list):
        items = cast("list[Any]", value)
        return [_redact(item) for item in items]
    return value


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
        return _redact(_redact_remote_value(value))
    remotes = cast("dict[object, Any]", value)
    shown = dict[str, Any]()
    for position, (name, url) in enumerate(remotes.items(), start=1):
        if name is None or isinstance(name, (int, float)):
            key = display.to_json(name).strip('"')
        else:
            key = display.redact_remote_name(str(name), position=position if raw_listing else None)
        if key in shown:
            key = display.remote_name_placeholder(position)
        shown[key] = _redact(_redact_remote_value(url))
    return shown


def _flatten_config(data: dict[str, Any], path: tuple[Any, ...] = ()) -> dict[tuple[Any, ...], Any]:
    """Flatten a nested config dict to the key path of each value, as the file nests them.

    A segment keeps the value YAML read: a mapping key can be an integer, a boolean, null, a date
    or a complex key, and the path stays a tuple so a row still says which entry it comes from.
    `_render_key` renders each segment for display.
    """
    result = dict[tuple[Any, ...], Any]()
    for key, value in data.items():
        full_path = (*path, key)
        if isinstance(value, dict) and key != "remotes":
            nested = cast("dict[str, Any]", value)
            result.update(_flatten_config(nested, full_path))
        else:
            result[full_path] = value
    return result


def _render_key(path: tuple[Any, ...]) -> str:
    """Render a key path as the dotted key a reader sees, segment by segment."""
    return ".".join(str(segment) for segment in path)


def _redact_key(key: str) -> str:
    """Mask an unsafe remote name in a displayed config key without changing the key itself."""
    if key.startswith("remotes."):
        name = key[len("remotes.") :]
        return f"remotes.{display.redact_remote_name(name)}"
    return key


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
    if use_global:
        data = config.load_config_file(config_files.get_global_config_path())
    elif use_local:
        data = config.load_config_file(config.get_local_config_path())
    else:
        merged = config.get_merged_config()
        data = merged.model_dump()
        # As `config get cache.dir` shows it: an unset value is this invocation's
        # `<state dir>/cache`, which the process-wide merged config does not hold.
        data["cache"]["dir"], _ = config.get_config_value("cache.dir")

    # Masked as one value before the listing flattens it, so no key of a `default_remote` mapping
    # becomes part of a shown key. A key matches by its text, as its row shows it: a raw file's
    # YAML-tagged key (`!!str default_remote`) shows as `default_remote` but is not equal to it.
    for key, value in data.items():
        if str(key) == "default_remote":
            data[key] = _redact_default_remote(value)

    if output_json:
        shown = {
            key: (
                _redact_remotes(value, raw_listing=use_global or use_local)
                if key == "remotes"
                else _redact(value)
            )
            for key, value in data.items()
        }
        click.echo(display.to_json(shown, indent=2))
        return

    flat = _flatten_config(data)

    if not flat:
        click.echo("No configuration set")
        return

    # A scoped listing (`--global`, `--local`) reads one file unvalidated, so it numbers a masked
    # remote name by its place in that file; the merged listing has passed the model, which
    # refuses such a name, and marks a value the state directory cannot use.
    merged_listing = not (use_global or use_local)
    # Inside a project, every `--global` row that comes from the file's `core.state_dir` entry,
    # whatever that value's type, is ignored: a mapping there flattens to several rows.
    global_state_dir_ignored = (
        use_global
        and any(path[:2] == _STATE_DIR_PATH for path in flat)
        and state_dir_mod.report_ignored_global_state_dir()
    )
    for path in sorted(flat, key=_render_key):
        key = _render_key(path)
        value = flat[path]
        if key == "remotes" and isinstance(value, dict):
            # YAML can read a remote's key as an integer, a boolean, null, a date or a complex key;
            # the row renders it as text, as `_render_key` renders every other segment, before the
            # name rule applies
            remotes_dict = cast("dict[object, Any]", value)
            for position, (remote_name, remote_url) in enumerate(remotes_dict.items(), start=1):
                if use_global:
                    source = config.ConfigSource.GLOBAL
                else:
                    _, source = config.get_config_value(f"remotes.{remote_name}")
                name = display.redact_remote_name(
                    str(remote_name), position=None if merged_listing else position
                )
                shown_value = _format_value(_redact_remote_value(remote_url))
                click.echo(f"remotes.{name} = {shown_value} ({source})")
        else:
            if use_global:
                # Every row comes from the global file, so every label does too.
                source = config.ConfigSource.GLOBAL
                if global_state_dir_ignored and path[:2] == _STATE_DIR_PATH:
                    source = config.ConfigSource.GLOBAL_IGNORED
            else:
                configured_value, source = config.get_config_value(key)
                if source == config.ConfigSource.GLOBAL_IGNORED:
                    value = configured_value
            if key == "remotes":
                value = _redact_remote_value(value)
            row = f"{display.escape_control(key)} = {_format_value(value)} ({source})"
            if (
                merged_listing
                and key == "core.state_dir"
                and not state_dir_mod.is_valid_state_dir_value(value)
            ):
                row += " invalid: core.state_dir must be a path"
            click.echo(row)


def _get_nested_value(data: dict[str, Any], key: str) -> Any:
    """Get nested value from dict using dotted key."""
    keys = key.split(".")
    current: dict[str, Any] = data
    for i, k in enumerate(keys):
        if k not in current:
            return None
        value: Any = current[k]
        if i < len(keys) - 1:
            if not isinstance(value, dict):
                return None
            current = cast("dict[str, Any]", value)
        else:
            return value
    return None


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

    if use_global:
        data = config.load_config_file(config_files.get_global_config_path())
        value = _get_nested_value(data, key)
        source = config.ConfigScope.GLOBAL
        # Outside a project nothing ignores the value. An unreadable local config only drops
        # the warning: labeling a global value never needs the local file.
        global_state_dir = key == "core.state_dir" and value is not None
        if global_state_dir and state_dir_mod.report_ignored_global_state_dir():
            source = config.ConfigSource.GLOBAL_IGNORED
    elif use_local:
        data = config.load_config_file(config.get_local_config_path())
        value = _get_nested_value(data, key)
        source = config.ConfigScope.LOCAL
    else:
        value, source = config.get_config_value(key)

    if key.startswith("remotes."):
        value = _redact_remote_value(value)
    elif key == "default_remote":
        value = _redact_default_remote(value)

    if output_json:
        click.echo(display.to_json({"key": key, "value": _redact(value), "source": str(source)}))
        return

    click.echo(f"{key} = {_format_value(value)} ({source})")


@config_cmd.command("set")
@click.argument("key", shell_complete=completion.complete_config_keys)
@click.argument("value")
@click.option("--global", "use_global", is_flag=True, help="Set in global config")
@cli_decorators.with_error_handling
def config_set(key: str, value: str, use_global: bool) -> None:
    """Set a configuration value."""
    try:
        validated = config.validate_config_value(key, value)
    except exceptions.ConfigValidationError as e:
        raise click.ClickException(str(e)) from e

    scope = config.ConfigScope.GLOBAL if use_global else config.ConfigScope.LOCAL
    try:
        notices = config.set_config_value(key, validated, scope)
    except exceptions.ConfigValidationError as e:
        raise click.ClickException(str(e)) from e
    for notice in notices:
        click.echo(notice)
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
        click.echo(notice)

    if removed:
        click.echo(f"Removed {key} from {scope} config")
    else:
        click.echo(f"Key {key} not set in {scope} config")
