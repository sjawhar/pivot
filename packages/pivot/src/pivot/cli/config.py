from typing import Any, cast

import click
import pydantic

from pivot import config, config_files, display, exceptions
from pivot import state_dir as state_dir_mod
from pivot.cli import completion
from pivot.cli import decorators as cli_decorators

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
    """``value`` with URL credentials hidden in every string it holds, for JSON output."""
    if isinstance(value, str):
        return display.redact_url_credentials(value)
    if isinstance(value, dict):
        mapping = cast("dict[Any, Any]", value)
        return {key: _redact(item) for key, item in mapping.items()}
    if isinstance(value, list):
        items = cast("list[Any]", value)
        return [_redact(item) for item in items]
    return value


def _flatten_config(data: dict[str, Any], path: tuple[Any, ...] = ()) -> dict[tuple[Any, ...], Any]:
    """Flatten a nested config dict to the key path of each value, as the file nests them.

    A segment keeps the value YAML read: a mapping key can be an integer, a boolean or null,
    and the path stays a tuple so a row still says which entry it comes from. `_render_key`
    renders each segment for display.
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


def refuse_non_string_state_dir() -> None:
    """Refuse a project config file (``.pivot/config.yaml``) whose ``core.state_dir`` is set to
    a value that is neither a string nor null.

    `pivot config list` and `pivot remote list` run this check before they read the merged
    config, so both fail in this one line where the merged read would refuse the value in its
    own words.

    Raises:
        click.ClickException: The project file's ``core.state_dir`` is neither a string nor
            null.
    """
    data = config.load_config_file(config.get_local_config_path())
    value = config_files.get_nested(data, list(_STATE_DIR_PATH))
    if value is not config_files.NOT_FOUND and not isinstance(value, str | None):
        raise click.ClickException("core.state_dir must be a string")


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
        refuse_non_string_state_dir()
        merged = config.get_merged_config()
        data = merged.model_dump()
        # As `config get cache.dir` shows it: an unset value is this invocation's
        # `<state dir>/cache`, which the process-wide merged config does not hold.
        data["cache"]["dir"], _ = config.get_config_value("cache.dir")

    if output_json:
        click.echo(display.to_json(_redact(data), indent=2))
        return

    flat = _flatten_config(data)

    if not flat:
        click.echo("No configuration set")
        return

    # `--global` and `--local` print the stored text as 0.5.2 does; the merged listing marks a
    # value the state directory cannot use.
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
            remotes_dict = cast("dict[str, str]", value)
            for remote_name, remote_url in remotes_dict.items():
                if use_global:
                    source = config.ConfigSource.GLOBAL
                else:
                    _, source = config.get_config_value(f"remotes.{remote_name}")
                name = display.escape_control(remote_name)
                click.echo(f"remotes.{name} = {_format_value(remote_url)} ({source})")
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
        raise click.ClickException(f"Unknown config key: '{key}'")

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
    except pydantic.ValidationError as e:
        errors = "; ".join(err["msg"] for err in e.errors())
        raise click.ClickException(f"Invalid value for '{key}': {errors}") from e

    scope = config.ConfigScope.GLOBAL if use_global else config.ConfigScope.LOCAL
    try:
        notices = config.set_config_value(key, validated, scope)
    except exceptions.ConfigValidationError as e:
        raise click.ClickException(str(e)) from e
    for notice in notices:
        click.echo(notice)
    click.echo(f"Set {key} = {_format_value(validated)} in {scope} config")


@config_cmd.command("unset")
@click.argument("key", shell_complete=completion.complete_config_keys)
@click.option("--global", "use_global", is_flag=True, help="Unset from global config")
@cli_decorators.with_error_handling
def config_unset(key: str, use_global: bool) -> None:
    """Remove a configuration value (reverts to default or inherited value)."""
    if not config.is_valid_key(key):
        raise click.ClickException(f"Unknown config key: '{key}'")

    scope = config.ConfigScope.GLOBAL if use_global else config.ConfigScope.LOCAL
    removed, notices = config.unset_config_value(key, scope)
    for notice in notices:
        click.echo(notice)

    if removed:
        click.echo(f"Removed {key} from {scope} config")
    else:
        click.echo(f"Key {key} not set in {scope} config")
