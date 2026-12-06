"""Reading one config file: the YAML parser, its comment lines, dotted keys, and the global config
path.

A leaf outside the ``pivot.config`` package: it imports nothing from pivot but ``exceptions``,
so ``pivot.state_dir`` reads config files without loading ``pivot.config``, and the merged config
in ``pivot.config.io`` imports ``pivot.state_dir`` without an import cycle.
"""

import contextlib
import itertools
import pathlib
from collections.abc import Generator
from typing import Any, TextIO, cast

import ruamel.yaml

from pivot import exceptions

NOT_FOUND: object = object()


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

    ``as_dict`` returns a plain dict (``{}`` for an empty document) and raises a ConfigError for
    a document whose top level is not a mapping; otherwise the document is returned as parsed.
    """
    try:
        data = ruamel.yaml.YAML(typ="rt").load(stream)
    except ruamel.yaml.YAMLError as e:
        raise exceptions.ConfigError(f"Invalid YAML in {source}: {e}") from e
    if as_dict:
        return {} if data is None else dict(require_mapping(data, source))
    return data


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
