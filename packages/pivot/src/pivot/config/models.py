import collections.abc
import enum
import os
import pathlib
import re
from typing import Annotated, Any, Self, cast

import pydantic
import pydantic_core

from pivot import config_files, depth_bound, display, distribution_names, exceptions, gc_guard

_REMOTES_PREFIX = "remotes."

# The pattern is matched against the whole name (`fullmatch`), so no other character, a final
# newline included, passes it.
_VALID_REMOTE_NAME = re.compile(r"[a-zA-Z0-9_-]+")


def remote_name_error(name: str) -> str | None:
    """The refusal of a remote name that ``_VALID_REMOTE_NAME`` does not match whole, the name
    shown as ``display.redact_remote_name`` gives it; None for a valid name."""
    if _VALID_REMOTE_NAME.fullmatch(name) is None:
        return (
            f"Invalid remote name '{display.redact_remote_name(name)}': "
            + "must be alphanumeric, hyphens, or underscores"
        )
    return None


ConfigValue = bool | str | int | list[str] | dict[str, str] | dict[str, int] | None


class CheckoutMode(enum.StrEnum):
    """Strategy for checking out workspace files from cache."""

    HARDLINK = "hardlink"
    SYMLINK = "symlink"
    COPY = "copy"


# The modes as pydantic's own enum error lists them, so a refused shared container reads as any
# other refused mode: 'hardlink', 'symlink' or 'copy'
_CHECKOUT_MODE_CHOICES = (
    ", ".join(repr(mode.value) for mode in list(CheckoutMode)[:-1])
    + f" or {list(CheckoutMode)[-1].value!r}"
)


def _checkout_mode_item(
    value: object, handler: pydantic.ValidatorFunctionWrapHandler
) -> CheckoutMode:
    """Preserve enum errors without rendering shared or excessively nested invalid input."""
    # Shared containers cannot be valid modes.
    if isinstance(value, (dict, list, tuple)) and display.holds_a_container_twice(
        cast("object", value)
    ):
        raise pydantic_core.PydanticCustomError(
            "enum", "Input should be {expected}", {"expected": _CHECKOUT_MODE_CHOICES}
        )
    try:
        with gc_guard.pause_gc():
            return cast("CheckoutMode", handler(value))
    except RecursionError:
        depth_bound.reached()
        raise ValueError("checkout mode value is too deeply nested") from None


class ConfigScope(enum.StrEnum):
    """Where to read/write config values."""

    LOCAL = "local"
    GLOBAL = "global"


class ConfigSource(enum.StrEnum):
    """Where a config value originated from."""

    LOCAL = "local"
    GLOBAL = "global"
    GLOBAL_IGNORED = "global, ignored"
    DEFAULT = "default"
    UNKNOWN = "unknown"


class CacheConfig(pydantic.BaseModel):
    """Cache configuration options."""

    dir: str = ".pivot/cache"
    checkout_mode: list[Annotated[CheckoutMode, pydantic.WrapValidator(_checkout_mode_item)]] = (
        pydantic.Field(default=[CheckoutMode.HARDLINK, CheckoutMode.SYMLINK, CheckoutMode.COPY])
    )

    @pydantic.field_validator("dir")
    @classmethod
    def refuse_nul_byte(cls, v: str) -> str:
        """Refuse a path that holds a NUL byte: no command can use it."""
        if "\0" in v:
            raise ValueError("a path holds no NUL byte")
        return v

    @pydantic.field_validator("checkout_mode", mode="before")
    @classmethod
    def parse_checkout_mode(cls, v: Any) -> list[str] | Any:
        """Parse comma-separated string into list."""
        if isinstance(v, str):
            return [m.strip() for m in v.split(",") if m.strip()]
        return v


def _distribution_name(name: str) -> str:
    """Validate a distribution name and store its PEP 503 form."""
    normalized = distribution_names.distribution_name(name)
    if normalized is None:
        raise ValueError(
            f"{name!r} is not a distribution name: PEP 508 allows ASCII letters, digits, "
            + "'.', '_' and '-', and a letter or digit first and last"
        )
    return normalized


class CoreConfig(pydantic.BaseModel):
    """Core execution configuration."""

    max_workers: int = -2
    state_dir: str = ".pivot"
    run_history_retention: Annotated[int, pydantic.Field(gt=0)] = 100
    unsafe_fingerprinting: bool = False
    watch_undeclared: bool = False
    keyed_index_distributions: list[Annotated[str, pydantic.AfterValidator(_distribution_name)]] = (
        pydantic.Field(default_factory=list)
    )

    @pydantic.field_validator("keyed_index_distributions", mode="before")
    @classmethod
    def parse_keyed_index_distributions(cls, v: Any) -> Any:
        """Accept comma-separated names as the CLI accepts checkout modes."""
        if isinstance(v, str):
            return [name.strip() for name in v.split(",")] if v else []
        return v

    @pydantic.field_validator("max_workers")
    @classmethod
    def validate_max_workers(cls, v: int) -> int:
        """Ensure max_workers is not zero."""
        if v == 0:
            raise ValueError("max_workers cannot be 0")
        return v


class RemoteTransferConfig(pydantic.BaseModel):
    """Remote transfer configuration."""

    jobs: Annotated[int, pydantic.Field(gt=0)] = 20
    retries: Annotated[int, pydantic.Field(ge=0)] = 10
    connect_timeout: Annotated[int, pydantic.Field(gt=0)] = 30
    run_cache: bool = False
    push_on_repro: bool = False


class WatchConfig(pydantic.BaseModel):
    """Watch mode configuration."""

    debounce: Annotated[int, pydantic.Field(ge=0)] = 300


class DisplayConfig(pydantic.BaseModel):
    """Display formatting configuration."""

    precision: Annotated[int, pydantic.Field(ge=0)] = 5


class DiffConfig(pydantic.BaseModel):
    """Data diff configuration."""

    max_rows: Annotated[int, pydantic.Field(gt=0)] = 10000


def _validate_remote_url(url: str) -> str:
    """Validate that a string is an s3:// or gs:// remote URL; the error says why it is not."""
    # pivot.remote.config imports pivot.config.io, which imports this module: imported on use
    from pivot.remote import config as remote_config

    try:
        remote_config.validate_remote_url(url)
    except exceptions.InvalidRemoteURLError as e:
        raise ValueError(str(e)) from None
    return url


def _normalize_resource_name(name: str) -> str:
    """The model's name for resource ``name``: white space stripped from each end, case-folded."""
    return name.strip().casefold()


# A key of one of the model's mapping fields (`resources`, `remotes`: each a `dict[str, …]`) as
# the model validates it: pydantic's `str` conversion, which also decodes bytes (a `!!binary` key)
_ENTRY_KEY = pydantic.TypeAdapter(str)


def _excuse_reason(value: object) -> object:
    """Refuse an excuse that gives no reason, as ``BUILD_ID:`` alone does."""
    if value is None or isinstance(value, str) and not value.strip():
        raise ValueError("the reason is missing: say why a change of it starts no stage")
    return value


def _excused_name_error(name: str, root: pathlib.Path | None) -> str | None:
    """Why ``name`` cannot be excused in the project at ``root``, None where it can. A path is
    compared as it is written: Pivot names what lies below the root by its relative path, and
    everything else by its absolute one (``undeclared.Asker``)."""
    if not os.path.isabs(name):
        if name and not any(sign in name for sign in "/.="):
            return None
        return (
            f"{name!r} names neither a variable nor an absolute path; name a file of the project "
            + "in .pivotignore"
        )
    path = os.path.normpath(name)
    if root is not None and pathlib.Path(path).is_relative_to(root):
        return f"{name} lies in the project: name it in .pivotignore instead"
    return None if path == name else f"pivot names this path another way: write {path}"


def entry_name(field: str, key: object) -> str | None:
    """The name the model gives the key ``key`` of an entry of its mapping field ``field``: the
    key's text as pydantic's ``str`` conversion gives it (``_ENTRY_KEY``), a resource's then
    through ``_normalize_resource_name``; None for a key that conversion refuses. Container
    keys cannot be strings and never reach pydantic, which can expand them in a location."""
    if isinstance(key, (collections.abc.Mapping, tuple)):
        return None
    try:
        name = _ENTRY_KEY.validate_python(key)
    except pydantic.ValidationError:
        return None
    return _normalize_resource_name(name) if field == "resources" else name


class PivotConfig(pydantic.BaseModel):
    """Complete Pivot configuration schema."""

    cache: CacheConfig = pydantic.Field(default_factory=CacheConfig)
    core: CoreConfig = pydantic.Field(default_factory=CoreConfig)
    remote: RemoteTransferConfig = pydantic.Field(default_factory=RemoteTransferConfig)
    watch: WatchConfig = pydantic.Field(default_factory=WatchConfig)
    display: DisplayConfig = pydantic.Field(default_factory=DisplayConfig)
    diff: DiffConfig = pydantic.Field(default_factory=DiffConfig)
    resources: dict[str, Annotated[int, pydantic.Field(gt=0)]] = pydantic.Field(
        default_factory=dict
    )
    default_remote: str = ""
    remotes: dict[str, str] = pydantic.Field(default_factory=dict)
    excused: dict[str, Annotated[str, pydantic.BeforeValidator(_excuse_reason)]] = pydantic.Field(
        default_factory=dict
    )

    @pydantic.field_validator("excused")
    @classmethod
    def validate_excused(cls, v: dict[str, str], info: pydantic.ValidationInfo) -> dict[str, str]:
        """Refuse a name that no comparison uses. The project's root comes as the ``root`` of the
        validation's context."""
        for name in v:
            error = _excused_name_error(name, info.context["root"] if info.context else None)
            if error is not None:
                raise ValueError(error)
        return v

    @pydantic.field_validator("remotes")
    @classmethod
    def validate_remotes(cls, v: dict[str, str]) -> dict[str, str]:
        """Validate remote names and URLs."""
        for name, url in v.items():
            name_error = remote_name_error(name)
            if name_error is not None:
                raise ValueError(name_error)
            try:
                _validate_remote_url(url)
            except ValueError as e:
                raise ValueError(f"Remote '{name}': {e}") from None
        return v

    @pydantic.field_validator("resources", "remotes", "excused", mode="before")
    @classmethod
    def bound_key_locations(cls, value: Any) -> Any:
        """Keep invalid doubled keys invalid without expanding pydantic's error locations."""
        if not isinstance(value, dict):
            return value
        mapping = cast("dict[object, object]", value)
        if not any(isinstance(key, (collections.abc.Mapping, tuple)) for key in mapping):
            return mapping
        # Both kinds fail pydantic's string conversion, as an object does. Give each doubled
        # key its own token to retain order and multiplicity; leave other keys as written.
        # The config formatter restores each refusal's original key, value, location and source.
        bounded = dict[object, object]()
        for key, item in mapping.items():
            if isinstance(
                key, (collections.abc.Mapping, tuple)
            ) and display.holds_a_container_twice(cast("object", key)):
                key = object()
            bounded[key] = item
        return bounded

    @pydantic.field_validator("resources")
    @classmethod
    def validate_resources(cls, v: dict[str, int]) -> dict[str, int]:
        """Normalize case-insensitive resource names and reject ambiguous entries."""
        normalized = dict[str, int]()
        for name, capacity in v.items():
            normalized_name = _normalize_resource_name(name)
            if not normalized_name:
                raise ValueError("resource names must not be empty")
            if normalized_name in normalized:
                shown_name = display.redact_config_key(name)
                raise ValueError(f"resource {shown_name!r} is declared more than once")
            normalized[normalized_name] = capacity
        return normalized

    @classmethod
    def get_default(cls) -> Self:
        """Get default configuration."""
        return cls()


# Config keys with descriptions (used by CLI completion)
CONFIG_KEY_DESCRIPTIONS: dict[str, str] = {
    "cache.dir": "Local cache directory",
    "cache.checkout_mode": "Checkout strategy (hardlink,symlink,copy)",
    "core.max_workers": "Most parallel execution workers",
    "core.state_dir": "State directory path",
    "core.run_history_retention": "Keep last N runs",
    "core.unsafe_fingerprinting": "Allow mutable closure captures (unsafe)",
    "core.watch_undeclared": "Run a stage again when a file or variable it used without declaring "
    + "it changed",
    "core.keyed_index_distributions": "Distributions installed from a package index whose "
    + "installed files a dist: key hashes, as for one installed from git or a local path",
    "remote.jobs": "Concurrent transfer jobs",
    "remote.retries": "Retry attempts",
    "remote.connect_timeout": "Connection timeout (seconds)",
    "remote.run_cache": "Read run-cache rows (pivot repro, status, pull) and send them (pivot push) "
    + "through the command's remote: the -r remote of push and pull, else the default remote.",
    "remote.push_on_repro": "pivot repro pushes each stage's objects and run-cache row to the "
    + "default remote as it finishes",
    "watch.debounce": "Debounce delay (ms)",
    "display.precision": "Decimal precision for metrics",
    "diff.max_rows": "Max rows for diff operations",
    "resources": "Scheduler resource capacities",
    "default_remote": "Default remote name",
    "excused": "Variables, and files outside the project by absolute path, whose change starts no "
    + "stage with core.watch_undeclared on, each with the reason (excused.BUILD_ID)",
}

# Keys that can be set via CLI (excludes the dynamic remotes.* and excused.* patterns)
_KNOWN_KEYS = frozenset(CONFIG_KEY_DESCRIPTIONS.keys())


def is_valid_key(key: str) -> bool:
    """Check if a config key is valid (known key, or valid remotes.* or excused.* pattern). A name
    that cannot be excused is one here too, so that `pivot config unset` removes it."""
    if key in _KNOWN_KEYS:
        return True
    if key.startswith(_REMOTES_PREFIX):
        return remote_name_error(key[len(_REMOTES_PREFIX) :]) is None
    return key.startswith(config_files.EXCUSED_PREFIX) and key != config_files.EXCUSED_PREFIX


def get_config_default(key: str) -> ConfigValue:
    """Get the default value for a config key."""
    defaults = PivotConfig.get_default()
    parts = key.split(".")

    if len(parts) == 1:
        if hasattr(defaults, key):
            return getattr(defaults, key)
        return None

    if len(parts) == 2:
        section, subkey = parts
        if section in ("remotes", "excused"):
            return None
        if hasattr(defaults, section):
            section_obj = getattr(defaults, section)
            if hasattr(section_obj, subkey):
                value = getattr(section_obj, subkey)
                if isinstance(value, list):
                    items = cast("list[CheckoutMode]", value)
                    return [str(item) for item in items]
                return value

    return None


_INT_VALIDATION_SPECS: dict[str, str] = {
    "core.run_history_retention": "must be a positive integer",
    "remote.jobs": "must be a positive integer",
    "remote.retries": "must be a non-negative integer",
    "remote.connect_timeout": "must be a positive integer",
    "watch.debounce": "must be a non-negative integer",
    "display.precision": "must be a non-negative integer",
    "diff.max_rows": "must be a positive integer",
}


def error_message(detail: "pydantic_core.ErrorDetails") -> str:
    """A pydantic error's message as Pivot shows it: a message a validator raises (pydantic type
    ``value_error``), Pivot's own or a stage's params model's, without the ``Value error, ``
    pydantic puts before it, and pydantic's own message as it is."""
    return detail["msg"].removeprefix("Value error, ")


def _refused(key: str, error: pydantic.ValidationError) -> exceptions.ConfigValidationError:
    """The refusal of a value for ``key``: ``'<key>': `` and each message ``error_message``
    gives, joined by ``"; "``."""
    msg = "; ".join(error_message(detail) for detail in error.errors())
    return exceptions.ConfigValidationError(f"'{key}': {msg}")


def validate_config_value(key: str, value: Any, *, root: pathlib.Path | None = None) -> ConfigValue:
    """Validate with the config model and return plain values, keeping stricter writer rules.
    ``root`` is the root of the project that will read it, where there is one: nothing below it can
    be excused."""
    if key.startswith(_REMOTES_PREFIX):
        name_error = remote_name_error(key[len(_REMOTES_PREFIX) :])
        if name_error is not None:
            raise exceptions.ConfigValidationError(name_error)
        if not isinstance(value, str):
            raise exceptions.ConfigValidationError(f"'{key}' must be a string")
        try:
            return _validate_remote_url(value)
        except ValueError as e:
            raise exceptions.ConfigValidationError(f"'{key}': {e}") from None

    if not is_valid_key(key):
        raise exceptions.ConfigValidationError(
            f"Unknown config key: '{display.redact_config_key(key)}'"
        )

    if key == "core.state_dir" and isinstance(value, str) and not value:
        raise exceptions.ConfigValidationError("'core.state_dir' must be a path")
    if key in (
        "core.unsafe_fingerprinting",
        "core.watch_undeclared",
        "remote.run_cache",
        "remote.push_on_repro",
    ) and not (
        isinstance(value, bool) or isinstance(value, str) and value.lower() in ("true", "false")
    ):
        raise exceptions.ConfigValidationError(f"'{key}' must be true or false")

    parts = config_files.parse_dotted_key(key)
    nested: object = value
    for part in reversed(parts):
        nested = {part: nested}
    try:
        with gc_guard.pause_gc():
            config = PivotConfig.model_validate(nested, context={"root": root})
    except pydantic.ValidationError as e:
        if key in _INT_VALIDATION_SPECS:
            raise exceptions.ConfigValidationError(
                f"'{key}' {_INT_VALIDATION_SPECS[key]}"
            ) from None
        raise _refused(key, e) from None
    return config_files.get_nested(config.model_dump(mode="json"), parts)
