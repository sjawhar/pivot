import enum
import re
from typing import Annotated, Any, Self, cast

import pydantic
import pydantic_core

from pivot import display, exceptions

_REMOTES_PREFIX = "remotes."

# Valid remote name pattern (alphanumeric, hyphens, underscores) - public for completion module
VALID_REMOTE_NAME = re.compile(r"^[a-zA-Z0-9_-]+$")

ConfigValue = bool | str | int | list[str] | dict[str, str] | dict[str, int] | None


class CheckoutMode(enum.StrEnum):
    """Strategy for checking out workspace files from cache."""

    HARDLINK = "hardlink"
    SYMLINK = "symlink"
    COPY = "copy"


def _checkout_mode_item(
    value: object, handler: pydantic.ValidatorFunctionWrapHandler
) -> CheckoutMode:
    """Preserve enum errors without rendering shared or excessively nested invalid input."""
    # A tracemalloc probe of CacheConfig.model_validate at 20 alias levels showed Enum's
    # diagnostic rendering the expanded list. Shared containers cannot be valid modes.
    if isinstance(value, (dict, list, tuple)) and display.holds_a_container_twice(
        cast("object", value)
    ):
        choices = [repr(mode.value) for mode in CheckoutMode]
        expected = (
            " or ".join(choices)
            if len(choices) < 3
            else ", ".join(choices[:-1]) + " or " + choices[-1]
        )
        raise pydantic_core.PydanticCustomError(
            "enum", "Input should be {expected}", {"expected": expected}
        )
    try:
        return cast("CheckoutMode", handler(value))
    except RecursionError:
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


class CoreConfig(pydantic.BaseModel):
    """Core execution configuration."""

    max_workers: int = -2
    state_dir: str = ".pivot"
    run_history_retention: Annotated[int, pydantic.Field(gt=0)] = 100
    unsafe_fingerprinting: bool = False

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


def normalize_resource_name(name: str) -> str:
    """The model's name for resource ``name``: white space stripped from each end, case-folded."""
    return name.strip().casefold()


# A key of one of the model's mapping fields (`resources`, `remotes`: each a `dict[str, …]`) as
# the model validates it: pydantic's `str` conversion, which also decodes bytes (a `!!binary` key)
_ENTRY_KEY = pydantic.TypeAdapter(str)


def entry_name(field: str, key: object) -> str | None:
    """The name the model gives the key ``key`` of an entry of its mapping field ``field``: the
    key's text as pydantic's ``str`` conversion gives it (``_ENTRY_KEY``), a resource's then
    through ``normalize_resource_name``; None for a key that conversion refuses."""
    try:
        name = _ENTRY_KEY.validate_python(key)
    except pydantic.ValidationError:
        return None
    return normalize_resource_name(name) if field == "resources" else name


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

    @pydantic.field_validator("remotes")
    @classmethod
    def validate_remotes(cls, v: dict[str, str]) -> dict[str, str]:
        """Validate remote names and URLs."""
        for name, url in v.items():
            if not VALID_REMOTE_NAME.match(name):
                shown_name = display.redact_remote_name(name)
                raise ValueError(
                    f"Invalid remote name '{shown_name}': "
                    + "must be alphanumeric, hyphens, or underscores"
                )
            try:
                _validate_remote_url(url)
            except ValueError as e:
                raise ValueError(f"Remote '{name}': {e}") from None
        return v

    @pydantic.field_validator("resources")
    @classmethod
    def validate_resources(cls, v: dict[str, int]) -> dict[str, int]:
        """Normalize case-insensitive resource names and reject ambiguous entries."""
        normalized = dict[str, int]()
        for name, capacity in v.items():
            normalized_name = normalize_resource_name(name)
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
    "remote.jobs": "Concurrent transfer jobs",
    "remote.retries": "Retry attempts",
    "remote.connect_timeout": "Connection timeout (seconds)",
    "watch.debounce": "Debounce delay (ms)",
    "display.precision": "Decimal precision for metrics",
    "diff.max_rows": "Max rows for diff operations",
    "resources": "Scheduler resource capacities",
    "default_remote": "Default remote name",
}

# Keys that can be set via CLI (excludes dynamic remotes.* pattern)
_KNOWN_KEYS = frozenset(CONFIG_KEY_DESCRIPTIONS.keys())


def is_valid_key(key: str) -> bool:
    """Check if a config key is valid (known key or valid remotes.* pattern)."""
    if key in _KNOWN_KEYS:
        return True
    if key.startswith(_REMOTES_PREFIX):
        remote_name = key[len(_REMOTES_PREFIX) :]
        return bool(VALID_REMOTE_NAME.match(remote_name))
    return False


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
        if section == "remotes":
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


_INT_VALIDATION_SPECS: dict[str, tuple[type[pydantic.BaseModel], str, str]] = {
    "core.run_history_retention": (
        CoreConfig,
        "run_history_retention",
        "must be a positive integer",
    ),
    "remote.jobs": (RemoteTransferConfig, "jobs", "must be a positive integer"),
    "remote.retries": (RemoteTransferConfig, "retries", "must be a non-negative integer"),
    "remote.connect_timeout": (
        RemoteTransferConfig,
        "connect_timeout",
        "must be a positive integer",
    ),
    "watch.debounce": (WatchConfig, "debounce", "must be a non-negative integer"),
    "display.precision": (DisplayConfig, "precision", "must be a non-negative integer"),
    "diff.max_rows": (DiffConfig, "max_rows", "must be a positive integer"),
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


def _validate_int_field(
    key: str, value: Any, model_cls: type[pydantic.BaseModel], field: str, error_msg: str
) -> int:
    """Validate an integer field using a Pydantic model."""
    try:
        instance = model_cls(**{field: value})
        result = getattr(instance, field)
        return cast("int", result)
    except (pydantic.ValidationError, TypeError):
        raise exceptions.ConfigValidationError(f"'{key}' {error_msg}") from None


def validate_config_value(key: str, value: Any) -> ConfigValue:
    """Validate and coerce a config value based on key."""
    if key.startswith(_REMOTES_PREFIX):
        remote_name = key[len(_REMOTES_PREFIX) :]
        if not VALID_REMOTE_NAME.match(remote_name):
            shown_name = display.redact_remote_name(remote_name)
            raise exceptions.ConfigValidationError(
                f"Invalid remote name '{shown_name}': "
                + "must be alphanumeric, hyphens, or underscores"
            )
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

    if key in _INT_VALIDATION_SPECS:
        model_cls, field, error_msg = _INT_VALIDATION_SPECS[key]
        return _validate_int_field(key, value, model_cls, field, error_msg)

    match key:
        case "core.state_dir":
            state_dir = str(value) if not isinstance(value, str) else value
            if not state_dir:
                raise exceptions.ConfigValidationError("'core.state_dir' must be a path")
            return state_dir
        case "cache.dir" | "default_remote":
            return str(value) if not isinstance(value, str) else value

        case "cache.checkout_mode":
            try:
                config = CacheConfig(checkout_mode=value)
                return [str(m) for m in config.checkout_mode]
            except pydantic.ValidationError as e:
                raise _refused(key, e) from None

        case "core.max_workers":
            try:
                config = CoreConfig(max_workers=value)
                return config.max_workers
            except pydantic.ValidationError as e:
                raise _refused(key, e) from None
            except TypeError:
                raise exceptions.ConfigValidationError(f"'{key}': must be an integer") from None
        case "resources":
            try:
                return PivotConfig(resources=value).resources
            except pydantic.ValidationError as e:
                raise _refused(key, e) from None

        case "core.unsafe_fingerprinting":
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.lower() in ("true", "false"):
                return value.lower() == "true"
            raise exceptions.ConfigValidationError(f"'{key}' must be true or false")

        case _:
            raise exceptions.ConfigValidationError(
                f"Unknown config key: '{display.redact_config_key(key)}'"
            )
