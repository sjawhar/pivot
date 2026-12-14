import pathlib

import click.testing
import pydantic
import pytest
import yaml

from pivot import cli, config, exceptions
from pivot.config import models
from tests import conftest

# --- PivotConfig defaults tests ---


def test_config_defaults_has_cache_section() -> None:
    defaults = config.PivotConfig.get_default()
    assert defaults.cache.dir == ".pivot/cache"
    assert defaults.cache.checkout_mode == [
        config.CheckoutMode.HARDLINK,
        config.CheckoutMode.SYMLINK,
        config.CheckoutMode.COPY,
    ]


def test_config_defaults_has_core_section() -> None:
    defaults = config.PivotConfig.get_default()
    assert defaults.core.max_workers == -2
    assert defaults.core.state_dir == ".pivot"


def test_config_defaults_has_remote_section() -> None:
    defaults = config.PivotConfig.get_default()
    assert defaults.remote.jobs == 20
    assert defaults.remote.retries == 10
    assert defaults.remote.connect_timeout == 30


def test_config_defaults_has_watch_section() -> None:
    defaults = config.PivotConfig.get_default()
    assert defaults.watch.debounce == 300


def test_config_defaults_has_display_section() -> None:
    defaults = config.PivotConfig.get_default()
    assert defaults.display.precision == 5


def test_config_defaults_has_diff_section() -> None:
    defaults = config.PivotConfig.get_default()
    assert defaults.diff.max_rows == 10000


def test_config_defaults_has_remotes_section() -> None:
    defaults = config.PivotConfig.get_default()
    assert defaults.remotes == {}


def test_config_defaults_has_default_remote() -> None:
    defaults = config.PivotConfig.get_default()
    assert defaults.default_remote == ""


def test_config_defaults_has_resources_section() -> None:
    defaults = config.PivotConfig.get_default()
    assert defaults.resources == {}


def test_pivot_config_validates_positive_resource_capacities() -> None:
    assert config.PivotConfig(resources={"GPU": 2}).resources == {"gpu": 2}
    with pytest.raises(pydantic.ValidationError):
        config.PivotConfig(resources={"gpu": 0})
    with pytest.raises(pydantic.ValidationError):
        config.PivotConfig(resources={"GPU": 1, "gpu": 2})


def test_pivot_config_rejects_invalid_remote_name() -> None:
    """PivotConfig Pydantic validator rejects invalid remote names."""
    with pytest.raises(pydantic.ValidationError) as exc_info:
        config.PivotConfig(remotes={"has space": "s3://bucket"})
    assert "invalid remote name" in str(exc_info.value).lower()


def test_pivot_config_accepts_valid_remote_names() -> None:
    """PivotConfig Pydantic validator accepts valid remote names."""
    cfg = config.PivotConfig(remotes={"my-remote": "s3://bucket", "my_remote": "s3://bucket2"})
    assert cfg.remotes == {"my-remote": "s3://bucket", "my_remote": "s3://bucket2"}


# --- validate_config_value tests ---


def test_validate_cache_dir_accepts_string() -> None:
    result = config.validate_config_value("cache.dir", "/tmp/cache")
    assert result == "/tmp/cache"


def test_validate_cache_dir_accepts_relative_path() -> None:
    result = config.validate_config_value("cache.dir", ".pivot/cache")
    assert result == ".pivot/cache"


def test_validate_cache_checkout_mode_accepts_valid_list() -> None:
    result = config.validate_config_value("cache.checkout_mode", ["hardlink", "copy"])
    assert result == ["hardlink", "copy"]


def test_validate_cache_checkout_mode_accepts_comma_separated_string() -> None:
    result = config.validate_config_value("cache.checkout_mode", "symlink,copy")
    assert result == ["symlink", "copy"]


def test_validate_cache_checkout_mode_accepts_single_mode() -> None:
    result = config.validate_config_value("cache.checkout_mode", "hardlink")
    assert result == ["hardlink"]


def test_validate_cache_checkout_mode_rejects_invalid_mode() -> None:
    with pytest.raises(exceptions.ConfigValidationError) as exc_info:
        config.validate_config_value("cache.checkout_mode", "invalid")
    assert "hardlink" in str(exc_info.value), "Error should mention valid options"


def test_validate_core_max_workers_accepts_positive_int() -> None:
    result = config.validate_config_value("core.max_workers", 4)
    assert result == 4


def test_validate_core_max_workers_accepts_negative_int() -> None:
    result = config.validate_config_value("core.max_workers", -2)
    assert result == -2


def test_validate_core_max_workers_accepts_string_int() -> None:
    result = config.validate_config_value("core.max_workers", "8")
    assert result == 8


def test_validate_core_max_workers_rejects_zero() -> None:
    with pytest.raises(exceptions.ConfigValidationError) as exc_info:
        config.validate_config_value("core.max_workers", 0)
    assert "cannot be 0" in str(exc_info.value) or "zero" in str(exc_info.value).lower()


def test_validate_core_max_workers_rejects_non_int() -> None:
    with pytest.raises(exceptions.ConfigValidationError) as exc_info:
        config.validate_config_value("core.max_workers", "not_a_number")
    assert "integer" in str(exc_info.value).lower()


def test_validate_core_state_dir_accepts_string() -> None:
    result = config.validate_config_value("core.state_dir", "/tmp/state")
    assert result == "/tmp/state"


def test_validate_remote_jobs_accepts_positive_int() -> None:
    result = config.validate_config_value("remote.jobs", 10)
    assert result == 10


def test_validate_remote_jobs_rejects_zero() -> None:
    with pytest.raises(exceptions.ConfigValidationError):
        config.validate_config_value("remote.jobs", 0)


def test_validate_remote_jobs_rejects_negative() -> None:
    with pytest.raises(exceptions.ConfigValidationError):
        config.validate_config_value("remote.jobs", -1)


def test_validate_remote_retries_accepts_zero() -> None:
    result = config.validate_config_value("remote.retries", 0)
    assert result == 0


def test_validate_remote_retries_accepts_positive() -> None:
    result = config.validate_config_value("remote.retries", 5)
    assert result == 5


def test_validate_remote_retries_rejects_negative() -> None:
    with pytest.raises(exceptions.ConfigValidationError):
        config.validate_config_value("remote.retries", -1)


def test_validate_remote_connect_timeout_accepts_positive() -> None:
    result = config.validate_config_value("remote.connect_timeout", 60)
    assert result == 60


def test_validate_remote_connect_timeout_rejects_zero() -> None:
    with pytest.raises(exceptions.ConfigValidationError):
        config.validate_config_value("remote.connect_timeout", 0)


def test_validate_watch_debounce_accepts_positive() -> None:
    result = config.validate_config_value("watch.debounce", 500)
    assert result == 500


def test_validate_watch_debounce_accepts_zero() -> None:
    result = config.validate_config_value("watch.debounce", 0)
    assert result == 0


def test_validate_watch_debounce_rejects_negative() -> None:
    with pytest.raises(exceptions.ConfigValidationError):
        config.validate_config_value("watch.debounce", -1)


def test_validate_display_precision_accepts_valid_range() -> None:
    result = config.validate_config_value("display.precision", 3)
    assert result == 3


def test_validate_display_precision_accepts_zero() -> None:
    result = config.validate_config_value("display.precision", 0)
    assert result == 0


def test_validate_display_precision_rejects_negative() -> None:
    with pytest.raises(exceptions.ConfigValidationError):
        config.validate_config_value("display.precision", -1)


def test_validate_diff_max_rows_accepts_positive() -> None:
    result = config.validate_config_value("diff.max_rows", 5000)
    assert result == 5000


def test_validate_diff_max_rows_rejects_zero() -> None:
    with pytest.raises(exceptions.ConfigValidationError):
        config.validate_config_value("diff.max_rows", 0)


def test_validate_remotes_accepts_valid_s3_url() -> None:
    result = config.validate_config_value("remotes.origin", "s3://my-bucket/prefix")
    assert result == "s3://my-bucket/prefix"


def test_validate_remotes_accepts_s3_url_without_prefix() -> None:
    result = config.validate_config_value("remotes.backup", "s3://bucket")
    assert result == "s3://bucket"


def test_validate_remotes_rejects_invalid_url() -> None:
    with pytest.raises(exceptions.ConfigValidationError) as exc_info:
        config.validate_config_value("remotes.origin", "not-an-s3-url")
    assert "s3://" in str(exc_info.value).lower()


def test_validate_remotes_rejects_http_url() -> None:
    with pytest.raises(exceptions.ConfigValidationError):
        config.validate_config_value("remotes.origin", "http://example.com")


def test_validate_remotes_accepts_gs_url() -> None:
    result = config.validate_config_value("remotes.gcs", "gs://my-bucket/prefix")
    assert result == "gs://my-bucket/prefix"


def test_validate_remotes_rejects_unknown_scheme_naming_both_schemes() -> None:
    with pytest.raises(exceptions.ConfigValidationError) as exc_info:
        config.validate_config_value("remotes.origin", "gcs://my-bucket/prefix")
    assert str(exc_info.value) == (
        "'remotes.origin': Invalid remote URL: gcs://***. "
        + "Expected format: s3://bucket/prefix or gs://bucket/prefix"
    )


def test_config_load_rejects_unknown_scheme_naming_both_schemes() -> None:
    """A remote with a wrong scheme fails when the config is loaded, naming both schemes."""
    with pytest.raises(pydantic.ValidationError) as exc_info:
        config.PivotConfig(remotes={"origin": "s3://ok/p", "gcs": "gcs://my-bucket/prefix"})
    assert (
        "Remote 'gcs': Invalid remote URL: gcs://***. "
        + "Expected format: s3://bucket/prefix or gs://bucket/prefix"
    ) in str(exc_info.value)


_BAD_GS_BUCKET = (
    "Invalid remote URL: 'gs://***'. The bucket name may contain only lowercase letters, digits, "
    + "'.', '-' and '_', starting and ending with a letter or digit. "
    + "Expected format: s3://bucket/prefix or gs://bucket/prefix"
)


def test_config_set_explains_why_a_gs_bucket_name_is_refused() -> None:
    with pytest.raises(exceptions.ConfigValidationError) as exc_info:
        config.validate_config_value("remotes.origin", "gs://Bad_Bucket/x")
    assert str(exc_info.value) == f"'remotes.origin': {_BAD_GS_BUCKET}"


def test_config_load_explains_why_a_gs_bucket_name_is_refused() -> None:
    with pytest.raises(pydantic.ValidationError) as exc_info:
        config.PivotConfig(remotes={"origin": "gs://Bad_Bucket/x"})
    assert f"Remote 'origin': {_BAD_GS_BUCKET}" in str(exc_info.value)


def test_config_load_accepts_gs_remote() -> None:
    cfg = config.PivotConfig(remotes={"origin": "s3://ok/p", "gcs": "gs://my-bucket/prefix"})
    assert cfg.remotes == {"origin": "s3://ok/p", "gcs": "gs://my-bucket/prefix"}


def test_validate_remotes_rejects_invalid_remote_name_with_dot() -> None:
    # A dot in the remote name creates a 3-part key, which is invalid
    with pytest.raises(exceptions.ConfigValidationError):
        config.validate_config_value("remotes.has.dot", "s3://bucket")


def test_validate_remotes_rejects_invalid_remote_name_with_space() -> None:
    with pytest.raises(exceptions.ConfigValidationError) as exc_info:
        config.validate_config_value("remotes.has space", "s3://bucket")
    assert "invalid remote name" in str(exc_info.value).lower()


def test_validate_remotes_accepts_valid_remote_names() -> None:
    # alphanumeric, hyphens, underscores are valid
    assert config.validate_config_value("remotes.origin", "s3://bucket") == "s3://bucket"
    assert config.validate_config_value("remotes.my-remote", "s3://bucket") == "s3://bucket"
    assert config.validate_config_value("remotes.my_remote", "s3://bucket") == "s3://bucket"
    assert config.validate_config_value("remotes.Remote123", "s3://bucket") == "s3://bucket"


def test_validate_default_remote_accepts_string() -> None:
    result = config.validate_config_value("default_remote", "origin")
    assert result == "origin"


def test_validate_default_remote_accepts_empty_string() -> None:
    result = config.validate_config_value("default_remote", "")
    assert result == ""


def test_validate_unknown_key_raises_error() -> None:
    with pytest.raises(exceptions.ConfigValidationError) as exc_info:
        config.validate_config_value("unknown.key", "value")
    assert "unknown" in str(exc_info.value).lower()


# --- get_config_default tests ---


def test_get_config_default_returns_default_for_cache_dir() -> None:
    result = config.get_config_default("cache.dir")
    assert result == ".pivot/cache"


def test_get_config_default_returns_default_for_core_max_workers() -> None:
    result = config.get_config_default("core.max_workers")
    assert result == -2


def test_get_config_default_returns_none_for_unknown_key() -> None:
    result = config.get_config_default("unknown.key")
    assert result is None


def test_get_config_default_returns_none_for_remotes() -> None:
    result = config.get_config_default("remotes.origin")
    assert result is None


# --- is_valid_key tests ---


def test_is_valid_key_returns_true_for_known_keys() -> None:
    assert config.is_valid_key("cache.dir") is True
    assert config.is_valid_key("core.max_workers") is True
    assert config.is_valid_key("remote.jobs") is True


def test_is_valid_key_returns_true_for_remotes_pattern() -> None:
    assert config.is_valid_key("remotes.origin") is True
    assert config.is_valid_key("remotes.backup") is True
    assert config.is_valid_key("remotes.my-remote") is True


def test_is_valid_key_returns_false_for_unknown_keys() -> None:
    assert config.is_valid_key("unknown.key") is False
    assert config.is_valid_key("foo.bar.baz") is False


# --- remote.run_cache and remote.push_on_repro (Table F) ---

# The key every value of `_BOOL_VALUES` is compared with: each new key takes a value as it does
_BOOL_REFERENCE_KEY = "core.unsafe_fingerprinting"

# Each value `pivot config set` is given: its exit code, stdout and stderr (``{key}`` stands for
# the key set), and the value the config file then holds at that key (None: not there)
_BOOL_VALUES = [
    pytest.param("true", 0, "Set {key} = True in local config\n", "", True, id="true"),
    pytest.param("false", 0, "Set {key} = False in local config\n", "", False, id="false"),
    pytest.param("True", 0, "Set {key} = True in local config\n", "", True, id="True"),
    pytest.param("yes", 1, "", "Error: '{key}' must be true or false\n", None, id="yes"),
    pytest.param("1", 1, "", "Error: '{key}' must be true or false\n", None, id="1"),
]


def _helper_config_set(
    runner: click.testing.CliRunner, key: str, value: str
) -> tuple[int, str, str, object]:
    """`pivot config set <key> <value>` in the project of the working directory: its exit code,
    stdout and stderr, and the value its config file then holds at ``key`` (None: not there)."""
    result = runner.invoke(cli.cli, ["config", "set", key, value])
    section, name = key.split(".")
    written = yaml.safe_load(pathlib.Path(".pivot/config.yaml").read_text())
    return result.exit_code, result.stdout, result.stderr, written.get(section, {}).get(name)


def _helper_validates_as_the_reference_key(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    key: str,
    value: str,
    outcome: tuple[int, str, str, object],
) -> None:
    """`pivot config set` of ``value`` for ``key`` and for `core.unsafe_fingerprinting` in one
    project: each gives ``outcome`` for its own key."""
    with conftest.isolated_pivot_dir(runner, tmp_path):
        pathlib.Path(".pivot/config.yaml").write_text("{}\n")
        got = {name: _helper_config_set(runner, name, value) for name in (key, _BOOL_REFERENCE_KEY)}
    exit_code, stdout, stderr, stored = outcome
    assert got == {
        name: (exit_code, stdout.format(key=name), stderr.format(key=name), stored)
        for name in (key, _BOOL_REFERENCE_KEY)
    }


@pytest.mark.parametrize(("value", "exit_code", "stdout", "stderr", "stored"), _BOOL_VALUES)
def test_remote_run_cache_key_validates_as_a_bool(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    value: str,
    exit_code: int,
    stdout: str,
    stderr: str,
    stored: object,
) -> None:
    """F5: `pivot config set remote.run_cache <value>` takes a value exactly as
    `core.unsafe_fingerprinting` takes it: "true" or "false" in any case is stored as the bool;
    any other value is refused, exit 1, naming the key, and the file is left without it."""
    _helper_validates_as_the_reference_key(
        runner, tmp_path, "remote.run_cache", value, (exit_code, stdout, stderr, stored)
    )


@pytest.mark.parametrize(("value", "exit_code", "stdout", "stderr", "stored"), _BOOL_VALUES)
def test_push_on_repro_key_validates_as_a_bool(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    value: str,
    exit_code: int,
    stdout: str,
    stderr: str,
    stored: object,
) -> None:
    """F5's rows for `remote.push_on_repro` (F6): it takes a value exactly as
    `core.unsafe_fingerprinting` takes it."""
    _helper_validates_as_the_reference_key(
        runner, tmp_path, "remote.push_on_repro", value, (exit_code, stdout, stderr, stored)
    )


def test_remote_run_cache_keys_are_known_with_their_descriptions() -> None:
    """Both keys are config keys, each with the description "Interfaces and texts" gives it."""
    keys = ("remote.run_cache", "remote.push_on_repro")
    assert {key: config.is_valid_key(key) for key in keys} == dict.fromkeys(keys, True)
    assert {key: models.CONFIG_KEY_DESCRIPTIONS.get(key) for key in keys} == {
        "remote.run_cache": "Read run-cache rows (pivot repro, status, pull) and send them (pivot "
        + "push) through the command's remote: the -r remote of push and pull, else the default "
        + "remote.",
        "remote.push_on_repro": "pivot repro pushes each stage's objects and run-cache row to "
        + "the default remote as it finishes",
    }


def test_remote_run_cache_keys_default_to_false() -> None:
    """Both keys are off unless set (R4: without them every command behaves as at v0.11.3)."""
    defaults = config.PivotConfig.get_default()
    assert (defaults.remote.run_cache, defaults.remote.push_on_repro) == (False, False)
    assert (
        config.get_config_default("remote.run_cache"),
        config.get_config_default("remote.push_on_repro"),
    ) == (False, False)


@pytest.mark.parametrize(
    ("run_cache", "push_on_repro"),
    [
        pytest.param(True, False, id="run-cache"),
        pytest.param(False, True, id="push-on-repro"),
    ],
)
def test_remote_run_cache_getters_read_the_merged_config(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, run_cache: bool, push_on_repro: bool
) -> None:
    """`config.get_remote_run_cache()` and `config.get_remote_push_on_repro()` read the
    project's config, each its own key."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"remote": {"run_cache": run_cache, "push_on_repro": push_on_repro}})
        )
        got = (config.get_remote_run_cache(), config.get_remote_push_on_repro())
    assert got == (run_cache, push_on_repro)


# --- validate_config_value takes each key's check from the model ---

# A value of each class a config file or a library caller can give
_VALUE_CLASSES = [
    "a\0b",
    "",
    "x\n",
    "  ",
    5,
    0,
    -1,
    "5",
    "0",
    "abc",
    True,
    1.5,
    ["a"],
    {"a": 1},
    None,
    b"x",
    "true",
    "yes",
]


def _helper_outcome(key: str, value: object) -> tuple[str, object]:
    """What `validate_config_value` does with ``value`` for ``key``: ``("returns", <the value it
    returns>)``, or ``("refuses", <its message>)``."""
    try:
        return ("returns", config.validate_config_value(key, value))
    except exceptions.ConfigValidationError as e:
        return ("refuses", str(e))


def _helper_model_refuses(key: str, value: object) -> bool:
    """Whether the config model refuses ``value`` as the value of the dotted ``key``."""
    nested: object = value
    for part in reversed(key.split(".")):
        nested = {part: nested}
    try:
        config.PivotConfig.model_validate(nested)
    except pydantic.ValidationError:
        return True
    return False


def test_validate_config_value_refuses_a_cache_dir_holding_a_nul_byte() -> None:
    """A library caller cannot store a `cache.dir` that every command then refuses."""
    with pytest.raises(exceptions.ConfigValidationError) as raised:
        config.validate_config_value("cache.dir", "a\0b")
    assert str(raised.value) == "'cache.dir': a path holds no NUL byte"


def test_validate_config_value_refuses_every_value_the_model_refuses() -> None:
    """For each key `config set` takes, a value of each class that the config model refuses for
    that key is refused, so no key has a laxer copy of its rule. It may refuse more."""
    keys = [*models.CONFIG_KEY_DESCRIPTIONS, "remotes.origin"]
    model_refuses = [
        (key, value)
        for key in keys
        for value in _VALUE_CLASSES
        if _helper_model_refuses(key, value)
    ]
    accepted = [
        (key, value) for key, value in model_refuses if _helper_outcome(key, value)[0] == "returns"
    ]
    assert model_refuses != [], "The inventory holds no value the model refuses"
    assert accepted == [], accepted


def test_validate_config_value_returns_plain_values() -> None:
    """`cache.checkout_mode` gives plain text, which the config file's writer can write, not the
    model's `CheckoutMode` members."""
    modes = config.validate_config_value("cache.checkout_mode", "hardlink,copy")

    assert isinstance(modes, list), modes
    assert modes == ["hardlink", "copy"]
    assert [type(mode) for mode in modes] == [str, str]


def test_validate_config_value_refuses_an_empty_state_dir() -> None:
    """An empty `core.state_dir` is refused, though the model reads it as its default."""
    with pytest.raises(exceptions.ConfigValidationError) as raised:
        config.validate_config_value("core.state_dir", "")
    assert str(raised.value) == "'core.state_dir' must be a path"


# Keys whose least value is 1, and keys whose least value is 0
_POSITIVE_KEYS = [
    "core.run_history_retention",
    "remote.jobs",
    "remote.connect_timeout",
    "diff.max_rows",
]
_NON_NEGATIVE_KEYS = ["remote.retries", "watch.debounce", "display.precision"]


@pytest.mark.parametrize(
    ("key", "value", "outcome"),
    [
        *(
            pytest.param(key, 0, ("refuses", f"'{key}' must be a positive integer"), id=f"{key}-0")
            for key in _POSITIVE_KEYS
        ),
        *(
            pytest.param(key, value, ("returns", value), id=f"{key}-{value}")
            for key in _POSITIVE_KEYS
            for value in (1, 2)
        ),
        *(
            pytest.param(
                key, -1, ("refuses", f"'{key}' must be a non-negative integer"), id=f"{key}--1"
            )
            for key in _NON_NEGATIVE_KEYS
        ),
        *(
            pytest.param(key, value, ("returns", value), id=f"{key}-{value}")
            for key in _NON_NEGATIVE_KEYS
            for value in (0, 1)
        ),
        pytest.param("core.max_workers", -1, ("returns", -1), id="core.max_workers--1"),
        pytest.param(
            "core.max_workers",
            0,
            ("refuses", "'core.max_workers': max_workers cannot be 0"),
            id="core.max_workers-0",
        ),
        pytest.param("core.max_workers", 1, ("returns", 1), id="core.max_workers-1"),
    ],
)
def test_validate_config_value_accepts_and_refuses_each_bounded_key_at_its_limit(
    key: str, value: int, outcome: tuple[str, object]
) -> None:
    """Each bounded key takes its least value and the one after it, and refuses the one before
    it, with its own message."""
    assert _helper_outcome(key, value) == outcome


@pytest.mark.parametrize(
    ("value", "outcome"),
    [
        pytest.param({"gpu": 2}, ("returns", {"gpu": 2}), id="valid"),
        pytest.param(
            {"gpu": 0}, ("refuses", "'resources': Input should be greater than 0"), id="capacity-0"
        ),
        pytest.param(
            {"GPU": 1, "gpu": 2},
            ("refuses", "'resources': resource 'gpu' is declared more than once"),
            id="name-given-twice",
        ),
    ],
)
def test_validate_config_value_checks_resources_as_the_model_does(
    value: dict[str, int], outcome: tuple[str, object]
) -> None:
    """`resources` takes a mapping of positive capacities, and refuses a capacity of 0 and a name
    given twice in any case."""
    assert _helper_outcome("resources", value) == outcome


# --- core.keyed_index_distributions ---

_KEYED_INDEX_KEY = "core.keyed_index_distributions"

# The rule a name that is no distribution name breaks, after its repr
_NOT_A_DISTRIBUTION_NAME = (
    " is not a distribution name: PEP 508 allows ASCII letters, digits, '.', '_' and '-', "
    + "and a letter or digit first and last"
)


@pytest.mark.parametrize(
    ("value", "outcome"),
    [
        pytest.param(
            "Task_Cuts, task.package",
            ("returns", ["task-cuts", "task-package"]),
            id="comma-separated-names-normalised",
        ),
        pytest.param(
            ["task-cuts", "Task--Package"],
            ("returns", ["task-cuts", "task-package"]),
            id="list-normalised",
        ),
        pytest.param("", ("returns", list[str]()), id="empty"),
        pytest.param([], ("returns", list[str]()), id="empty-list"),
        pytest.param(
            [""],
            ("refuses", f"'{_KEYED_INDEX_KEY}': ''{_NOT_A_DISTRIBUTION_NAME}"),
            id="empty-name",
        ),
        pytest.param(
            ["cuts\n"],
            ("refuses", f"'{_KEYED_INDEX_KEY}': 'cuts\\n'{_NOT_A_DISTRIBUTION_NAME}"),
            id="line-end",
        ),
        pytest.param(
            ["cuts>=1.0"],
            ("refuses", f"'{_KEYED_INDEX_KEY}': 'cuts>=1.0'{_NOT_A_DISTRIBUTION_NAME}"),
            id="requirement-not-name",
        ),
        pytest.param(
            "task cuts",
            ("refuses", f"'{_KEYED_INDEX_KEY}': 'task cuts'{_NOT_A_DISTRIBUTION_NAME}"),
            id="space-inside",
        ),
        pytest.param(
            ["task-cuts", "-cuts"],
            ("refuses", f"'{_KEYED_INDEX_KEY}': '-cuts'{_NOT_A_DISTRIBUTION_NAME}"),
            id="hyphen-first",
        ),
        pytest.param(
            ["ta\u017fk"],
            ("refuses", f"'{_KEYED_INDEX_KEY}': 'ta\u017fk'{_NOT_A_DISTRIBUTION_NAME}"),
            id="not-ascii",
        ),
        pytest.param(
            [5],
            ("refuses", f"'{_KEYED_INDEX_KEY}': Input should be a valid string"),
            id="not-text",
        ),
    ],
)
def test_validate_config_value_checks_keyed_index_distributions_as_the_model_does(
    value: object, outcome: tuple[str, object]
) -> None:
    """`core.keyed_index_distributions` takes distribution names, as a list or as text separated
    by commas, and stores each as PEP 503 normalises it; a name that is not a PEP 508 name, and an
    item that is not text, is refused with its own message."""
    assert _helper_outcome(_KEYED_INDEX_KEY, value) == outcome


def test_keyed_index_distributions_is_a_known_key_with_no_names_by_default() -> None:
    """The key is a config key with a description, and names no distribution unless set: the
    default project's config lists none."""
    assert config.is_valid_key(_KEYED_INDEX_KEY) is True
    assert models.CONFIG_KEY_DESCRIPTIONS[_KEYED_INDEX_KEY] == (
        "Distributions installed from a package index whose installed files a dist: key hashes, "
        + "as for one installed from git or a local path"
    )
    assert config.get_config_default(_KEYED_INDEX_KEY) == []
    assert config.get_keyed_index_distributions() == frozenset()


def test_keyed_index_distributions_getter_reads_the_merged_config(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`config.get_keyed_index_distributions()` gives the PEP 503 names the project's config
    lists."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / ".pivot" / "config.yaml").write_text(
            "core:\n  keyed_index_distributions:\n  - Task_Cuts\n  - task-package\n"
        )
        named = config.get_keyed_index_distributions()
    assert named == frozenset({"task-cuts", "task-package"})


def test_a_config_file_naming_no_distribution_is_refused_naming_the_key_and_the_file(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A project config that lists a name that is no distribution name under
    `core.keyed_index_distributions` is refused when it is read, naming the key, the file, the
    value and the rule."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        path = root / ".pivot" / "config.yaml"
        path.write_text("core:\n  keyed_index_distributions:\n  - task-cuts\n  - task cuts\n")
        with pytest.raises(exceptions.ConfigValidationError) as raised:
            config.get_keyed_index_distributions()
    assert str(raised.value) == (
        f"Invalid config {_KEYED_INDEX_KEY} in {path}: 'task cuts'; "
        + f"'task cuts'{_NOT_A_DISTRIBUTION_NAME}"
    )


@pytest.mark.parametrize(
    ("value", "exit_code", "stdout", "stderr", "stored"),
    [
        pytest.param(
            "Task_Cuts,task-package",
            0,
            f"Set {_KEYED_INDEX_KEY} = task-cuts, task-package in local config\n",
            "",
            ["task-cuts", "task-package"],
            id="names",
        ),
        pytest.param(
            "task cuts",
            1,
            "",
            f"Error: '{_KEYED_INDEX_KEY}': 'task cuts'{_NOT_A_DISTRIBUTION_NAME}\n",
            None,
            id="no-distribution-name",
        ),
    ],
)
def test_config_set_keyed_index_distributions_stores_normalised_names(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    value: str,
    exit_code: int,
    stdout: str,
    stderr: str,
    stored: object,
) -> None:
    """`pivot config set core.keyed_index_distributions <names>` stores the names, separated by
    commas, as a list of PEP 503 names; a name that is no distribution name is refused, exit 1,
    naming the key, and the file is left without it."""
    with conftest.isolated_pivot_dir(runner, tmp_path):
        pathlib.Path(".pivot/config.yaml").write_text("{}\n")
        got = _helper_config_set(runner, _KEYED_INDEX_KEY, value)
    assert got == (exit_code, stdout, stderr, stored)
