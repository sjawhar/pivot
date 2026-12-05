from __future__ import annotations

import pathlib

import pytest

from tests import helpers

_HOME = pathlib.Path("/pivot-test-home")


@pytest.mark.parametrize(
    ("host", "extra", "expected"),
    [
        pytest.param(
            {"AWS_PROFILE": "dev", "AWS_DEFAULT_PROFILE": "dev"},
            dict[str, str | None](),
            {"AWS_PROFILE": None, "AWS_DEFAULT_PROFILE": None},
            id="aws-profile-dropped",
        ),
        pytest.param(
            {"AWS_PROFILE": "dev"},
            {"AWS_PROFILE": "pivot-test-no-such-profile"},
            {"AWS_PROFILE": "pivot-test-no-such-profile"},
            id="extra-sets-aws-profile",
        ),
        pytest.param(
            {"PYTHONDONTWRITEBYTECODE": "1"},
            {"PYTHONDONTWRITEBYTECODE": None},
            {"PYTHONDONTWRITEBYTECODE": None},
            id="none-removes-variable",
        ),
        pytest.param(
            dict[str, str](),
            {"PYTHONDONTWRITEBYTECODE": None},
            {"PYTHONDONTWRITEBYTECODE": None},
            id="none-for-absent-variable",
        ),
        pytest.param(
            {"PYTHONDONTWRITEBYTECODE": "1"},
            {"PYTHONDONTWRITEBYTECODE": ""},
            {"PYTHONDONTWRITEBYTECODE": ""},
            id="empty-string-sets-variable",
        ),
        pytest.param(
            {"PIVOT_CACHE_DIR": "/dev-cache", "VIRTUAL_ENV": "/dev-venv"},
            dict[str, str | None](),
            {"PIVOT_CACHE_DIR": None, "VIRTUAL_ENV": None},
            id="pivot-and-virtual-env-dropped",
        ),
        pytest.param(
            {"PIVOT_CACHE_DIR": "/dev-cache"},
            {"PIVOT_CACHE_DIR": "/test-cache"},
            {"PIVOT_CACHE_DIR": "/test-cache"},
            id="extra-sets-pivot-variable",
        ),
        pytest.param(
            {"HOME": "/dev-home"},
            dict[str, str | None](),
            {"HOME": str(_HOME)},
            id="home-is-home",
        ),
        pytest.param(
            {"LANG": "C.UTF-8"},
            dict[str, str | None](),
            {"LANG": "C.UTF-8"},
            id="other-variable-kept",
        ),
    ],
)
def test_cli_env_applies_its_rule(
    monkeypatch: pytest.MonkeyPatch,
    host: dict[str, str],
    extra: dict[str, str | None],
    expected: dict[str, str | None],
) -> None:
    """With the variables a case checks unset in this process except those ``host`` sets,
    ``cli_env(home, **extra)`` gives each its ``expected`` value; ``None`` means the variable is
    not in the environment at all (a key holding ``None`` is not absent)."""
    for key in expected:
        monkeypatch.delenv(key, raising=False)
    for key, value in host.items():
        monkeypatch.setenv(key, value)

    env = helpers.cli_env(_HOME, **extra)

    assert {key: env[key] for key in expected if key in env} == {
        key: value for key, value in expected.items() if value is not None
    }
