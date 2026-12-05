"""Keep the developer's shell settings out of the test processes of Pivot's two suites.

``packages/pivot/tests/conftest.py`` and ``packages/pivot-tui/tests/conftest.py`` each load this
file by path at their top, before their first ``from pivot import`` (``pivot.metrics`` reads
``PIVOT_METRICS`` when it is imported), call ``isolate_from_shell(os.environ)``, and bind
``isolate_home`` into their own namespace so pytest applies it to their suite. No conftest above
both suites would do: CI runs pivot-tui's suite with ``packages/pivot-tui`` as its rootdir, which
loads no conftest above it. This file imports nothing from Pivot or from either suite.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import MutableMapping

# The suite's own inputs, which Pivot's source reads nowhere: CI names its uv in PIVOT_TEST_UV
# after taking uv off PATH (.github/workflows/pr-and-main.yaml), and the other two widen two
# generated tests for a long run (tests/cli/test_dry_run_keep_going_generated.py,
# tests/storage/test_input_ignore_matches_git.py).
SHELL_VARIABLES_KEPT = frozenset(
    {"PIVOT_TEST_UV", "PIVOT_DIFFERENTIAL_SEEDS", "PIVOT_IGNORE_GIT_CASES"}
)


def isolate_from_shell(environ: MutableMapping[str, str]) -> None:
    """Take the shell's Pivot settings out of ``environ`` and turn off git's background
    maintenance for every git command run with it.

    Every ``PIVOT*`` variable but ``SHELL_VARIABLES_KEPT`` leaves, and ``VIRTUAL_ENV``,
    ``AWS_PROFILE`` and ``AWS_DEFAULT_PROFILE``: the rule ``tests.helpers.cli_env`` applies to a
    pivot command a test starts, applied to the test process. The profile goes because
    ``isolate_home`` replaces the ``HOME`` whose ``~/.aws/config`` defines it, and boto3 refuses
    to make a client for a profile it cannot find.

    Then ``maintenance.auto`` = ``false`` becomes git config entry ``GIT_CONFIG_COUNT``, after the
    shell's own entries: git reads ``GIT_CONFIG_KEY_<n>`` and ``GIT_CONFIG_VALUE_<n>`` after its
    config files (the ``GIT_CONFIG_GLOBAL`` file ``init_git_repo`` sets among them) and the last
    value wins, so no ``git commit`` starts ``git maintenance run --auto`` in the background, whose
    lock in ``.git/objects`` races a test that copies the repository. An entry already last, as a
    child pytest inherits it, is not added again.

    A ``GIT_CONFIG_COUNT`` that is not empty and not ASCII digits raises ``ValueError`` before
    anything changes: where the shell's entries end is then unknown.
    """
    count = environ.get("GIT_CONFIG_COUNT", "")
    if count and not (count.isascii() and count.isdigit()):
        raise ValueError(f"GIT_CONFIG_COUNT is {count!r}, not a number of git config entries")
    shell = [
        key
        for key in environ
        if key in ("VIRTUAL_ENV", "AWS_PROFILE", "AWS_DEFAULT_PROFILE")
        or (key.startswith("PIVOT") and key not in SHELL_VARIABLES_KEPT)
    ]
    for key in shell:
        del environ[key]
    entries = int(count or "0")
    last = entries - 1
    if (
        entries
        and environ.get(f"GIT_CONFIG_KEY_{last}") == "maintenance.auto"
        and environ.get(f"GIT_CONFIG_VALUE_{last}") == "false"
    ):
        return
    environ[f"GIT_CONFIG_KEY_{entries}"] = "maintenance.auto"
    environ[f"GIT_CONFIG_VALUE_{entries}"] = "false"
    environ["GIT_CONFIG_COUNT"] = str(entries + 1)


@pytest.fixture(autouse=True)
def isolate_home(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each test a ``HOME`` of its own: a fresh directory beside its ``tmp_path``, not in it.

    ``pivot.config_files.get_global_config_path()`` reads ``pathlib.Path.home()``, so no test
    reads or writes the shell's ``~/.config/pivot/``. A test that sets ``HOME`` itself, in its
    body or in a fixture it requests, keeps its own value: autouse fixtures run first.
    """
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
