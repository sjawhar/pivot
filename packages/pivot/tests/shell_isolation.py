"""Keep the developer's shell settings out of the test processes of Pivot's two suites.

``packages/pivot/tests/conftest.py`` and ``packages/pivot-tui/tests/conftest.py`` each load this
file by path at their top, before their first ``from pivot import`` (``pivot.metrics`` reads
``PIVOT_METRICS`` when it is imported), call ``isolate_from_shell(os.environ)``, and bind
``isolate_session_home`` and ``isolate_home`` into their own namespace so pytest applies them to
their suite. Both load it under one name in ``sys.modules``, so in a run of both suites in one
process the fixtures they bind share one ``_home_ids`` counter (a module that imports or loads this
file for its constants gets another copy, whose fixtures nothing binds).
No conftest above both suites would do: CI runs pivot-tui's suite with ``packages/pivot-tui`` as
its rootdir, which loads no conftest above it. This file imports nothing from Pivot or from either
suite, and importing it changes nothing.
"""

from __future__ import annotations

import itertools
import os
import pathlib
import pwd
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, MutableMapping

# The suite's own inputs, which Pivot's source reads nowhere: CI names its uv in PIVOT_TEST_UV
# after taking uv off PATH (.github/workflows/pr-and-main.yaml), and the other two widen
# generated tests for a long run: PIVOT_DIFFERENTIAL_SEEDS replaces the covering set of each
# agreement and guard test that takes it (tests/cli/test_dry_run_keep_going_generated.py,
# tests/cli/test_start_agreement.py and the others that read it) with a range of its full grid,
# and PIVOT_IGNORE_GIT_CASES widens tests/storage/test_input_ignore_matches_git.py.
SHELL_VARIABLES_KEPT = frozenset(
    {"PIVOT_TEST_UV", "PIVOT_DIFFERENTIAL_SEEDS", "PIVOT_IGNORE_GIT_CASES"}
)

# Shell settings outside PIVOT* that leave too: the shell's virtualenv, and its AWS profile, which
# boto3 looks for in the ~/.aws/config of the HOME that isolate_home replaces and refuses to make
# a client without. tests.helpers.cli_env drops the same names from a command a test starts.
SHELL_VARIABLES_REMOVED = frozenset({"VIRTUAL_ENV", "AWS_PROFILE", "AWS_DEFAULT_PROFILE"})

# One entry of GIT_CONFIG_PARAMETERS in the quoted 'key=value' form every git reads (git 2.47
# writes 'key'='value' for `git -c`, and reads both).
_MAINTENANCE_OFF_PARAMETER = "'maintenance.auto=false'"


def isolate_from_shell(environ: MutableMapping[str, str]) -> None:
    """Take the shell's Pivot settings out of ``environ`` and turn off git's background
    maintenance for the git commands run with it, but for a local push's ``receive-pack``.

    Every ``PIVOT*`` variable but ``SHELL_VARIABLES_KEPT`` leaves, and every name in
    ``SHELL_VARIABLES_REMOVED``.

    Then ``maintenance.auto`` is ``false`` for git, so no ``git commit`` starts ``git maintenance
    run --auto`` in the background, whose lock in ``.git/objects`` races a test that copies the
    repository. git reads its config files (the ``GIT_CONFIG_GLOBAL`` file ``init_git_repo`` sets
    among them), then the ``GIT_CONFIG_KEY_<n>`` and ``GIT_CONFIG_VALUE_<n>`` entries
    ``GIT_CONFIG_COUNT`` counts, then ``GIT_CONFIG_PARAMETERS``, and the last value wins. So the
    setting becomes entry ``GIT_CONFIG_COUNT``, after the shell's own entries, and, where the
    shell set ``GIT_CONFIG_PARAMETERS`` (empty or not), is appended to it as ``git -c`` appends,
    after the shell's own settings there. Neither is added where it is already last, as a child
    pytest inherits it.

    The setting reaches every git command run with ``environ`` except the ``receive-pack`` a
    local ``git push`` starts, for which git clears ``GIT_CONFIG_COUNT`` and
    ``GIT_CONFIG_PARAMETERS`` (on git 2.47.3 a ``--receive-pack`` wrapper saw
    ``GIT_CONFIG_GLOBAL`` but neither of these), and receive-pack runs auto maintenance after it
    receives. Of the two suites only ``tests/test_release_workflow.py`` pushes, and it sets
    ``maintenance.auto = false`` in the gitconfig its ``GIT_CONFIG_GLOBAL`` names, which
    receive-pack still reads.

    A ``GIT_CONFIG_COUNT`` that is not empty and not ASCII digits raises ``ValueError`` before
    anything changes: where the shell's entries end is then unknown.
    """
    count = environ.get("GIT_CONFIG_COUNT", "")
    if count and not (count.isascii() and count.isdigit()):
        raise ValueError(f"GIT_CONFIG_COUNT is {count!r}, not a number of git config entries")
    shell = [
        key
        for key in environ
        if key in SHELL_VARIABLES_REMOVED
        or (key.startswith("PIVOT") and key not in SHELL_VARIABLES_KEPT)
    ]
    for key in shell:
        del environ[key]
    parameters = environ.get("GIT_CONFIG_PARAMETERS")
    # `git -c` puts one space between entries, and in a value git accepts a space inside quotes is
    # never followed by a whole quoted entry: the text after the last space is ours only when the
    # last entry is.
    if parameters is not None and parameters.rpartition(" ")[2] != _MAINTENANCE_OFF_PARAMETER:
        separator = " " if parameters else ""
        environ["GIT_CONFIG_PARAMETERS"] = f"{parameters}{separator}{_MAINTENANCE_OFF_PARAMETER}"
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


_home_ids = itertools.count()


def _new_home(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A new empty directory ``home-<n>`` in pytest's base temporary directory, ``n`` the next of
    ``_home_ids``: a numbered ``mktemp`` lists the whole base directory to pick its number."""
    return str(tmp_path_factory.mktemp(f"home-{next(_home_ids)}", numbered=False))


# What the session points back at the shell's home, each variable mapped to the path under the
# shell's home the programs that read it use by default: docker's config, so fake_gcs_server's
# docker keeps the developer's context and credential helpers, and the XDG cache and data
# directories, so uv's cache ($XDG_CACHE_HOME/uv), its tools and Pythons (under $XDG_DATA_HOME/uv)
# and matplotlib's font cache (under $XDG_CACHE_HOME) stay where they are. XDG_CONFIG_HOME is not
# pointed back: where the shell leaves it unset, a tool's config (git's, uv's) is looked up under
# the test's HOME.
POINTED_BACK = {
    "DOCKER_CONFIG": ".docker",
    "XDG_CACHE_HOME": ".cache",
    "XDG_DATA_HOME": ".local/share",
}


def pointed_back(environ: Mapping[str, str], database_home: str | None) -> dict[str, str]:
    """The variables of ``POINTED_BACK`` to set, each to its path under the shell's home: those
    to which ``environ`` gives no absolute path (unset, empty or relative). Docker and the XDG Base
    Directory Specification read an empty value as unset, the specification and uv ignore a
    relative ``XDG_*`` value, and a relative ``DOCKER_CONFIG`` names another directory once a test
    changes its working directory.

    The shell's home is ``environ``'s ``HOME``, or, where that is unset or empty,
    ``database_home``, the home in the user database's entry. A home that is missing or not an
    absolute path gives none.
    """
    home = environ.get("HOME") or database_home
    if home is None or not pathlib.Path(home).is_absolute():
        return {}
    return {
        variable: str(pathlib.Path(home) / default)
        for variable, default in POINTED_BACK.items()
        if not pathlib.Path(environ.get(variable, "")).is_absolute()
    }


def _database_home() -> str | None:
    """This user's home in the user database, or ``None`` without an entry."""
    try:
        return pwd.getpwuid(os.getuid()).pw_dir
    except KeyError:
        return None


@pytest.fixture(scope="session", autouse=True)
def isolate_session_home(tmp_path_factory: pytest.TempPathFactory) -> Generator[None]:
    """Give the session a ``HOME`` of its own: the one a module-scoped fixture, or a
    session-scoped one a test requests, sees, since pytest sets those up after the autouse
    session fixtures and before the function-scoped ``isolate_home``.

    This process, and every program started with its environment, sees this empty ``HOME`` until
    a test's own replaces it, so boto3 loses the shell's ``~/.aws``, and git and uv lose their
    config under the shell's home, except what they read through an ``XDG_CONFIG_HOME`` the shell
    sets, as Pivot does. The ``pointed_back`` variables are first set to their paths under the
    shell's home, where their programs look by default. None of them is Pivot's configuration.

    All are set through a ``pytest.MonkeyPatch`` of this fixture's own and put back when the
    session ends.
    """
    with pytest.MonkeyPatch.context() as patch:
        for variable, path in pointed_back(os.environ, _database_home()).items():
            patch.setenv(variable, path)
        patch.setenv("HOME", _new_home(tmp_path_factory))
        yield


@pytest.fixture(autouse=True)
def isolate_home(
    isolate_session_home: None, tmp_path_factory: pytest.TempPathFactory
) -> Generator[None]:
    """Give each test a ``HOME`` of its own: a fresh directory beside its ``tmp_path``, not in it.

    ``pivot.config_files.get_global_config_path()`` reads ``pathlib.Path.home()``, so no test
    reads or writes the shell's ``~/.config/pivot/``. ``HOME`` is set through a
    ``pytest.MonkeyPatch`` of this fixture's own, so a test's ``monkeypatch.undo()`` leaves it in
    place, and the ``HOME`` it replaced comes back at the test's teardown. A test that sets
    ``HOME`` itself, in its body or in a function-scoped fixture it requests, keeps its own value:
    pytest sets up a scope's autouse fixtures before its other fixtures.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HOME", _new_home(tmp_path_factory))
        yield
