# pyright: reportMissingImports=false, reportImplicitRelativeImport=false
from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import importlib
import importlib.util
import json
import linecache
import logging
import multiprocessing as mp
import os
import pathlib
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import types
import urllib.error
import urllib.request
import uuid
import zipimport
from collections.abc import AsyncGenerator, Callable, Generator
from multiprocessing import reduction
from typing import TYPE_CHECKING, cast

import _pytest.assertion.rewrite as pytest_rewrite
import click.testing
import pytest
from moto import server as moto_server
from moto.core import utils as moto_utils

from tests import owner_access

# shell_isolation.py runs before the first `from pivot` below: pivot.metrics reads PIVOT_METRICS
# when it is imported. pivot-tui's conftest loads it under the same name, so in a run of both
# suites in one process both conftests bind the fixtures of one module.
_SHELL_ISOLATION = "pivot_tests_shell_isolation"
if _SHELL_ISOLATION not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        _SHELL_ISOLATION, pathlib.Path(__file__).with_name("shell_isolation.py")
    )
    assert _spec is not None and _spec.loader is not None
    sys.modules[_SHELL_ISOLATION] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules[_SHELL_ISOLATION])
sys.modules[_SHELL_ISOLATION].isolate_from_shell(os.environ)
isolate_session_home = sys.modules[_SHELL_ISOLATION].isolate_session_home
isolate_home = sys.modules[_SHELL_ISOLATION].isolate_home

from pivot import (  # noqa: E402
    archive_scope,
    discovery,
    fingerprint,
    installed_distributions,
    library_logs,
    loaded_source,
    project,
    read_warnings,
    restored_archive,
    stage_code,
)
from pivot.compose import Pipeline  # noqa: E402
from pivot.config import io as config_io  # noqa: E402
from pivot.executor import core as executor_core  # noqa: E402
from pivot.registry import PipelineLike, StageRegistry  # noqa: E402
from pivot.storage import run_writes  # noqa: E402
from tests import helpers  # noqa: E402

_tests_dir = pathlib.Path(__file__).parent
if str(_tests_dir) not in sys.path:
    sys.path.insert(0, str(_tests_dir))
_tests_root = _tests_dir.parent
_assertion_source_pid = os.getpid()
if str(_tests_root) not in sys.path:
    sys.path.insert(0, str(_tests_root))
pythonpath = os.environ.get("PYTHONPATH")
if pythonpath:
    os.environ["PYTHONPATH"] = os.pathsep.join([str(_tests_root), pythonpath])
else:
    os.environ["PYTHONPATH"] = str(_tests_root)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from pytest_mock import MockerFixture
    from types_aiobotocore_s3 import S3Client

    from pivot.engine.engine import Engine
    from pivot.engine.types import OutputEvent
    from pivot.types import OutputMessage

# Type alias for git_repo fixture: (repo_path, commit_fn)
GitRepo = tuple[pathlib.Path, Callable[[str], str]]

# Each xdist worker spawns loky workers + Manager; ~2 GB per worker needed
_MEMORY_PER_WORKER_BYTES = 2 * 1024**3
# Hard cap on worker count to prevent resource exhaustion
_MAX_WORKERS_CAP = 16


def pytest_configure() -> None:
    """Give every process the suite starts SIGINT at its default disposition.

    A background job of a non-interactive shell (``cmd &`` in a script) starts with SIGINT
    ignored, and an ignored signal stays ignored across exec, through ``uv run`` too. The tests
    that press Ctrl-C on pivot would then wait out their timeouts. A handled signal resets to the
    default on exec, so installing Python's own handler here gives each child the default.
    """
    if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.default_int_handler)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--split-record",
        metavar="FILE",
        help="write the part's number, the number of parts, and a digest of the list of tests they"
        + " divide, for scripts/check_split.py",
    )


# trylast, so the list is the one pytest-split splits, after every other selection: its own hook is
# trylast too and registers later, so it runs after this one. Were it to run first, each part would
# record its own tests alone, and the check would fail.
@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Write the record ``--split-record`` asks for.

    Under pytest-xdist each worker collects the whole list and the controller collects nothing. The
    first worker writes the record; xdist stops a run whose workers got different tests to run.
    """
    # The default is for a run that finds this conftest only as it collects, such as `pytest
    # packages`: the option is then unknown.
    record: str | None = config.getoption("--split-record", default=None)
    worker: dict[str, str] = getattr(config, "workerinput", {})
    if record is None or worker.get("workerid", "gw0") != "gw0":
        return
    ids = "\n".join(item.nodeid for item in items)
    content = {
        "part": config.getoption("--group"),
        "parts": config.getoption("--splits"),
        "tests": len(items),
        "digest": hashlib.sha256(ids.encode()).hexdigest(),
    }
    pathlib.Path(record).write_text(json.dumps(content), encoding="utf-8")


@pytest.hookimpl(tryfirst=True, optionalhook=True)
def pytest_xdist_auto_num_workers(config: pytest.Config) -> int:
    """Cap ``-n auto`` based on cgroup memory, not CPU count.

    Each xdist worker spawns loky workers + a multiprocessing Manager,
    so ~2 GB per worker is needed. Falls back to min(cpu_count, 8)
    outside containers, capped at 16 workers.
    """
    try:
        cpu_count = len(os.sched_getaffinity(0))
    except AttributeError:
        cpu_count = os.cpu_count() or 1
    limit_bytes = _get_cgroup_memory_limit_bytes()
    if limit_bytes is not None:
        workers = min(limit_bytes // _MEMORY_PER_WORKER_BYTES, cpu_count)
    else:
        # Fallback: cap at 8 workers outside containers (conservative default)
        workers = min(cpu_count, 8)
    return max(1, min(workers, _MAX_WORKERS_CAP))


def _get_cgroup_memory_limit_bytes() -> int | None:
    try:
        v2 = pathlib.Path("/sys/fs/cgroup/memory.max")
        if v2.exists():
            text = v2.read_text().strip()
            if text != "max":
                return int(text)

        v1 = pathlib.Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        if v1.exists():
            limit = int(v1.read_text().strip())
            # Threshold: 2^60 bytes (~1 EB) — skip unrealistic limits
            if limit < (1 << 60):
                return limit
    except (OSError, ValueError):
        # Ignore if cgroup files are unreadable (non-Linux, CI, or permission issues)
        pass

    return None


@pytest.fixture
def tmp_path(tmp_path: pathlib.Path) -> Generator[pathlib.Path]:
    """pytest's ``tmp_path``, with owner access given back to every directory in it at teardown.

    Pivot publishes cache trees read-only (0o555), and some tests take a directory's write or read
    bit to reach an error path. pytest's delete makes a directory writable only after it fails to
    remove a file in it, so it cannot remove the subdirectories of a read-only directory that holds
    only directories, nor anything in a directory its owner cannot read. One such tree left behind
    stopped the next run that reused the same ``--basetemp`` at start.
    """
    yield tmp_path
    owner_access.restore_owner_access(tmp_path)


@pytest.fixture(autouse=True)
def reads_closed() -> Generator[None]:
    """Fail each row that leaves a settle read open (`library_logs.kept_for_stage`), and close
    what it left: the reads open are counted for the whole process, so a reader a row left
    hanging fails that row, by an error at its teardown, and no later one."""
    yield
    left = len(library_logs._TAKEN.reads)
    library_logs._TAKEN.reads.clear()
    root = logging.getLogger()
    if library_logs._TAKEN in root.handlers:
        root.handlers = [handler for handler in root.handlers if handler is not library_logs._TAKEN]
    assert left == 0, f"the row left {left} settle read(s) open"


@pytest.fixture
def tmp_pipeline_dir() -> Generator[pathlib.Path]:
    with tempfile.TemporaryDirectory() as tmpdir:
        yield pathlib.Path(tmpdir)


@pytest.fixture
def sample_data_file(tmp_pipeline_dir: pathlib.Path) -> pathlib.Path:
    data_file = tmp_pipeline_dir / "data.csv"
    data_file.write_text("id,value\n1,10\n2,20\n3,30\n")
    return data_file


@pytest.fixture
def test_pipeline(tmp_path: pathlib.Path) -> Generator[PipelineLike]:
    """Provide a fresh Pipeline for tests.

    Note: This fixture does NOT mock the project root. Tests that register
    stages with path annotations should either:
    1. Use mock_discovery fixture (which mocks project root)
    2. Or explicitly mock project._project_root_cache themselves
    """
    pipeline = Pipeline("test", root=tmp_path)
    yield pipeline


@pytest.fixture
def mock_discovery(
    test_pipeline: PipelineLike,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> PipelineLike:
    """Mock discover_pipeline to return the test_pipeline.

    Use this fixture for CLI tests that need stages to be discovered
    without creating actual pivot.yaml or pipeline.py files.

    This fixture:
    - Creates .pivot and .git directories in the pipeline root
    - Changes cwd to the pipeline root
    - Sets project._project_root_cache to the pipeline root
    - Mocks discover_pipeline to return test_pipeline
    - Mocks get_pipeline_from_context for cli_helpers

    Tests using this fixture should NOT use isolated_filesystem() since
    this fixture already sets up the environment correctly.

    Note: The test_pipeline fixture is automatically used.
    """
    from pivot import discovery
    from pivot.cli import decorators as cli_decorators

    # Set up filesystem environment
    (test_pipeline.root / ".pivot").mkdir(exist_ok=True)
    (test_pipeline.root / ".git").mkdir(exist_ok=True)
    monkeypatch.chdir(test_pipeline.root)

    # Mock discovery
    mocker.patch.object(discovery, "discover_pipeline", return_value=test_pipeline)
    mocker.patch.object(project, "_project_root_cache", test_pipeline.root)
    mocker.patch.object(cli_decorators, "get_pipeline_from_context", return_value=test_pipeline)
    return test_pipeline


@pytest.fixture
def test_registry() -> StageRegistry:
    """Provide a fresh StageRegistry for tests that need direct registry access."""
    return StageRegistry()


_PIVOT_LOGGERS = ("pivot", "pivot.project", "pivot.executor", "pivot.registry", "")


@pytest.fixture(scope="session")
def _default_project_root(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Session-scoped default project root with .pivot directory.

    Provides a fallback project root for tests that don't explicitly set one.
    This prevents ProjectNotInitializedError when code calls get_project_root().
    """
    root = tmp_path_factory.mktemp("default_project")
    (root / ".pivot").mkdir()
    (root / ".git").mkdir()
    return root


@pytest.fixture(autouse=True)
def reset_pivot_state(_default_project_root: pathlib.Path) -> Generator[None]:
    """Reset global pivot state between tests.

    CliRunner can leave the project root cache pointing to old directories and merged
    config cached.

    Sets project root to a default directory with .pivot to prevent
    ProjectNotInitializedError. Tests that need a specific project root
    should use set_project_root, mock_discovery, or pipeline_dir fixtures.

    Tests using isolated_filesystem() that create their own .pivot should
    reset the cache: project.forget_root()
    """
    project._project_root_cache = _default_project_root
    config_io.clear_config_cache()
    installed_distributions.reset()
    read_warnings.reset()
    for name in _PIVOT_LOGGERS:
        logging.getLogger(name).handlers.clear()
    yield
    project.forget_root()


@functools.cache
def _assertion_source(filename: str) -> bytes | str:
    # Rewriting changes code, not source ownership. Bootstrap only files unchanged since this
    # process started. pytest's rewriter compiles the source itself and writes its own cache into
    # `__pycache__` after start, so CPython's bytecode check does not apply to these modules.
    # The code passed with these bytes is the rewritten code pytest ran (`_assertion_code`).
    data, _code, why = loaded_source._verified_file(
        filename, loaded_source._process_start_ns(), bytecode=False
    )
    if data is not None:
        return data
    assert why is not None, "a refused file names why"
    return why


@functools.cache
def _assertion_code(filename: str, config: pytest.Config) -> types.CodeType:
    # pytest's rewrite of the file; bytes edited after verification only leave functions unreadable.
    _stat, code = pytest_rewrite._rewrite_test(pathlib.Path(filename), config)
    return code


def declare_rewritten_source(module: types.ModuleType, config: pytest.Config) -> None:
    """Declare the source of ``module`` when it is a rewritten test or conftest module of this
    package, not a test project: its file's bytes when unchanged since before this process
    started, else why not (a file saved just before the run), which the warning of a check of a
    stage it defines then names, as does the record a worker is sent."""
    namespace = vars(module)
    # Source-state regressions install their own empty authority. Bootstrap would make their
    # unknown-code and callback controls depend on fixture ordering.
    if namespace.get("_PIVOT_SOURCE_ISOLATION"):
        return
    if not isinstance(namespace.get("__loader__"), pytest_rewrite.AssertionRewritingHook):
        return
    filename = namespace.get("__file__")
    if not isinstance(filename, str) or not (
        pathlib.Path(filename).resolve().is_relative_to(_tests_dir.resolve())
    ):
        return
    source = _assertion_source(filename)
    if isinstance(source, str):
        # The record of pytest's one run of the module, with why its source is unreadable, kept
        # when an import session ends (`loaded_source.prune`); a second record would count a
        # second run.
        if loaded_source.file_record(filename) is None:
            loaded_source.record_loaded_module(module, None, source)
    else:
        loaded_source._record_initial_source(
            module, filename, source, _assertion_code(filename, config)
        )


@pytest.fixture(autouse=True)
def _record_assertion_rewritten_test_source(request: pytest.FixtureRequest) -> None:
    """Declare this package's rewritten test and conftest modules (``declare_rewritten_source``)."""
    if os.getpid() != _assertion_source_pid:
        return
    for module in [getattr(request, "module", None), *request.config.pluginmanager.get_plugins()]:
        if isinstance(module, types.ModuleType):
            declare_rewritten_source(module, request.config)


@pytest.fixture(autouse=True)
def restore_zipimport() -> Generator[None]:
    """Give the next test zipimport as this test found it, and no parent archive lookup running.

    zipimport keeps the directory of each archive it reads in one module-level dict for the life
    of the process, and a child's overlay installs its readers in zipimport's namespace
    (``restored_archive.serve_data``) until it closes. Left behind, an archive a test makes, a
    table it edits in place, or the readers of an overlay a failing test never closed reach every
    later test of the worker. Each name of zipimport's namespace gets back the value the test
    found; the directory cache is the dict object the test started with, holding the entries it
    held, each plain-``dict`` table with the entries it had; the served readers
    ``restored_archive`` counts as zipimport's own are as they stood; and no parent lookup is
    left running on this thread (``archive_scope.leave``). ``restore_stage_pool_picklers``
    requests this fixture, so all of it is put back after the test's ``monkeypatch`` changes are
    undone and its import session ends.
    """
    names: dict[str, object] = zipimport.__dict__
    held = dict(names)
    cache = cast("dict[str, object]", names["_zip_directory_cache"])
    entries = {
        key: (table, dict(cast("dict[str, object]", table)) if type(table) is dict else None)
        for key, table in cache.items()
    }
    served = list(restored_archive._SERVED)
    yield
    for name in names.keys() - held.keys():
        del names[name]
    names.update(held)
    cache.clear()
    for key, (table, contents) in entries.items():
        cache[key] = table
        if contents is not None:
            table = cast("dict[str, object]", table)
            table.clear()
            table.update(contents)
    restored_archive._SERVED[:] = served
    archive_scope.leave()


@pytest.fixture(autouse=True)
def restore_stage_pool_picklers(
    restore_zipimport: None, monkeypatch: pytest.MonkeyPatch
) -> Generator[None]:
    """Restore pool pickler hooks without importing optional joblib.

    The test's ``monkeypatch`` changes are undone first, so an undo cannot reinstall a hook or
    delete one already restored. ``restore_import_machinery`` requests this fixture, so its import
    session ends before that undo.
    """
    missing = object()
    picklers: list[tuple[type, object]] = [
        (
            reduction.ForkingPickler,
            vars(reduction.ForkingPickler).get("reducer_override", missing),
        )
    ]
    joblib_pool = sys.modules.get("joblib.pool")
    if joblib_pool is not None:
        pickler: type = joblib_pool.CustomizablePickler
        picklers.append((pickler, vars(pickler).get("reducer_override", missing)))
    yield
    monkeypatch.undo()
    loaded_pool = sys.modules.get("joblib.pool")
    if joblib_pool is None and loaded_pool is not None:
        picklers.append((loaded_pool.CustomizablePickler, missing))
    for pickler, original in picklers:
        if original is missing:
            if "reducer_override" in vars(pickler):
                delattr(pickler, "reducer_override")
        else:
            pickler.reducer_override = original


@contextlib.contextmanager
def restored_import_machinery() -> Generator[None]:
    """Give back the import machinery the block started with (``restore_import_machinery``).

    Closing the block's import session puts back the ``sys.path`` entries the session displaced
    when it started (``discovery._end_import_session``), also an entry that a ``MonkeyPatch``
    context inside the block prepended and has already removed. ``sys.path`` is restored after
    that close, so a finished test's project root never stays on a later test's import path.
    """
    path = list(sys.path)
    meta_path = list(sys.meta_path)
    path_hooks = list(sys.path_hooks)
    importer_cache = dict(sys.path_importer_cache)
    spec_from_file_location = importlib.util.spec_from_file_location
    session = discovery._import_session
    yield
    if discovery._import_session is not None and discovery._import_session is not session:
        discovery._close_import_session(discovery._import_session)
    sys.path[:] = path
    sys.meta_path[:] = meta_path
    sys.path_hooks[:] = path_hooks
    sys.path_importer_cache.clear()
    sys.path_importer_cache.update(importer_cache)
    importlib.util.spec_from_file_location = spec_from_file_location


@pytest.fixture(autouse=True)
def restore_import_machinery(restore_stage_pool_picklers: None) -> Generator[None]:
    """Give the next test the import machinery this test started with.

    One pytest-xdist worker runs many tests in one process. A test that installs Pivot's user-code
    loader (``discovery.install_user_code_loader``, as a worker's initializer does) or runs a
    discovery changes process-wide import state: ``sys.path``, ``sys.meta_path``,
    ``sys.path_hooks``, ``sys.path_importer_cache``, ``importlib.util.spec_from_file_location``,
    and the import session a discovery leaves for fingerprinting and workers, with its records of
    loaded source. Left behind, they change what a later test imports and fingerprints: a finished
    test's root with a ``json.py`` in it shadows the module in every later worker. The session is
    ended before ``restore_stage_pool_picklers`` undoes the test's ``sys.modules`` changes through
    ``monkeypatch``; this fixture requests that fixture for that order.
    """
    with restored_import_machinery():
        yield


@dataclasses.dataclass(slots=True)
class FactCheck:
    """Check mode (``fact_check``): while ``on``, each composite read
    ``fingerprint.located_hold`` takes by its facts (``fingerprint._facts_hold``) is also asked
    in full and counted (``compared``), and each whose answer differs, or whose lookup now reads
    other facts than the ones held, is described in ``differences``. A difference names an input
    of the lookup it does not record, even where the answer happens to match. A test in a module
    whose ``pytestmark`` turns check mode on, and that counts the lookups Pivot makes itself,
    requests ``fact_check`` and sets ``on`` to False."""

    compared: int = 0
    differences: list[str] = dataclasses.field(default_factory=list[str])
    on: bool = True

    def compare(
        self, read: fingerprint._Read, answer: object, facts: Mapping[fingerprint._Read, object]
    ) -> None:
        """Make the lookup of ``read`` in full where the active stage scope reads the workspace
        (``fingerprint.scope_foresee``), as each lookup taken by its facts reads it
        (``fingerprint._same_scope``), and add how its answer and the facts it reads differ from
        ``answer`` and the held ``facts``."""
        observed = dict[fingerprint._Read, object]()

        def seen(op: str, path: str, found: object) -> None:
            observed.setdefault(
                fingerprint._import_fact(op, path), fingerprint.import_answer(op, found)
            )

        now = fingerprint._ask(read, fingerprint.scope_foresee(), seen)
        held = {fact: found for fact, found in facts.items() if fact != read}
        self.compared += 1
        missing = object()
        differing = sorted(
            (str(fact), held.get(fact, missing), observed.get(fact, missing))
            for fact in held.keys() | observed.keys()
            if held.get(fact, missing) != observed.get(fact, missing)
        )
        if now != answer or differing:
            self.differences.append(f"{read}: held {answer!r}, now {now!r}; facts {differing!r}")


@pytest.fixture
def fact_check(monkeypatch: pytest.MonkeyPatch) -> Generator[FactCheck]:
    """Check mode for a test file that makes module lookups (``FactCheck``): each lookup a memo
    takes by its facts (``fingerprint._facts_hold``, wrapped for the test) is also made in full,
    and the test fails where its answer or the facts it reads differ from the held ones. pytest's
    assertion rewriter, a finder of ``sys.meta_path`` Pivot does not model and a run of Pivot
    does not have, is taken off it for the test, so a lookup reaches the facts check instead of
    being asked again in full."""
    check = FactCheck()
    facts_hold = fingerprint._facts_hold

    def checked(
        memo: dict[tuple[str, int | str], fingerprint._MemoEntry] | None,
        read: fingerprint._Read,
        answer: object,
        reads: Mapping[fingerprint._Read, object],
    ) -> bool:
        if not facts_hold(memo, read, answer, reads):
            return False
        if check.on:
            assert memo is not None
            check.compare(read, answer, memo[(f"located:{read[0]}", read[1])].reads)
        return True

    monkeypatch.setattr(fingerprint, "_facts_hold", checked)
    monkeypatch.setattr(
        sys,
        "meta_path",
        [
            finder
            for finder in sys.meta_path
            if not isinstance(finder, pytest_rewrite.AssertionRewritingHook)
        ],
    )
    yield check
    assert not check.differences, check.differences


@pytest.fixture
def settled_around_a_note(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[str], None]:
    """Settle each stage of the project whose `pipeline.py` is the text given
    (`helpers.discover_project`) inside one fingerprint pass, as a run settles stages between
    worker results (`stage_code.stage_code`), then, after a note of the run's writes that changed
    nothing, settle each again: each worker lookup the first settles made is then taken by its
    facts, which check mode (`fact_check`) compares with the lookup made in full."""

    def settle(pipeline_text: str) -> None:
        pipeline = helpers.discover_project(tmp_path, monkeypatch, {}, pipeline_text)
        root = tmp_path / "project"
        names = sorted(pipeline.list_stages())
        with fingerprint.fingerprint_pass():
            for _ in range(2):
                for name in names:
                    stage_code.stage_code(pipeline, pipeline.get_stage(name), root, foresee=None)
                run_writes.disk_written()

    return settle


@pytest.fixture
def set_project_root(tmp_path: pathlib.Path, mocker: MockerFixture) -> Generator[pathlib.Path]:
    """Set project root to tmp_path for tests that register stages with temp paths.

    Creates .pivot directory so project root discovery works.
    Also creates .git for fingerprinting and other git-dependent operations.
    """
    mocker.patch.object(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir(exist_ok=True)
    (tmp_path / ".git").mkdir(exist_ok=True)
    yield tmp_path


_VENV_LIBRARY = "pivot_test_native_ext"


@pytest.fixture
def venv_inside_root_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[pathlib.Path]:
    """A project whose virtualenv sits inside its root, as `uv venv` in the project makes.

    `pipeline.py` imports a library from `<root>/.venv/.../site-packages` that, like numpy's C
    extension, fails when imported a second time in one process.
    """
    site_packages = tmp_path / ".venv" / "lib" / "python3.13" / "site-packages"
    library = site_packages / _VENV_LIBRARY
    library.mkdir(parents=True)
    (library / "__init__.py").write_text(
        "import pathlib\n"
        + "_marker = pathlib.Path(__file__).with_name('imported')\n"
        + "if _marker.exists():\n"
        + "    raise ImportError('cannot load module more than once per process')\n"
        + "_marker.touch()\n"
    )
    (tmp_path / "pipeline.py").write_text(
        "from typing import TypedDict\n\n"
        + f"import {_VENV_LIBRARY}\n"
        + "from pivot.compose import Pipeline, stage\n\n\n"
        + "class TrainOutputs(TypedDict):\n    model: str\n    score: str\n\n\n"
        + "@stage\n"
        + "def train() -> TrainOutputs:\n"
        + '    return {"model": "m", "score": "1"}\n\n\n'
        + 'with Pipeline("venv") as pipeline:\n'
        + "    train()\n"
    )
    (tmp_path / ".git").mkdir()
    (tmp_path / ".pivot").mkdir()
    monkeypatch.syspath_prepend(str(site_packages))
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    monkeypatch.chdir(tmp_path)
    yield tmp_path
    sys.modules.pop(_VENV_LIBRARY, None)


def init_git_repo(path: pathlib.Path, monkeypatch: pytest.MonkeyPatch | None = None) -> None:
    """Initialize a git repo with user config at the given path.

    This is a helper function for tests that need git in a path they control.
    For tests that just need a standard git repo, use the `git_repo` fixture.

    Args:
        path: Directory to initialize as a git repository.
        monkeypatch: Optional MonkeyPatch to set GIT_CONFIG_GLOBAL, avoiding 2 subprocess calls.
    """
    # Resolve to absolute path to avoid issues with cwd changes
    abs_path = path.resolve()
    if monkeypatch is not None:
        # Use GIT_CONFIG_GLOBAL to avoid per-repo config subprocess calls
        # Place config in parent directory to avoid it being included in git commits
        config_file = abs_path.parent / f".gitconfig_test_{abs_path.name}"
        config_file.write_text("[user]\n\temail = test@test.com\n\tname = Test\n")
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config_file))
        subprocess.run(["git", "init"], cwd=abs_path, check=True, capture_output=True)
    else:
        # Fallback: configure per-repo (3 subprocess calls)
        subprocess.run(["git", "init"], cwd=abs_path, check=True, capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"],
            cwd=abs_path,
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"], cwd=abs_path, check=True, capture_output=True
        )


@contextlib.contextmanager
def stage_module_isolation(path: pathlib.Path) -> Generator[None]:
    """Add path to sys.path and ensure 'stages' module is freshly imported.

    Cleans up sys.path and removes cached 'stages' module on exit to prevent
    test pollution. Use this in fixtures that need to import a stages.py file
    from a test-specific directory.

    Example:
        @pytest.fixture
        def my_pipeline(tmp_path: Path, mocker: MockerFixture) -> Generator[Path]:
            # ... setup ...
            mocker.patch.object(project, "_project_root_cache", tmp_path)
            with stage_module_isolation(tmp_path):
                yield tmp_path
    """
    if "stages" in sys.modules:
        del sys.modules["stages"]
    path_str = str(path)
    sys.path.insert(0, path_str)
    try:
        yield
    finally:
        # Guard against ValueError if path was removed by other code
        if path_str in sys.path:
            sys.path.remove(path_str)
        if "stages" in sys.modules:
            del sys.modules["stages"]


@pytest.fixture
def git_repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> GitRepo:
    """Create a git repo in tmp_path, return (path, commit_fn).

    Uses GIT_CONFIG_GLOBAL to configure user settings with a single subprocess call
    instead of 3, improving test performance.
    """
    init_git_repo(tmp_path, monkeypatch)

    def commit(message: str) -> str:
        subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", message], cwd=tmp_path, check=True, capture_output=True
        )
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return result.stdout.strip()

    return tmp_path, commit


@pytest.fixture(scope="session", autouse=True)
def clear_source_caches() -> Generator[None]:
    """Clear linecache and importlib caches at session start.

    This prevents stale bytecode/source cache from causing fingerprinting tests
    to fail when source files have changed. inspect.getsource() relies on
    linecache, which can return outdated content if not cleared.
    """
    linecache.clearcache()
    importlib.invalidate_caches()
    yield


@pytest.fixture(scope="session", autouse=True)
def start_resource_trackers() -> Generator[None]:
    """Start process trackers before any in-process Textual capture begins."""
    executor_core.start_resource_trackers()
    yield


@pytest.fixture(scope="session", autouse=True)
def cleanup_worker_pool() -> Generator[None]:
    """Kill loky worker pool at end of test session to prevent orphaned workers."""
    yield
    executor_core._cleanup_worker_pool()


# Type alias for make_valid_lock_content fixture
# Returns dict matching StorageLockData structure (code_manifest, params, deps, outs)
ValidLockContentFactory = Callable[..., dict[str, object]]


@pytest.fixture
def make_valid_lock_content() -> ValidLockContentFactory:
    """Factory fixture for creating valid lock file data with all required fields."""

    def _factory(
        code_manifest: dict[str, str] | None = None,
        params: dict[str, object] | None = None,
        deps: list[dict[str, object]] | None = None,
        outs: list[dict[str, object]] | None = None,
    ) -> dict[str, object]:
        return {
            "code_manifest": code_manifest or {},
            "params": params or {},
            "deps": deps or [],
            "outs": outs or [],
        }

    return _factory


@pytest.fixture
def pipeline_dir(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Set up a temporary pipeline directory with .pivot marker.

    Creates `.pivot` directory but NOT pivot.yaml, allowing tests to register
    stages programmatically without auto-discovery. Tests that need pivot.yaml
    (e.g., those using CLI commands that trigger auto-discovery) should define
    a local fixture override that creates pivot.yaml.
    """
    (tmp_path / ".pivot").mkdir()
    monkeypatch.chdir(tmp_path)
    project.forget_root()
    return tmp_path


@pytest.fixture
def stages_dir(pipeline_dir: pathlib.Path) -> pathlib.Path:
    """Return the stages directory, creating it if needed."""
    dir_path = pipeline_dir / ".pivot" / "stages"
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


@pytest.fixture
def runner() -> click.testing.CliRunner:
    """Create a CLI runner for testing."""
    return click.testing.CliRunner()


@contextlib.contextmanager
def isolated_pivot_dir(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> Generator[pathlib.Path]:
    """Context manager for isolated filesystem with .pivot directory.

    Use this instead of runner.isolated_filesystem() for tests that need
    real pipeline discovery (not using mock_discovery fixture).

    Creates .pivot and .git directories and resets the project root cache
    so find_project_root() discovers the isolated directory.

    Example:
        def test_something(runner, tmp_path):
            with isolated_pivot_dir(runner, tmp_path) as cwd:
                Path("pipeline.py").write_text("...")
                result = runner.invoke(cli, ["status"])
    """
    with runner.isolated_filesystem(temp_dir=tmp_path):
        cwd = pathlib.Path.cwd()
        (cwd / ".pivot").mkdir()
        (cwd / ".git").mkdir()
        project.forget_root()
        yield cwd


@pytest.fixture
def output_queue() -> Generator[mp.Queue[OutputMessage]]:
    """Create a multiprocessing queue for worker output using spawn context.

    Uses spawn context to match production behavior and avoid Python 3.13+
    deprecation warnings about fork() in multi-threaded contexts.
    """
    spawn_ctx = mp.get_context("spawn")
    q: mp.Queue[OutputMessage] = spawn_ctx.Queue()
    try:
        yield q
    finally:
        q.close()
        with contextlib.suppress(OSError, ValueError):
            q.join_thread()


@pytest.fixture
async def test_engine(test_pipeline: PipelineLike) -> AsyncGenerator[Engine]:
    """Provide a context-managed Engine instance.

    The engine is properly closed after each test to ensure sinks are cleaned up.
    """
    from pivot.engine.engine import Engine

    async with Engine(pipeline=test_pipeline) as eng:
        yield eng


@pytest.fixture
def worker_env(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Set up worker execution environment with cache and stages directories."""
    cache_dir = tmp_path / ".pivot" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "files").mkdir(exist_ok=True)
    (tmp_path / ".pivot" / "stages").mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path)
    return cache_dir


# =============================================================================
# RPC Test Utilities
# =============================================================================


def send_rpc(
    sock_path: pathlib.Path, method: str, params: dict[str, object] | None = None
) -> dict[str, object]:
    """Send JSON-RPC request via Unix socket and return response.

    This is a synchronous helper for integration tests that need to communicate
    with the engine's RPC server via agent.sock.

    Args:
        sock_path: Path to the Unix socket (typically .pivot/agent.sock).
        method: JSON-RPC method name (e.g., "status", "run", "events_since").
        params: Optional parameters for the method.

    Returns:
        Parsed JSON response as a dict.
    """
    import json
    import socket

    request: dict[str, object] = {"jsonrpc": "2.0", "id": 1, "method": method}
    if params:
        request["params"] = params

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(5.0)
        sock.connect(str(sock_path))
        sock.sendall(json.dumps(request).encode() + b"\n")
        response = sock.recv(4096).decode()
    return json.loads(response)


class AsyncEventCaptureSink:
    """Async sink that captures all events for inspection."""

    def __init__(self) -> None:
        self.events: list[OutputEvent] = []

    async def handle(self, event: OutputEvent) -> None:
        self.events.append(event)

    async def close(self) -> None:
        pass


@pytest.fixture
def minimal_pipeline(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, test_pipeline: PipelineLike
) -> PipelineLike:
    """Set up a minimal pipeline for testing."""
    from pivot import config

    monkeypatch.setattr(config, "get_cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setattr(config, "get_state_dir", lambda: tmp_path / "state")
    monkeypatch.chdir(tmp_path)

    (tmp_path / ".pivot").mkdir(exist_ok=True)
    (tmp_path / ".git").mkdir(exist_ok=True)

    return test_pipeline


# =============================================================================
# tests.helpers default pipeline
# =============================================================================


@pytest.fixture(autouse=True)
def bind_test_pipeline_helper(request: pytest.FixtureRequest) -> Generator[None]:
    """Point tests.helpers' default pipeline at the test_pipeline fixture.

    Active only for tests that request test_pipeline (directly or through
    mock_discovery, minimal_pipeline, test_engine, ...), so register_test_stage()
    registers into that pipeline without an explicit pipeline argument.
    """
    if "test_pipeline" not in request.fixturenames:
        yield
        return
    from tests import helpers

    helpers.set_test_pipeline(request.getfixturevalue("test_pipeline"))
    yield
    helpers.set_test_pipeline(None)


# =============================================================================
# S3 (moto)
# =============================================================================


@pytest.fixture(scope="session")
def moto_services() -> Generator[dict[str, str]]:
    """Serve moto in-process, replacing pytest-aioboto3's moto_services.

    The plugin's fixture runs ``moto_server`` as a subprocess with stdout/stderr
    piped and never read; after ~70 requests in one pytest process the pipe
    buffer fills with request logs, moto_server blocks writing, and every
    later S3 call hangs. ThreadedMotoServer has no pipe to fill.
    """
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    server = moto_server.ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    # moto loads STS's model on its first STS request, in this process, and botocore logs that. moto
    # keeps the model, so with it loaded here no test that reads the libraries' records sees that
    # one line, whichever tests ran before it.
    moto_utils.get_service_model("sts")
    host, port = server.get_host_and_port()
    yield {"s3": f"http://{host}:{port}"}
    server.stop()


@pytest.fixture
async def moto_s3_bucket(
    moto_patch_session: object, aioboto3_s3_client: S3Client
) -> AsyncGenerator[str]:
    """Create a test bucket in moto with unique name for xdist support.

    Uses pytest-aioboto3's moto_patch_session to mock S3 and aioboto3_s3_client
    to create the bucket. Bucket name includes a unique suffix to prevent
    conflicts when running tests in parallel with pytest-xdist.

    Yields:
        str: The bucket name (e.g., "test-bucket-a1b2c3d4").
    """
    bucket_name = f"test-bucket-{uuid.uuid4().hex[:8]}"
    await aioboto3_s3_client.create_bucket(Bucket=bucket_name)
    yield bucket_name


# =============================================================================
# GCS (fake-gcs-server)
# =============================================================================

_FAKE_GCS_IMAGE = "fsouza/fake-gcs-server:1.56.1"
_FAKE_GCS_LABEL = "owner=pivot-tests"
_FAKE_GCS_START_TIMEOUT = 60


def _free_local_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


def _fake_gcs_ready(endpoint: str) -> bool:
    try:
        with urllib.request.urlopen(f"{endpoint}/storage/v1/b", timeout=1) as resp:
            return resp.status == 200
    except (urllib.error.URLError, ConnectionError):
        return False


@pytest.fixture(scope="session")
def fake_gcs_server() -> Generator[str]:
    """Serve fake-gcs-server from Docker for this test process and yield its endpoint URL.

    One container per xdist worker, removed when the worker's session ends. Without Docker the
    GCS tests are skipped locally and fail in CI (``CI`` set), so CI never loses them silently.
    """
    if shutil.which("docker") is None:
        message = "fake-gcs-server needs Docker, which is not installed"
        if os.environ.get("CI"):
            pytest.fail(message)
        pytest.skip(message)

    port = _free_local_port()
    endpoint = f"http://127.0.0.1:{port}"
    run = subprocess.run(
        [
            "docker",
            "run",
            "--detach",
            "--label",
            _FAKE_GCS_LABEL,
            "--publish",
            f"127.0.0.1:{port}:{port}",
            _FAKE_GCS_IMAGE,
            "-scheme",
            "http",
            "-port",
            str(port),
            "-backend",
            "memory",
            "-external-url",
            endpoint,
            "-log-level",
            "error",
        ],
        capture_output=True,
        text=True,
    )
    if run.returncode != 0:
        pytest.fail(f"docker run {_FAKE_GCS_IMAGE} failed: {run.stderr.strip()}")
    container = run.stdout.strip()
    try:
        deadline = time.monotonic() + _FAKE_GCS_START_TIMEOUT
        while not _fake_gcs_ready(endpoint):
            if time.monotonic() > deadline:
                logs = subprocess.run(
                    ["docker", "logs", container], capture_output=True, text=True
                ).stderr
                pytest.fail(f"fake-gcs-server did not answer at {endpoint}: {logs}")
            time.sleep(0.1)
        yield endpoint
    finally:
        subprocess.run(["docker", "rm", "--force", container], capture_output=True)


@pytest.fixture
def gcs_bucket(fake_gcs_server: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """Create a uniquely named fake-gcs-server bucket and point gcloud-aio-storage at it."""
    monkeypatch.setenv("STORAGE_EMULATOR_HOST", fake_gcs_server)
    name = f"pivot-test-{uuid.uuid4().hex[:12]}"
    request = urllib.request.Request(
        f"{fake_gcs_server}/storage/v1/b?project=pivot-test",
        data=json.dumps({"name": name}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as resp:
        assert resp.status == 200, resp.read()
    return name
