from __future__ import annotations

import functools
import gc
import importlib.abc
import importlib.machinery
import importlib.util
import json
import pathlib
import subprocess
import sys
import types
import weakref
import zipfile
import zipimport
from typing import TYPE_CHECKING, Any, Self, cast, final, override

import pytest
import xxhash
from tests import helpers
from tests.fingerprint import source_races

from pivot import api, compose, decorators, discovery, loaded_source, project

if TYPE_CHECKING:
    import collections.abc

# Opt out of package-wide test-module bootstrap: these regressions build fresh projects and
# isolate loaded-source state to exercise real loaders and unknown-code failure paths.
_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")


def test_no_fingerprint_stage_ignores_unreadable_undeclared_helper_modules(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    undeclared_path = same_stat_project / "undeclared_helper.py"
    undeclared_path.write_bytes(source_races.OLD)
    undeclared = types.ModuleType("undeclared_helper")
    undeclared.__file__ = str(undeclared_path)
    exec(compile(source_races.OLD, str(undeclared_path), "exec"), vars(undeclared))
    monkeypatch.setitem(sys.modules, undeclared.__name__, undeclared)
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"import undeclared_helper\n\n\n"
        + b"def stage():\n"
        + b"    return undeclared_helper.value()\n",
    )
    info = helpers.registry_stage_info(stage)
    info["no_fingerprint"] = True
    computed = api.stage_fingerprint(info["name"], info)
    assert not source_races.native_unreadable(computed.manifest), computed.manifest


_ROW23_VIEW_HELPER = (
    b"import numpy\n\nDATA = numpy.array([[1, 2, 3], [4, 5, 6]])\n"
    + b"assert DATA.T is not DATA.T\n"
)
_ROW23_VIEW_STAGE = (
    b"def stage() -> list[list[int]]:\n"
    + b"    value = reload_helper.DATA\n"
    + b"    for _ in range(3):\n"
    + b"        value = value.T\n"
    + b"    return value.tolist()\n"
)


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_row23_file_hash_rejects_a_second_run_that_retains_the_called_function(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(source_races.OLD)
    module = helper.load(monkeypatch)
    pipeline = source_races.row23_pipeline(same_stat_project, monkeypatch, helper)
    info = pipeline.get_stage("row23/stage")
    first = dict(pipeline.ensure_fingerprint(info["name"]))
    assert info["func"]() == "old"
    assert (
        first[f"file:{helper.path.relative_to(same_stat_project)}"]
        == xxhash.xxh64(source_races.OLD).hexdigest()
    )
    source_races.assert_reuse(first, reusable=True)

    original = module.value
    helper.write(source_races.REPLACEMENT)
    helper.reload(module, monkeypatch)

    assert sys.modules[helper.name] is module
    assert module.value is original
    assert info["func"]() == "old"
    assert loaded_source.digests()[helper.name] == source_races.text(
        helper.path, source_races.REPLACEMENT
    )
    second = pipeline.ensure_fingerprint(info["name"])
    assert second == api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    source_races.row23_assert_unreadable(second, helper, same_stat_project)
    assert pipeline.ensure_fingerprint(info["name"]) == second


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_row23_file_hash_rejects_redefined_reachable_code_with_an_unrelated_old_holder(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(source_races.OLD)
    module = helper.load(monkeypatch)
    unrelated_holder = [module.value]
    pipeline = source_races.row23_pipeline(same_stat_project, monkeypatch, helper)
    info = pipeline.get_stage("row23/stage")
    first = dict(pipeline.ensure_fingerprint(info["name"]))
    assert info["func"]() == "old"
    assert not source_races.native_unreadable(first), first

    helper.write(source_races.NEW)
    helper.reload(module, monkeypatch)

    assert sys.modules[helper.name] is module
    assert module.value is not unrelated_holder[0]
    assert unrelated_holder[0]() == "old"
    assert info["func"]() == "new"
    assert loaded_source.digests()[helper.name] == source_races.text(helper.path, source_races.NEW)
    second = pipeline.ensure_fingerprint(info["name"])
    assert second == api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    source_races.row23_assert_unreadable(second, helper, same_stat_project)


def _helper_row23_loaded_process(root: str, route: str) -> None:
    directory = pathlib.Path(root)
    with project.bound_root(directory), pytest.MonkeyPatch.context() as patch:
        helper = source_races.Route(directory, "reload_helper", route)
        module = helper.load(patch)
        assert loaded_source.digest(str(helper.path)) is not None
        stage_module = source_races.Route(directory, "reload_stage", "project").load(patch)
        pipeline = cast("compose.Pipeline", stage_module.pipeline)
        info = pipeline.get_stage("row23/stage")
        assert sys.modules[helper.name] is module
        output = info["func"]()
        manifest = pipeline.ensure_fingerprint(info["name"])
        assert not source_races.native_unreadable(manifest), manifest
        source_races.assert_reuse(manifest, reusable=True)
        print(json.dumps({"value": output, "manifest": manifest}))


def _helper_row23_run_process(root: pathlib.Path, route: str) -> dict[str, Any]:
    program = (
        "import sys\n"
        + f"sys.path.insert(0, {str(pathlib.Path(__file__).parents[2])!r})\n"
        + "from tests.fingerprint import test_declared_file_one_run as cases\n"
        + f"cases._helper_row23_loaded_process({str(root)!r}, {route!r})\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return cast("dict[str, Any]", json.loads(done.stdout))


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_row23_file_hash_of_one_recorded_run_matches_a_fresh_process(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(source_races.NEW)
    module = helper.load(monkeypatch)
    pipeline = source_races.row23_pipeline(same_stat_project, monkeypatch, helper)
    info = pipeline.get_stage("row23/stage")
    manifest = pipeline.ensure_fingerprint(info["name"])
    file_key = f"file:{helper.path.relative_to(same_stat_project)}"

    assert info["func"]() == module.value() == "new"
    assert loaded_source.digests()[helper.name] == source_races.text(helper.path, source_races.NEW)
    assert manifest[file_key] == xxhash.xxh64(source_races.NEW).hexdigest()
    assert not source_races.native_unreadable(manifest), manifest
    source_races.assert_reuse(manifest, reusable=True)

    fresh = _helper_row23_run_process(same_stat_project, route)
    assert fresh["value"] == "new"
    assert fresh["manifest"][file_key] == manifest[file_key]


@pytest.mark.parametrize("route", source_races.ROUTES)
@pytest.mark.parametrize(
    ("judge", "judged"),
    [
        pytest.param(loaded_source.digests, False, id="unjudged"),
        pytest.param(loaded_source.record_unseen_modules, True, id="judged-unreadable"),
    ],
)
def test_row23_file_hash_counts_an_unverified_run_before_the_first_recorder(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    judge: collections.abc.Callable[[], object],
    judged: bool,
) -> None:
    first_run = source_races.Route(same_stat_project, "reload_helper", "project")
    first_run.write(source_races.OLD)
    loader = importlib.machinery.SourceFileLoader(first_run.name, str(first_run.path))
    monkeypatch.setitem(sys.modules, first_run.name, types.ModuleType(first_run.name))
    module = source_races.import_with(first_run.name, loader, str(first_run.path))
    assert type(module.__loader__) is importlib.machinery.SourceFileLoader
    assert first_run.name not in loaded_source.digests()
    assert "__builtins__" in vars(module)
    original = module.value
    judge()
    assert (first_run.name in loaded_source.digests()) is judged
    assert loaded_source.digest(str(first_run.path)) is None
    helper = source_races.Route(same_stat_project, first_run.name, route)
    pipeline = source_races.row23_pipeline(same_stat_project, monkeypatch, helper)
    info = pipeline.get_stage("row23/stage")

    second_source = b'def replacement() -> str:\n    return "new"\n'
    helper.write(second_source)
    helper.execute(module)

    assert sys.modules[helper.name] is module
    assert module.value is original
    assert info["func"]() == "old"
    assert loaded_source.digests()[helper.name] == source_races.text(helper.path, second_source)
    kept = pipeline.ensure_fingerprint(info["name"])
    source_races.row23_assert_unreadable(kept, helper, same_stat_project)

    # Reaching only the recorded second run must not hide the unobserved first run.
    # This control distinguishes the run counter from retained-code provenance checks.
    declared = str(helper.path.relative_to(same_stat_project))
    with compose.Pipeline("row23-current") as current:
        compose.stage(decorators.no_fingerprint(code_deps=[declared])(module.replacement))()
    current_info = current.get_stage("row23-current/replacement")
    assert current_info["func"]() == "new"
    found = current.ensure_fingerprint(current_info["name"])
    source_races.row23_assert_unreadable(found, helper, same_stat_project)


_DELETES_BUILTINS = b"VALUE = 'old'\ndel __builtins__\n"


def _scalar_pipeline(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, helper: source_races.Route
) -> compose.Pipeline:
    """A stage that declares the helper's file and returns the `VALUE` it imported; the stage
    module keeps the value, not the helper module object, so that object can retire."""
    declared = str(helper.path.relative_to(root))
    source = (
        b"import pivot\nfrom reload_helper import VALUE\n\n\n"
        + f"@pivot.no_fingerprint(code_deps=[{declared!r}])\n".encode()
        + b"def stage() -> str:\n    return VALUE\n"
        + b"\n\nwith pivot.Pipeline('row23') as pipeline:\n    pivot.stage(stage)()\n"
    )
    stage = source_races.load_stage(root, monkeypatch, source)
    return cast("compose.Pipeline", stage.__globals__["pipeline"])


@pytest.mark.parametrize("route", source_races.ROUTES)
@pytest.mark.parametrize(
    ("judge", "judged"),
    [
        pytest.param(loaded_source.digests, False, id="unjudged"),
        pytest.param(loaded_source.record_unseen_modules, True, id="judged-unreadable"),
    ],
)
def test_row23_file_hash_counts_a_first_run_that_deleted_its_builtins(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    judge: collections.abc.Callable[[], object],
    judged: bool,
) -> None:
    """A module body can delete the `__builtins__` key that `exec` added. That run still happened,
    so the recorded run after it is the module object's second, and the value the first run left
    keeps the declared file unreadable, also after the module object retires."""
    first_run = source_races.Route(same_stat_project, "reload_helper", "project")
    first_run.write(_DELETES_BUILTINS)
    loader = importlib.machinery.SourceFileLoader(first_run.name, str(first_run.path))
    monkeypatch.setitem(sys.modules, first_run.name, types.ModuleType(first_run.name))
    module = source_races.import_with(first_run.name, loader, str(first_run.path))
    assert type(module.__loader__) is importlib.machinery.SourceFileLoader
    assert module.VALUE == "old"
    assert "__builtins__" not in vars(module)
    judge()
    assert (first_run.name in loaded_source.digests()) is judged
    assert loaded_source.digest(str(first_run.path)) is None
    helper = source_races.Route(same_stat_project, first_run.name, route)
    pipeline = _scalar_pipeline(same_stat_project, monkeypatch, helper)
    info = pipeline.get_stage("row23/stage")

    second_source = b'def replacement() -> str:\n    return "new"\n'
    helper.write(second_source)
    helper.execute(module)

    assert sys.modules[helper.name] is module
    assert module.VALUE == info["func"]() == "old"
    assert loaded_source.digests()[helper.name] == source_races.text(helper.path, second_source)
    kept = pipeline.ensure_fingerprint(info["name"])
    source_races.row23_assert_unreadable(kept, helper, same_stat_project)

    retired = weakref.ref(module)
    sys.modules.pop(helper.name)
    del module
    for _ in range(3):
        gc.collect()
        loaded_source.prune()
    assert retired() is None, "the helper object must die, not merely leave sys.modules"
    assert loaded_source.file_record(str(helper.path)) is None
    assert info["func"]() == "old"
    uncached = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    source_races.row23_assert_unreadable(uncached, helper, same_stat_project)


# A first run that leaves no key of its own: it keeps its value in another module, then deletes
# each name it bound and `__builtins__`, so the namespace holds only the keys creation sets.
_ERASES_ITS_NAMES = (
    b"import sys\nsys.modules['reload_holder'].VALUE = 'old'\ndel sys\ndel __builtins__\n"
)


@pytest.mark.parametrize("route", source_races.ROUTES)
@pytest.mark.parametrize(
    ("judge", "judged"),
    [
        pytest.param(loaded_source.digests, False, id="unjudged"),
        pytest.param(loaded_source.record_unseen_modules, True, id="judged-unreadable"),
    ],
)
def test_row23_file_hash_counts_a_first_run_that_erased_its_names(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    judge: collections.abc.Callable[[], object],
    judged: bool,
) -> None:
    """A first run Pivot did not see can leave its namespace holding only the keys module creation
    sets. Nothing then shows that run, so current evidence cannot show that the recorded run
    after it is the module object's only one, and the declared file stays unreadable while the
    value that first run left is what the stage returns."""
    holder = types.ModuleType("reload_holder")
    monkeypatch.setitem(sys.modules, holder.__name__, holder)
    first_run = source_races.Route(same_stat_project, "reload_helper", "project")
    first_run.write(_ERASES_ITS_NAMES)
    loader = importlib.machinery.SourceFileLoader(first_run.name, str(first_run.path))
    monkeypatch.setitem(sys.modules, first_run.name, types.ModuleType(first_run.name))
    module = source_races.import_with(first_run.name, loader, str(first_run.path))
    assert type(module.__loader__) is importlib.machinery.SourceFileLoader
    assert holder.VALUE == "old"
    assert set(vars(module)) <= loaded_source._CREATION_KEYS, sorted(vars(module))
    judge()
    assert (first_run.name in loaded_source.digests()) is judged
    helper = source_races.Route(same_stat_project, first_run.name, route)
    declared = str(helper.path.relative_to(same_stat_project))
    source = (
        b"import pivot\nfrom reload_holder import VALUE\n\n\n"
        + f"@pivot.no_fingerprint(code_deps=[{declared!r}])\n".encode()
        + b"def stage() -> str:\n    return VALUE\n"
        + b"\n\nwith pivot.Pipeline('row23') as pipeline:\n    pivot.stage(stage)()\n"
    )
    stage = source_races.load_stage(same_stat_project, monkeypatch, source)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    info = pipeline.get_stage("row23/stage")

    second_source = b'def replacement() -> str:\n    return "new"\n'
    helper.write(second_source)
    helper.execute(module)

    assert sys.modules[helper.name] is module
    assert info["func"]() == "old"
    assert loaded_source.digests()[helper.name] == source_races.text(helper.path, second_source)
    kept = pipeline.ensure_fingerprint(info["name"])
    source_races.row23_assert_unreadable(kept, helper, same_stat_project)


def _helper_bare_module(helper: source_races.Route) -> types.ModuleType:
    """A module object made outside Pivot's loaders, holding only the keys module creation sets."""
    return types.ModuleType(helper.name)


@pytest.mark.parametrize("route", source_races.ROUTES)
@pytest.mark.parametrize(
    ("create", "runs", "refused"),
    [
        pytest.param(_helper_bare_module, (2, 2), True, id="no-pivot-loader-created-it"),
        pytest.param(source_races.Route.create, (1, 1), False, id="pivot-loader-created-it"),
    ],
)
def test_run_evidence_is_whether_a_pivot_loader_created_the_module_object(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    create: collections.abc.Callable[[source_races.Route], types.ModuleType],
    runs: tuple[int, int],
    refused: bool,
) -> None:
    """Two module objects whose namespaces hold only the keys module creation sets look alike, but
    only an object one of Pivot's loaders created for the import shows it has not run. An object
    no Pivot loader created may have run already, so Pivot's loader counts that earlier run, and
    the declared file's one run is not shown."""
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(b"VALUE = 'loaded'\n")
    module = create(helper)
    assert set(vars(module)) <= loaded_source._CREATION_KEYS, sorted(vars(module))
    monkeypatch.setitem(sys.modules, helper.name, module)

    helper.execute(module)

    assert module.VALUE == "loaded"
    owner = loaded_source.snapshot().owners[id(module)]
    assert (owner.executions, owner.completed) == runs, owner
    refusals = loaded_source.modules_without_one_run({str(helper.path)})
    assert (helper.name in refusals) is refused, refusals


def test_a_reload_counts_the_earlier_run_of_a_first_import_that_erased_its_names(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`importlib.reload` executes an existing module object, which no Pivot loader created for
    that import. CPython's loader imported this one before Pivot's recorder, and its body erased
    every name it bound and `__builtins__`, so its namespace holds only the keys module creation
    sets; the reload through Pivot's loader still counts that first run."""
    holder = types.ModuleType("reload_holder")
    monkeypatch.setitem(sys.modules, holder.__name__, holder)
    helper = source_races.Route(same_stat_project, "reload_helper", "project")
    helper.write(_ERASES_ITS_NAMES)
    module = helpers.import_before_recorder(helper.path, monkeypatch)
    helper.name = module.__name__
    assert type(module.__loader__) is importlib.machinery.SourceFileLoader
    assert holder.VALUE == "old"
    assert set(vars(module)) <= loaded_source._CREATION_KEYS, sorted(vars(module))

    helper.write(b"VALUE = 'loaded'\n")
    helper.reload(module, monkeypatch)

    assert module.VALUE == "loaded"
    owner = loaded_source.snapshot().owners[id(module)]
    assert (owner.executions, owner.completed) == (2, 2), owner
    refusals = loaded_source.modules_without_one_run({str(helper.path)})
    assert helper.name in refusals, refusals


# Each loader Pivot trusts, around the import system's creation of a fresh module object: Pivot's
# project loader, its wrapper around zipimport and around CPython's source loader, and CPython's
# source loader alone, as it imports a module before Pivot's recorder.
_TRUSTED_LOADERS = ("project", "zip", "wrapped-source-file", "source-file")


def _trusted_spec(root: pathlib.Path, loader: str, package: bool) -> importlib.machinery.ModuleSpec:
    """The spec `loader` gives a fresh module whose body sets `VALUE`, a package when `package`."""
    name = f"fresh_{loader.replace('-', '_')}_{'package' if package else 'module'}"
    body = b"VALUE = 'one run'\n"
    if loader == "zip":
        archive = root / f"{name}.zip"
        with zipfile.ZipFile(archive, "w") as files:
            files.writestr(f"{name}/__init__.py" if package else f"{name}.py", body)
        spec = zipimport.zipimporter(str(archive)).find_spec(name)
        assert spec is not None and spec.loader is not None
        spec.loader = discovery._RecordingLoader(spec.loader)
        return spec
    path = root / name / "__init__.py" if package else root / f"{name}.py"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(body)
    plain = importlib.machinery.SourceFileLoader(name, str(path))
    chosen: importlib.abc.Loader = {
        "project": discovery._ProjectSourceLoader(name, str(path)),
        "wrapped-source-file": discovery._RecordingLoader(plain),
        "source-file": plain,
    }[loader]
    locations = [str(path.parent)] if package else None
    spec = importlib.util.spec_from_file_location(
        name, path, loader=chosen, submodule_search_locations=locations
    )
    assert spec is not None
    return spec


@pytest.mark.parametrize("package", [False, True], ids=["module", "package"])
@pytest.mark.parametrize("loader", _TRUSTED_LOADERS)
def test_a_namespace_only_module_creation_filled_shows_no_earlier_run(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, loader: str, package: bool
) -> None:
    """Before a body runs, the import system and each loader Pivot trusts leave only module
    creation's keys (`__path__` for a package), so the namespace shows no earlier run, and a fresh
    import through Pivot's loaders counts exactly one execution. After the body runs, the
    namespace shows its run."""
    spec = _trusted_spec(same_stat_project, loader, package)
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    namespace = vars(module)
    assert set(namespace) <= loaded_source._CREATION_KEYS, sorted(namespace)
    assert ("__path__" in namespace) is package
    assert not loaded_source._shows_a_run(namespace)
    monkeypatch.setitem(sys.modules, spec.name, module)

    spec.loader.exec_module(module)

    assert namespace["VALUE"] == "one run"
    assert loaded_source._shows_a_run(namespace)
    owner = loaded_source.snapshot().owners.get(id(module))
    if loader == "source-file":
        assert owner is None, "CPython's own loader runs no Pivot recorder"
        return
    assert owner is not None
    assert (owner.executions, owner.completed) == (1, 1), owner


@final
class _EqualityFails:
    """A namespace key that is no string: its hash equals `__cached__`'s, and its equality fails
    the test, so a lookup of `__cached__` that compares the two keys runs it. `ran` records each
    call of its hash and its equality."""

    def __init__(self) -> None:
        self.ran = list[str]()

    @override
    def __hash__(self) -> int:
        self.ran.append("__hash__")
        return hash("__cached__")

    @override
    def __eq__(self, other: object) -> bool:
        self.ran.append("__eq__")
        raise AssertionError("reading a module namespace ran a key's equality")


@final
class _StrSubclassEqualityFails(str):
    """A namespace key that is a `str` subclass, so no exact string, with `__cached__`'s text and
    hash: its equality fails the test, as `_EqualityFails`'s does, and `ran` records each call of
    its hash and its equality."""

    def __new__(cls) -> Self:
        return super().__new__(cls, "__cached__")

    def __init__(self) -> None:
        self.ran = list[str]()

    @override
    def __hash__(self) -> int:
        self.ran.append("__hash__")
        return hash("__cached__")

    @override
    def __eq__(self, other: object) -> bool:
        self.ran.append("__eq__")
        raise AssertionError("reading a module namespace ran a key's equality")


@pytest.mark.parametrize(
    "key_type",
    [
        pytest.param(_EqualityFails, id="non-string"),
        pytest.param(_StrSubclassEqualityFails, id="str-subclass"),
    ],
)
def test_run_evidence_runs_no_code_of_a_namespace_key(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    key_type: type[_EqualityFails | _StrSubclassEqualityFails],
) -> None:
    """In a module object Pivot's loader created, a key that is no exact string, a `str` subclass
    included, shows a run's writes, and reading it runs none of its code: the module loads, the
    key's hash and equality never run, and the earlier run counts."""
    helper = source_races.Route(same_stat_project, "reload_helper", "project")
    helper.write(b"VALUE = 'loaded'\n")
    module = helper.create()
    key = key_type()
    cast("dict[object, object]", vars(module))[key] = "planted"
    assert key.ran == ["__hash__"], "planting the key hashes it"
    key.ran.clear()
    monkeypatch.setitem(sys.modules, helper.name, module)
    assert loaded_source._created_for_import(module), "Pivot's loader noted the object it created"

    helper.execute(module)

    assert key.ran == [], f"reading the namespace ran {key.ran}"
    assert module.VALUE == "loaded"
    owner = loaded_source.snapshot().owners[id(module)]
    assert (owner.executions, owner.completed) == (2, 2), owner


@final
class _CreationKeysAddedWhileRead:
    """A profiler that adds the module creation keys a namespace lacks when the run rule starts
    to read it, as another thread's write between two reads of the namespace would."""

    def __init__(self, namespace: dict[str, Any]) -> None:
        self.namespace = namespace
        self.added = list[str]()

    def __call__(self, frame: types.FrameType, event: str, _arg: object) -> None:
        caller = frame.f_back
        if (
            event != "call"
            or self.added
            or caller is None
            or caller.f_code.co_name != "_shows_a_run"
            or caller.f_globals.get("__name__") != loaded_source.__name__
        ):
            return
        for name in sorted(loaded_source._CREATION_KEYS - set(self.namespace)):
            self.namespace[name] = list[str]() if name == "__path__" else None
            self.added.append(name)


def test_run_evidence_reads_one_view_of_a_namespace_another_write_changes(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A namespace of a module object Pivot's loader created that shows an earlier run still shows
    it when the creation keys it lacks are added while the rule reads it: the rule reads the keys
    of one moment."""
    helper = source_races.Route(same_stat_project, "reload_helper", "project")
    helper.write(b"VALUE = 'loaded'\n")
    module = helper.create()
    namespace = vars(module)
    exec("VALUE = 'earlier'", namespace)
    assert {"__builtins__", "VALUE"} <= set(namespace)
    monkeypatch.setitem(sys.modules, helper.name, module)
    added = _CreationKeysAddedWhileRead(namespace)
    assert loaded_source._created_for_import(module), "Pivot's loader noted the object it created"

    source_races._profiled(added, functools.partial(helper.execute, module))

    assert added.added == ["__cached__", "__path__"], added.added
    assert namespace["VALUE"] == "loaded"
    owner = loaded_source.snapshot().owners[id(module)]
    assert (owner.executions, owner.completed) == (2, 2), owner


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_a_body_run_in_a_created_object_that_deleted_its_builtins_shows_its_run(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    """A module object Pivot's loader created can run a body before Pivot's first execution of it.
    A body that deletes `__builtins__` still leaves the names it bound, so the namespace shows that
    run, and Pivot's loader counts it."""
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(b"VALUE = 'loaded'\n")
    module = helper.create()
    namespace = vars(module)
    exec("VALUE = 'earlier'\ndel __builtins__", namespace)
    assert "__builtins__" not in namespace, sorted(namespace)
    assert namespace["VALUE"] == "earlier"
    monkeypatch.setitem(sys.modules, helper.name, module)
    assert loaded_source._created_for_import(module), "Pivot's loader noted the object it created"

    helper.execute(module)

    assert module.VALUE == "loaded"
    owner = loaded_source.snapshot().owners[id(module)]
    assert (owner.executions, owner.completed) == (2, 2), owner


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_row23_file_hash_of_a_native_transpose_loop_finishes_and_is_reusable(
    same_stat_project: pathlib.Path, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(_ROW23_VIEW_HELPER)
    source_races.Route(same_stat_project, "reload_stage", "project").write(
        source_races.row23_source(same_stat_project, helper, _ROW23_VIEW_STAGE)
    )
    result = _helper_row23_run_process(same_stat_project, route)
    assert result["value"] == [[1, 4], [2, 5], [3, 6]]
    manifest = cast("dict[str, str]", result["manifest"])
    assert (
        manifest["file:reload_stage.py"]
        == xxhash.xxh64((same_stat_project / "reload_stage.py").read_bytes()).hexdigest()
    )
    assert (
        manifest[f"file:{helper.path.relative_to(same_stat_project)}"]
        == xxhash.xxh64(_ROW23_VIEW_HELPER).hexdigest()
    )
    assert not source_races.native_unreadable(manifest), manifest
    source_races.assert_reuse(manifest, reusable=True)


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_row23_file_hash_stays_unreadable_after_a_fresh_module_replaces_the_pruned_owner(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(source_races.OLD)
    with monkeypatch.context() as old_session:
        module = helper.load(old_session)
        pipeline = source_races.row23_pipeline(same_stat_project, old_session, helper)
        info = pipeline.get_stage("row23/stage")
        assert info["func"]() == "old"
        helper.write(source_races.NEW)
        helper.reload(module, old_session)
        assert info["func"]() == "new"
        reloaded = pipeline.ensure_fingerprint(info["name"])
        source_races.row23_assert_unreadable(reloaded, helper, same_stat_project)
        retired = weakref.ref(module)
        del module, pipeline, info

    fresh = helper.load(monkeypatch)
    assert fresh is not retired()
    loaded_source.prune()
    gc.collect()
    loaded_source.prune()
    assert retired() is None, "prune must release the replaced module object"
    pipeline = source_races.row23_pipeline(same_stat_project, monkeypatch, helper)
    info = pipeline.get_stage("row23/stage")
    assert info["func"]() == fresh.value() == "new"
    manifest = pipeline.ensure_fingerprint(info["name"])
    source_races.row23_assert_unreadable(manifest, helper, same_stat_project)
    uncached = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    source_races.row23_assert_unreadable(uncached, helper, same_stat_project)
    assert uncached == manifest
