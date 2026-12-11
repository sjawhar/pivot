from __future__ import annotations

import contextlib
import functools
import io
import json
import pathlib
import subprocess
import sys
import types
import weakref
from typing import Any, cast, final

import immutables
import pytest
import xxhash
from tests.fingerprint import source_races
from tests.fingerprint import test_reload_reuse_tiers as reuse_tests
from tests.fingerprint import test_source_evidence_attempts as attempt_tests

from pivot import ast_utils, fingerprint, loaded_source, source_provenance, source_types

_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")


@final
class _FullObservations:
    def __init__(self) -> None:
        self.observe = loaded_source.observe_source

    def __call__(
        self,
        obj: object,
        *,
        previous: source_provenance.SourceCheck | None = None,
        revision: source_types.Identity | None = None,
    ) -> source_provenance.SourceObservation:
        observation = self.observe(obj)
        check = observation.check
        return observation._replace(check=None if check is None else check._replace(exact=None))


@final
class _WitnessCalls:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, frame: types.FrameType, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code is source_provenance.code_witness.__code__:
            self.calls += 1


def _helper_same_observation(
    cached: source_provenance.SourceObservation, full: source_provenance.SourceObservation
) -> None:
    assert cached.witness == full.witness, "cached and full paths must select the same source"
    assert cached.token == full.token, "cached and full paths must preserve admission"
    assert cached.check is not None and full.check is not None
    assert loaded_source.checks_current({0: cached.check}) == loaded_source.checks_current(
        {0: full.check._replace(exact=None)}
    ), "cached and full validation must agree"


def _helper_function(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> types.FunctionType:
    path = root / "receipt_source.py"
    filename = str(path)
    data = b'def value():\n    return "old"\n\nclass Worker:\n    pass\n'
    path.write_bytes(data)
    if case == "realpath":
        alias = root / "receipt_alias.py"
        alias.symlink_to(path)
        filename = str(alias)
    module = types.ModuleType("receipt_source")
    module.__file__ = filename
    code = compile(data, filename, "exec")
    exec(code, vars(module))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    function = cast("types.FunctionType", module.value)
    loaded = source_types.Loaded(
        filename, str(path), module.__name__, data, xxhash.xxh64(data).hexdigest()
    )
    owner = source_types.Identity()
    run = source_types.Run(
        loaded,
        owner,
        immutables.Map({id(function.__code__): weakref.ref(function.__code__)}),
        source_types.empty_map(),
        namespace_id=id(vars(module)),
        root=id(code),
    )
    runs = immutables.Map({0: run})
    if case in ("wildcard", "earlier-wildcard"):
        runs = runs.set(0, run._replace(namespace_id=None))
    if case == "earlier-wildcard":
        runs = runs.set(1, run)
    if case == "initial":
        runs = runs.set(0, run._replace(initial=True))
    if case == "unprepared":
        runs = runs.set(0, run._replace(root=None))
    if case == "unreadable":
        runs = runs.set(0, run._replace(loaded=loaded._replace(data=None, digest=None)))
    state = source_types.Payload(
        by_module=immutables.Map({module.__name__: loaded}),
        runs=immutables.Map({str(path): source_types.RunBucket(runs=runs)}),
        code_ids=immutables.Map({id(function.__code__): None}),
        history=immutables.Map({owner: source_types.Owner(owner, poisoned=case == "poisoned")}),
    )
    monkeypatch.setattr(loaded_source, "_state", loaded_source._Publication(state))
    return function


@pytest.mark.parametrize(
    ("case", "eligible"),
    [
        ("prepared", True),
        ("wildcard", False),
        ("initial", False),
        ("unprepared", False),
        ("realpath", False),
        ("earlier-wildcard", False),
        ("unreadable", False),
        ("poisoned", False),
    ],
)
def test_only_the_selected_exact_prepared_run_gets_a_receipt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str, eligible: bool
) -> None:
    function = _helper_function(tmp_path, monkeypatch, case)
    first = loaded_source.observe_source(function)
    check = first.check
    assert check is not None
    assert (check.exact is not None) is eligible
    counter = _WitnessCalls()
    repeated = source_races._profiled(
        counter,
        lambda: loaded_source.observe_source(
            function, previous=check, revision=loaded_source.source_revision()
        ),
    )
    assert counter.calls == (0 if eligible else 1), "only an eligible receipt avoids reconstruction"
    _helper_same_observation(repeated, loaded_source.observe_source(function))
    counter.calls = 0
    assert source_races._profiled(counter, lambda: loaded_source.checks_current({0: check}))
    assert counter.calls == (0 if eligible else 1)


@pytest.mark.parametrize("target", ["code", "method", "module", "class", "wrapper"])
def test_nonfunction_subjects_never_receive_an_exact_receipt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    function = _helper_function(tmp_path, monkeypatch, "prepared")
    targets = {
        "code": function.__code__,
        "method": types.MethodType(function, object()),
        "module": sys.modules[function.__module__],
        "class": function.__globals__["Worker"],
        "wrapper": functools.lru_cache()(function),
    }
    observation = loaded_source.observe_source(targets[target])
    assert observation.check is None or observation.check.exact is None


def test_repeated_attempt_observations_keep_recording_checks_and_selected_sources(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = source_races.Route(same_stat_project, "receipt_source", "project")
    route.write(source_races.OLD)
    function = route.load(monkeypatch).value
    with fingerprint.source_evidence(merge=False) as evidence:
        first = fingerprint._note_source(function)
        assert first.check is not None and first.check.exact is not None
        evidence.records.clear()
        counter = _WitnessCalls()
        second = source_races._profiled(counter, lambda: fingerprint._note_source(function))
        assert counter.calls == 0, "the attempt-local check must serve repeated exact functions"
        assert evidence.checks[id(function)] is first.check
        assert evidence.records[route.name] == first.witness == second.witness
        assert evidence.current()
    _helper_same_observation(second, loaded_source.observe_source(function))


@pytest.mark.parametrize("change", ["attempt", "authority"])
def test_observation_reuse_requires_both_attempt_and_live_authority_revision(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    route = source_races.Route(same_stat_project, "receipt_source", "project")
    route.write(source_races.OLD)
    module = route.load(monkeypatch)
    function = module.value
    first = loaded_source.observe_source(function)
    revision = loaded_source.source_revision()
    if change == "attempt":
        revision = source_types.Identity()
    else:
        route.write(source_races.NEW)
        route.reload(module)
    counter = _WitnessCalls()
    repeated = source_races._profiled(
        counter,
        lambda: loaded_source.observe_source(function, previous=first.check, revision=revision),
    )
    assert counter.calls == 1, "both source revisions are required to reuse an observation"
    _helper_same_observation(repeated, loaded_source.observe_source(function))


def test_code_aba_matches_full_validation_and_permanently_invalidates_the_attempt(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = source_races.Route(same_stat_project, "receipt_source", "project")
    route.write(b'def value():\n    return "old"\n\ndef other():\n    return "new"\n')
    module = route.load(monkeypatch)
    function = cast("types.FunctionType", module.value)
    original = function.__code__
    with fingerprint.source_evidence(merge=False) as evidence:
        first = fingerprint._note_source(function)
        assert first.check is not None and first.check.exact is not None
        monkeypatch.setattr(function, "__code__", module.other.__code__)
        assert not loaded_source.checks_current(evidence.checks), (
            "live code must reject the receipt"
        )
        second = fingerprint._note_source(function)
        _helper_same_observation(second, loaded_source.observe_source(function))
        assert evidence.invalid, "a conflicting code observation invalidates the entire attempt"
        monkeypatch.setattr(function, "__code__", original)
        third = fingerprint._note_source(function)
        _helper_same_observation(third, loaded_source.observe_source(function))
        assert third.token == first.token
        assert not evidence.current(), "restoring code cannot erase the observed conflict"


def test_raw_origin_aba_matches_full_validation_without_a_receipt(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, unsafe = source_races.source_free(same_stat_project, monkeypatch, "A1")
    with fingerprint.source_evidence(merge=False) as evidence:
        first = fingerprint._note_source(module.value)
        assert first.check is not None and first.check.exact is None
        vars(module)["__spec__"] = unsafe
        second = fingerprint._note_source(module.value)
        _helper_same_observation(second, loaded_source.observe_source(module.value))
        vars(module).pop("__spec__")
        third = fingerprint._note_source(module.value)
        _helper_same_observation(third, loaded_source.observe_source(module.value))
        assert first.token != second.token and first.token == third.token
        assert not evidence.current()
    assert unsafe.reads == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_same_code_different_actual_globals_cannot_share_a_receipt(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    function = _helper_function(same_stat_project, monkeypatch, "prepared")
    namespace: dict[str, Any] = {
        "__name__": "not_the_recorded_namespace",
        "__spec__": source_races.UnsafeOrigin(),
    }
    other = types.FunctionType(function.__code__, namespace)
    functions = [other, function] if reverse else [function, other]
    with fingerprint.source_evidence(merge=False):
        for subject in functions * 2:
            observed = fingerprint._note_source(subject)
            assert observed.check is not None
            assert (observed.check.exact is not None) is (subject is function)
            _helper_same_observation(observed, loaded_source.observe_source(subject))
    previous = loaded_source.observe_source(function).check
    _helper_same_observation(
        loaded_source.observe_source(
            other, previous=previous, revision=loaded_source.source_revision()
        ),
        loaded_source.observe_source(other),
    )


@pytest.mark.parametrize("full", [False, True], ids=["cached", "full-witness"])
@pytest.mark.parametrize("moment", ["before", "after"])
def test_final_evidence_revision_guards_surround_receipt_validation(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, full: bool, moment: str
) -> None:
    route = source_races.Route(same_stat_project, "receipt_source", "project")
    route.write(source_races.OLD)
    module = route.load(monkeypatch)
    function = module.value
    if full:
        monkeypatch.setattr(loaded_source, "observe_source", _FullObservations())
    with fingerprint.source_evidence(merge=False) as evidence:
        fingerprint._note_source(function)
    observer = attempt_tests._ReloadAfterSourceChecks(loaded_source.checks_current, route, module)
    if moment == "before":
        route.write(source_races.NEW)
        route.reload(module)
        assert loaded_source.checks_current(evidence.checks)
        counter = _WitnessCalls()
        assert not source_races._profiled(counter, evidence.current)
        assert counter.calls == 0, "the pre-validation revision guard must reject before rebuilding"
    else:
        monkeypatch.setattr(loaded_source, "checks_current", observer)
        assert not evidence.current(), "the revision guard after validation must reject publication"
        assert observer.published
    assert loaded_source.checks_current(evidence.checks), "an old receipt must use full validation"
    assert loaded_source.getsource(function) == source_races.OLD.decode()
    assert source_provenance.source_descriptions(loaded_source.snapshot(), evidence.records) == {
        route.name: source_races.text(route.path, source_races.OLD)
    }


@pytest.mark.parametrize("boundary", ["code_witness", "source_check"])
def test_mutation_during_receipt_construction_never_certifies_another_code(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    route = source_races.Route(same_stat_project, "receipt_source", "project")
    route.write(b'def value():\n    return "old"\n\ndef other():\n    return "new"\n')
    module = route.load(monkeypatch)
    function = cast("types.FunctionType", module.value)
    code = function.__code__
    target = getattr(source_provenance if boundary == "code_witness" else loaded_source, boundary)
    mutated = False

    def mutate(frame: types.FrameType, event: str, _arg: object) -> None:
        nonlocal mutated
        if not mutated and event == "return" and frame.f_code is target.__code__:
            mutated = True
            function.__code__ = module.other.__code__

    observed = source_races._profiled(mutate, lambda: loaded_source.observe_source(function))
    assert mutated and observed.check is not None
    assert observed.check.exact is None, "a receipt cannot combine selected and later live code"
    monkeypatch.setattr(function, "__code__", code)


def test_receipt_revision_is_the_payload_that_selected_the_witness(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = source_races.Route(same_stat_project, "receipt_source", "project")
    route.write(source_races.OLD)
    module = route.load(monkeypatch)
    function = module.value
    revision = loaded_source.source_revision()
    published = False

    def publish(frame: types.FrameType, event: str, _arg: object) -> None:
        nonlocal published
        if (
            not published
            and event == "return"
            and frame.f_code is source_provenance.code_witness.__code__
        ):
            published = True
            route.write(source_races.NEW)
            route.reload(module)

    observed = source_races._profiled(publish, lambda: loaded_source.observe_source(function))
    check = observed.check
    assert published and check is not None and check.exact is not None
    assert check.exact.revision is revision
    assert check.exact.revision is not loaded_source.source_revision()
    counter = _WitnessCalls()
    assert source_races._profiled(counter, lambda: loaded_source.checks_current({0: check}))
    assert counter.calls == 1, "a stale receipt must fall back, not refuse or shortcut"


@pytest.mark.parametrize("full", [False, True], ids=["cached", "full-witness"])
def test_code_aba_registry_retry_matches_fresh_manifest_and_selected_sources(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, full: bool
) -> None:
    if full:
        monkeypatch.setattr(loaded_source, "observe_source", _FullObservations())
    attempt_tests.test_within_scope_function_code_aba_retries_and_never_poisons_manifest_cache(
        same_stat_project, monkeypatch
    )


@pytest.mark.parametrize("full", [False, True], ids=["cached", "full-witness"])
def test_origin_aba_registry_retry_matches_fresh_manifest_and_selected_sources(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, full: bool
) -> None:
    if full:
        monkeypatch.setattr(loaded_source, "observe_source", _FullObservations())
    attempt_tests.test_within_scope_raw_origin_metadata_aba_retries_and_stays_reusable(
        same_stat_project, monkeypatch
    )


@pytest.mark.parametrize("full", [False, True], ids=["cached", "full-witness"])
@pytest.mark.parametrize(("moment", "expected_validations"), [("before", 0), ("after", 1)])
def test_ast_final_revision_guards_prevent_cache_publication(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    full: bool,
    moment: str,
    expected_validations: int,
) -> None:
    route = source_races.Route(same_stat_project, "receipt_source", "project")
    route.write(source_races.OLD)
    module = route.load(monkeypatch)
    function = module.value
    if full:
        monkeypatch.setattr(loaded_source, "observe_source", _FullObservations())
    published = False
    validations = 0
    target = (
        fingerprint._compute_function_hash if moment == "before" else loaded_source.checks_current
    )

    def publish(frame: types.FrameType, event: str, _arg: object) -> None:
        nonlocal published
        nonlocal validations
        if event == "call" and frame.f_code is loaded_source.checks_current.__code__:
            validations += 1
        if not published and event == "return" and frame.f_code is target.__code__:
            published = True
            route.write(source_races.NEW)
            route.reload(module)

    source_races._profiled(publish, lambda: fingerprint.hash_function_ast(function))
    assert published
    assert validations == expected_validations, "the pre-validation revision guard must run first"
    assert function not in fingerprint._hash_function_ast_cache, (
        "stale AST work must not enter memory"
    )
    assert not any(fingerprint._pending_ast_writes.values()), "stale AST work must not be persisted"


def test_wrapper_target_selection_stays_outside_exact_receipt_reuse(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = source_races.Route(same_stat_project, "receipt_source", "project")
    route.write(b"def value():\n    return own.value\n\ndef other():\n    return target.value\n")
    module = route.load(monkeypatch)
    module.value.__wrapped__ = module.other
    assert ast_utils.extract_module_attr_usage(module.value, follow_wrapped=False) == [
        ("own", "value")
    ]
    assert ast_utils.extract_module_attr_usage(module.value) == [("target", "value")]
    module.value.__wrapped__ = module.value
    assert ast_utils.extract_module_attr_usage(module.value, follow_wrapped=False) == [
        ("own", "value")
    ]


@pytest.mark.parametrize("route", source_races.ROUTES)
@pytest.mark.parametrize("case", ["function", "partial-class"])
def test_persistent_hybrid_cached_and_full_witness_paths_match(
    tmp_path: pathlib.Path, route: str, case: str
) -> None:
    results = list[list[dict[str, Any]]]()
    for full in (False, True):
        root = tmp_path / str(full)
        root.mkdir()
        program = (
            "import sys\n"
            + f"sys.path.insert(0, {str(pathlib.Path(__file__).parents[2])!r})\n"
            + "from tests.fingerprint import test_source_exact_recheck as checks\n"
            + "from pivot import loaded_source\n"
            + ("loaded_source.observe_source = checks._FullObservations()\n" if full else "")
        )
        results.append(_helper_hybrid_processes(root, route, case, program))
    cached, full_result = results
    assert cached == full_result, "receipts must preserve persistent hit/miss and selected sources"


def _helper_hybrid_processes(
    root: pathlib.Path, route: str, case: str, program: str
) -> list[dict[str, Any]]:
    results = list[dict[str, Any]]()
    for phase in ("hybrid", "fresh"):
        call = program + (
            f"checks._helper_cache_process({str(root)!r}, {route!r}, {phase!r}, {case!r})\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", call],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert done.returncode == 0, done.stdout + done.stderr
        results.append(cast("dict[str, Any]", json.loads(done.stdout)))
    hybrid, fresh = results
    assert hybrid["stored"], "the writer must store the retained-code manifest"
    assert hybrid["manifest"] != fresh["uncached"]
    assert fresh["manifest"] == fresh["uncached"]
    return results


def _helper_cache_process(root: str, route: str, phase: str, case: str) -> None:
    selections = set[str]()
    observe_code = getattr(loaded_source.observe_source, "__code__", None)
    if observe_code is None:
        observe_code = _FullObservations.__call__.__code__

    def collect(frame: types.FrameType, event: str, arg: object) -> None:
        if event == "return" and frame.f_code is observe_code:
            observation = cast("source_provenance.SourceObservation", arg)
            if observation.witness is not None:
                selections.add(source_provenance.record_text(observation.witness.loaded))

    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        source_races._profiled(
            collect, lambda: reuse_tests._helper_cache_process(root, route, phase, case)
        )
    result = cast("dict[str, Any]", json.loads(output.getvalue()))
    assert selections, "the child must report the sources it actually selected"
    result["selected"] = sorted(selections)
    print(json.dumps(result).replace(root, "<project>"))
