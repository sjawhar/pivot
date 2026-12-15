"""Fixtures that several fingerprint test modules request. Only `value_blind_relations` is autouse,
and it checks only the shared-key modules (`test_shared_key_*.py`); a module opts in to any
other fixture."""

import inspect
import json
import pathlib
import sys
import types
from collections.abc import Generator
from typing import Any

import pytest

from pivot import fingerprint, loaded_source, source_types
from pivot.storage import state as state_mod


@pytest.fixture
def same_stat_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[pathlib.Path]:
    """A project root with a StateDB that the fingerprint caches read and flush to; no bytecode
    is cached, so a module imported again runs its file's current source."""
    state_dir = tmp_path / ".pivot"
    state_dir.mkdir()
    with state_mod.StateDB(state_dir):
        pass
    monkeypatch.setattr("pivot.project._project_root_cache", tmp_path)
    monkeypatch.setattr(fingerprint, "_producing_state_dir", lambda: state_dir)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    fingerprint._pending_manifest_writes.clear()
    fingerprint._pending_ast_writes.clear()
    fingerprint._hash_function_ast_cache.clear()
    fingerprint._state_db = None
    fingerprint._state_db_init_attempted = False
    try:
        yield tmp_path
    finally:
        if fingerprint._state_db is not None:
            fingerprint._state_db.close()
        fingerprint._state_db = None
        fingerprint._state_db_init_attempted = False


@pytest.fixture
def isolated_record(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test starts from an empty record, as a new process does."""
    monkeypatch.setattr(loaded_source, "_state", loaded_source._Publication(source_types.Payload()))
    monkeypatch.setattr(loaded_source, "_warned", set[str]())


@pytest.fixture
def rewired_relations() -> None:
    """Opts a shared-key test out of `value_blind_relations`: it rebinds which objects relate to
    which, a change of structure the value-blind graph must see, not a swap of values."""


def _helper_holder_pin(owner: object) -> list[object]:
    """Where a holder is defined, which no swap of eligible values moves: its holder name
    (`_relation_holder_ref`) and, for a function or a class from source, its first line. Two
    loads of one module define their holders at one place, so for those holders the pinned
    certificate checks no more than the isomorphic one."""
    line: object = None
    if type(owner) is types.FunctionType:
        line = owner.__code__.co_firstlineno
    elif issubclass(type(owner), type):
        line = vars(owner).get("__firstlineno__")
    return [fingerprint._relation_holder_ref(owner), line]


@pytest.fixture(autouse=True)
def value_blind_relations(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Generator[None]:
    """In a shared-key module, every value-blind relation graph one test builds for one stage,
    root, set of eligible keys and count of their owners has one canonical certificate: a swap of
    eligible values, at run time or by a source edit of each holder's own expression that writes
    it (a literal or a name, as the source-swap tests make), changes nothing that graph sees, or
    the orbit check that reads it misses a symmetry the swap breaks (`fingerprint._relation_graph`).
    The graph must also keep one certificate with each holder pinned to where it is defined
    (`_helper_holder_pin`): a graph whose shape follows the values can stay isomorphic across a
    swap while it tells the holders apart differently, as when a swap changes which two of three
    holders share a value.
    The certificates are computed after the test, so a test that counts the relation search's calls
    counts only its own. It reads private `fingerprint` functions, against
    `docs/contributing/testing.md`, because no public surface shows the value-blind graph this
    check is about."""
    if (
        not request.path.name.startswith("test_shared_key_")
        or "rewired_relations" in request.fixturenames
    ):
        yield
        return
    graphs = list[tuple[tuple[object, ...], list[str], list[list[tuple[str, int]]]]]()
    build = fingerprint._relation_graph
    signature = inspect.signature(build)

    def recorded(*args: Any, **kwargs: Any) -> Any:
        graph = build(*args, **kwargs)
        # By name, so a renamed or reordered parameter fails here instead of hiding the check.
        arguments = signature.bind(*args, **kwargs).arguments
        nodes, blind = arguments["nodes"], arguments["blind"]
        if blind is not None:
            scope = (
                fingerprint._current_stage_name.get(),
                nodes[0].key,
                blind.keys,
                len(blind.owners),
            )
            edges = [list(row) for row in graph.edges]
            graphs.append(((*scope, "isomorphic"), list(graph.local), edges))
            owners = {id(member.owner): member.owner for node in nodes for member in node.members}
            pinned = list(graph.local)
            for identity, index in graph.holders.items():
                pinned[index] = json.dumps([pinned[index], _helper_holder_pin(owners[identity])])
            graphs.append(((*scope, "pinned"), pinned, edges))
        return graph

    monkeypatch.setattr(fingerprint, "_relation_graph", recorded)
    yield
    certificates = dict[tuple[object, ...], set[str]]()
    for scope, local, edges in graphs:
        certificate = fingerprint._canonical_relation_digest(local, edges)
        certificates.setdefault(scope, set[str]()).add(certificate)
    changed = [scope for scope, found in certificates.items() if len(found) > 1]
    assert not changed, f"Eligible values changed the value-blind relation graph of {changed}"
