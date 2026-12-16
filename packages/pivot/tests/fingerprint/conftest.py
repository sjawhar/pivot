"""Fixtures that several fingerprint test modules request. Only `value_blind_relations` is autouse,
and it checks only the shared-key modules (`test_shared_key_*.py`); a module opts in to any
other fixture."""

import json
import pathlib
import re
import sys
import types
import typing
from collections.abc import Generator
from typing import Any

import pytest
from tests.fingerprint import relation_checks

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


@typing.final
class _EqualText(str):
    __slots__ = ()


@typing.final
class _EqualInt(int):
    __slots__ = ()


@typing.final
class _EqualFloat(float):
    __slots__ = ()


# Each scalar type a leaf map replaces with an equal value of its subclass, which `json.dumps`
# writes alike.
_EQUAL_LEAVES: dict[type, type] = {str: _EqualText, int: _EqualInt, float: _EqualFloat}


def _helper_equal_leaf(part: object, _obj: object) -> object:
    """A leaf map that replaces each string, int and float with an equal one, so a rendering
    rewrites every container that holds one: it writes their texts, steps, ties and labels
    itself (`_RelationRendering.pieces`), from the texts it writes, not as the builder wrote
    them."""
    equal = _EQUAL_LEAVES.get(type(part))
    return None if equal is None else equal(part)


def _helper_form_misses(form: Any) -> list[object]:
    """Each text, step, tie and label of `form`'s tree that a rendering under
    `_helper_equal_leaf` writes otherwise than the builder wrote it."""
    rendering = fingerprint._RelationRendering(_helper_equal_leaf)
    if form.built is None:
        return []
    found: list[tuple[object, object, object]] = [("tree", form.text, rendering.text(form))]
    found.extend(
        ("step", str(step), rendering.step(step))
        for path, _, _ in form.reports
        for step in path
        if type(step) is fingerprint._TreeStep
    )
    found.extend(
        (
            "occurrence",
            (occurrence.tied, occurrence.texts),
            (rendering.tied(occurrence), rendering.labels(occurrence)),
        )
        for occurrence in form.occurrences
    )
    return [
        ("tree text", kind, built, rendered) for kind, built, rendered in found if built != rendered
    ]


def _helper_tree_misses(build: relation_checks.Build) -> list[object]:
    """Each text of the trees an exact graph is rendered from that `_helper_form_misses` finds."""
    if build.blind:
        return []
    return [
        miss
        for node in build.nodes
        for _, form in build.relations[node].roots
        for miss in _helper_form_misses(form)
    ]


# A member step as `fingerprint._binding_text` writes it into a reference: a set member's rank
# (`{0}`), a dict key's text (`["key"]`) or a key's own step (`.kk:`). An entry written from such
# a reference needs a record of how it was written (`_EntryEvent`), or the value-blind graph
# writes it as the walk did, value and all.
_MEMBER_TEXT = re.compile(r'\{\d+\}|\["|\.kk:')


def _helper_walk_text_misses(build: relation_checks.Build) -> list[object]:
    """Each walk text an exact graph's rendering (`texts`) writes otherwise than the walk wrote
    it: a node's key, each entry key it wrote from a reference (`_NodeRelations.entry_texts`), a
    holder site's path or a reach's path, rendered from the trees the walk's values formed; and
    each entry key a node wrote that holds a member step (`_MEMBER_TEXT`) with no record of how
    it was written."""
    if build.blind:
        return []
    texts = build.texts
    misses = list[object]()
    for node in build.nodes:
        relation = build.relations[node]
        found: list[tuple[object, object, object]] = [("key", node.key, texts.names[node])]
        found.extend(
            ("entry", entry, f"{prefix}{texts.ref(text)}{suffix}")
            for entry, prefix, text, suffix in relation.entry_texts
        )
        found.extend(
            ("site", member.path, texts.steps(node, member.path, member.owner))
            for member in node.members
        )
        found.extend(
            ("reach", path, texts.steps(node, path, getattr(target, "obj", target)))
            for path, target in relation.relation_reaches
        )
        # As JSON, so a step the rendering keeps as its tree's place (`_TreeStep`) compares by
        # the text it writes.
        misses.extend(
            ("walk text", node.key, kind, walk, rendered)
            for kind, walk, rendered in found
            if json.dumps(walk) != json.dumps(rendered)
        )
        misses.extend(
            ("unrecorded entry", node.key, key)
            for key in node.entries
            if key not in texts.entries and _MEMBER_TEXT.search(key)
        )
    return misses


@pytest.fixture(autouse=True)
def value_blind_relations(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Generator[None]:
    """In a shared-key module, every value-blind relation graph one test builds for one stage,
    root, set of eligible keys and count of their owners has one canonical certificate with each
    holder pinned to where it is defined (`_helper_holder_pin`): a swap of eligible values, at
    run time or by a source edit of each holder's own expression that writes it (a literal or a
    name, as the source-swap tests make), changes nothing that graph sees, or the orbit check
    that reads it misses a symmetry the swap breaks (`fingerprint._relation_graph`). Pinned, a
    graph whose shape follows the values cannot stay isomorphic across a swap while it tells the
    holders apart differently, as when a swap changes which two of three holders share a value.
    Each eligible write's value must be one a producer computes from the objects its
    observation names (`relation_checks.unproduced_writes`), as the value-blind graph masks the
    copies of a value by the trees of those objects.
    Each exact graph's walk texts must also be the walk's own, byte for byte
    (`_helper_walk_text_misses`), as must the texts of the trees it is rendered from
    (`_helper_tree_misses`): the value-blind graph's are the value-blind rendering of those
    trees, so an exact one that misses would leave the value-blind one rendered from a place the
    walk never wrote.
    In a test that requests `mocker`, every check runs after the test, so a test that spies on
    the relation search or on `json.dumps` counts only its own calls. It reads private
    `fingerprint` functions, against `docs/contributing/testing.md`, because no public surface
    shows the relation graphs this check is about."""
    if (
        not request.path.name.startswith("test_shared_key_")
        or "rewired_relations" in request.fixturenames
    ):
        yield
        return
    recorder = relation_checks.RelationRecorder(
        fingerprint._relation_graph,
        _helper_holder_pin,
        (_helper_walk_text_misses, _helper_tree_misses, relation_checks.unproduced_writes),
        deferred="mocker" in request.fixturenames,
    )
    monkeypatch.setattr(fingerprint, "_relation_graph", recorder)
    yield
    recorder.finish()
    assert not recorder.misses, f"Relation graph checks found: {recorder.misses[:5]}"
    certificates = dict[tuple[object, ...], set[str]]()
    for graph in recorder.graphs:
        if graph.blind:
            certificate = fingerprint._canonical_relation_digest(graph.local, graph.edges)
            certificates.setdefault(graph.scope, set[str]()).add(certificate)
    changed = [scope for scope, found in certificates.items() if len(found) > 1]
    assert not changed, f"Eligible values changed the value-blind relation graph of {changed}"
