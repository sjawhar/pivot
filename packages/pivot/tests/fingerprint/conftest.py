"""Fixtures that several fingerprint test modules request. Only `value_blind_relations` is autouse,
and it checks only the shared-key modules (`test_shared_key_*.py`); a module opts in to any
other fixture."""

import dataclasses
import inspect
import json
import pathlib
import sys
import types
import typing
from collections.abc import Callable, Generator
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


def _helper_tree_misses(form: Any) -> list[tuple[object, object, object]]:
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
    return [(kind, built, rendered) for kind, built, rendered in found if built != rendered]


def _helper_walk_text_misses(nodes: list[Any], relations: Any, texts: Any) -> list[object]:
    """Each walk text the exact rendering (`texts`) writes otherwise than the walk wrote it: a
    node's key, an own entry's key, a holder site's path or a reach's path, rendered from the
    trees the walk's values formed."""
    misses = list[object]()
    for node in nodes:
        relation = relations[node]
        found: list[tuple[object, object, object]] = [("key", node.key, texts.names[node])]
        found.extend(("entry", key, texts.entry(key)) for key in relation.own_entries)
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
            (node.key, kind, walk, rendered)
            for kind, walk, rendered in found
            if json.dumps(walk) != json.dumps(rendered)
        )
    return misses


def _helper_unobserved(nodes: list[Any], forms: Any, leaf: Any) -> list[object]:
    """Each write of an eligible key whose observation found no tree among the value-blind leaf
    map's observations (`leaf.observed`): a write with no value to form, or one whose value's
    tree, formed as the relation digest forms it (`forms`), is not among them. A write with no
    tree would leave each copy of its value unmasked."""
    digests = fingerprint._RelationDigests()
    unobserved = list[object]()
    for node in nodes:
        for member in node.members:
            for key, roots in member.observed:
                if key not in leaf.keys:
                    continue
                if not roots:
                    unobserved.append((key, member.binding_ref, "no value"))
                unobserved.extend(
                    (key, member.binding_ref, root[0])
                    for root in roots
                    if digests.of(forms.root(root).built) not in leaf.observed
                )
    return unobserved


@dataclasses.dataclass
class _RelationRecorder:
    """Each relation graph `fingerprint._relation_graph` builds (`build`), as the relation digest
    hashes it (`fingerprint._relation_reduced`): each value-blind one's certificate input, with
    each holder pinned to where it is defined (`_helper_holder_pin`), by its stage, root, set of
    eligible keys and count of their owners, and each eligible write whose observation found no
    tree (`_helper_unobserved`); and each exact one's walk texts that its rendering writes
    otherwise (`_helper_walk_text_misses`), and each text of the trees it is rendered from that
    `_helper_tree_misses` renders otherwise. In a test that spies (`deferred`), the trees are
    rendered again after the test, so it counts only its own renderings; any other test keeps no
    tree past the graph, so a value the test drops is collected."""

    build: Callable[..., Any]
    deferred: bool
    graphs: list[tuple[tuple[object, ...], list[str], list[list[tuple[str, int]]]]] = (
        dataclasses.field(default_factory=list)
    )
    misses: list[object] = dataclasses.field(default_factory=list)
    unobserved: list[object] = dataclasses.field(default_factory=list)
    forms: list[Any] = dataclasses.field(default_factory=list)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        graph = self.build(*args, **kwargs)
        # By name, so a renamed or reordered parameter fails here instead of hiding the check.
        arguments = inspect.signature(self.build).bind(*args, **kwargs).arguments
        nodes, texts = arguments["nodes"], arguments["texts"]
        if type(texts.leaf) is fingerprint._ExactLeaf:
            relations = arguments["relations"]
            self.misses.extend(_helper_walk_text_misses(nodes, relations, texts))
            forms = [form for node in nodes for _, form in relations[node].roots]
            if self.deferred:
                self.forms.extend(forms)
            else:
                self.misses.extend(miss for form in forms for miss in _helper_tree_misses(form))
            return graph
        scope = (
            fingerprint._current_stage_name.get(),
            nodes[0].key,
            texts.leaf.keys,
            len(texts.leaf.owners),
        )
        self.unobserved.extend(_helper_unobserved(nodes, arguments["forms"], texts.leaf))
        reduced = fingerprint._relation_reduced(graph)
        owners = {id(member.owner): member.owner for node in nodes for member in node.members}
        pinned = list(reduced.local)
        for identity, index in reduced.holders.items():
            pinned[index] = json.dumps([pinned[index], _helper_holder_pin(owners[identity])])
        self.graphs.append((scope, pinned, [list(row) for row in reduced.edges]))
        return graph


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
    Each eligible observation must find its tree among the value-blind graph's observations
    (`_helper_unobserved`), or a copy of its value would stay unmasked.
    Each exact graph's walk texts must also be the walk's own, byte for byte
    (`_helper_walk_text_misses`): the value-blind graph's are the value-blind rendering of the
    trees the exact ones are rendered from, so an exact one that misses would leave the
    value-blind one rendered from a place the walk never wrote.
    Both are checked after the test, so a test that counts the relation search's calls counts
    only its own, and a test that spies has the trees rendered again after it too. It reads private `fingerprint` functions, against
    `docs/contributing/testing.md`, because no public surface shows the relation graphs this
    check is about."""
    if (
        not request.path.name.startswith("test_shared_key_")
        or "rewired_relations" in request.fixturenames
    ):
        yield
        return
    recorder = _RelationRecorder(fingerprint._relation_graph, "mocker" in request.fixturenames)
    monkeypatch.setattr(fingerprint, "_relation_graph", recorder)
    yield
    for form in recorder.forms:
        recorder.misses.extend(_helper_tree_misses(form))
    assert not recorder.misses, (
        f"The exact rendering wrote walk texts the walk did not: {recorder.misses[:5]}"
    )
    assert not recorder.unobserved, (
        f"Eligible observations found no tree: {recorder.unobserved[:5]}"
    )
    certificates = dict[tuple[object, ...], set[str]]()
    for scope, local, edges in recorder.graphs:
        certificate = fingerprint._canonical_relation_digest(local, edges)
        certificates.setdefault(scope, set[str]()).add(certificate)
    changed = [scope for scope, found in certificates.items() if len(found) > 1]
    assert not changed, f"Eligible values changed the value-blind relation graph of {changed}"
