"""The relation graphs a fingerprint builds, recorded for the checks that read them: the
shared-key modules' (`conftest.value_blind_relations`) and the relation swap properties'
(`test_relation_swap_properties.py`). It reads private `fingerprint` names, against
`docs/contributing/testing.md`, because no public surface shows the relation graphs."""

from __future__ import annotations

import dataclasses
import inspect
import json
from typing import TYPE_CHECKING, Any

import xxhash

from pivot import fingerprint

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclasses.dataclass(frozen=True)
class Build:
    """One relation graph `fingerprint._relation_graph` built: the stage it was built for, what
    it was built from, and the graph, copied before the fallback's token relabels the exact
    graph's holders."""

    stage: str | None
    nodes: list[Any]
    relations: Any
    texts: Any
    forms: Any
    graph: Any

    @property
    def blind(self) -> bool:
        return type(self.texts.leaf) is fingerprint._ValueBlindLeaf


type Check = Callable[[Build], list[object]]


@dataclasses.dataclass(frozen=True)
class Recorded:
    """One graph as the relation digest hashes it (`fingerprint._relation_reduced`): its stage
    and root, with a value-blind graph's eligible keys and count of their owners (`scope`); its
    labels, each of a value-blind graph's holders pinned (`RelationRecorder.pin`); its edges; and
    a value-blind graph's eligible keys, each with the values its holders write
    (`_BindingMember.written`), which the manifest's `values:` entry records."""

    blind: bool
    scope: tuple[object, ...]
    local: list[str]
    edges: list[list[tuple[str, int]]]
    observations: dict[str, frozenset[str]]


@dataclasses.dataclass
class RelationRecorder:
    """Stands in for `fingerprint._relation_graph` (`build`): records each graph it builds
    (`graphs`), each value-blind graph's holders pinned by `pin`, and what each of `checks` finds
    in it (`misses`). A `deferred` recorder keeps each build until `finish`, so a test that spies
    on what a fingerprint calls counts none of the checks' calls; any other records each build at
    once and keeps no tree past the graph, so a value the test drops is collected."""

    build: Callable[..., Any]
    pin: Callable[[object], object]
    checks: tuple[Check, ...]
    deferred: bool
    graphs: list[Recorded] = dataclasses.field(default_factory=list)
    misses: list[object] = dataclasses.field(default_factory=list)
    pending: list[Build] = dataclasses.field(default_factory=list)

    @property
    def __signature__(self) -> inspect.Signature:
        """`build`'s, so a recorder over another recorder binds its arguments by name too."""
        return inspect.signature(self.build)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        graph = self.build(*args, **kwargs)
        # By name, so a renamed or reordered parameter fails here instead of hiding the checks.
        arguments = inspect.signature(self.build).bind(*args, **kwargs).arguments
        copied = fingerprint._RelationGraph(
            list(graph.local), [list(row) for row in graph.edges], dict(graph.holders)
        )
        build = Build(
            fingerprint._current_stage_name.get(),
            arguments["nodes"],
            arguments["relations"],
            arguments["texts"],
            arguments["forms"],
            copied,
        )
        if self.deferred:
            self.pending.append(build)
        else:
            self._record(build)
        return graph

    def finish(self) -> None:
        for build in self.pending:
            self._record(build)
        self.pending.clear()

    def _record(self, build: Build) -> None:
        self.misses.extend(miss for check in self.checks for miss in check(build))
        reduced = fingerprint._relation_reduced(build.graph)
        scope: tuple[object, ...] = (build.stage, build.nodes[0].key)
        local = list(reduced.local)
        observations = dict[str, frozenset[str]]()
        if build.blind:
            keys = build.texts.leaf.keys
            scope = (*scope, keys, len(build.texts.leaf.owners))
            owners = {
                id(member.owner): member.owner for node in build.nodes for member in node.members
            }
            for identity, index in reduced.holders.items():
                local[index] = json.dumps([local[index], self.pin(owners[identity])])
            observations = {
                key: frozenset(
                    value
                    for node in build.nodes
                    for member in node.members
                    for written, value in member.written
                    if written == key
                )
                for key in keys
            }
        edges = [list(row) for row in reduced.edges]
        self.graphs.append(Recorded(build.blind, scope, local, edges, observations))


def unproduced_writes(build: Build) -> list[object]:
    """Each write of an eligible key (`_BindingMember.written`) that no producer of its kind of
    entry computes from the objects of the roots it observes (`_BindingMember.observed`). The
    value-blind graph masks a copy of a value by the trees of those roots, so a root that names
    another object than the one its value was computed from leaves each copy unmasked."""
    if not build.blind:
        return []
    keys = build.texts.leaf.keys
    found = list[object]()
    for node in build.nodes:
        for member in node.members:
            for (key, value), (_, roots) in zip(member.written, member.observed, strict=True):
                if key in keys:
                    produced = _produced(key, roots, build.forms, member.owner)
                    if value not in produced:
                        found.append(
                            ("unproduced write", key, member.binding_ref, value, sorted(produced))
                        )
    return found


def _produced(key: str, roots: tuple[Any, ...], forms: Any, owner: Any) -> set[str]:
    """Each value a caller of `fingerprint._put_value` that writes `key`'s kind of entry writes
    for the objects of `roots`, each root's form as the relation digest formed it (`forms`),
    whose text is the one the producer's form writes; a model's entry also takes the names of
    `owner`'s fields. A loader's config entry has no case: a graph's only loader node is its
    root, so no other owner shares that entry's key, and a key one owner writes is never
    eligible."""
    texts = [forms.root(root).text for root in roots]
    found = set[str | None]()
    match key.partition(":")[0], [obj for _, obj, _ in roots]:
        case "default", [obj]:
            found = {
                fingerprint._observation_digest(texts[0]),
                fingerprint._immutable_value_text(obj),
            }
        case "const", [obj]:
            found = {fingerprint._immutable_value_text(obj)}
            if fingerprint._is_user_enum_member(obj):
                found.add(fingerprint._enum_member_text(obj))
        case "ext", [obj]:
            found = {fingerprint._library_name(obj)}
        case "partial", [_]:
            found = {fingerprint._observation_digest(texts[0])}
        case "schema", [schema, *_]:
            found = {_schema_hash(owner, schema, texts[1:])}
        case _:
            pass
    return {text for text in found if text is not None}


def _schema_hash(model: Any, schema: object, defaults: list[str]) -> str | None:
    """The hash `fingerprint._compute_schema_parts` writes for `model`'s JSON schema (`schema`)
    and the form texts of its field defaults (`defaults`), in field order, beside the code hash
    of each field's default factory; None where the defaults are not one per field that has
    one. An oracle, written apart from the producer so a wrong root shows: a change to how
    `_compute_schema_parts` builds its payload must be made here too."""
    texts = iter(defaults)
    hashes = dict[str, str]()
    for name, field in model.model_fields.items():
        if type(field.default).__name__ != "PydanticUndefinedType":
            text = next(texts, None)
            if text is None:
                return None
            hashes[name] = xxhash.xxh64(text.encode()).hexdigest()
        elif callable(field.default_factory):
            hashes[name] = fingerprint.hash_function_ast(field.default_factory)
    if next(texts, None) is not None:
        return None
    payload = json.dumps({"schema": schema, "defaults": hashes}, sort_keys=True)
    return fingerprint._observation_digest(payload)


def characters(written: Any, rendered: Any) -> int:
    """The characters `json.dumps` (`written`, spied) and the renderings
    (`fingerprint._RelationRendering.render`, spied) wrote: a rendering's text for each part
    once, as a part's text met again is the one it kept."""
    texts = {
        (id(call.args[0]), id(call.args[1])): text
        for call, text in zip(rendered.call_args_list, rendered.spy_return_list, strict=True)
    }
    return sum(map(len, written.spy_return_list)) + sum(map(len, texts.values()))
