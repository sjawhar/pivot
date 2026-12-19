from __future__ import annotations

import copy
import dataclasses
import functools
import inspect
import itertools
import json
import logging
import pathlib
import posixpath
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    NotRequired,
    Protocol,
    TypedDict,
    override,
    runtime_checkable,
)

import pygtrie

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

from pivot import (
    depth_bound,
    display,
    exceptions,
    fingerprint,
    gc_guard,
    loaded_source,
    project,
    skip,
    stage_def,
    types,
)
from pivot import state_dir as state_dir_mod
from pivot.storage import cache, lock, workspace
from pivot.storage import store as store_mod

if TYPE_CHECKING:
    from inspect import Signature

    from networkx import DiGraph

logger = logging.getLogger(__name__)


class RegistryStageInfo(TypedDict):
    """Metadata for a registered stage.

    Attributes:
        func: The stage function to execute.
        name: Unique stage identifier (function name or custom name).
        deps: Named input dependencies (param name -> ArtifactRef).
        outs: Output specs as artifact references.
        incremental_inputs: Previous-output parameters (param name -> own output identity).
        params: Pydantic model instance with parameter values.
        resources: Scheduler resource requests declared on the stage.
        variant: Variant name for matrix stages (None for regular stages).
        signature: Function signature for parameter injection.
        fingerprint: Code fingerprint mapping (key -> hash), or None if not computed yet.
        params_arg_name: Name of the StageParams parameter in function signature (or None).
        state_dir: Per-stage state directory (None means use default determined at runtime).
        no_fingerprint: Use file-level hashing instead of AST fingerprinting.
        code_deps: Extra project-relative files hashed into a no_fingerprint stage's fingerprint.
        input_paths: Project-relative paths by input artifact identity, for the wiring manifest.
        unsafe_fingerprint: The fingerprint was computed with a refusal downgraded to a
            warning (unsafe fingerprinting), so the run cache neither files nor reuses results.
        read_submodules: The names of the submodules the stage reads through the library
            packages that hold them, sorted (`fingerprint.read_submodules`), set with the
            fingerprint (`ensure_fingerprint`), for a `@no_fingerprint` stage too: the fingerprint,
            as a lock records it, leaves out the entries that name them, and the coordinator
            sends each with the stage, by name where cloudpickle pickles it by reference and as
            the module where it pickles it by value and Pivot's own pickler pickles it alone or
            refuses a value it holds (`executor.core._pickles_alone`), for its worker to bind on
            the package (`executor.core.add_sent_submodules`). Absent while the fingerprint is
            not computed.
        source_evidence: Source checks and default expectations used before `ensure_fingerprint`
            returns the fingerprint again (`fingerprint.SourceEvidence.reusable`). Identity
            expectations retain the actual default objects. Absent before computing or in a pickle.
        instance_of: For an instance of a mapped stage (``instantiate``), that stage's name,
            which every lock and ``--no-commit`` record of the instance records; absent for
            every other stage.
    """

    func: Callable[..., Any]
    name: str
    deps: dict[str, types.ArtifactRef]
    outs: list[types.ArtifactRef]
    incremental_inputs: dict[str, types.ArtifactIdentity]
    params: stage_def.StageParams | None
    resources: dict[str, int | str]
    variant: str | None
    signature: Signature | None
    fingerprint: dict[str, str] | None
    params_arg_name: str | None
    state_dir: pathlib.Path | None
    collection_params: dict[str, str]
    no_fingerprint: bool
    code_deps: list[str]
    input_paths: dict[str, str]
    unsafe_fingerprint: bool
    read_submodules: NotRequired[tuple[str, ...]]
    source_evidence: NotRequired[fingerprint.SourceEvidence]
    instance_of: NotRequired[str]


class MapTemplate(TypedDict):
    """A stage mapped over a directory output (``Pipeline.map``): not a stage itself, but the
    pattern of one instance per file of the directory, ``<name>@<key>``, made when a run finds
    its producer current.

    Attributes:
        info: The stage as declared, named by the template. A mapped dependency reads the
            whole directory (``source``), or an upstream template's output; the rest are
            ordinary dependencies every instance shares.
        source: The directory output whose files expand the template.
        mapped_deps: Each mapped dependency's name, mapped to None for the file of the
            instance's key, or to the name of the upstream template whose instance of that key
            the dependency reads.
    """

    info: RegistryStageInfo
    source: types.ArtifactIdentity
    mapped_deps: dict[str, str | None]


def pickle_stage_info(info: RegistryStageInfo) -> RegistryStageInfo:
    """Copy a stage definition without process-local fingerprint validation or its cache."""
    result = info.copy()
    result.pop("source_evidence", None)
    result.pop("read_submodules", None)
    result["fingerprint"] = None
    result["unsafe_fingerprint"] = False
    return result


def pickle_template(template: MapTemplate) -> MapTemplate:
    """Keep a template's wiring and definition, omitting its runtime fingerprint cache."""
    result = template.copy()
    result["info"] = pickle_stage_info(template["info"])
    return result


class StageRegistry:
    """Registry for pipeline stages and DAG construction."""

    _stages: dict[str, RegistryStageInfo]
    _templates: dict[str, MapTemplate]
    # Each expanded template's instances, in the order they were added
    _instances: dict[str, list[str]]
    _output_paths: pygtrie.Trie[types.ArtifactIdentity]

    def __init__(self) -> None:
        self._stages = dict[str, RegistryStageInfo]()
        self._templates = dict[str, MapTemplate]()
        self._instances = dict[str, list[str]]()
        self._output_paths = pygtrie.Trie()
        self._cached_dag: DiGraph[str] | None = None

    @override
    def __getstate__(self) -> dict[str, Any]:
        state = dict(vars(self))
        state["_stages"] = {name: pickle_stage_info(info) for name, info in self._stages.items()}
        state["_templates"] = {
            name: pickle_template(template) for name, template in self._templates.items()
        }
        state["_cached_dag"] = None
        return state

    def __deepcopy__(self, memo: dict[int, Any]) -> StageRegistry:
        copied = type(self).__new__(type(self))
        memo[id(self)] = copied
        vars(copied).update(copy.deepcopy(vars(self), memo))
        return copied

    def add_existing(self, stage_info: RegistryStageInfo) -> None:
        """Add a pre-validated stage info (for pipeline composition).

        Args:
            stage_info: Complete stage info to add.

        Raises:
            ValidationError: If stage name already exists, or is the name an instance of a
                template would have (``<template>@<key>``).
            OutputPathConflictError: If an output's workspace path equals, contains, or lies
                inside the path of an output already registered. Each worker resolves paths
                in its own store, so this is the only place that sees every output at once.
        """
        name = stage_info["name"]
        template = template_of(name, self._templates)
        if template is not None:
            raise exceptions.ValidationError(_instance_name_error(name, template))
        self._add(stage_info)

    def _add(self, stage_info: RegistryStageInfo) -> None:
        """``add_existing`` for a stage that may be a template's instance (``expand``)."""
        name = stage_info["name"]
        if name in self._stages or name in self._templates:
            raise exceptions.ValidationError(f"Stage '{name}' already registered")
        for out in stage_info["outs"]:
            if out.identity.producer != name:
                raise ValueError(
                    f"Output producer '{out.identity.producer}' for stage '{name}' must match stage name"
                )
        added = list[tuple[str, ...]]()
        try:
            for out in stage_info["outs"]:
                parts = store_mod.relative_output_path(out).parts
                _check_output_path_free(self._output_paths, parts, out.identity)
                self._output_paths[parts] = out.identity
                added.append(parts)
        except exceptions.OutputPathConflictError:
            for parts in added:
                del self._output_paths[parts]
            raise
        self._stages[name] = stage_info
        self._cached_dag = None

    def check_input_path(self, name: str, parts: tuple[str, ...]) -> None:
        """Raise if input ``name``'s project-relative path overlaps a registered output.

        An input that reads a stage's output file, a directory holding one, or a file inside
        an output directory would read bytes a stage rewrites with no DAG edge between them.

        Raises:
            OutputPathConflictError: Naming the input, the output and both paths.
        """
        path = "/".join(parts) or "."
        if parts in self._output_paths:
            output = types.identity_key(self._output_paths[parts])
            raise exceptions.OutputPathConflictError(
                f"Output path conflict: input '{name}' reads {path}, which '{output}' writes."
            )
        if self._output_paths.has_subtrie(parts):
            inner_parts = next(iter(self._output_paths.keys(prefix=parts)))
            output = types.identity_key(self._output_paths[inner_parts])
            raise exceptions.OutputPathConflictError(
                f"Output path conflict: input '{name}' reads {path}, which contains "
                + f"{'/'.join(inner_parts)} that '{output}' writes."
            )
        enclosing = self._output_paths.shortest_prefix(parts)
        if enclosing is not None and enclosing.is_set:
            outer = enclosing.value
            assert outer is not None  # is_set guarantees a stored value
            raise exceptions.OutputPathConflictError(
                f"Output path conflict: input '{name}' reads {path}, inside "
                + f"{'/'.join(enclosing.key)} that '{types.identity_key(outer)}' writes."
            )

    def get(self, name: str) -> RegistryStageInfo:
        """Get stage info by name (raises KeyError if not found)."""
        return self._stages[name]

    def list_stages(self) -> list[str]:
        """Get list of all stage names: no template, and each expanded instance."""
        return list(self._stages.keys())

    def add_template(self, template: MapTemplate) -> None:
        """Add a template (``Pipeline.map``). It writes nothing, so it claims no output path;
        each instance's paths are checked when it is added (``expand``).

        Raises:
            ValidationError: If a stage or template already has its name, a stage or template
                has the name of one of its instances, or it has the name of an instance of
                another template.
        """
        name = template["info"]["name"]
        if name in self._stages or name in self._templates:
            raise exceptions.ValidationError(f"Stage '{name}' already registered")
        owner = template_of(name, self._templates)
        if owner is not None:
            raise exceptions.ValidationError(_instance_name_error(name, owner))
        taken = next(
            (other for other in (*self._stages, *self._templates) if template_of(other, [name])),
            None,
        )
        if taken is not None:
            raise exceptions.ValidationError(_instance_name_error(taken, name))
        self._templates[name] = template
        self._cached_dag = None

    def list_templates(self) -> list[str]:
        """The names of the templates, in the order they were added."""
        return list(self._templates)

    def get_template(self, name: str) -> MapTemplate:
        """Get a template by name (raises KeyError if not found)."""
        return self._templates[name]

    def graph_stages(self) -> dict[str, RegistryStageInfo]:
        """Every stage and every template, as the stage graph holds them: a template stands
        for its instances until a run expands it, and reads its whole source directory."""
        return {**self._stages, **{name: t["info"] for name, t in self._templates.items()}}

    def expand(self, name: str, keys: Sequence[tuple[str, str]]) -> list[str]:
        """Add template ``name``'s instance for each (key, file key) of ``keys``
        (``map_instance_keys``), and return their names.

        Each instance is added as any stage is (``add_existing``), so a name or an output path
        another stage holds is refused. The expansion is all or nothing: on a refusal no
        instance of it stays.

        Raises:
            PipelineConfigError: An instance name is not a legal stage name.
            ValidationError: A stage already has an instance's name.
            OutputPathConflictError: An instance's output path overlaps another's.
        """
        template = self._templates[name]
        added = list[str]()
        try:
            for key, file_key in keys:
                info = instantiate(template, key, file_key)
                reason = lock.stage_name_error(info["name"])
                if reason is not None:
                    raise exceptions.PipelineConfigError(
                        f"Mapped stage '{name}' cannot name its instance for file {file_key!r} "
                        + f"of '{types.identity_key(template['source'])}': {reason}"
                    )
                self._add(info)
                added.append(info["name"])
        except exceptions.PivotError:
            for stage_name in added:
                self._remove(stage_name)
            raise
        self._instances.setdefault(name, []).extend(added)
        return added

    def instances_of(self, name: str) -> list[str]:
        """The instances template ``name`` was expanded into since the last reset."""
        return list(self._instances.get(name, []))

    def reset_expansions(self) -> None:
        """Remove every instance, leaving each template unexpanded, as a load leaves it."""
        for instances in self._instances.values():
            for stage_name in instances:
                self._remove(stage_name)
        self._instances.clear()

    def _remove(self, name: str) -> None:
        info = self._stages.pop(name)
        for out in info["outs"]:
            del self._output_paths[store_mod.relative_output_path(out).parts]
        self._cached_dag = None

    def ensure_fingerprint(self, stage_name: str) -> dict[str, str]:
        """Ensure a stage fingerprint is computed and cached. Reuse requires current source, each
        function whose defaults the computation listed still having defaults of exactly the same
        names, none included, and each default argument still matching its recorded value, source
        literal or identity (`fingerprint.SourceEvidence.reusable`)."""
        info = self._stages[stage_name]
        if info["fingerprint"] is None or (
            "source_evidence" in info and not info["source_evidence"].reusable()
        ):
            computed, evidence = fingerprint.until_current(
                functools.partial(compute_fingerprint, stage_name, info)
            )
            info["fingerprint"] = computed.manifest
            info["unsafe_fingerprint"] = computed.unsafe
            info["read_submodules"] = computed.read_submodules
            info["source_evidence"] = evidence
        return info["fingerprint"]

    def build_dag(self) -> DiGraph[str]:
        """Build DAG from registered stages and templates (``graph_stages``).

        Returns:
            NetworkX DiGraph with stages as nodes and dependencies as edges
        """
        if self._cached_dag is not None:
            return self._cached_dag

        from pivot.engine import graph as engine_graph

        # Build bipartite graph, extract stage DAG
        bipartite = engine_graph.build_graph(self.graph_stages())
        graph = engine_graph.get_stage_dag(bipartite)

        self._cached_dag = graph

        return graph

    def clear(self) -> None:
        """Clear all registered stages and templates (for testing)."""
        self._stages.clear()
        self._templates.clear()
        self._instances.clear()
        self._output_paths = pygtrie.Trie()
        self._cached_dag = None

    def invalidate_dag_cache(self) -> None:
        """Invalidate cached DAG without clearing stages.

        Call when external state changes (code reload, config change) that
        would affect DAG construction but stage registrations haven't changed yet.
        """
        self._cached_dag = None

    def snapshot(self) -> dict[str, RegistryStageInfo]:
        """Return a shallow copy of the registered stages.

        Engine reload keeps this copy of the previous pipeline's stages to report which
        stages the reloaded pipeline added, removed, or modified.
        """
        return dict(self._stages)

    def copy(self) -> StageRegistry:
        """A registry holding these stages, templates, instances and output paths, which can
        change without changing this one (``Pipeline.include`` tries an include on one). The
        stage and template entries are shared, as ``snapshot`` shares them."""
        copied = StageRegistry()
        copied._stages = dict(self._stages)
        copied._templates = dict(self._templates)
        copied._instances = {name: list(stages) for name, stages in self._instances.items()}
        copied._output_paths = self._output_paths.copy()
        return copied


@runtime_checkable
class PipelineLike(Protocol):
    """What pivot reads and expands of a pipeline (``compose.Pipeline`` implements it).

    ``expansion_copy`` returns a pipeline that shares every stage and template with this one
    but has a registry of its own: expanding the copy, or resetting its expansions, leaves this
    pipeline's instances as they are. A reader that expands while others may read the pipeline,
    as the RPC ``explain`` and ``pivot status`` do, expands the copy."""

    @property
    def name(self) -> str: ...

    @property
    def root(self) -> pathlib.Path: ...

    @property
    def state_dir(self) -> pathlib.Path: ...

    @property
    def resolved_state_dirs(self) -> Mapping[pathlib.Path, state_dir_mod.StateDirResolution]: ...

    @property
    def input_bindings(self) -> dict[str, str]: ...

    @property
    def loaded_pipelines(self) -> frozenset[str]: ...

    def list_stages(self) -> list[str]: ...

    def get_stage(self, name: str) -> RegistryStageInfo: ...

    def list_templates(self) -> list[str]: ...

    def get_template(self, name: str) -> MapTemplate: ...

    def expand_template(self, name: str, keys: Sequence[tuple[str, str]]) -> list[str]: ...

    def instances_of(self, name: str) -> list[str]: ...

    def reset_expansions(self) -> None: ...

    def expansion_copy(self) -> PipelineLike: ...

    def ensure_fingerprint(self, name: str) -> dict[str, str]: ...

    def build_dag(self) -> DiGraph[str]: ...

    def invalidate_dag_cache(self) -> None: ...

    def snapshot(self) -> dict[str, RegistryStageInfo]: ...

    def include(self, other: PipelineLike) -> None: ...


def loader_modules(pipeline: PipelineLike) -> frozenset[str]:
    """The first-use imports of every stage's loaders, in the directions the pipeline uses."""
    infos = itertools.chain(
        (pipeline.get_stage(name) for name in pipeline.list_stages()),
        (pipeline.get_template(name)["info"] for name in pipeline.list_templates()),
    )
    modules = set[str]()
    for info in infos:
        for dependency in info["deps"].values():
            modules.update(dependency.format.imports_on_load)
        previous = set(info["incremental_inputs"].values())
        for output in info["outs"]:
            modules.update(output.format.imports_on_save)
            if output.identity in previous:
                modules.update(output.format.imports_on_load)
    return frozenset(modules)


def map_instance_keys(file_keys: Iterable[str]) -> list[tuple[str, str]]:
    """Each file of a mapped directory as (instance key, file key), sorted by instance key.

    A file's instance key is its path inside the directory without its extension: a template
    ``p/cut`` over ``plan/a.yaml`` has the instance ``p/cut@a``. The key follows the
    variant-name rule (``lock.variant_name_error``), so a key never holds ``/`` or ``@`` and
    no two files map to one instance.

    Raises:
        PipelineConfigError: Naming every file whose key breaks the rule and every two files
            that share a key.
    """
    file_by_key = dict[str, str]()
    errors = list[str]()
    for file_key in sorted(file_keys):
        key = posixpath.splitext(file_key)[0]
        reason = lock.variant_name_error(key)
        if reason is not None:
            errors.append(
                f"file {file_key!r}: its key {key!r} (its path without the extension) cannot "
                + f"name a stage: {reason}"
            )
        elif key in file_by_key:
            errors.append(f"files {file_by_key[key]!r} and {file_key!r} have one key {key!r}")
        else:
            file_by_key[key] = file_key
    if errors:
        raise exceptions.PipelineConfigError("; ".join(errors))
    return sorted(file_by_key.items())


def template_of(stage_name: str, templates: Iterable[str]) -> str | None:
    """The template of ``templates`` whose instance ``stage_name`` names (``<template>@<key>``,
    with a key ``map_instance_keys`` allows), or None. A key holds no ``@``, so at most one
    template matches."""
    for template in templates:
        prefix = f"{template}@"
        if (
            stage_name.startswith(prefix)
            and lock.variant_name_error(stage_name[len(prefix) :]) is None
        ):
            return template
    return None


def run_target(stage: str, templates: Collection[str]) -> str:
    """The name a run schedules for target ``stage``: an instance (``<template>@<key>``) is
    reached through its template; any other target is itself."""
    if stage in templates:
        return stage
    return template_of(stage, templates) or stage


def _instance_name_error(name: str, template: str) -> str:
    """Why stage or template ``name`` cannot load beside template ``template``: it has the name
    of one of its instances, so a target, a lock and a ``params.yaml`` key could mean either."""
    return (
        f"'{name}' has the name of an instance of mapped stage '{template}' "
        + f"('{template}@<key>'): call one of them inside a pipeline.variant(...) block"
    )


def instance_outputs(template: MapTemplate, key: str) -> list[types.ArtifactRef]:
    """The outputs of template ``template``'s instance for ``key``, ``<template>@<key>``: each
    output the template declares, as that instance's own."""
    name = f"{template['info']['name']}@{key}"
    return [
        dataclasses.replace(out, identity=types.ArtifactIdentity(name, out.identity.key))
        for out in template["info"]["outs"]
    ]


class InstanceParametersTooDeepError(exceptions.PipelineConfigError):
    """The parameter copy for a mapped instance exceeds Python's recursion limit."""


def instantiate(template: MapTemplate, key: str, file_key: str) -> RegistryStageInfo:
    """Template ``template``'s stage for one key: named ``<template>@<key>``, its entry reading
    file ``file_key`` of the source directory, each mapped dependency on an upstream template
    reading that template's instance of the key, its outputs its own (``instance_outputs``), and
    ``instance_of`` the template's name."""
    declared = template["info"]
    name = f"{declared['name']}@{key}"

    def instance_of(identity: types.ArtifactIdentity) -> types.ArtifactIdentity:
        return types.ArtifactIdentity(f"{identity.producer}@{key}", identity.key)

    deps = dict[str, types.ArtifactRef]()
    for dep_name, ref in declared["deps"].items():
        if dep_name not in template["mapped_deps"]:
            deps[dep_name] = ref
        elif template["mapped_deps"][dep_name] is None:
            source = template["source"]
            deps[dep_name] = dataclasses.replace(
                ref, identity=types.directory_file_identity(source, file_key), directory=source
            )
        else:
            deps[dep_name] = dataclasses.replace(
                ref,
                identity=instance_of(ref.identity),
                directory=None if ref.directory is None else instance_of(ref.directory),
            )
    variant = declared["variant"]
    try:
        with gc_guard.pause_gc():
            # Each instance owns its params, as an included stage owns a deep copy of its info
            params = copy.deepcopy(declared["params"])
    except RecursionError:
        raise InstanceParametersTooDeepError(
            f"Mapped stage '{declared['name']}' parameters are nested too deep to copy"
        ) from None
    return RegistryStageInfo(
        func=declared["func"],
        name=name,
        deps=deps,
        outs=instance_outputs(template, key),
        incremental_inputs={
            param: types.ArtifactIdentity(name, identity.key)
            for param, identity in declared["incremental_inputs"].items()
        },
        params=params,
        resources=dict(declared["resources"]),
        variant=key if variant is None else f"{variant}@{key}",
        signature=declared["signature"],
        fingerprint=None,
        params_arg_name=declared["params_arg_name"],
        state_dir=declared["state_dir"],
        collection_params=dict(declared["collection_params"]),
        no_fingerprint=declared["no_fingerprint"],
        code_deps=list(declared["code_deps"]),
        input_paths=dict(declared["input_paths"]),
        unsafe_fingerprint=False,
        instance_of=declared["name"],
    )


def _check_output_path_free(
    paths: pygtrie.Trie[types.ArtifactIdentity],
    parts: tuple[str, ...],
    identity: types.ArtifactIdentity,
) -> None:
    """Raise if ``parts`` equals, contains, or lies inside a registered output path."""
    new = f"'{types.identity_key(identity)}'"
    path = "/".join(parts)
    if parts in paths:
        other = f"'{types.identity_key(paths[parts])}'"
        raise exceptions.OutputPathConflictError(
            f"Output path conflict: {new} and {other} both write {path}."
        )
    if paths.has_subtrie(parts):
        inner_parts = next(iter(paths.keys(prefix=parts)))
        inner = f"'{types.identity_key(paths[inner_parts])}'"
        raise exceptions.OutputPathConflictError(
            f"Output path conflict: {inner} writes {'/'.join(inner_parts)}, "
            + f"inside the directory {path} that {new} writes."
        )
    enclosing = paths.shortest_prefix(parts)
    if enclosing is not None and enclosing.is_set:
        outer = enclosing.value
        assert outer is not None  # is_set guarantees a stored value
        raise exceptions.OutputPathConflictError(
            f"Output path conflict: {new} writes {path}, inside the directory "
            + f"{'/'.join(enclosing.key)} that '{types.identity_key(outer)}' writes."
        )


class ComputedFingerprint(NamedTuple):
    """What `compute_fingerprint` gives of a stage."""

    # The fingerprint as a lock records it (`fingerprint.as_locked`).
    manifest: dict[str, str]
    # A refusal in it was downgraded to a warning (unsafe fingerprinting).
    unsafe: bool
    # The names of the submodules the stage reads through the library packages that hold them
    # (`fingerprint.read_submodules`), read from the whole manifest before the lock leaves out
    # the entries that name them.
    read_submodules: tuple[str, ...]


def compute_fingerprint(
    stage_name: str, info: RegistryStageInfo, *, use_manifest_cache: bool = True
) -> ComputedFingerprint:
    """Compute a stage's fingerprint (`ComputedFingerprint`) at the caller's depth, or again at a
    fixed depth where the walk reached a recursion bound, so every surface meets each bound at
    the same place (`depth_bound.first_at_caller_depth`)."""
    return depth_bound.first_at_caller_depth(
        functools.partial(
            _compute_stage_fingerprint, stage_name, info, use_manifest_cache=use_manifest_cache
        )
    )


def _compute_stage_fingerprint(
    stage_name: str, info: RegistryStageInfo, *, use_manifest_cache: bool
) -> ComputedFingerprint:
    """`compute_fingerprint`, read from the whole manifest on a manifest-cache hit or miss alike;
    each error wrapped in the one that names the stage (`_fingerprinting_failed`)."""
    try:
        with fingerprint.stage_fingerprint_scope(stage_name) as scope:
            no_fp = info["no_fingerprint"]
            if no_fp:
                result = _compute_file_fingerprint(info["func"], info["code_deps"], stage_name)
                # The walk does not read the stage's code, so a scan of it finds what it reads
                # through a library package; its loaders are walked below.
                result.update(fingerprint.submodule_entries(info["func"]))
            elif use_manifest_cache:
                result = fingerprint.get_stage_fingerprint_cached(stage_name, info["func"])
            else:
                result = fingerprint.get_stage_fingerprint(info["func"])
            result.update(_wiring_manifest(info))
            for dep_name, dep in info["deps"].items():
                fingerprint.merge_loader_fingerprint(result, f"dep:{dep_name}:", dep.format)
            outputs = set[str]()
            for out in info["outs"]:
                out_key = types.identity_key(out.identity)
                outputs.add(out_key)
                # The tag places the output (data/, metrics/, plots/, a directory) and decides
                # how it is written, and a type alias can change it without touching the source.
                result[f"out:{out_key}:tag"] = out.tag.value
                fingerprint.merge_loader_fingerprint(result, f"out:{out_key}:", out.format)
            evidence = scope["source_evidence"]
            fingerprint.render_code_owners(result, evidence.contributions, outputs)
            loaded_source.check_worker_imports(result, outputs)
            # After every loader's `byname:` entries joined the stage's, on a manifest-cache hit or
            # miss alike: a reinstall to the same path changes no file a hit re-checks.
            fingerprint.add_distribution_keys(result)
            fingerprint.mark_source_trust(result, evidence.records)
        return ComputedFingerprint(
            manifest=fingerprint.as_locked(result),
            unsafe=scope["unsafe"],
            read_submodules=fingerprint.read_submodules(result),
        )
    except Exception as exc:
        depth_bound.reached_if(exc)
        raise _fingerprinting_failed(stage_name, exc) from exc


def _fingerprinting_failed(stage_name: str, error: Exception) -> exceptions.PivotError:
    """The error stage ``stage_name``'s fingerprint fails with for ``error``: it names the stage
    once, first, so a refusal that starts with the stage's name is given without it
    (``fingerprint.without_stage_prefix``)."""
    message = fingerprint.without_stage_prefix(display.text_of(error), stage_name)
    return exceptions.PivotError(
        display.compose(
            "Stage '{stage}': fingerprinting failed: {message}", stage=stage_name, message=message
        )
    )


def _wiring_manifest(info: RegistryStageInfo) -> dict[str, str]:
    """Return the call-site artifact wiring that gives a stage its input meaning.

    Dependency content hashes intentionally collapse duplicate identities for cache reuse, but
    a stage call does not: ``combine(a, b)`` differs from ``combine(b, a)``, and a list differs
    from a tuple. Inputs also carry their project-relative binding path because a ``PathOnly``
    stage can observe it even when old and new files have identical contents.
    """
    paths = info["input_paths"]
    result = dict[str, str]()
    collection_params = info["collection_params"]
    for parameter, kind in collection_params.items():
        refs = [
            dep
            for _index, dep in sorted(
                (
                    (int(name.removeprefix(f"{parameter}[").removesuffix("]")), dep)
                    for name, dep in info["deps"].items()
                    if name.startswith(f"{parameter}[") and name.endswith("]")
                ),
                key=lambda item: item[0],
            )
        ]
        identities = [types.identity_key(ref.identity) for ref in refs]
        result[f"wire:{parameter}"] = json.dumps(
            {"kind": kind, "identities": identities}, separators=(",", ":")
        )
        input_paths = [
            paths.get(identity) if ref.tag is types.ArtifactTag.INPUT else None
            for ref, identity in zip(refs, identities, strict=True)
        ]
        if any(path is not None for path in input_paths):
            result[f"wire:{parameter}:paths"] = json.dumps(input_paths, separators=(",", ":"))
    for parameter, ref in info["deps"].items():
        if parameter.split("[", 1)[0] in collection_params:
            continue
        identity = types.identity_key(ref.identity)
        result[f"wire:{parameter}"] = identity
        if ref.tag is types.ArtifactTag.INPUT and identity in paths:
            result[f"wire:{parameter}:path"] = paths[identity]
    return result


class CodeFile(NamedTuple):
    """One file a ``@no_fingerprint`` stage's fingerprint hashes (``code_files``)."""

    # What the manifest records for it: its path relative to the project root (``file:<key>``).
    key: str
    # The file as it is spelled, absolute: the stage's ``co_filename``, or the root joined with
    # a ``code_deps`` entry. A module this process loaded from it is found by this name first.
    spelled: pathlib.Path
    # The entry as the stage declared it, for an error that names what its author wrote.
    declared: str


def code_files(
    func: Callable[..., Any], code_deps: Iterable[str], root: pathlib.Path, stage_name: str
) -> list[CodeFile]:
    """The files a ``@no_fingerprint`` stage hashes: the file that defines ``func``, then each
    entry of ``code_deps``, each recorded by its path relative to ``root``. Raises
    ``StageDefinitionError`` naming every file outside ``root`` (``code_file_errors``).

    Decorators are unwrapped (``fingerprint.unwrap``, ``inspect.unwrap``'s reading), so the
    stage's own source file is found through a stack of them.

    A file outside ``root`` is refused: its key would hold an absolute path, which differs for
    the same project at another path, so a shared run cache would never serve the stage there.
    Containment is by the entry's spelling (``project.relative_within``): a link inside the
    project is recorded as it is spelled. A ``..`` is placed where the kernel places it on the
    disk (``_place_dotdot``): ``sub/../inside.py`` is ``inside.py``, and ``linked/../x`` lies
    beside the directory ``linked`` leads to, not where ``normpath`` puts it.
    """
    return _code_files(func, code_deps, root, stage_name, workspace.DISK)


def code_file_errors(
    func: Callable[..., Any], code_deps: Iterable[str], root: pathlib.Path, stage_name: str
) -> list[str]:
    """Why each file of ``code_files`` that lies outside ``root`` is refused, one message each.
    Compose collects them where the stage is declared, so one load names them all."""
    return _placed_code_files(func, code_deps, root, stage_name, workspace.DISK)[1]


def _code_files(
    func: Callable[..., Any],
    code_deps: Iterable[str],
    root: pathlib.Path,
    stage_name: str,
    view: state_dir_mod.View,
) -> list[CodeFile]:
    """``code_files``, each ``..`` placed as ``view`` reads the workspace."""
    files, errors = _placed_code_files(func, code_deps, root, stage_name, view)
    if errors:
        raise exceptions.StageDefinitionError(display.join("\n", errors))
    return files


def _placed_code_files(
    func: Callable[..., Any],
    code_deps: Iterable[str],
    root: pathlib.Path,
    stage_name: str,
    view: state_dir_mod.View,
) -> tuple[list[CodeFile], list[str]]:
    """The ``CodeFile`` of each file inside ``root``, and a refusal for each file outside it,
    each ``..`` placed as ``view`` reads the workspace (``_place_dotdot``)."""
    source = pathlib.Path(inspect.getfile(fingerprint.unwrap(func)))
    entries = [
        (
            source,
            str(source),
            f"Stage '{stage_name}': the file that defines it, '{source}', which "
            + "@no_fingerprint hashes,",
        ),
        *(
            (root / dep, dep, f"Stage '{stage_name}': the code_deps entry '{dep}'")
            for dep in code_deps
        ),
    ]
    files = list[CodeFile]()
    errors = list[str]()
    for spelled, declared, subject in entries:
        placed = _place_dotdot(spelled, view) if ".." in spelled.parts else spelled
        relative = project.relative_within(placed, root)
        if relative is None:
            errors.append(
                f"{subject} is outside the project root '{root}'. A stage's fingerprint records "
                + "each of its code files by the path it has in the project, so one outside the "
                + "project would tie the stage's run cache to this machine. Move the file into "
                + "the project. For an installed library, remove @no_fingerprint; what Pivot then "
                + 'records for it is in "What Triggers a Re-Run" in docs/concepts/fingerprinting.md.'
            )
        else:
            files.append(CodeFile(key=str(relative), spelled=spelled, declared=declared))
    return files, errors


def _place_dotdot(path: pathlib.Path, view: state_dir_mod.View) -> pathlib.Path:
    """``path`` with each ``..`` taken as the kernel takes it where ``view`` reads the workspace,
    and every other part as spelled.

    A ``..`` after a directory steps back over its name; after a link it leads to the parent of
    where the link leads, which is resolved. A link that no ``..`` follows stays as spelled, so
    ``sub/../linked/x.py`` is ``linked/x.py``, as ``linked/x.py`` is.
    """
    placed = pathlib.Path(path.parts[0])
    for part in path.parts[1:]:
        if part != "..":
            placed /= part
        elif state_dir_mod.is_symlink(view, placed):
            placed = view.resolve(placed).parent
        else:
            placed = placed.parent
    return placed


def _compute_file_fingerprint(
    func: Callable[..., Any], code_deps: list[str], stage_name: str
) -> dict[str, str]:
    """Compute file-hash fingerprint (no AST analysis).

    Returns dict with keys like ``file:path/to/module.py`` -> hash, one for each file of
    ``code_files``: the stage function's source file and each of ``code_deps``.

    A file this process loaded a module from is hashed as it was loaded, else as it is on the
    disk now (``_code_file_source``). Its entry is empty, with the native unreadable-source mark,
    when its record holds no readable bytes or Pivot cannot show that each module object recorded
    from it ran exactly once, including a persistent repeat fact after retirement
    (``loaded_source.modules_without_one_run``). No value the stage captures is read.
    """
    result = dict[str, str]()
    for code_file in code_files(func, code_deps, project.get_project_root(), stage_name):
        paths = {str(code_file.spelled)}
        if unproven := loaded_source.modules_without_one_run(paths):
            skip.mark_unreadable_source(result, unproven)
            result[f"file:{code_file.key}"] = ""
            continue
        digest = _source_digest(_code_file_source(code_file, workspace.DISK))
        if not digest:
            skip.mark_unreadable_source(result, loaded_source.modules_from_files(paths))
        result[f"file:{code_file.key}"] = digest
    return result


def _code_file_source(code_file: CodeFile, view: state_dir_mod.View) -> str | pathlib.Path:
    """Where a fingerprint takes ``code_file``'s digest from: the record of a module this process
    loaded from it (``fingerprint.source_file_record``), the code a worker receives, looked up by
    the name it was loaded under first, since a link on the way may lead elsewhere by now, then
    by its absolute path, then by its resolution through ``view``; else the file at that
    resolution, which the fingerprint hashes from the disk.

    Raises:
        FileNotFoundError: No record holds it, and nothing stands at that resolution as ``view``
            reads it.
    """
    spelled = str(code_file.spelled)
    digest = fingerprint.source_file_record(spelled)
    if digest is None:
        absolute = str(code_file.spelled.absolute())
        if absolute != spelled:
            digest = fingerprint.source_file_record(absolute)
    if digest is not None:
        return digest
    resolved = view.resolve(code_file.spelled)
    digest = fingerprint.source_file_record(str(resolved))
    if digest is not None:
        return digest
    if not state_dir_mod.exists(view, resolved):
        raise FileNotFoundError(f"code file not found: {code_file.declared}")
    return resolved


class StageCodeFiles(NamedTuple):
    """What a fingerprint of a stage, computed now, reads of its code files
    (``stage_code_files``)."""

    # Each file of ``code_files``, each ``..`` placed as the view reads the workspace; none for a
    # stage that is not ``@no_fingerprint``.
    files: list[CodeFile]
    # The stage's cached fingerprint with each code file's ``file:`` entry as that fingerprint
    # gives it: the cached fingerprint itself where it holds each such entry.
    manifest: dict[str, str]


def stage_code_files(
    info: RegistryStageInfo, root: pathlib.Path, view: state_dir_mod.View, manifest: dict[str, str]
) -> StageCodeFiles:
    """The code files of the stage ``info`` registers, and ``manifest``, its cached fingerprint,
    as a fingerprint computed now reads them where ``view`` reads the workspace: each ``..``
    placed through ``view``, each file it hashes from the disk (``_code_file_source``) found
    there, and each ``file:`` entry it gives. A file it hashes from the disk under a key no entry
    of ``manifest`` holds (a ``..`` after a link ``view`` removes, landing on another file) is
    hashed now, into no cache; under a key ``manifest`` holds, it is the file that entry hashed,
    since ``view`` only removes entries. Raises the error that fingerprint fails with
    (``_fingerprinting_failed``) where it meets a file outside ``root``, missing or unreadable.

    A cached fingerprint read the disk when it was computed, which a watch or serve session's
    start and a prediction's walk each do before the run's start removes the instances no plan
    holds. So the run's settle (``view`` the disk) and the walk (its own view) take a stage's code
    files here once they have its fingerprint, and the stage is decided, or fails, as on a
    fingerprint computed at its turn in the run.
    """
    if not info["no_fingerprint"]:
        return StageCodeFiles([], manifest)
    stage_name = info["name"]
    entries = dict[str, str]()
    try:
        files = _code_files(info["func"], info["code_deps"], root, stage_name, view)
        for code_file in files:
            key = f"file:{code_file.key}"
            if loaded_source.modules_without_one_run({str(code_file.spelled)}):
                entries[key] = ""
                continue
            source = _code_file_source(code_file, view)
            entries[key] = (
                manifest[key]
                if isinstance(source, pathlib.Path) and key in manifest
                else _source_digest(source)
            )
    except Exception as exc:
        raise _fingerprinting_failed(stage_name, exc) from exc
    rest = {key: value for key, value in manifest.items() if not key.startswith("file:")}
    if {**rest, **entries} == manifest:
        return StageCodeFiles(files, manifest)
    return StageCodeFiles(files, {**rest, **entries})


def _source_digest(source: str | pathlib.Path) -> str:
    """The digest a fingerprint gives a code file whose digest comes from ``source``
    (``_code_file_source``): a record's, or the hash of the file it names."""
    return source if isinstance(source, str) else cache.hash_file(source)[0]


def get_stage_state_dir(stage_info: RegistryStageInfo, default: pathlib.Path) -> pathlib.Path:
    """Return the stage's state_dir, falling back to the given default."""
    return stage_info["state_dir"] or default
