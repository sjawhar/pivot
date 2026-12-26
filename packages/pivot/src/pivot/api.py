"""Pivot's stable programmatic interface, for code that drives Pivot from outside it.

Pipelines are written with the names ``pivot`` exports (``Pipeline``, ``stage``, ``StageParams``,
...). This module adds what a program needs to run Pivot's command line with hooks, read what a
lock records, or ask how Pivot reads a module. These two are Pivot's stable surface: a change
to either that breaks a caller is released as a breaking change (a ``feat!`` commit) whose
release notes name it. A public name of any other module of the package carries no such
promise, and a private name (one that starts with ``_``) none at all.

What it gives:

- ``main`` runs the command line with ``Hooks``: code run around each pipeline load, after
  each load, and before each ``repro`` or ``run`` starts, which can refuse targets.
- ``project_scope`` and ``cache_files_dir`` read another project, and where it keeps its cache
  objects.
- ``stage_fingerprint`` is a stage's code manifest as a run computes it and a lock records it.
- ``stage_decisions`` predicts reuse, restores and runs, with run keys and waiting producers.
- ``manifest_value`` is the value one key of that manifest records for the object it names,
  for a lock whose stage no walk reaches (a stage renamed or gone, or another checkout's).
  Pivot is to narrow module constants and defaults to scalars; then what it returns for a
  ``const:`` or ``default:`` key holding a tuple, a frozenset or a compiled regex changes, as a
  ``feat!`` to this module.
- ``distribution_key_values`` is the value of a ``dist:`` key. It is apart from
  ``manifest_value`` because no object gives it: it hashes the files of an install found on
  ``sys.path``, and a caller needs each install's answer (none, one, several, or one Pivot gives
  no key), which one value cannot carry.
- ``handle_pipeline``, ``is_user_module`` and ``find_module_spec`` answer what Pivot knows of a
  handle and of a module.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, cast

from pivot import fingerprint, installed_distributions, registry, types
from pivot import hooks as hooks_mod
from pivot.config import io as config_io
from pivot.config import models as config_models

if TYPE_CHECKING:
    import contextlib
    import importlib.machinery
    import pathlib
    from collections.abc import Collection

    from pivot import compose

__all__ = [
    "ComputedFingerprint",
    "Hooks",
    "PipelineLike",
    "RegistryStageInfo",
    "RunPlan",
    "RunRequest",
    "StageDecision",
    "cache_files_dir",
    "distribution_key_values",
    "find_module_spec",
    "handle_pipeline",
    "is_user_module",
    "main",
    "manifest_value",
    "project_scope",
    "stage_decisions",
    "stage_fingerprint",
]

Hooks = hooks_mod.Hooks
RunRequest = hooks_mod.RunRequest
RunPlan = hooks_mod.RunPlan
ComputedFingerprint = registry.ComputedFingerprint
RegistryStageInfo = registry.RegistryStageInfo
PipelineLike = registry.PipelineLike
StageDecision = types.StageDecision


def main(hooks: Hooks | None = None) -> None:
    """Run Pivot's command line on ``sys.argv`` in this process, as ``pivot.cli.main`` does, with
    ``hooks`` set for that command alone. It ends as the command does, by ``SystemExit``.

    - ``around_load()``: each pipeline discovery runs inside the context it returns; the context
      must not suppress the load's exceptions. A ``pipeline.py`` that ``repro`` names as a
      target is loaded outside it.
    - ``after_load(pipeline)``: each pipeline a command stores for its own use, before it reads an
      input of it; a watch session's reloads are not stored so.
    - ``before_run(request)``: each ``repro`` and ``run`` command, once, before its first run
      (``RunRequest``); it returns what to run (``RunPlan``). Pivot prints each refused target on
      stderr as ``<target>: refused: <why>``, counts it failed in the run's summary and its
      ``--jsonl`` events, and exits 1; its ``stage_complete`` event carries a ``timestamp`` in
      place of the run's ``index`` and ``total`` (``docs/architecture/watch.md``). A plan that
      would still run a refused target (kept and refused, refused beside the whole pipeline, or
      a dependency of a kept target, an instance of a mapped stage the run expands included)
      or adds a target the command did not name is an error. A plan's empty target list runs
      nothing, also when the request's own list is empty: ``repro <dir>/pipeline.py`` whose
      pipeline registers no stage of its own asks with ``targets: []``, so a hook that passes
      the request's targets through unchanged runs nothing there, where the command without a
      hook runs the whole project. ``--dry-run`` and ``--explain`` start no run and ask no
      hook; a watch session asks it for its first run only, and neither its later runs nor
      runs a client requests over its RPC socket count a refusal, so such a session ends as it
      would without one; a TUI quit early exits as it quits.

    Pivot's workers start by importing the main module, so a script calls this under
    ``if __name__ == "__main__":``, with its hooks defined at module level.
    """
    from pivot import cli

    with hooks_mod.installed(hooks or Hooks()):
        cli.main()


def project_scope(root: pathlib.Path) -> contextlib.AbstractContextManager[None]:
    """Read the project at ``root`` inside the block: its root and its merged configuration,
    whatever this process read before. Both come back when the block ends, however it ends."""
    return config_io.project_bound(root)


def cache_files_dir() -> pathlib.Path:
    """The directory of the current project's cache objects: ``files`` of the cache that
    ``PIVOT_CACHE_DIR``, the ``cache.dir`` configuration or the state directory gives."""
    return config_io.locate_cache_dir() / "files"


def stage_fingerprint(
    stage_name: str, info: registry.RegistryStageInfo, *, use_manifest_cache: bool = True
) -> ComputedFingerprint:
    """The fingerprint of the stage ``stage_name`` whose registry entry is ``info`` (a loaded
    pipeline's ``get_stage(name)``, or a mapped stage's template's ``get_template(name)["info"]``):
    its manifest as a lock records it, whether unsafe fingerprinting downgraded a refusal, and
    the submodules it reads through library packages. As a run computes it, the manifest cache
    included; ``use_manifest_cache=False`` walks the stage's code even where that cache holds it.
    Raises ``pivot.exceptions.PivotError`` naming the stage when Pivot refuses to fingerprint it.
    """
    from pivot import discovery

    computed, _evidence = discovery.fingerprint_with_evidence(
        stage_name, info, use_manifest_cache=use_manifest_cache
    )
    return computed


def stage_decisions(
    pipeline: PipelineLike,
    targets: list[str] | None = None,
    *,
    single_stage: bool = False,
    force: bool = False,
    remote_run_cache: bool | None = None,
) -> list[StageDecision]:
    """Predict each stage in execution order without running or restoring it.

    ``skip`` means its lock and workspace outputs match; ``restore`` restores outputs from the
    cache under a matching lock. Only when no lock matches may ``run_cache`` restore a local or
    remote row; unavailable locked outputs require ``run``. ``run`` executes code, ``cannot_run``
    names a refusal, and ``waits`` needs other stages first: its direct producers, or a mapped
    stage that waits, which the run can still expand, whose existing instance holds a path it reads.
    Where ``pivot repro`` refuses before any stage on the project's state directory (no state
    database there and none can be made, as for a ``core.state_dir`` path that cannot be a
    directory), every stage is ``cannot_run`` with that error as its reason. A state database
    there that this user cannot write, such as a read-only replica, is read, and refuses nothing.
    The list includes instances and mapped stages not yet expanded, but no orphaned instance.
    Each row has ``stage``, ``outcome``, ``source``, ``reason``, ``run_key`` and ``waits_on``.
    A run key is the 64-hex key when inputs are known, otherwise None. ``waits_on`` names the
    direct producers that are not current: one whose decision is run, waits or cannot_run, and
    one whose step failed after its decision returned, which keeps that decision's outcome, run
    key and source, with the error as its reason. One case names a stage that is no direct
    producer: a stage that reads a path an existing instance of a waiting mapped stage holds, by
    that instance's lock or its ``nocommit:`` records, waits on that mapped stage, whose
    expansion may remove the path, where the run can still expand it. A mapped stage that waits
    names the producer of each input it declares that is not current, in the order it declares
    them: a mapped stage it is mapped over that is not expanded, its producer, or the producer of
    an input its instances share. Other outcomes have no waits.

    Each target names a stage, a mapped stage or an instance (``<mapped stage>@<key>``) as every
    command takes it (``names.resolve_target``): by its whole name, or by the part after a ``/``
    of exactly one such name (``train``, ``cut@a``).

    ``single_stage`` predicts ``pivot run <targets>`` from workspace input bytes, in the run's
    order (each target after the targets it reads from, else as given), waiting only on a
    selected target. With ``targets=None`` it decides as ``pivot run`` with every stage named:
    every stage is selected, so a stage that reads a stage that runs waits on it, and a later
    stage reads what an earlier one's restore leaves. Each stage given alone as the target gets
    the decision ``pivot commit`` makes of it from the workspace bytes, which that command makes
    on its own, not through this function. Single-stage mode reads no remote row. Otherwise
    ``remote_run_cache=None`` reads ``remote.run_cache``.

    The project is the one at the pipeline's own root. Raises ``PipelineConfigError`` where the
    run refuses the pipeline: a pipeline it includes sets a ``root=`` other than that project's,
    a fingerprinted source file changed, disappeared or cannot be read on disk, or the state
    directory moved since load;
    ``StageNotFoundError`` for targets that name nothing or more than one; ``RemoteError`` for an
    unusable requested remote; and ``ValueError`` for ``single_stage=True,
    remote_run_cache=True``. Mapped targets refuse single-stage mode.
    A value reassigned in the caller's own process, with no source file changed, is not followed.
    A caller that changes code must load the pipeline again; this function never reloads it.
    """
    from pivot import discovery, project, status
    from pivot import state_dir as state_dir_mod

    if single_stage and remote_run_cache:
        raise ValueError(
            "pivot run reads no remote run-cache row: remote_run_cache=True cannot be given "
            + "with single_stage=True"
        )
    with (
        config_io.project_bound(pipeline.root),
        state_dir_mod.entry_invocation(pipeline.resolved_state_dirs),
    ):
        discovery.require_project_roots(pipeline, project.get_project_root())
        discovery.require_current_state_dirs(pipeline)
        loaded = discovery.loaded_sources(pipeline)
        # One pass for the registry's disk fingerprints and the walk, so their re-checks share
        # each workspace read; the source check below reads the disk itself, after it.
        with fingerprint.fingerprint_pass():
            decisions = status.stage_decisions(
                pipeline,
                targets,
                single_stage=single_stage,
                force=force,
                remote_run_cache=remote_run_cache,
            )
        discovery.require_decided_sources_on_disk(
            pipeline, [decision["stage"] for decision in decisions], loaded
        )
        return decisions


def manifest_value(key: str, obj: Any) -> str | None:
    """The value a lock written now would record under code-manifest key ``key``, computed from
    ``obj`` in this process, without walking a stage. ``obj`` is what the key's reference names:

    - ``func:``, ``class:``: the function or class; its code hash. A decorated function's
      wrapper will do: the hash is the wrapped function's, which is what the walk records,
      unless the key is the wrapper's own (``<binding>.<wrapper>``). A property or a
      cached_property is its getter's hash, and the descriptor itself may be passed.
    - ``dep:``/``out:`` ``<name>:loader:<class>:<load|save|empty>``: the loader method; its
      hash. A loader's other keys under ``dep:<name>:`` or ``out:<key>:`` are not read (a
      dependency's or an output's name may itself be a kind, so the key does not say where the
      inner key starts): they raise ``ValueError``.
    - ``schema:``: the pydantic model; its schema hash.
    - ``const:``: the constant's value: a scalar's repr, the form of a tuple or frozenset of
      scalars or of a compiled regex, or a user Enum member's class, name and value.
    - ``ext:``: the library object; where it is defined, ``<module>.<qualname>``.
    - ``default:<owner>.<name>``: the OWNER of the default, the function whose parameter
      ``name`` it is or the dataclass whose field ``name`` it is. For a decorated function the
      defaults read are the wrapped function's, whichever of the two is passed, unless the key
      is the wrapper's own (``<binding>.<wrapper>.<name>``). A parameter's scalar default is its
      repr, a ``StageParams`` default the digest of its form, a tuple, frozenset or regex its
      form; a dataclass field's default is the digest of its form.

    None where Pivot records no such text for ``obj``: a list as a constant, a dataclass field
    with no default, with a default factory (whose code is walked instead) or that a base class
    declares (its key is that base's), and a parameter default the source spells as a literal
    while its live value equals that literal with the same types at every level (the code hash
    covers it; one whose value differs is its text as above, or else the digest of its form); the
    walk records no ``default:`` key for any of them. Raises
    ``LookupError`` for a ``default:`` key whose function has no default of that name or whose
    dataclass has no field of that name, and ``ValueError`` for a key this function does not
    compute: ``self:``, ``wire:``, ``dist:``, ``module:``, ``byname:``, ``partial:``, ``owner:``,
    ``file:``, a loader's keys other than its methods' (its ``config`` among them), an output's
    ``tag``, and the ``default:`` keys of an lru_cache's ``cache_parameters``, a wrapper's
    ``__wrapped__`` and a pydantic model's ``model_config``.

    The ``const:`` and ``default:`` texts of tuples, frozensets and regexes may change when Pivot
    narrows module constants and defaults to scalars (a ``feat!`` to this module).
    """
    return fingerprint.manifest_value(key, obj)


def distribution_key_values(
    name: str, *, keyed_index_distributions: Collection[str] = ()
) -> list[str | None]:
    """For each install of the distribution ``name`` (normalised as PEP 503 names it, as a
    ``dist:<name>`` key does) that lies in a library location on ``sys.path``, in the order
    ``sys.path`` finds them: the value of ``dist:<name>`` when a stage reaches that install
    alone, or None when Pivot gives that install no key. It gives none to the install whose
    files are the running Pivot's own packages (``pivot``, and ``pivot_tui`` when found), an
    install from a package index unless ``keyed_index_distributions`` lists its name, an
    editable install, one from a remote archive, one whose ``direct_url.json`` it cannot
    classify, and one with no RECORD it can read. Empty when no such install is on the path.
    A stage that reaches two installs of one name records one value for both.

    No project or configuration is read, and nothing read is kept for a later call. A stage that
    reaches one install reaches every install of that name in the same ``sys.path`` directory,
    so the value given for each of them covers them all. The optional names use the same PEP 508
    validation and PEP 503 normalisation as ``core.keyed_index_distributions``. To match a
    project's configured stages, pass its resolved names explicitly."""
    names = config_models.validate_config_value(
        "core.keyed_index_distributions", keyed_index_distributions
    )
    return installed_distributions.install_key_values(
        name,
        sys.path,
        fingerprint._pivot_dir_names(),  # pyright: ignore[reportPrivateUsage] - the API is its public reader
        foresee=None,
        keyed_index_distributions=frozenset(cast("list[str]", names)),
    )


def handle_pipeline(handle: compose.ArtifactHandle) -> compose.Pipeline:
    """The pipeline that made ``handle`` (``pipeline.input(...)``, a stage's output, a mapped
    handle). A function, not an attribute: a handle's attributes name its stage's outputs."""
    return handle._pipeline  # pyright: ignore[reportPrivateUsage] - the API is the handle's public reader


def is_user_module(name: str) -> bool:
    """Whether Pivot takes the module ``name`` for user code, whose source it fingerprints,
    rather than library code it records by name; found without importing it or its packages."""
    return fingerprint._is_user_module_name(name, foresee=None)  # pyright: ignore[reportPrivateUsage] - the API is its public reader


def find_module_spec(name: str) -> importlib.machinery.ModuleSpec | None:
    """The spec Pivot finds for the module ``name`` when it judges it, found through the import
    finders without running a package's initializer; None when no finder locates it."""
    return fingerprint._module_spec_without_import(name, foresee=None)  # pyright: ignore[reportPrivateUsage] - the API is its public reader
