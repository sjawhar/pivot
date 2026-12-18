"""The cases of the start-agreement test (``test_start_agreement.py``) as data, and the generator
that combines them.

A run's start (``engine.start.plan``) makes, in its order, every check that refuses the run
before its first stage, and each of the run's five predictions makes the same checks read-only.
A cause (``Cause``) is one kind of refusal (``KINDS``) set up on one subject. Each kind names
what refuses it (``Kind.reaches``): a step of ``plan`` (``Kind.steps``), an expansion refusal of
``expansion.py``, the pipeline's load, or the command's resolution of its targets, both before
the start. A case (``Case``) is one cause, or two, a target mode and the flags of its commands.

``full`` generates each cause alone on each of its subjects, each pair of causes of two kinds
that change different things, each pair of one kind on two subjects, each in the target modes
that reach its causes, with the flags that reach them (``Kind.flags``) and those they need
(``Kind.needs``), and the pairs of ``_FURTHER_PAIRS``. ``fixed`` is the subset the normal test
job runs: each kind alone, and each pair type, target mode and flag once; the seeded run of
``full`` holds the rest (``full_coverage``).
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Literal, NamedTuple, override

from pivot.engine import start

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

type Step = Callable[..., None]
"""A step of ``engine.start.plan``: a function of ``engine.start.STEPS``."""

type Flag = Literal[
    "checkout-missing",
    "allow-uncached",
    "force",
    "resources-lift",
    "resources-lower",
    "resources-malformed",
    "keep-going",
]

type TargetMode = Literal["none", "given", "reversed"]

type Group = Literal["repro", "run", "leave-out"]
"""A run and its predictions: `pivot repro`, `pivot run` and `pivot repro --all --keep-going`."""

type Effect = Literal["start", "expansion", "decision", "restored", "copied"]
"""What a run does with a cause: refuses at its start, fails a mapped stage's expansion, decides
that a stage cannot run, restores a tracked path, or restores it as a copy of its cache object."""

FLAG_ARGS: Mapping[Flag, tuple[str, ...]] = {
    "checkout-missing": ("--checkout-missing",),
    "allow-uncached": ("--allow-uncached-incremental",),
    "force": ("--force",),
    # The project configures 2 units of gpu (``test_start_agreement._CONFIG``)
    "resources-lift": ("--resources", "gpu=3"),
    "resources-lower": ("--resources", "gpu=1"),
    "resources-malformed": ("--resources", "gpu"),
    "keep-going": ("--keep-going",),
}

_RESOURCE_FLAGS: frozenset[Flag] = frozenset(
    {"resources-lift", "resources-lower", "resources-malformed"}
)

TARGET_MODES: tuple[TargetMode, ...] = ("none", "given", "reversed")

INSTANCES: Mapping[str, tuple[str, ...]] = {"p/cut": ("p/cut@a", "p/cut@b")}
"""The pipeline's mapped stage and its instances, one for each file its producer writes."""


class Kind(NamedTuple):
    """A kind of refusal."""

    reaches: str
    """What refuses it, in words: a step of ``engine.start.plan`` (``steps``), an expansion
    refusal, the pipeline's load, or the command's resolution of its targets."""
    subjects: tuple[str, ...]
    """What it can be set up on, the first its default: each is the target a run given targets
    names to reach it, the stage, mapped stage or instance it changes, or, where no stage holds
    the cause, a stage of the pipeline."""
    footprint: tuple[str, ...]
    """What it changes, with ``{subject}``, ``{stage}`` (an instance's mapped stage) and
    ``{instance}`` (each instance of a mapped stage, ``INSTANCES``; an instance is its own)
    filled in: two causes that change one thing do not pair."""
    alone: tuple[Group, Effect]
    """What the run of the group does with it alone on its default subject, in the first target
    mode it is emitted in, with no flag but those it needs: a case that does not set its cause
    up fails."""
    flags: tuple[Flag, ...] = ()
    """The flags that change what a run does with it: each is emitted with it and without."""
    needs: tuple[Flag, ...] = ()
    """The flags its commands always take."""
    needs_targets: bool = False
    not_root: bool = False
    """It needs a user who is not root, as root reads and writes whatever a mode says."""
    status_refuses: bool = False
    """`pivot status --json` refuses it too, as the documentation and the tests say it does."""
    decisions_refuse: bool = False
    """`pivot.api.stage_decisions` refuses it too, as its docstring and the tests say it does."""
    refusal: tuple[str, str] = ("", "")
    """Of a kind whose run alone refuses at its start (``alone``), the class of the error that
    run raises, and what its message names: the path, stage, key or option the cause changes,
    with ``{subject}``, ``{stage}``, ``{tracked}`` (the subject's tracked path),
    ``{tracked_directory}`` (the directory that holds it) and ``{input}`` (the input of the
    subject's stage) filled in, each copy's root read as ``<root>``."""
    steps: tuple[Step, ...] = ()
    """The steps of ``engine.start.STEPS`` that refuse it; none for a refusal that no step of
    ``engine.start.plan`` makes."""


_PLAIN = ("p/copy", "p/other", "p/make", "p/score", "p/cut", "p/cut@a")
"""The stages a resource request is set on: two plain ones the run takes in the targets' order,
one reading the other's output, the mapped stage, and the mapped stage through an instance."""

_TRACKED_READERS = ("p/reada", "p/readb")
"""The stages that each read a tracked file of their own."""

_CONFIG_ERROR = "pivot.exceptions.PipelineConfigError"
_CACHE_ERROR = "pivot.exceptions.CacheError"
_TRACKED_MISSING = "pivot.exceptions.TrackedFileMissingError"
_INVALID = "pivot.exceptions.ValidationError"

KINDS: Mapping[str, Kind] = {
    # The check of the loaded pipeline's state directory, which an embedder's `after_load` hook
    # reaches (`pivot.api.main`): it changes the project's config once the command has loaded
    # its pipeline. `stage_decisions` refuses a pipeline whose state directory moved since its
    # load (its docstring); `pivot status` loads its own
    "state_dir_moved": Kind(
        "the state directory the pipeline loaded with",
        ("p/copy",),
        ("config:core.state_dir",),
        ("repro", "start"),
        decisions_refuse=True,
        refusal=(_CONFIG_ERROR, "<root>/.state"),
        steps=(start._loaded_state,),
    ),
    # Each command refuses it as it loads the pipeline (discovery), before the start, so the
    # start's own check of it (``start._loaded_state``), for a pipeline loaded earlier, meets none
    "cache_overlap": Kind(
        "the pipeline's load: a cache in the project that holds a workspace path",
        ("p/copy",),
        ("config:cache.dir",),
        ("repro", "start"),
        status_refuses=True,
        decisions_refuse=True,
        refusal=(_CONFIG_ERROR, "<root>/data"),
    ),
    "own_mount_store": Kind(
        "a cache whose object store is a mount of its own",
        ("p/copy",),
        ("mount:store",),
        ("repro", "start"),
        refusal=(_CACHE_ERROR, "<root>/.pivot/cache/files"),
        steps=(start._registration,),
    ),
    "missing_tracked_unread": Kind(
        "a missing tracked file no stage reads",
        ("p/copy",),
        ("tracked:ghost",),
        ("repro", "start"),
        flags=("checkout-missing",),
        refusal=(_TRACKED_MISSING, "<root>/data/raw/ghost.txt"),
        steps=(start._tracked_files,),
    ),
    "missing_tracked_output": Kind(
        "a missing tracked file at a stage's output",
        ("p/copy",),
        ("tracked:output:{subject}",),
        ("repro", "start"),
        flags=("checkout-missing",),
        refusal=(_TRACKED_MISSING, "<root>/data/{stage}.txt"),
        steps=(start._tracked_files,),
    ),
    "missing_tracked_read": Kind(
        "a missing tracked file a stage reads, at the tracked files with no targets and at the "
        + "missing inputs with targets",
        _TRACKED_READERS,
        ("tracked:{subject}",),
        ("repro", "start"),
        flags=("checkout-missing",),
        refusal=(_TRACKED_MISSING, "{tracked}"),
        steps=(start._tracked_files, start._missing_inputs),
    ),
    # The mapped stage, named itself or through an instance, loses its producer's input, so a
    # run in leave-out mode with targets leaves it out through ``registry.run_target``
    "missing_input": Kind(
        "a missing input; in leave-out mode with targets, expansion.keep_targets",
        ("p/other", "p/cut@a", "p/cut"),
        ("input:{stage}",),
        ("repro", "start"),
        flags=("keep-going",),
        refusal=("pivot.exceptions.DependencyNotFoundError", "{input}"),
        steps=(start._missing_inputs,),
    ),
    "uncached": Kind(
        "an incremental output the cache does not hold",
        ("p/grow", "p/grow2"),
        ("lock:{subject}",),
        ("repro", "start"),
        flags=("allow-uncached",),
        refusal=("pivot.exceptions.UncachedIncrementalOutputError", "{subject}"),
        steps=(start._incremental_outputs,),
    ),
    "restart_proof": Kind(
        "an incremental lock an older pivot rewrote beside a restart proof",
        ("p/grow", "p/grow2"),
        ("lock:{subject}",),
        ("repro", "start"),
        flags=("force",),
        refusal=("pivot.exceptions.RestartedIncrementalOutputError", "{subject}"),
        steps=(start._incremental_outputs,),
    ),
    "resource_over": Kind(
        "a request over its resource's capacity",
        _PLAIN,
        ("pipeline:{stage}",),
        ("repro", "start"),
        flags=("resources-lift",),
        refusal=(_INVALID, "{stage}"),
        steps=(start._resources,),
    ),
    "resource_lowered": Kind(
        "a request over the capacity --resources lowers",
        ("p/other", "p/copy"),
        ("pipeline:{stage}",),
        ("repro", "start"),
        needs=("resources-lower",),
        refusal=(_INVALID, "{stage}"),
        steps=(start._resources,),
    ),
    # `pivot status` and `stage_decisions` read params.yaml as the run does, and refuse a key no
    # stage or field has as it does
    # (`test_a_structural_error_on_an_instance_key_still_refuses_every_surface`)
    "params_unknown_key": Kind(
        "a params.yaml key no stage has",
        ("p/copy",),
        ("params:p/nosuchstage",),
        ("repro", "start"),
        status_refuses=True,
        decisions_refuse=True,
        refusal=(_CONFIG_ERROR, "p/nosuchstage"),
        steps=(start._params,),
    ),
    "params_unknown_field": Kind(
        "a params.yaml field an instance's params class lacks",
        ("p/cut@a",),
        ("params:{subject}",),
        ("repro", "start"),
        status_refuses=True,
        decisions_refuse=True,
        refusal=(_CONFIG_ERROR, "{subject}"),
        steps=(start._params,),
    ),
    # On the mapped stage, a restart proof beside each instance's lock, the mapped stage named
    "instance_restart_proof": Kind(
        "expansion.plan_instances: an instance's restart proof",
        ("p/cut@a", "p/cut@b", "p/cut"),
        ("lock:{instance}",),
        ("repro", "expansion"),
        flags=("force", "keep-going"),
    ),
    "instance_uncached": Kind(
        "expansion.plan_instances: an instance's incremental output the cache does not hold",
        ("p/cut@a", "p/cut@b"),
        ("lock:{subject}",),
        ("repro", "expansion"),
        flags=("allow-uncached", "keep-going"),
    ),
    "listing_missing": Kind(
        "expansion.read_keys: the producer's listing is missing",
        ("p/cut",),
        ("listing:p/plan",),
        ("repro", "expansion"),
        flags=("force", "keep-going"),
    ),
    "listing_unreadable": Kind(
        "expansion.read_keys: the producer's listing cannot be read",
        ("p/cut",),
        ("listing:p/plan",),
        ("repro", "expansion"),
        flags=("force", "keep-going"),
        not_root=True,
    ),
    "instance_value_rejected": Kind(
        "skip.decide of an instance: a params.yaml value its params class rejects",
        ("p/cut@a", "p/cut"),
        ("params:{subject}",),
        ("repro", "decision"),
        flags=("keep-going",),
    ),
    # The restore of --checkout-missing (``start._tracked_files``), planned by
    # tracked_restore.check_tracked
    "fifo": Kind(
        "a FIFO in a tracked file's place",
        _TRACKED_READERS,
        ("tracked:{subject}",),
        ("repro", "restored"),
        needs=("checkout-missing",),
        steps=(start._tracked_files,),
    ),
    "socket": Kind(
        "a socket in a tracked file's place",
        _TRACKED_READERS,
        ("tracked:{subject}",),
        ("repro", "restored"),
        needs=("checkout-missing",),
        steps=(start._tracked_files,),
    ),
    "symlink_to_fifo": Kind(
        "a symlink to a FIFO in a tracked file's place",
        _TRACKED_READERS,
        ("tracked:{subject}",),
        ("repro", "restored"),
        needs=("checkout-missing",),
        steps=(start._tracked_files,),
    ),
    "object_missing": Kind(
        "a tracked file's object missing from the cache",
        _TRACKED_READERS,
        ("tracked:{subject}",),
        ("repro", "start"),
        needs=("checkout-missing",),
        refusal=(_TRACKED_MISSING, "{tracked}"),
        steps=(start._tracked_files,),
    ),
    "object_unreadable": Kind(
        "a tracked file's object this user cannot read",
        _TRACKED_READERS,
        ("tracked:{subject}",),
        ("repro", "start"),
        needs=("checkout-missing",),
        not_root=True,
        refusal=("builtins.PermissionError", "<root>/.pivot/cache/files/"),
        steps=(start._tracked_files,),
    ),
    "listing_unavailable": Kind(
        "a tracked directory whose listing is stale with no cached copy",
        ("p/scan",),
        ("tracked:{subject}",),
        ("repro", "start"),
        needs=("checkout-missing",),
        refusal=("pivot.exceptions.ListingUnavailableError", "{tracked}.pvt.listing"),
        steps=(start._tracked_files,),
    ),
    # Of ``state_dir.nearest_entry_problem``'s branches a tracked restore reaches only an
    # existing directory it cannot write in: the `.pvt` beside a tracked path
    # (``track.get_pvt_path``), where ``track.discover_pvt_files`` finds it, keeps the path's
    # parent a directory, so "must be a directory" and a missing parent below an unwritable
    # directory have no case
    "restore_target_read_only": Kind(
        "a tracked file or directory whose directory this user cannot write in",
        (*_TRACKED_READERS, "p/scan"),
        ("tracked:{subject}",),
        ("repro", "start"),
        needs=("checkout-missing",),
        not_root=True,
        refusal=("pivot.storage.cache.UnwritableDirectoryError", "{tracked_directory}"),
        steps=(start._tracked_files,),
    ),
    "register_read_only_copy": Kind(
        "a cache register on a read-only mount, COPY among the checkout modes",
        _TRACKED_READERS,
        ("tracked:{subject}", "register", "config:cache.checkout_mode"),
        ("repro", "copied"),
        needs=("checkout-missing",),
        steps=(start._tracked_files,),
    ),
    "register_read_only_no_copy": Kind(
        "a cache register on a read-only mount, no COPY among the checkout modes",
        _TRACKED_READERS,
        ("tracked:{subject}", "register", "config:cache.checkout_mode"),
        ("repro", "start"),
        needs=("checkout-missing",),
        refusal=(_CACHE_ERROR, "{tracked}"),
        steps=(start._tracked_files,),
    ),
    # Refused as the command resolves its targets, before the run's start
    "unknown_target": Kind(
        "target resolution: a target that names no stage",
        ("p/nosuch",),
        ("target:unknown",),
        ("repro", "start"),
        needs_targets=True,
        status_refuses=True,
        decisions_refuse=True,
        refusal=("click.exceptions.ClickException", "{subject}"),
    ),
    "mapped_target_run": Kind(
        "target resolution: a mapped stage or instance under pivot run "
        + "(expansion.single_stage_refusal)",
        ("p/cut", "p/cut@a"),
        ("target:mapped",),
        ("run", "start"),
        needs_targets=True,
        refusal=(_CONFIG_ERROR, "{subject}"),
    ),
    "malformed_resources": Kind(
        "target resolution: a malformed --resources",
        ("p/copy",),
        ("flag:resources",),
        ("repro", "start"),
        needs=("resources-malformed",),
        refusal=("click.exceptions.BadParameter", "--resources"),
    ),
}

NOT_REACHED: Mapping[Step, str] = {
    start._snapshot: "it checks only in a watch or serve session, which no group of this grid "
    + "starts; tests/cli/test_definition_error.py holds a watch session's refusal there",
    start._mapped_targets: "its refusals are the state database's read checks, which guard (a) "
    + "(tests/engine/test_start_writes_agree.py) injects at each path; it reads an instance "
    + "target as its mapped stage, which the cases with an instance target (p/cut@a, p/cut@b) "
    + "reach",
    start._saved_input_warnings: "it warns and never refuses",
    start._target_stages: "each command resolves its targets before the start, and refuses an "
    + "unknown one or a mapped one under pivot run there, so the start's own check meets none "
    + "from the command line; the target-resolution causes stand for it",
    start._execution_order: "it refuses nothing: an empty execution order runs nothing",
}
"""Each step of ``engine.start.STEPS`` that no cause reaches from the command line, and why."""

EXPANSION_KINDS = frozenset(
    name for name, kind in KINDS.items() if kind.alone[1] in ("expansion", "decision")
)
START_KINDS = frozenset(name for name, kind in KINDS.items() if kind.alone[1] == "start")


class Cause(NamedTuple):
    kind: str
    subject: str

    def footprint(self) -> frozenset[str]:
        stage = self.subject.partition("@")[0]
        return frozenset(
            item.format(subject=self.subject, stage=stage, instance=instance)
            for item in KINDS[self.kind].footprint
            for instance in INSTANCES.get(self.subject, (self.subject,))
        )

    @override
    def __str__(self) -> str:
        return f"{self.kind}@{self.subject}"


class Case(NamedTuple):
    causes: tuple[Cause, ...]
    targets: TargetMode
    flags: tuple[Flag, ...]

    def target_names(self) -> list[str]:
        """The targets of each command: none, each cause's subject in the causes' order, or
        those reversed."""
        if self.targets == "none":
            return []
        names = list(dict.fromkeys(cause.subject for cause in self.causes))
        return names if self.targets == "given" else names[::-1]

    def flag_args(self) -> list[str]:
        return [arg for flag in self.flags for arg in FLAG_ARGS[flag]]

    def kinds(self) -> list[Kind]:
        return [KINDS[cause.kind] for cause in self.causes]

    def pair_kind(self) -> str:
        """``alone``, ``same`` (one kind on two subjects), ``expansion+start`` (an expansion
        refusal or decision with a start refusal) or ``different``."""
        if len(self.causes) == 1:
            return "alone"
        names = {cause.kind for cause in self.causes}
        if len(names) == 1:
            return "same"
        if names & EXPANSION_KINDS and names & START_KINDS:
            return "expansion+start"
        return "different"

    @override
    def __str__(self) -> str:
        shown = "+".join(str(cause) for cause in self.causes)
        flags = f"|{','.join(self.flags)}" if self.flags else ""
        return f"{shown}|{self.targets}{flags}"


def _compatible(causes: tuple[Cause, ...]) -> bool:
    return all(
        not (first.footprint() & second.footprint())
        for first, second in itertools.combinations(causes, 2)
    )


def target_modes(causes: tuple[Cause, ...]) -> list[TargetMode]:
    """``none`` unless a cause needs targets, ``given``, and ``reversed`` where the causes name
    two targets."""
    modes = list[TargetMode]()
    if not any(KINDS[cause.kind].needs_targets for cause in causes):
        modes.append("none")
    modes.append("given")
    if len({cause.subject for cause in causes}) > 1:
        modes.append("reversed")
    return modes


def _needs(causes: tuple[Cause, ...]) -> tuple[Flag, ...]:
    """The flags ``causes`` need, each once, in their order."""
    needs = list[Flag]()
    for cause in causes:
        for flag in KINDS[cause.kind].needs:
            if flag not in needs:
                needs.append(flag)
    return tuple(needs)


def flag_sets(causes: tuple[Cause, ...], *, every_subset: bool) -> list[tuple[Flag, ...]]:
    """The flags the causes need, with each subset of those that reach them (``every_subset``)
    or with none and each one alone; a set holding two `--resources` is left out."""
    needs = _needs(causes)
    optional = list[Flag]()
    for cause in causes:
        for flag in KINDS[cause.kind].flags:
            if flag not in needs and flag not in optional:
                optional.append(flag)
    chosen: list[tuple[Flag, ...]] = (
        [
            subset
            for size in range(len(optional) + 1)
            for subset in itertools.combinations(optional, size)
        ]
        if every_subset
        else [(), *((flag,) for flag in optional)]
    )
    found = list[tuple[Flag, ...]]()
    for subset in chosen:
        flags: tuple[Flag, ...] = (*needs, *subset)
        if len(_RESOURCE_FLAGS.intersection(flags)) <= 1:
            found.append(flags)
    return found


def _kinds(locked_out: bool) -> list[str]:
    return [name for name, kind in KINDS.items() if locked_out or not kind.not_root]


def _cases(causes: tuple[Cause, ...], *, every_subset: bool) -> list[Case]:
    return [
        Case(causes, targets, flags)
        for targets in target_modes(causes)
        for flags in flag_sets(causes, every_subset=every_subset)
    ]


def _first_compatible(first: str, second: str) -> tuple[Cause, ...] | None:
    """Causes of kinds ``first`` and ``second`` on the first pair of their subjects that change
    different things, or None."""
    for one, two in itertools.product(KINDS[first].subjects, KINDS[second].subjects):
        causes = (Cause(first, one), Cause(second, two))
        if _compatible(causes):
            return causes
    return None


# Pairs beside the first compatible one of their two kinds (``_first_compatible``): a restart
# proof on each instance of the mapped stage, which is named, beside one on a plain stage, so a
# mapped stage is named ahead of a plain stage (given) and after it (reversed)
_FURTHER_PAIRS = ((Cause("instance_restart_proof", "p/cut"), Cause("restart_proof", "p/grow")),)


def full(*, locked_out: bool) -> list[Case]:
    """Every case: each cause alone, each pair of kinds, each kind on two subjects, and the
    pairs of ``_FURTHER_PAIRS``. A user who is not root (``locked_out``) gets the kinds that need
    one too."""
    names = _kinds(locked_out)
    found = [
        case
        for name in names
        for subject in KINDS[name].subjects
        for case in _cases((Cause(name, subject),), every_subset=True)
    ]
    for first, second in itertools.combinations(names, 2):
        causes = _first_compatible(first, second)
        if causes is not None:
            found += _cases(causes, every_subset=False)
    for name in names:
        for one, two in itertools.combinations(KINDS[name].subjects, 2):
            causes = (Cause(name, one), Cause(name, two))
            if _compatible(causes):
                found += _cases(causes, every_subset=False)
    for causes in _FURTHER_PAIRS:
        if all(cause.kind in names for cause in causes):
            found += _cases(causes, every_subset=False)
    return found


def _alone(name: str, subject: str | None = None) -> tuple[Cause, ...]:
    return (Cause(name, subject or KINDS[name].subjects[0]),)


def _pair(first: str, second: str) -> tuple[Cause, ...]:
    """Causes of two kinds as ``full`` pairs them, the kind ``KINDS`` names first first."""
    order = list(KINDS)
    one, two = sorted((first, second), key=order.index)
    causes = _first_compatible(one, two)
    assert causes is not None, (first, second)
    return causes


def _same(name: str, one: str, two: str) -> tuple[Cause, ...]:
    """One kind on two subjects as ``full`` pairs them, in the order of ``Kind.subjects``."""
    subjects = KINDS[name].subjects
    first, second = sorted((one, two), key=subjects.index)
    return (Cause(name, first), Cause(name, second))


def fixed(*, locked_out: bool) -> list[Case]:
    """The cases the normal test job runs with every command in the test's process: each kind
    alone on its default subject, in its first target mode, with only the flags it needs, the
    case whose run ``Kind.alone`` describes; then the fewest cases that hold each other pair
    type, the reversed target mode and each other flag."""
    found = list[Case]()
    for name in _kinds(locked_out):
        causes = _alone(name)
        found.append(Case(causes, target_modes(causes)[0], KINDS[name].needs))
    found += [
        # One kind on two subjects, reversed: p/score reads p/make's output, so the run checks
        # p/make first though it is named last
        Case(_same("resource_over", "p/make", "p/score"), "reversed", ()),
        # An expansion refusal beside the start refusal the flag lifts
        Case(_pair("uncached", "instance_restart_proof"), "given", ("allow-uncached",)),
        # Two kinds of the start, the flag lifting the one the run meets first
        Case(_pair("resource_over", "params_unknown_key"), "none", ("resources-lift",)),
        Case(_alone("instance_restart_proof"), "none", ("force", "keep-going")),
    ]
    return found


def processes() -> list[Case]:
    """The cases the normal test job runs with every prediction and run a process of its own
    (``helpers.run_pivot``), as a user runs them: each names targets, so each of the five
    predictions, `--explain` (text) and `--dry-run --json` (JSON), runs beside its run, and the
    leave-out pair too. One refuses at the start and one runs its stages. Neither cause is set
    up in the test's process (a mount table, a register, a hook), which no process of its own
    sees."""
    return [
        Case(_alone("resource_over"), "given", ()),
        Case(_alone("uncached"), "given", ("allow-uncached",)),
    ]


def _shape(target: str) -> str:
    if target in INSTANCES:
        return "mapped"
    return "instance" if "@" in target else "plain"


def covered(cases: Iterable[Case]) -> set[str]:
    """What ``cases`` hold between them, in the words of ``expected_coverage`` and
    ``full_coverage``."""
    found = set[str]()
    for case in cases:
        pair = case.pair_kind()
        found.add(f"pair {pair}")
        found.add(f"targets {case.targets}")
        found.update(f"flag {flag}" for flag in case.flags)
        found.update(f"subject {cause}" for cause in case.causes)
        kinds = sorted({cause.kind for cause in case.causes})
        if pair == "alone":
            (cause,) = case.causes
            kind = KINDS[cause.kind]
            found.add(f"alone {cause}")
            found.update(f"alone {cause.kind} {flag}" for flag in case.flags)
            first = target_modes(case.causes)[0]
            if (cause.subject, case.targets, case.flags) == (kind.subjects[0], first, kind.needs):
                found.add(f"proves {cause.kind}")
        elif pair == "same":
            found.add(f"same {kinds[0]} {case.targets}")
        else:
            found.update(f"paired {kind}" for kind in kinds)
        if pair == "expansion+start":
            found.update(
                f"expansion {kind} with a start refusal"
                for kind in kinds
                if kind in EXPANSION_KINDS
            )
        by_subject = {cause.subject: cause.kind for cause in case.causes}
        names = case.target_names()
        if len(names) > 1:
            found.add("order " + " ".join(f"{by_subject[n]}:{_shape(n)}" for n in names))
    return found


def expected_coverage(*, locked_out: bool) -> set[str]:
    """What the fixed cases must hold between them: each kind alone in the case whose run
    ``Kind.alone`` describes, each pair type, each target mode and each flag."""
    return {
        *(f"proves {name}" for name in _kinds(locked_out)),
        *(f"pair {pair}" for pair in ("alone", "same", "expansion+start", "different")),
        *(f"targets {targets}" for targets in TARGET_MODES),
        *(f"flag {flag}" for flag in FLAG_ARGS),
    }


def full_coverage(*, locked_out: bool) -> set[str]:
    """What the full grid must hold beside ``expected_coverage``: each kind alone on each of
    its subjects and with each flag that reaches it, each kind paired with another, each
    expansion refusal and decision paired with a start refusal; the resource request and the
    restart proof each on two plain stages, given and reversed; a request on the mapped stage
    named ahead of one on a plain stage, and on a plain stage beside an instance; and a restart
    proof on an instance named after and ahead of one on a plain stage, and on the mapped stage
    named ahead of one on a plain stage."""
    names = _kinds(locked_out)
    return {
        *expected_coverage(locked_out=locked_out),
        *(f"alone {name}@{subject}" for name in names for subject in KINDS[name].subjects),
        *(f"alone {name} {flag}" for name in names for flag in KINDS[name].flags),
        *(f"paired {name}" for name in names),
        *(f"expansion {name} with a start refusal" for name in names if name in EXPANSION_KINDS),
        *(
            f"same {name} {targets}"
            for name in ("resource_over", "restart_proof")
            for targets in ("given", "reversed")
        ),
        "order resource_over:mapped resource_over:plain",
        "order resource_over:plain resource_over:instance",
        "order restart_proof:plain instance_restart_proof:instance",
        "order instance_restart_proof:instance restart_proof:plain",
        "order instance_restart_proof:mapped restart_proof:plain",
    }
