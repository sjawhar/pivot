"""The cases of the start-agreement test (``test_start_agreement.py``) as data, and the generator
that combines them.

A run's start (``engine.start.plan``) makes, in its order, every check that refuses the run
before its first stage, and each of the run's five predictions makes the same checks read-only.
A cause (``Cause``) is one kind of refusal (``KINDS``) set up on one subject. Each kind names
what refuses it (``Kind.reaches``): a step of ``plan``, an expansion refusal of ``expansion.py``,
the pipeline's load, or the command's resolution of its targets, both before the start. A case
(``Case``) is one cause, or two, a target mode and the flags of its commands.

``full`` generates each cause alone on each of its subjects, each pair of causes of two kinds
that change different things, each pair of one kind on two subjects, each in the target modes
that reach its causes, with the flags that reach them (``Kind.flags``) and those they need
(``Kind.needs``). ``fixed`` is the covering subset the normal test job runs.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Literal, NamedTuple, override

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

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

type Effect = Literal["start", "expansion", "decision", "restored"]
"""What a run does with a cause: refuses at its start, fails a mapped stage's expansion, decides
that a stage cannot run, or restores a tracked path."""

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


class Kind(NamedTuple):
    """A kind of refusal."""

    reaches: str
    """What refuses it: a step of ``engine.start.plan`` (its docstring numbers them), an
    expansion refusal, the pipeline's load, or the command's resolution of its targets."""
    subjects: tuple[str, ...]
    """What it can be set up on, the first its default: each is the target a run given targets
    names to reach it, the stage, mapped stage or instance it changes, or, where no stage holds
    the cause, a stage of the pipeline."""
    footprint: tuple[str, ...]
    """What it changes, with ``{subject}``, and ``{stage}`` (an instance's mapped stage), filled
    in: two causes that change one thing do not pair."""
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


_PLAIN = ("p/copy", "p/other", "p/make", "p/score", "p/cut", "p/cut@a")
"""The stages a resource request is set on: two plain ones the run takes in the targets' order,
one reading the other's output, the mapped stage, and the mapped stage through an instance."""

_TRACKED_READERS = ("p/reada", "p/readb")
"""The stages that each read a tracked file of their own."""

KINDS: Mapping[str, Kind] = {
    # The check of the loaded pipeline's state directory, which an embedder's `after_load` hook
    # reaches (`pivot.api.main`): it changes the project's config once the command has loaded
    # its pipeline. `stage_decisions` refuses a pipeline whose state directory moved since its
    # load (its docstring); `pivot status` loads its own
    "state_dir_moved": Kind(
        "step 1: the state directory the pipeline loaded with",
        ("p/copy",),
        ("config:core.state_dir",),
        ("repro", "start"),
        decisions_refuse=True,
    ),
    # Each command refuses it as it loads the pipeline (discovery), before the start, so the
    # start's own check of it (step 1), for a pipeline loaded earlier, meets none
    "cache_overlap": Kind(
        "the pipeline's load: a cache in the project that holds a workspace path",
        ("p/copy",),
        ("config:cache.dir",),
        ("repro", "start"),
        status_refuses=True,
        decisions_refuse=True,
    ),
    "own_mount_store": Kind(
        "step 2: a cache whose object store is a mount of its own",
        ("p/copy",),
        ("mount:store",),
        ("repro", "start"),
    ),
    "missing_tracked_unread": Kind(
        "step 4: a missing tracked file no stage reads",
        ("p/copy",),
        ("tracked:ghost",),
        ("repro", "start"),
        flags=("checkout-missing",),
    ),
    "missing_tracked_output": Kind(
        "step 4: a missing tracked file at a stage's output",
        ("p/copy",),
        ("tracked:output:{subject}",),
        ("repro", "start"),
        flags=("checkout-missing",),
    ),
    "missing_tracked_read": Kind(
        "step 4 (no targets), step 6 (targets): a missing tracked file a stage reads",
        _TRACKED_READERS,
        ("tracked:{subject}",),
        ("repro", "start"),
        flags=("checkout-missing",),
    ),
    "missing_input": Kind(
        "step 6: a missing input; in leave-out mode with targets, expansion.keep_targets",
        ("p/other",),
        ("input:{subject}",),
        ("repro", "start"),
        flags=("keep-going",),
    ),
    "uncached": Kind(
        "step 9: an incremental output the cache does not hold",
        ("p/grow", "p/grow2"),
        ("lock:{subject}",),
        ("repro", "start"),
        flags=("allow-uncached",),
    ),
    "restart_proof": Kind(
        "step 9: an incremental lock an older pivot rewrote beside a restart proof",
        ("p/grow", "p/grow2"),
        ("lock:{subject}",),
        ("repro", "start"),
        flags=("force",),
    ),
    "resource_over": Kind(
        "step 10: a request over its resource's capacity",
        _PLAIN,
        ("pipeline:{stage}",),
        ("repro", "start"),
        flags=("resources-lift",),
    ),
    "resource_lowered": Kind(
        "step 10: a request over the capacity --resources lowers",
        ("p/other", "p/copy"),
        ("pipeline:{stage}",),
        ("repro", "start"),
        needs=("resources-lower",),
    ),
    # `pivot status` and `stage_decisions` read params.yaml as the run does, and refuse a key no
    # stage or field has as it does
    # (`test_a_structural_error_on_an_instance_key_still_refuses_every_surface`)
    "params_unknown_key": Kind(
        "step 11: a params.yaml key no stage has",
        ("p/copy",),
        ("params:p/nosuchstage",),
        ("repro", "start"),
        status_refuses=True,
        decisions_refuse=True,
    ),
    "params_unknown_field": Kind(
        "step 11: a params.yaml field an instance's params class lacks",
        ("p/cut@a",),
        ("params:{subject}",),
        ("repro", "start"),
        status_refuses=True,
        decisions_refuse=True,
    ),
    "instance_restart_proof": Kind(
        "expansion.plan_instances: an instance's restart proof",
        ("p/cut@a", "p/cut@b"),
        ("lock:{subject}",),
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
    # The restore of --checkout-missing (step 4), planned by tracked_restore.check_tracked
    "fifo": Kind(
        "step 4: a FIFO in a tracked file's place",
        _TRACKED_READERS,
        ("tracked:{subject}",),
        ("repro", "restored"),
        needs=("checkout-missing",),
    ),
    "socket": Kind(
        "step 4: a socket in a tracked file's place",
        _TRACKED_READERS,
        ("tracked:{subject}",),
        ("repro", "restored"),
        needs=("checkout-missing",),
    ),
    "symlink_to_fifo": Kind(
        "step 4: a symlink to a FIFO in a tracked file's place",
        _TRACKED_READERS,
        ("tracked:{subject}",),
        ("repro", "restored"),
        needs=("checkout-missing",),
    ),
    "object_missing": Kind(
        "step 4: a tracked file's object missing from the cache",
        _TRACKED_READERS,
        ("tracked:{subject}",),
        ("repro", "start"),
        needs=("checkout-missing",),
    ),
    "object_unreadable": Kind(
        "step 4: a tracked file's object this user cannot read",
        _TRACKED_READERS,
        ("tracked:{subject}",),
        ("repro", "start"),
        needs=("checkout-missing",),
        not_root=True,
    ),
    "listing_unavailable": Kind(
        "step 4: a tracked directory whose listing is stale with no cached copy",
        ("p/scan",),
        ("tracked:{subject}",),
        ("repro", "start"),
        needs=("checkout-missing",),
    ),
    "restore_target_read_only": Kind(
        "step 4: a tracked file whose directory this user cannot write in",
        _TRACKED_READERS,
        ("tracked:{subject}",),
        ("repro", "start"),
        needs=("checkout-missing",),
        not_root=True,
    ),
    "register_read_only_copy": Kind(
        "step 4: a cache register on a read-only mount, COPY among the checkout modes",
        _TRACKED_READERS,
        ("tracked:{subject}", "register", "config:cache.checkout_mode"),
        ("repro", "restored"),
        needs=("checkout-missing",),
    ),
    "register_read_only_no_copy": Kind(
        "step 4: a cache register on a read-only mount, no COPY among the checkout modes",
        _TRACKED_READERS,
        ("tracked:{subject}", "register", "config:cache.checkout_mode"),
        ("repro", "start"),
        needs=("checkout-missing",),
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
    ),
    "mapped_target_run": Kind(
        "target resolution: a mapped stage or instance under pivot run "
        + "(expansion.single_stage_refusal)",
        ("p/cut", "p/cut@a"),
        ("target:mapped",),
        ("run", "start"),
        needs_targets=True,
    ),
    "malformed_resources": Kind(
        "target resolution: a malformed --resources",
        ("p/copy",),
        ("flag:resources",),
        ("repro", "start"),
        needs=("resources-malformed",),
    ),
}

NOT_REACHED: Mapping[str, str] = {
    "step 3": "it refuses nothing: it reads an instance target as its mapped stage, which the "
    + "cases with an instance target (p/cut@a, p/cut@b) reach",
    "step 5": "it warns and never refuses",
    "step 7": "each command resolves its targets before the start, and refuses an unknown one "
    + "or a mapped one under pivot run there, so the start's own check meets none from the "
    + "command line; the target-resolution causes stand for it",
    "step 8": "it refuses nothing: an empty execution order runs nothing",
}
"""Each step of ``engine.start.plan`` that no cause reaches from the command line, and why."""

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
            item.format(subject=self.subject, stage=stage) for item in KINDS[self.kind].footprint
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


def full(*, locked_out: bool) -> list[Case]:
    """Every case: each cause alone, each pair of kinds, each kind on two subjects. A user who
    is not root (``locked_out``) gets the kinds that need one too."""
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


# Pairs of causes of two kinds, each given its causes' subjects as targets. The start refuses at
# the first of its steps either reaches, so most pair two steps; each expansion refusal and
# decision is paired with a start refusal, which comes first, and each kind with another
_FIXED_PAIRS = (
    _pair("state_dir_moved", "own_mount_store"),
    _pair("cache_overlap", "missing_tracked_output"),
    _pair("own_mount_store", "missing_tracked_unread"),
    _pair("missing_tracked_read", "missing_input"),
    _pair("missing_input", "uncached"),
    _pair("restart_proof", "resource_over"),
    _pair("resource_over", "params_unknown_key"),
    _pair("resource_lowered", "params_unknown_field"),
    _pair("object_missing", "restart_proof"),
    _pair("register_read_only_no_copy", "resource_over"),
    _pair("fifo", "missing_input"),
    _pair("unknown_target", "resource_over"),
    _pair("mapped_target_run", "uncached"),
    _pair("malformed_resources", "missing_tracked_output"),
    _pair("instance_restart_proof", "resource_over"),
    _pair("instance_uncached", "restart_proof"),
    _pair("listing_missing", "missing_input"),
    _pair("listing_unreadable", "params_unknown_key"),
    _pair("instance_value_rejected", "own_mount_store"),
    _pair("instance_value_rejected", "missing_input"),
    _pair("socket", "restart_proof"),
    _pair("symlink_to_fifo", "resource_over"),
    _pair("object_unreadable", "uncached"),
    _pair("listing_unavailable", "params_unknown_key"),
    _pair("restore_target_read_only", "resource_lowered"),
    _pair("register_read_only_copy", "missing_input"),
    # A restart proof on an instance and one on a plain stage: the plain stage's is refused at
    # the start, ahead of the mapped stage's expansion, the mapped stage's instance named first
    # or last
    _pair("instance_restart_proof", "restart_proof"),
)

# One kind on two subjects, with the target modes each runs in: two plain stages, given and
# reversed; a stage that reads the other's output, downstream first when reversed; a mapped
# stage ahead of a plain stage (reversed); an instance target; two instances; an instance and
# its mapped stage; two tracked files
_FIXED_SAME: tuple[tuple[tuple[Cause, ...], tuple[TargetMode, ...]], ...] = (
    (_same("resource_over", "p/copy", "p/other"), ("given", "reversed")),
    (_same("resource_over", "p/make", "p/score"), ("given", "reversed")),
    (_same("resource_over", "p/copy", "p/cut"), ("reversed",)),
    (_same("resource_over", "p/other", "p/cut@a"), ("given",)),
    (_same("resource_lowered", "p/other", "p/copy"), ("given",)),
    (_same("restart_proof", "p/grow", "p/grow2"), ("given", "reversed")),
    (_same("uncached", "p/grow", "p/grow2"), ("given",)),
    (_same("instance_restart_proof", "p/cut@a", "p/cut@b"), ("given",)),
    (_same("instance_uncached", "p/cut@a", "p/cut@b"), ("given",)),
    (_same("instance_value_rejected", "p/cut@a", "p/cut"), ("given",)),
    (_same("missing_tracked_read", "p/reada", "p/readb"), ("given",)),
    *(
        (_same(name, "p/reada", "p/readb"), ("given",))
        for name in (
            "fifo",
            "socket",
            "symlink_to_fifo",
            "object_missing",
            "object_unreadable",
            "restore_target_read_only",
        )
    ),
)


def fixed(*, locked_out: bool) -> list[Case]:
    """The cases the normal test job runs: each kind alone on its default subject in each target
    mode, and with each flag that reaches it; the pairs above, with no flag but those they need;
    each other subject alone, given as a target, where no pair holds it; and, for each flag
    that lifts or lowers a refusal, a pair of kinds it reaches."""
    names = _kinds(locked_out)
    found = list[Case]()
    for name in names:
        kind = KINDS[name]
        causes = _alone(name)
        found += [Case(causes, targets, kind.needs) for targets in target_modes(causes)]
        first = target_modes(causes)[0]
        found += [Case(causes, first, (*kind.needs, flag)) for flag in kind.flags]
    found += [
        Case(causes, "given", _needs(causes))
        for causes in _FIXED_PAIRS
        if all(cause.kind in names for cause in causes)
    ]
    found += [
        Case(causes, targets, _needs(causes))
        for causes, modes in _FIXED_SAME
        if causes[0].kind in names
        for targets in modes
    ]
    held = {cause for case in found for cause in case.causes}
    found += [
        Case(_alone(name, subject), "given", KINDS[name].needs)
        for name in names
        for subject in KINDS[name].subjects
        if Cause(name, subject) not in held
    ]
    found += [
        Case(_pair("resource_over", "params_unknown_key"), "none", ()),
        Case(_pair("resource_over", "uncached"), "none", ("resources-lift",)),
        Case(_pair("resource_over", "uncached"), "given", ("allow-uncached",)),
        Case(_pair("restart_proof", "resource_lowered"), "none", ("resources-lower", "force")),
        Case(_pair("missing_tracked_read", "resource_over"), "given", ("checkout-missing",)),
        Case(_same("resource_over", "p/copy", "p/other"), "reversed", ("resources-lift",)),
        Case(_pair("instance_restart_proof", "missing_input"), "given", ("keep-going",)),
    ]
    return list(dict.fromkeys(found))


def covered(cases: Iterable[Case]) -> set[str]:
    """What ``cases`` hold between them, in the words of ``expected_coverage``."""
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
            found.add(f"alone {cause}")
            found.update(f"alone {cause.kind} {flag}" for flag in case.flags)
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
    return found


def expected_coverage(*, locked_out: bool) -> set[str]:
    """What the fixed cases must hold between them: each pair kind and target mode, each flag,
    each kind alone on its default subject and with each flag that reaches it, each subject of
    each kind, each kind paired with another, each expansion refusal and decision paired with a
    start refusal, and the resource request and the restart proof each on two subjects, given
    and reversed."""
    names = _kinds(locked_out)
    return {
        *(f"pair {pair}" for pair in ("alone", "same", "expansion+start", "different")),
        *(f"targets {targets}" for targets in TARGET_MODES),
        *(f"flag {flag}" for flag in FLAG_ARGS),
        *(f"alone {name}@{KINDS[name].subjects[0]}" for name in names),
        *(f"subject {name}@{subject}" for name in names for subject in KINDS[name].subjects),
        *(f"alone {name} {flag}" for name in names for flag in KINDS[name].flags),
        *(f"paired {name}" for name in names),
        *(f"expansion {name} with a start refusal" for name in names if name in EXPANSION_KINDS),
        *(
            f"same {name} {targets}"
            for name in ("resource_over", "restart_proof")
            for targets in ("given", "reversed")
        ),
    }
