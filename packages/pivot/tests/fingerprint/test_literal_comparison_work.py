from __future__ import annotations

import functools
from typing import TYPE_CHECKING, NamedTuple, cast, final

import pytest
from tests.fingerprint import source_races

from pivot import api, exceptions, fingerprint, registry

if TYPE_CHECKING:
    import pathlib
    import types
    from collections.abc import Callable, Iterable, Sized

    from pivot import compose

# These tests load fresh projects rather than borrowing the test-package source bootstrap.
_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")

_HELPER = "literal_work_helper"
_STAGE = "defaults/stage"
_KEY = f"default:{_HELPER}.helper.values"
_PIPELINE_SOURCE = (
    b"from pivot import compose\n"
    + b"from literal_work_helper import helper\n\n\n"
    + b"def stage() -> str:\n    return helper()\n\n\n"
    + b"with compose.Pipeline('defaults') as pipeline:\n    compose.stage(stage)()\n"
)

# The members of the small literals the helper's `def` writes.
_LITERAL_MEMBERS = ((1, 2), (3, 4))
_SET_LITERAL = set(_LITERAL_MEMBERS)
# The one pair that every widened or deepened member shares, so a replacement stays a few objects
# however many children it has.
_SHARED = (7, 8)
# Frames one comparison with a literal may run for each pair of a literal node and a member of the
# literal, or the literal itself: a set's members are matched both ways, and each match runs a
# frame for each literal node it reads, a few to read that node's container, and a step of the
# iteration that paired them.
_FRAMES_PER_PAIR = 4

_COMPARE = fingerprint.equals_literal.__code__
_COMPUTE = registry._fingerprint_and_hashed.__code__

type _Members = tuple[tuple[object, ...], tuple[object, ...]]


def _helper_source(literal: object) -> bytes:
    """A helper module whose function's one default is `literal`, written as Python source."""
    return f"def helper(values={literal!r}) -> str:\n    return repr(len(values))\n".encode()


# A class of the helper module whose instance equals any value and hashes and prints as `4` does,
# so a set that holds it in place of the literal's `4` is `==` to the literal.
_HOOKED_SOURCE = (
    b"class HookedValue:\n"
    + b"    def __eq__(self, other):\n        return True\n\n"
    + b"    def __hash__(self):\n        return hash(4)\n\n"
    + b"    def __repr__(self):\n        return '4'\n\n\n"
    + _helper_source(_SET_LITERAL)
)
# A frozenset of scalars named by the `def`: a memo checks it by identity.
_FROZENSET_SOURCE = (
    b"NAMES = frozenset({1, 2})\n\n\n"
    + b"def helper(values=NAMES) -> str:\n    return repr(len(values))\n"
)


class _Comparison(NamedTuple):
    """One comparison (`fingerprint.equals_literal`) made outside every other comparison and every
    fingerprint computation: the frames it entered and what it returned."""

    frames: int
    result: object


@final
class _LiteralWork:
    """A profiler (`source_races._profiled`) that records each `_Comparison` made outside every
    fingerprint computation (`registry._fingerprint_and_hashed`): in a stage lookup, those of its
    memo check (`fingerprint.SourceEvidence.reusable`), never those of the computation after a
    miss. A comparison's frames are each frame entered from its start to its return, its own, its
    recursive calls' and every generator step included, whatever module the code is in. It also
    counts the computations, and records each function of the module whose namespace is
    `namespace` that runs outside them."""

    def __init__(self, namespace: object) -> None:
        self.namespace = namespace
        self.computing = 0
        self.computations = 0
        self.comparison: types.FrameType | None = None
        self.frames = 0
        self.comparisons = list[_Comparison]()
        self.ran = list[str]()

    def __call__(self, frame: types.FrameType, event: str, arg: object) -> None:
        if event == "call":
            self._enter(frame)
        elif event == "return":
            self._leave(frame, arg)

    def _enter(self, frame: types.FrameType) -> None:
        code = frame.f_code
        if self.comparison is not None:
            self.frames += 1
        elif code is _COMPARE and not self.computing:
            self.comparison = frame
            self.frames = 1
        if code is _COMPUTE:
            self.computations += 1
            self.computing += 1
        elif not self.computing and frame.f_globals is self.namespace:
            self.ran.append(code.co_qualname)

    def _leave(self, frame: types.FrameType, arg: object) -> None:
        if frame is self.comparison:
            self.comparisons.append(_Comparison(self.frames, arg))
            self.comparison = None
        elif frame.f_code is _COMPUTE:
            self.computing -= 1


class _Loaded(NamedTuple):
    """The helper module, its function and the defaults it loaded with, and the retained pipeline
    whose stage calls it, with that stage's lookup."""

    module: types.ModuleType
    helper: types.FunctionType
    defaults: tuple[object, ...]
    pipeline: compose.Pipeline
    lookup: Callable[[], dict[str, str]]


class _Rejected(NamedTuple):
    """The memo check's one comparison of a replacement default, and the manifest computed after."""

    comparison: _Comparison
    manifest: dict[str, str]


def _helper_load(
    project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, helper_source: bytes
) -> _Loaded:
    """Load `helper_source` and a pipeline whose stage calls its `helper`, through Pivot's project
    loader."""
    route = source_races.Route(project, _HELPER, "project")
    route.write(helper_source)
    module = route.load(monkeypatch)
    helper = cast("types.FunctionType", module.helper)
    defaults = helper.__defaults__
    assert defaults is not None
    stage = source_races.load_stage(project, monkeypatch, _PIPELINE_SOURCE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    lookup = functools.partial(pipeline.ensure_fingerprint, _STAGE)
    return _Loaded(module, helper, defaults, pipeline, lookup)


def _helper_lookup(loaded: _Loaded) -> tuple[_LiteralWork, dict[str, str]]:
    """Look the stage up under a `_LiteralWork` profiler. The cyclic collector is off, so no
    finalizer it would run enters a frame inside a comparison."""
    observer = _LiteralWork(vars(loaded.module))
    with source_races._collector_restored():
        manifest = source_races._profiled(observer, loaded.lookup)
    return observer, manifest


def _helper_fresh(loaded: _Loaded) -> dict[str, str]:
    """The stage's manifest from an uncached walk."""
    info = loaded.pipeline.get_stage(_STAGE)
    return api.stage_fingerprint(_STAGE, info, use_manifest_cache=False).manifest


def _helper_reject(
    loaded: _Loaded, monkeypatch: pytest.MonkeyPatch, replacement: object
) -> _Rejected:
    """Make the memo with the default the helper loaded with, which equals its literal, so its
    evidence holds the literal's snapshot; then assign `replacement`, which the memo check must
    compare with that snapshot once and reject, and look the stage up again."""
    monkeypatch.setattr(loaded.helper, "__defaults__", loaded.defaults)
    assert _KEY not in loaded.lookup(), "A default equal to its literal records nothing"

    monkeypatch.setattr(loaded.helper, "__defaults__", (replacement,))
    observer, manifest = _helper_lookup(loaded)

    assert observer.ran == [], "The memo check must run no code of the helper's module"
    assert observer.computations == 1, "A rejected default must compute again, once"
    assert len(observer.comparisons) == 1, observer.comparisons
    assert observer.comparisons[0].result is False, "The memo check must reject the replacement"
    assert _KEY in manifest, "The computation after the miss records the replacement"
    return _Rejected(observer.comparisons[0], manifest)


def _helper_compare(value: object, literal: object) -> _Comparison:
    """One direct comparison of `value` with `literal`, profiled."""
    observer = _LiteralWork(None)
    compare = functools.partial(fingerprint.equals_literal, value, literal)
    with source_races._collector_restored():
        source_races._profiled(observer, compare)
    assert len(observer.comparisons) == 1, observer.comparisons
    return observer.comparisons[0]


def _helper_nodes(value: object) -> int:
    """The nodes of a literal: itself and, in a container, those of each item, key and value."""
    kind = type(value)
    if kind is dict:
        mapping = cast("dict[object, object]", value)
        return 1 + sum(_helper_nodes(key) + _helper_nodes(item) for key, item in mapping.items())
    if kind in (tuple, list, set):
        return 1 + sum(map(_helper_nodes, cast("Iterable[object]", value)))
    return 1


def _helper_allowance(literal: object) -> int:
    """The frames a comparison with `literal` may run, whatever value it compares: a fixed number
    for each pair of a node of `literal` and a member of `literal`, or `literal` itself."""
    return _FRAMES_PER_PAIR * (len(cast("Sized", literal)) + 1) * _helper_nodes(literal)


def _helper_wide(width: int) -> _Members:
    """The literal's members `(1, 2)` and `(3, 4)`, each followed by `width` references to one
    shared pair: children the literal has no node for."""
    surplus = (_SHARED,) * width
    return (1, 2, *surplus), (3, 4, *surplus)


def _helper_deep(depth: int) -> _Members:
    """The literal's members `(1, 2)` and `(3, 4)` with their first item replaced by one binary
    tuple `depth` levels deep, whose two children at each level are one shared object."""
    node: object = _SHARED
    for _ in range(depth):
        node = (node, node)
    return (node, 2), (node, 4)


def _helper_keyed(members: _Members) -> dict[object, int]:
    """A dict whose keys are `members`, in their order."""
    return {member: index for index, member in enumerate(members)}


def _helper_set_in_list(members: _Members) -> list[set[object]]:
    """A list holding a set of `members`."""
    return [set[object](members)]


def _helper_set_in_tuple(members: _Members) -> tuple[set[object]]:
    """A tuple holding a set of `members`."""
    return (set[object](members),)


# Each replacement keeps the literal's size at every level the literal has and replaces each of its
# members alike, so a comparison that follows the literal does the same work whichever member it
# meets first, while one that reads every member of a set it compares does more at each size.
@pytest.mark.parametrize(
    ("members", "sizes"),
    [
        pytest.param(_helper_wide, (1, 8, 64), id="wider"),
        pytest.param(_helper_deep, (1, 4, 8), id="deeper"),
    ],
)
@pytest.mark.parametrize(
    ("literal", "container"),
    [
        pytest.param(_SET_LITERAL, set, id="set"),
        pytest.param([_SET_LITERAL], _helper_set_in_list, id="set-in-list"),
        pytest.param((_SET_LITERAL,), _helper_set_in_tuple, id="set-in-tuple"),
        pytest.param(_SET_LITERAL, frozenset, id="set-to-frozenset"),
        pytest.param(_helper_keyed(_LITERAL_MEMBERS), _helper_keyed, id="dict-keys"),
        pytest.param(_LITERAL_MEMBERS, tuple, id="tuple"),
        pytest.param(list(_LITERAL_MEMBERS), list, id="list"),
    ],
)
def test_a_rejected_literal_default_costs_the_same_bounded_work_at_every_size(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    literal: object,
    container: Callable[[_Members], object],
    members: Callable[[int], _Members],
    sizes: tuple[int, ...],
) -> None:
    """A retained pipeline's memo compares a default with the snapshot of its source literal and
    rejects a replacement whose members are wider or deeper than the literal's, a set inside a
    literal list or tuple included, with work its literal bounds: the same at every size of the
    replacement, and within an allowance computed from the literal alone."""
    loaded = _helper_load(same_stat_project, monkeypatch, _helper_source(literal))
    allowance = _helper_allowance(literal)

    frames = [
        _helper_reject(loaded, monkeypatch, container(members(size))).comparison.frames
        for size in sizes
    ]

    assert frames == [frames[0]] * len(frames), (
        f"The comparison's frames grew with the replacement, sizes {sizes}: {frames}"
    )
    assert max(frames) <= allowance, f"{frames} frames exceed the literal's allowance {allowance}"


@pytest.mark.parametrize(
    ("literal", "replacements"),
    [
        pytest.param(
            _SET_LITERAL,
            (set[object](), {_helper_wide(64)[0]}, {*_LITERAL_MEMBERS, _helper_deep(8)[0]}),
            id="fewer-or-more-members",
        ),
        pytest.param(
            set[object](),
            ({0}, {_helper_wide(64)[0]}, set(_helper_deep(8))),
            id="empty-literal",
        ),
    ],
)
def test_a_set_of_another_size_is_rejected_before_any_member_is_read(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    literal: set[object],
    replacements: tuple[set[object], ...],
) -> None:
    """A set default of another size than its literal is rejected with the same work whatever
    members it holds, none included: the memo check reads none of them."""
    loaded = _helper_load(same_stat_project, monkeypatch, _helper_source(literal))

    frames = [
        _helper_reject(loaded, monkeypatch, replacement).comparison.frames
        for replacement in replacements
    ]

    assert frames == [frames[0]] * len(frames), f"The work depends on the members: {frames}"


def _helper_assert_kept(loaded: _Loaded, memo: dict[str, str], literal: object) -> None:
    """A lookup keeps `memo` after one comparison with `literal` that finds them equal."""
    observer, manifest = _helper_lookup(loaded)
    assert manifest is memo, "A default equal to its literal keeps the memo"
    assert observer.computations == 0, "A kept memo computes nothing"
    assert observer.ran == [], "The memo check must run no code of the helper's module"
    assert len(observer.comparisons) == 1, observer.comparisons
    comparison = observer.comparisons[0]
    assert comparison.result is True, "The memo check compares the default with its literal"
    assert comparison.frames >= _helper_nodes(literal), (
        f"An equal value is read at each node of its literal; the observer saw {comparison.frames}"
    )


@pytest.mark.parametrize(
    ("literal", "equal"),
    [
        pytest.param(_SET_LITERAL, {(3, 4), (1, 2)}, id="set-of-tuples"),
        pytest.param(set[object](), set[object](), id="empty-set"),
        pytest.param(
            _helper_keyed(_LITERAL_MEMBERS), {(1, 2): 0, (3, 4): 1}, id="dict-with-tuple-keys"
        ),
    ],
)
def test_an_equal_literal_default_keeps_the_memo_after_comparing_its_literal(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    literal: object,
    equal: object,
) -> None:
    """A default equal to its literal keeps a retained pipeline's memo, the object the helper
    loaded with and another equal object alike (a set's members written in another order, a
    dict's keys in their order): the memo check compares it with the literal's snapshot, which
    the observer sees read at every literal node, and computes nothing."""
    loaded = _helper_load(same_stat_project, monkeypatch, _helper_source(literal))
    memo = loaded.lookup()
    assert _KEY not in memo, "A default equal to its literal records nothing"

    _helper_assert_kept(loaded, memo, literal)

    assert equal == literal, "The other object equals the literal"
    assert type(equal) is type(literal), "The other object has the literal's exact type"
    assert equal is not loaded.defaults[0], "The other object is not the loaded default"
    monkeypatch.setattr(loaded.helper, "__defaults__", (equal,))

    _helper_assert_kept(loaded, memo, literal)


def _helper_bool_member(module: types.ModuleType) -> set[object]:
    """The literal with a `bool` in place of its `int` 1."""
    return {(True, 2), (3, 4)}


def _helper_float_member(module: types.ModuleType) -> set[object]:
    """The literal with a `float` in place of its `int` 4."""
    return {(1, 2), (3, 4.0)}


def _helper_user_member(module: types.ModuleType) -> set[object]:
    """The literal with the helper module's `HookedValue` in place of its `int` 4."""
    return {(1, 2), (3, module.HookedValue())}


@pytest.mark.parametrize(
    "replace",
    [
        pytest.param(_helper_bool_member, id="bool-for-int"),
        pytest.param(_helper_float_member, id="float-for-int"),
        pytest.param(_helper_user_member, id="user-value-equal-to-anything"),
    ],
)
def test_a_set_equal_to_its_literal_with_another_member_type_is_rejected_running_no_user_code(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    replace: Callable[[types.ModuleType], set[object]],
) -> None:
    """A set that Python finds `==` to its literal, with a member of another exact type in place
    of an `int`, is rejected without running any `__eq__`, `__hash__` or `__repr__` of the helper's
    module, with work within the literal's allowance; the manifest computed after is an uncached
    walk's."""
    loaded = _helper_load(same_stat_project, monkeypatch, _HOOKED_SOURCE)
    replacement = replace(loaded.module)
    assert replacement == _SET_LITERAL, "Python's own comparison finds the replacement equal"

    rejected = _helper_reject(loaded, monkeypatch, replacement)

    assert rejected.comparison.frames <= _helper_allowance(_SET_LITERAL), rejected.comparison
    assert rejected.manifest == _helper_fresh(loaded)


@pytest.mark.parametrize(
    "replacement",
    [
        pytest.param(frozenset({1, 2}), id="equal-members"),
        pytest.param(frozenset(range(64)), id="wide-members"),
    ],
)
def test_a_named_frozenset_default_is_checked_by_identity_without_a_comparison(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    replacement: frozenset[int],
) -> None:
    """A frozenset default the `def` names is checked by identity: the same object keeps the memo
    and another object computes again, and neither is compared with anything."""
    loaded = _helper_load(same_stat_project, monkeypatch, _FROZENSET_SOURCE)
    memo = loaded.lookup()
    assert _KEY in memo, "A named frozenset of scalars is recorded by its text"

    kept, manifest = _helper_lookup(loaded)
    assert manifest is memo, "The same frozenset keeps the memo"
    assert (kept.comparisons, kept.computations, kept.ran) == ([], 0, [])

    monkeypatch.setattr(loaded.helper, "__defaults__", (replacement,))
    rejected, after = _helper_lookup(loaded)

    assert (rejected.comparisons, rejected.computations, rejected.ran) == ([], 1, []), (
        "Another frozenset must compute again, once, without being compared"
    )
    assert after is not memo
    assert after == _helper_fresh(loaded)


@pytest.mark.parametrize(
    "members",
    [
        pytest.param(_helper_wide(64), id="shared-wide-tuples"),
        pytest.param(_helper_deep(8), id="shared-deep-tuples"),
    ],
)
def test_a_named_frozenset_of_tuples_is_rejected_by_identity_before_the_walk_refuses_it(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, members: _Members
) -> None:
    """Another frozenset assigned in place of a named one, holding wide or deep shared tuples, is
    rejected by identity without being compared; the computation after it refuses it, as a
    frozenset holding tuples is no frozenset of scalars."""
    loaded = _helper_load(same_stat_project, monkeypatch, _FROZENSET_SOURCE)
    assert _KEY in loaded.lookup(), "A named frozenset of scalars is recorded by its text"
    monkeypatch.setattr(loaded.helper, "__defaults__", (frozenset(members),))
    observer = _LiteralWork(vars(loaded.module))

    with (
        source_races._collector_restored(),
        pytest.raises(exceptions.PivotError, match="non-scalar variable 'NAMES'"),
    ):
        source_races._profiled(observer, loaded.lookup)

    assert (observer.comparisons, observer.computations, observer.ran) == ([], 1, []), (
        "The memo check must reject another frozenset without comparing it, then compute once"
    )


def _helper_bare(members: frozenset[object]) -> object:
    """`members` itself."""
    return members


def _helper_in_set(members: frozenset[object]) -> object:
    """A set whose one member is `members`."""
    return {members}


@pytest.mark.parametrize(
    "wrap",
    [
        pytest.param(_helper_bare, id="frozenset"),
        pytest.param(_helper_in_set, id="frozenset-member-of-a-set"),
    ],
)
def test_equals_literal_reads_no_frozenset(wrap: Callable[[frozenset[object]], object]) -> None:
    """No Python literal is a frozenset, so `equals_literal` has no frozenset rule: a frozenset,
    alone or as a set's member, never equals one, and the comparison does the work it does for
    empty frozensets whatever members they hold."""
    contents = frozenset[object]({*_helper_wide(64), *_helper_deep(8)})
    value, literal = wrap(contents), wrap(frozenset[object](set(contents)))
    assert value == literal, "Python's own comparison finds them equal"

    full = _helper_compare(value, literal)
    empty = _helper_compare(wrap(frozenset[object]()), wrap(frozenset[object]()))

    assert full.result is False
    assert empty.result is False
    assert full.frames == empty.frames, f"A frozenset's members were read: {full}, {empty}"
