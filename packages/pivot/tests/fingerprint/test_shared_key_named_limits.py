from __future__ import annotations

import functools
import typing

import pytest
from tests import helpers
from tests.fingerprint import shared_key_routes as shared

if typing.TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

# A swap keeps each file's size, so bytecode written in the same second would still match the
# swapped source and run the old values.
_ENV = {"PYTHONDONTWRITEBYTECODE": "1"}
# Each load of `held` takes its value and tag from `order`. Only the tag, a function attribute
# no walk reads, tells the loads apart, and `_helper_weighted` weights each reader's value by it,
# so the stage's output shows which load holds which value. The swap edits `order.py`, which no
# stage reads.
_HELD_SOURCE = """import order

VALUE, TAG = order.VALUES.pop(0)


def read():
    return VALUE


read.tag = TAG
"""
_LOADS_HEAD = """import functools
import sys

from pivot import Pipeline, stage

import held as H0

del sys.modules["held"]
import held as H1


def _helper_weighted(reader):
    return reader() * (1 if reader.tag == "left" else 2)
"""
_STAGE_TAIL = """

@stage
def result() -> str:
    return str({output})


with Pipeline("probe") as pipeline:
    result()
"""
_COLLECT = """

def _helper_collect(entries):
    pairs = entries.items() if type(entries) is dict else entries
    return sum(_helper_weighted(reader) for _, reader in pairs)


_BOUND = functools.partial(_helper_collect, {container})
"""
_COMPUTED_KEY_PIPELINE = (
    _LOADS_HEAD
    + _COLLECT.format(container="{H0.VALUE * 10: H0.read, H1.VALUE * 10: H1.read}")
    + _STAGE_TAIL.format(output="_BOUND()")
)
_COMPUTED_NAME_PIPELINE = (
    _LOADS_HEAD
    + """

class Registry:
    pass


setattr(Registry, f"h{H0.VALUE * 10}", H0.read)
setattr(Registry, f"h{H1.VALUE * 10}", H1.read)
"""
    + _STAGE_TAIL.format(
        output="_helper_weighted(Registry.h10) + 10 * _helper_weighted(Registry.h20)"
    )
)
_INDEX_PIPELINE = (
    _LOADS_HEAD
    + """

def _helper_slots(slots):
    return _helper_weighted(slots[1]) + 10 * _helper_weighted(slots[2])


slots = [None] * 3
slots[H0.VALUE] = H0.read
slots[H1.VALUE] = H1.read
_BOUND = functools.partial(_helper_slots, slots)
"""
    + _STAGE_TAIL.format(output="_BOUND()")
)
_SET_PIPELINE = (
    _LOADS_HEAD
    + _COLLECT.format(
        container=(
            "frozenset(((frozenset({1, H0.VALUE}), H0.read), (frozenset({1, H1.VALUE}), H1.read)))"
        )
    )
    + _STAGE_TAIL.format(output="_BOUND()")
)
# Two `_helper` definitions in a set, told apart only by a `tag` no walk reads, each holding the
# defaults `x` and `y` of a row of `_JOINT_ROWS`.
_JOINT_PIPELINE = """import functools

from pivot import Pipeline, stage


class Pair:
    pass


def _leaf(value):
    return value


def _helper(x={left[0]}, y={left[1]}):
    return x


_helper.tag = "left"
_LEFT = _helper


def _helper(x={right[0]}, y={right[1]}):
    return x


_helper.tag = "right"


def _helper_named(helpers):
    return sorted((helper.tag, getattr(helper(), "__name__", helper())) for helper in helpers)


_BOUND = functools.partial(_helper_named, frozenset((_LEFT, _helper)))
"""
# `x` is a user function on one holder and 1 on the other, so it is eligible. `y` holds 3 and 4,
# so it is eligible too, or a user function and a user class, which record one absence.
_JOINT_ROWS = {
    "second-key-eligible": {1: ("_leaf", "3"), 2: ("1", "4")},
    "second-key-code-only": {1: ("_leaf", "_leaf"), 2: ("1", "Pair")},
}
# Two pydantic models `M` in a set with alike bodies, each read through a closure told apart only
# by a `tag` no walk reads; pydantic writes each base's config into its model's `model_config`.
_BASED_PIPELINE = """import functools

import pydantic

from pivot import Pipeline, stage


class Base1(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(frozen=True)


class Base2(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(frozen=False)


def make(cls):
    def _helper():
        return cls().show()

    _helper.__qualname__ = "_helper"
    return _helper


class M(Base{left}):
    x: int = 0

    def show(self):
        return self.model_config.get("frozen")


_LEFT = make(M)
_LEFT.tag = "left"


class M(Base{right}):
    x: int = 0

    def show(self):
        return self.model_config.get("frozen")


_RIGHT = make(M)
_RIGHT.tag = "right"
del M


def collect(fs):
    return sorted((f.tag, f()) for f in fs)


_BOUND = functools.partial(collect, frozenset((_LEFT, _RIGHT)))
"""
_SWAP = ((1, 2), (2, 1))
_LIMIT = "Named limit placed on BET-1969: the swap leaves the stage cached with the old output"


def _helper_loads_project(pipeline: str, values: tuple[int, int]) -> dict[str, str]:
    """The files of a project whose `pipeline` loads `held` twice, `order` giving the first load
    (tag `left`) the first of `values` and the second (tag `right`) the second."""
    first, second = values
    return {
        "order.py": f'VALUES = [({first}, "left"), ({second}, "right")]\n',
        "held.py": _HELD_SOURCE,
        "pipeline.py": pipeline,
    }


def _helper_holders_project(
    collect: str, container: str, values: tuple[int, int]
) -> dict[str, str]:
    """A one-file project whose two `_helper` definitions hold `values` as their defaults, told
    apart only by a `tag` no walk reads; `collect` reads them from `container`."""
    return {"pipeline.py": shared.holders_source("default-literal", values, collect, container)}


def _helper_joint_project(
    rows: dict[int, tuple[str, str]], values: tuple[int, int]
) -> dict[str, str]:
    """A one-file project whose first `_helper` (tag `left`) holds the row of `rows` the first of
    `values` names, and the second (tag `right`) the row the second names."""
    left, right = (rows[value] for value in values)
    pipeline = _JOINT_PIPELINE.format(left=left, right=right)
    return {"pipeline.py": pipeline + _STAGE_TAIL.format(output="_BOUND()")}


# Two classes `C` in a set, each read through a closure told apart only by a `tag` no walk reads.
# In a class body `f_locals` is the namespace itself, so `_set` binds `SCALE` in its caller's.
_FRAME_PIPELINE = """import functools
import sys

from pivot import Pipeline, stage


def _set(name, value):
    sys._getframe(1).f_locals[name] = value


def make(cls):
    def _helper():
        return cls.SCALE

    _helper.__qualname__ = "_helper"
    return _helper


class C:
    _set("SCALE", {left})


_LEFT = make(C)
_LEFT.tag = "left"


class C:
    _set("SCALE", {right})


_RIGHT = make(C)
_RIGHT.tag = "right"
del C


def collect(fs):
    return sorted((f.tag, f()) for f in fs)


_BOUND = functools.partial(collect, frozenset((_LEFT, _RIGHT)))
"""


# Two functions `factory` in a set's readers, each told apart only by a `tag` no walk reads and
# each reached, that make their holder at run time: a class with `type()`, or a
# `functools.partial` of `_ident`, holding the factory's own literal.
_MADE_PIPELINE = """import functools

from pivot import Pipeline, stage


def _ident(value):
    return value


def make(factory):
    made = factory()

    def _helper():
        return ({read}, factory.__name__)

    _helper.__qualname__ = "_helper"
    return _helper


def factory():
    return {made}


_LEFT = make(factory)
_LEFT.tag = "left"


def factory():
    return {made}


_RIGHT = make(factory)
_RIGHT.tag = "right"
del factory


def collect(fs):
    return sorted((f.tag, f()) for f in fs)


_BOUND = functools.partial(collect, frozenset((_LEFT, _RIGHT)))
"""
# What each `factory` of `_MADE_PIPELINE` makes, with `{v}` where its literal goes, and how
# `_helper` reads it.
_MADE_HOLDERS = {
    "type-class": ('type("C", (), {{"SCALE": {v}}})', "made.SCALE"),
    "partial": ("functools.partial(_ident, {v})", "made()"),
}


def _helper_made_project(made: str, values: tuple[int, int]) -> dict[str, str]:
    """A one-file project whose first `factory` (tag `left`) makes `_MADE_HOLDERS[made]`'s holder
    from the first of `values` and the second (tag `right`) from the second."""
    holder, read = _MADE_HOLDERS[made]
    left, right = (holder.format(v=value) for value in values)
    pipeline = _MADE_PIPELINE.replace("{read}", read)
    pipeline = pipeline.replace("{made}", left, 1).replace("{made}", right, 1)
    return {"pipeline.py": pipeline + _STAGE_TAIL.format(output="_BOUND()")}


def _helper_classes_project(pipeline: str, values: tuple[int, int]) -> dict[str, str]:
    """A one-file project whose `pipeline` builds its first class (tag `left`) from the first of
    `values` and its second (tag `right`) from the second."""
    left, right = values
    pipeline = pipeline.format(left=left, right=right)
    return {"pipeline.py": pipeline + _STAGE_TAIL.format(output="_BOUND()")}


def _helper_pivot(root: pathlib.Path, home: pathlib.Path, *args: str) -> None:
    """Run `pivot` with `args`. A nonzero exit, such as a refusal by BET-1969, fails the test
    through `pytest.fail`, which an expected `AssertionError` does not cover."""
    ran = helpers.run_pivot(root, home, *args, extra_env=_ENV)
    if ran.returncode != 0:
        pytest.fail(f"`pivot {' '.join(args)}` exited {ran.returncode}:\n{ran.stdout}{ran.stderr}")


def _helper_write(root: pathlib.Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (root / name).write_text(text)


def _helper_cached_and_forced(
    tmp_path: pathlib.Path,
    project: Callable[[tuple[int, int]], dict[str, str]],
    swap: tuple[tuple[int, int], tuple[int, int]],
    outputs: dict[tuple[int, int], str],
) -> tuple[str, str]:
    """In a new CLI project, run `pivot repro` on `project`'s files for the first values of
    `swap`, then on those for the second, keeping the output that run leaves, then
    `pivot repro --force`; return the kept output and the forced one. The first run must write
    `outputs`' output for the first values, and the forced run the one for the second, or the
    test fails through `pytest.fail`: a fixture whose output does not change with the swap proves
    nothing."""
    before, after = swap
    root = tmp_path / "project"
    root.mkdir()
    home = tmp_path / "home"
    initialized = helpers.run_cli(root, home, "git", "init", "-q")
    if initialized.returncode != 0:
        pytest.fail(f"`git init` exited {initialized.returncode}:\n{initialized.stderr}")
    _helper_pivot(root, home, "init")
    _helper_pivot(root, home, "config", "set", "core.max_workers", "1")
    output = root / "data" / "probe" / "result.txt"

    _helper_write(root, project(before))
    _helper_pivot(root, home, "repro")
    if (first := output.read_text()) != outputs[before]:
        pytest.fail(f"The first run must write {outputs[before]!r}, not {first!r}")
    _helper_write(root, project(after))
    _helper_pivot(root, home, "repro")
    cached = output.read_text()
    _helper_pivot(root, home, "repro", "--force")
    if (forced := output.read_text()) != outputs[after]:
        pytest.fail(f"The forced run after the swap must write {outputs[after]!r}, not {forced!r}")
    return cached, forced


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_LIMIT)
@pytest.mark.parametrize(
    ("project", "outputs"),
    [
        pytest.param(
            functools.partial(_helper_loads_project, _COMPUTED_KEY_PIPELINE),
            {(1, 2): "5", (2, 1): "4"},
            id="module-value",
        ),
        pytest.param(
            functools.partial(
                _helper_holders_project, "_helper_keyed", "{_H0() * 10: _H0, _H1() * 10: _H1}"
            ),
            {(1, 2): "90", (2, 1): "60"},
            id="default",
        ),
    ],
)
def test_a_swap_of_values_under_dict_keys_computed_from_them_reruns_the_stage(
    tmp_path: pathlib.Path,
    project: Callable[[tuple[int, int]], dict[str, str]],
    outputs: dict[tuple[int, int], str],
) -> None:
    """A named limit, decision 3 (dispatch://BET-36/comment/737ee864-d974-4fea-8953-08947e969d21),
    placed on BET-1969 (dispatch://BET-1969): a dict key computed from the value of the holder it
    reaches, `{h.VALUE * 10: h.read}` for two loads of one module or `{_H0() * 10: _H0}` for two
    `_helper` defaults, equals no observation, so the value-blind graph does not mask it as a copy,
    and it moves with the value. A source swap of the values leaves the manifest as it was, so
    `pivot repro` keeps the old output while `pivot repro --force` writes the new one: the last
    assertion fails until BET-1969 sees the read."""
    cached, forced = _helper_cached_and_forced(tmp_path, project, _SWAP, outputs)
    assert cached == forced, "The swap must rerun the stage: the cached output is the old one"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_LIMIT)
def test_a_swap_of_values_under_crossed_dict_keys_computed_from_them_reruns_the_stage(
    tmp_path: pathlib.Path,
) -> None:
    """A named limit, decision 3 (dispatch://BET-36/comment/737ee864-d974-4fea-8953-08947e969d21),
    placed on BET-1969 (dispatch://BET-1969): a dict key computed from the other holder's value,
    `{_H1() * 10: _H0, _H0() * 10: _H1}` for two `_helper` defaults, equals no observation, so the
    value-blind graph does not mask it as a copy. A source swap of the defaults leaves the
    manifest as it was, so `pivot repro` keeps the old output while `pivot repro --force` writes
    the new one: the last assertion fails until BET-1969 sees the read."""
    project = functools.partial(
        _helper_holders_project, "_helper_valued", "{_H1() * 10: _H0, _H0() * 10: _H1}"
    )
    cached, forced = _helper_cached_and_forced(tmp_path, project, _SWAP, {(1, 2): "5", (2, 1): "4"})
    assert cached == forced, "The swap must rerun the stage: the cached output is the old one"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_LIMIT)
def test_a_swap_of_values_under_attribute_names_computed_from_them_reruns_the_stage(
    tmp_path: pathlib.Path,
) -> None:
    """A named limit, decision 3 (dispatch://BET-36/comment/737ee864-d974-4fea-8953-08947e969d21),
    placed on BET-1969 (dispatch://BET-1969): a class attribute named from the value of the holder
    it holds, `setattr(Registry, f"h{h.VALUE * 10}", h.read)` read as `Registry.h10`, equals no
    observation, so the value-blind graph does not mask it as a copy, and it moves with the value.
    A source swap of the values leaves the manifest as it was, so `pivot repro` keeps the old
    output while `pivot repro --force` writes the new one: the last assertion fails until
    BET-1969 sees the read."""
    project = functools.partial(_helper_loads_project, _COMPUTED_NAME_PIPELINE)
    cached, forced = _helper_cached_and_forced(
        tmp_path, project, _SWAP, {(1, 2): "41", (2, 1): "22"}
    )
    assert cached == forced, "The swap must rerun the stage: the cached output is the old one"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_LIMIT)
def test_a_swap_of_values_under_indexes_set_from_them_reruns_the_stage(
    tmp_path: pathlib.Path,
) -> None:
    """A named limit, decision 3 (dispatch://BET-36/comment/737ee864-d974-4fea-8953-08947e969d21),
    placed on BET-1969 (dispatch://BET-1969): an index set from the value of the holder it holds,
    `slots[h.VALUE] = h.read` read as `slots[1]`, is never masked, because masking an index equal
    to its holder's value would rerun every tuple of holders whose values equal their positions.
    The index moves with the value, and a source swap of the values leaves the manifest as it was,
    so `pivot repro` keeps the old output while `pivot repro --force` writes the new one: the last
    assertion fails until BET-1969 sees the read."""
    project = functools.partial(_helper_loads_project, _INDEX_PIPELINE)
    cached, forced = _helper_cached_and_forced(
        tmp_path, project, _SWAP, {(1, 2): "41", (2, 1): "22"}
    )
    assert cached == forced, "The swap must rerun the stage: the cached output is the old one"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_LIMIT)
def test_a_swap_of_values_in_sets_built_from_them_reruns_the_stage(
    tmp_path: pathlib.Path,
) -> None:
    """A named limit, decision 3 (dispatch://BET-36/comment/737ee864-d974-4fea-8953-08947e969d21),
    placed on BET-1969 (dispatch://BET-1969): two holders with the values 1 and 2, each held with
    its own `frozenset({1, h.VALUE})`. The set built at load time has one member where the value
    is 1, so its size tells the holders apart even once every scalar in it is masked, and it moves
    with the value. A source swap of the values leaves the manifest as it was, so `pivot repro`
    keeps the old output while `pivot repro --force` writes the new one: the last assertion fails
    until BET-1969 sees the read."""
    project = functools.partial(_helper_loads_project, _SET_PIPELINE)
    cached, forced = _helper_cached_and_forced(tmp_path, project, _SWAP, {(1, 2): "5", (2, 1): "4"})
    assert cached == forced, "The swap must rerun the stage: the cached output is the old one"


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(_JOINT_ROWS["second-key-eligible"], id="second-key-eligible"),
        pytest.param(
            _JOINT_ROWS["second-key-code-only"],
            id="second-key-code-only",
            marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=_LIMIT),
        ),
    ],
)
def test_a_value_swapped_together_with_a_second_keys_values_reruns_the_stage(
    tmp_path: pathlib.Path, rows: dict[int, tuple[str, str]]
) -> None:
    """Two holders in a set, told apart only by a tag no walk reads, and a source edit that swaps
    both their keys' values together. `x` is eligible. Where `y` is eligible too, the value-blind
    graph masks both and the stage takes the fallback, so `pivot repro` reruns it. Where `y` holds
    different code on each holder, one absence, it is not eligible, so its code tells the holders
    apart in the value-blind graph, and the swap leaves all Pivot reads as it was and changes only
    which tag goes with it: a named limit placed on BET-1969
    (dispatch://BET-1969/comment/80f37248-bcc2-4574-8018-9075c07f6dad), where `pivot repro`
    keeps the old output while `pivot repro --force` writes the new one, so the last assertion
    fails until BET-1969 sees the read."""
    outputs = {
        (1, 2): "[('left', '_leaf'), ('right', 1)]",
        (2, 1): "[('left', 1), ('right', '_leaf')]",
    }
    project = functools.partial(_helper_joint_project, rows)
    cached, forced = _helper_cached_and_forced(tmp_path, project, _SWAP, outputs)
    assert cached == forced, "The swap must rerun the stage: the cached output is the old one"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_LIMIT)
def test_a_swap_of_the_bases_of_two_pydantic_models_reruns_the_stage(
    tmp_path: pathlib.Path,
) -> None:
    """Two pydantic models `M` in a set with alike bodies, each read through a closure told apart
    only by a tag no walk reads, name the bases `Base1` and `Base2`, whose configs pydantic writes
    into each model's `model_config`; a source edit swaps the bases. Each base is state Pivot
    reads, the walk's edge from `M` to the base, whose code holds its config, so it tells the
    holders apart in the value-blind graph, and after the swap the model naming `Base1` still
    holds `Base1`'s config: only which unread tag goes with that pair changed. A named limit
    placed on BET-1969 (dispatch://BET-2642/comment/2680e558-28a5-4b42-b70a-87e5bfc8a389), the
    class of dispatch://BET-1969/comment/80f37248-bcc2-4574-8018-9075c07f6dad, where
    `pivot repro` keeps the old output while `pivot repro --force` writes the new one, so the
    last assertion fails until BET-1969 sees the read."""
    outputs = {
        (1, 2): "[('left', True), ('right', False)]",
        (2, 1): "[('left', False), ('right', True)]",
    }
    project = functools.partial(_helper_classes_project, _BASED_PIPELINE)
    cached, forced = _helper_cached_and_forced(tmp_path, project, _SWAP, outputs)
    assert cached == forced, "The swap must rerun the stage: the cached output is the old one"


def test_a_swap_of_values_written_through_the_callers_frame_reruns_the_stage(
    tmp_path: pathlib.Path,
) -> None:
    """Two classes `C` in a set, each read through a closure told apart only by a tag no walk
    reads, bind `SCALE` by calling `_set("SCALE", v)` in their bodies with their own literals,
    where `_set` is a module-level function that writes its caller's frame; a source edit swaps
    the literals. The value-blind graph hides each class statement whole, so the holders are
    symmetric, the stage takes the fallback, and `pivot repro` writes what `pivot repro --force`
    writes."""
    outputs = {(1, 2): "[('left', 1), ('right', 2)]", (2, 1): "[('left', 2), ('right', 1)]"}
    project = functools.partial(_helper_classes_project, _FRAME_PIPELINE)
    cached, forced = _helper_cached_and_forced(tmp_path, project, _SWAP, outputs)
    assert cached == forced, "The swap must rerun the stage: the cached output is the old one"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_LIMIT)
@pytest.mark.parametrize("made", list(_MADE_HOLDERS))
def test_a_swap_of_values_in_holders_a_reached_function_makes_reruns_the_stage(
    tmp_path: pathlib.Path, made: str
) -> None:
    """Two functions `factory` in a set's readers, each told apart only by a tag no walk reads and
    each reached, make their holder at run time from their own literal: a class with `type()`, or
    a `functools.partial`; a source edit swaps the literals. No definition encloses such a
    holder, so the value-blind graph keeps each factory's code, and after the swap the factory
    whose text holds 1 still makes the holder whose value is 1: only which unread tag goes with
    that pair changed. The second named limit, kept reached code moved with the value
    (dispatch://BET-2642/comment/effb5418-a2aa-4c9d-9768-d1d7f6880405), placed on BET-1969, where
    `pivot repro` keeps the old output while `pivot repro --force` writes the new one, so the
    last assertion fails until BET-1969 sees the read."""
    outputs = {
        (1, 2): "[('left', (1, 'factory')), ('right', (2, 'factory'))]",
        (2, 1): "[('left', (2, 'factory')), ('right', (1, 'factory'))]",
    }
    project = functools.partial(_helper_made_project, made)
    cached, forced = _helper_cached_and_forced(tmp_path, project, _SWAP, outputs)
    assert cached == forced, "The swap must rerun the stage: the cached output is the old one"
