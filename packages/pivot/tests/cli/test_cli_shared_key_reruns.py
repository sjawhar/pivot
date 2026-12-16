from __future__ import annotations

import typing

import pytest

from tests import helpers

if typing.TYPE_CHECKING:
    import pathlib

_HEAD = """import enum
import functools
import operator
import typing

from pivot import Pipeline, stage
"""
# Each holder is one more definition of `_helper`, so all of them share one code and one value
# key. Only the tag, an attribute no walk reads, tells them apart, and the stage weighs each
# holder's value by its tag, so its output shows which holder holds which value.
_HOLDER = """

def _helper(x={value}):
    return x


_helper.tag = {tag}
_H{index} = _helper
"""
_TAGS = (1, 10, 100)
_TAIL = """

@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""
# The stage reaches the holders through `container`; `score` reads them from `entries`.
_WALK = """
{before}


def _collect(entries):
    return {score}


_BOUND = functools.partial(_collect, {container})
"""
# The stage reads the holders' values from a frozenset of them, and reaches them again through
# `meta`, metadata of `read`'s return hint, which the walk reads.
_METADATA = """

def _collect(entries):
    return {score}


_PART = functools.partial(_collect, frozenset(_HS))
{before}


def read() -> typing.Annotated[int, {meta}]:
    return _PART()


_BOUND = read
"""
_SUM = "sum(h() * h.tag for h in entries)"
_SUM_VALUES = "sum(h() * h.tag for h in entries.values())"
_ENUMS = """

class Color(enum.IntEnum):
    RED = 1
    BLUE = 2


class Tone(enum.StrEnum):
    LOW = "low"
    HIGH = "high"
"""
_DEEP_AND_BOX = """
D = 0
for _ in range({depth}):
    D = (D,)


class Box:
    pass


_L = Box()
"""
_REGISTRY_BY_VALUE = """
class Registry:
    pass


for _h in _HS:
    setattr(Registry, _h.__defaults__[0], _h)
del _h
"""
_SAME_CODE_KEYS = """
def _make():
    def key():
        return 0

    return key
"""
_OWN_KEYS = "{h.__defaults__[0]: h for h in _HS}"
_PAIRS = "frozenset((h.__defaults__[0], h) for h in _HS)"
_LITERAL_KEYS_SCORE = "sum(h.tag * (len(repr(k)) + 3 * len(repr(h()))) for k, h in entries.items())"


def _helper_walk(container: str, score: str = _SUM, before: str = "") -> str:
    return _WALK.format(before=before, score=score, container=container)


def _helper_metadata(meta: str, score: str = _SUM, before: str = "") -> str:
    return _METADATA.format(before=before, score=score, meta=meta)


# The shapes come from the tester's probes under
# gs://theorem-build-io/out/BET-2642/01a267b2-37ca-70ab-bd24-f4d145dfe2c8/ (tester13-evidence/
# probe33.py and probe37.py, tester14-evidence/probe39.py and probe40.py), and from the
# reviewer's shapes_tied.py, r8_enum.py and r8_ext.py in gs://theorem-build-io/out/BET-2642/
# 01a26b88-685a-730d-90e7-30ceec83ac3b/reviewer-r8-probes-ed94993f.tgz, the reviewer's findings
# A and B; each id names the probe and its case.
_MOVES = [
    # Three holders whose values repeat: a move changes which holders share a value.
    pytest.param(
        "",
        _helper_walk("frozenset(_HS)"),
        ("1", "1", "2"),
        ("1", "2", "1"),
        id="probe33-f1-frozenset-112-121",
    ),
    pytest.param(
        "",
        _helper_walk("dict.fromkeys(_HS, 1)"),
        ("1", "1", "2"),
        ("2", "1", "1"),
        id="probe33-f1-dict-keys-112-211",
    ),
    # Copies of a `bytes` value in a key or a member beside its holder.
    pytest.param(
        "",
        _helper_walk(_OWN_KEYS, "sorted((repr(k), h.tag) for k, h in entries.items())"),
        ('b"a"', 'b"b"'),
        ('b"b"', 'b"a"'),
        id="probe33-f2-bytes-dict-keys",
    ),
    pytest.param(
        "",
        _helper_walk(_PAIRS, "sorted((repr(k), h.tag) for k, h in entries)"),
        ('b"a"', 'b"b"'),
        ('b"b"', 'b"a"'),
        id="probe33-f2-bytes-pairs",
    ),
    # Copies inside `Annotated` metadata, and inside a class with no source that it holds.
    pytest.param(
        "",
        _helper_metadata(_PAIRS),
        ("1", "1", "2"),
        ("1", "2", "1"),
        id="probe33-f6-pairs-112-121",
    ),
    pytest.param(
        "",
        _helper_metadata(
            "Registry", before=f'Registry = type("Registry", (), {{"ITEMS": {_PAIRS}}})'
        ),
        ("1", "2"),
        ("2", "1"),
        id="probe33-f6-sourceless-class-pairs-12-21",
    ),
    pytest.param(
        "",
        _helper_metadata("frozenset((frozenset({h.__defaults__[0]}), h) for h in _HS)"),
        ("1", "1", "2"),
        ("1", "2", "1"),
        id="probe33-f7-frozenset-of-frozenset-pairs-112-121",
    ),
    pytest.param(
        "",
        _helper_metadata(
            "Registry",
            before=(
                'Registry = type("Registry", (), {"INNER": type("Inner", (), {"ITEMS": '
                + _PAIRS
                + "})})"
            ),
        ),
        ("1", "2"),
        ("2", "1"),
        id="probe33-f7-nested-sourceless-classes-12-21",
    ),
    # A holder's value copied into an attribute name, into triples, or beside same-code keys.
    pytest.param(
        "",
        _helper_walk(
            "Registry", "entries.a.tag * 10 + len(entries.a())", before=_REGISTRY_BY_VALUE
        ),
        ('"a"', '"b"'),
        ('"b"', '"a"'),
        id="probe37-registry",
    ),
    pytest.param(
        "",
        _helper_walk(
            "frozenset((h.__defaults__[0], h, 2) for h in _HS)",
            "sum(v * 10 * h.tag * n for v, h, n in entries)",
        ),
        ("1", "2"),
        ("2", "1"),
        id="probe37-triples",
    ),
    pytest.param(
        "",
        _helper_walk(
            "{_make(): (h.__defaults__[0], h) for h in _HS}",
            "sum(v * 10 * h.tag for v, h in entries.values())",
            before=_SAME_CODE_KEYS,
        ),
        ("1", "2"),
        ("2", "1"),
        id="probe37-closure-keys",
    ),
    # Labels that tell the holders apart beside a key that refers back to its own container, or
    # beside a part nested past the recursion limit.
    pytest.param(
        _DEEP_AND_BOX.format(depth=1),
        _helper_walk(
            "_CYC",
            _SUM_VALUES,
            before='_CYC = {("A", _L): _H0, ("B", _L): _H1}\n_L.ref = _CYC',
        ),
        ("1", "2"),
        ("2", "1"),
        id="probe39-walk-cyclic-keys",
    ),
    pytest.param(
        _DEEP_AND_BOX.format(depth=1),
        _helper_metadata(
            "META",
            before=(
                'META = frozenset(((("A", _L), _H0),)) | frozenset([(("B", _L), _H1)])\n'
                "_L.ref = META"
            ),
        ),
        ("1", "2"),
        ("2", "1"),
        id="probe39-metadata-cyclic-members",
    ),
    pytest.param(
        _DEEP_AND_BOX.format(depth=1500),
        _helper_metadata('frozenset((D, n, h) for n, h in zip("AB", _HS))'),
        ("1", "2"),
        ("2", "1"),
        id="probe39-metadata-deep-label-pairs-1500",
    ),
    pytest.param(
        _DEEP_AND_BOX.format(depth=1500),
        _helper_walk('{(D, n): h for n, h in zip("AB", _HS)}', _SUM_VALUES),
        ("1", "2"),
        ("2", "1"),
        id="probe39-walk-deep-label-keys-1500",
    ),
    # Values whose texts hold a comma, and literal keys equal to no value but close to one: `1`
    # and `True`, `1` and `1.0`, `"a"` inside `"a, bb"`, `-1` and `1`.
    pytest.param(
        "",
        _helper_walk(
            _OWN_KEYS,
            "sum(len(repr(k)) * 10 * h.tag + h.tag * (h() == k) for k, h in entries.items())",
        ),
        ('"a, b"', '"c"'),
        ('"c"', '"a, b"'),
        id="probe40-str-comma-own-keys",
    ),
    pytest.param(
        "",
        _helper_walk("{1: _H0, 0: _H1}", _LITERAL_KEYS_SCORE),
        ("True", "False"),
        ("False", "True"),
        id="probe40-literal-bool-vs-int",
    ),
    pytest.param(
        "",
        _helper_walk("{1.0: _H0, 22.0: _H1}", _LITERAL_KEYS_SCORE),
        ("1", "22"),
        ("22", "1"),
        id="probe40-literal-int-vs-float",
    ),
    pytest.param(
        "",
        _helper_walk("{'a, bb': _H0, '[a]': _H1}", _LITERAL_KEYS_SCORE),
        ('"a"', '"bb"'),
        ('"bb"', '"a"'),
        id="probe40-literal-str-inside",
    ),
    pytest.param(
        "",
        _helper_walk("{1: _H0, 22: _H1}", _LITERAL_KEYS_SCORE),
        ("-1", "-22"),
        ("-22", "-1"),
        id="probe40-literal-neg-vs-pos",
    ),
    # A: holders reached through sibling sets that tie, where which siblings tie follows which
    # holders hold equal values.
    pytest.param(
        "",
        _helper_metadata("frozenset(frozenset((h.__defaults__[0], h)) for h in _HS)"),
        ("1", "1", "2"),
        ("1", "2", "1"),
        id="reviewer-A-metadata-sets-of-copy-and-holder-112-121",
    ),
    pytest.param(
        "",
        _helper_walk(
            'frozenset(frozenset((h, "a")) for h in _HS)',
            "sum(h() * h.tag for member in entries for h in member if callable(h))",
        ),
        ("1", "1", "2"),
        ("1", "2", "1"),
        id="reviewer-A-walk-sets-of-holder-and-name-112-121",
    ),
    # B: copies of an IntEnum or StrEnum member, or of a library function, beside their holders.
    pytest.param(
        _ENUMS,
        _helper_walk(_OWN_KEYS, "sorted((h.tag, repr(k)) for k, h in entries.items())"),
        ("Color.RED", "Color.BLUE"),
        ("Color.BLUE", "Color.RED"),
        id="reviewer-B-intenum-dict-keys",
    ),
    pytest.param(
        _ENUMS,
        _helper_metadata(_PAIRS, "sorted((h.tag, h()) for h in entries)"),
        ("Tone.LOW", "Tone.HIGH"),
        ("Tone.HIGH", "Tone.LOW"),
        id="reviewer-B-strenum-metadata-pairs",
    ),
    pytest.param(
        _ENUMS,
        _helper_walk(_PAIRS, "sorted((h.tag, repr(v)) for v, h in entries)"),
        ("Tone.LOW", "Tone.LOW", "Tone.HIGH"),
        ("Tone.LOW", "Tone.HIGH", "Tone.LOW"),
        id="reviewer-B-strenum-pairs-112-121",
    ),
    pytest.param(
        "",
        _helper_metadata(_OWN_KEYS, "sum(h()(3, 4) * h.tag for h in entries)"),
        ("operator.add", "operator.mul"),
        ("operator.mul", "operator.add"),
        id="reviewer-B-library-function-metadata-dict-keys",
    ),
]


def _helper_source(prelude: str, body: str, values: tuple[str, ...]) -> str:
    """A `pipeline.py` whose holders `_H0`, `_H1`, ... (also in `_HS`) hold `values`, after
    `prelude`, then `body`, which binds `_BOUND`, the stage's one read."""
    holders = "".join(
        _HOLDER.format(value=value, tag=_TAGS[index], index=index)
        for index, value in enumerate(values)
    )
    names = "".join(f"_H{index}, " for index in range(len(values)))
    return _HEAD + prelude + holders + f"_HS = ({names})\n" + body + _TAIL


def _helper_repro(root: pathlib.Path, home: pathlib.Path, *args: str) -> tuple[object, str]:
    """`pivot repro --json` with `args` in a new process: the stage's status in the run's report
    and its output after the run. A nonzero exit fails the test through `pytest.fail`, apart from
    the assertion on the rerun."""
    done = helpers.run_pivot(root, home, "repro", "--json", *args)
    if done.returncode != 0:
        pytest.fail(f"`pivot repro {' '.join(args)}` exited {done.returncode}:\n{done.stderr}")
    status = helpers.stage_statuses(done.stdout)["probe/result"]
    return status, (root / "data" / "probe" / "result.txt").read_text()


@pytest.mark.parametrize(("prelude", "body", "before", "after"), _MOVES)
def test_a_move_of_shared_key_values_reruns_the_stage_in_a_fresh_process(
    tmp_path: pathlib.Path,
    prelude: str,
    body: str,
    before: tuple[str, ...],
    after: tuple[str, ...],
) -> None:
    """`pivot repro`, a source edit that moves the holders' values from `before` to `after`, and
    `pivot repro` in a new process, whose stage must run again, through a changed manifest or the
    fallback, and write what `pivot repro --force` then writes. A move that leaves the output as
    it was fails the test through `pytest.fail`: such a fixture proves nothing."""
    root, home = helpers.git_project(tmp_path)
    helpers.ok(helpers.run_pivot(root, home, "config", "set", "core.max_workers", "1"))
    pipeline = root / "pipeline.py"
    pipeline.write_text(_helper_source(prelude, body, before))
    _, first = _helper_repro(root, home)
    pipeline.write_text(_helper_source(prelude, body, after))
    moved = _helper_repro(root, home)
    _, forced = _helper_repro(root, home, "--force")
    if forced == first:
        pytest.fail(f"The move must change the stage's output, which stays {first!r}")
    assert moved == ("ran", forced), (
        f"The move must rerun the stage and write {forced!r}, "
        f"not report {moved[0]!r} with {moved[1]!r}"
    )
