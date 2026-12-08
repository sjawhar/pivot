"""`round_trip.same_meaning`: whether the text a config save writes reads back as the document it
holds, by YAML meaning, never by how the text writes it nor by Python equality."""

from __future__ import annotations

import time

import pytest

from pivot import config_files
from pivot.config import round_trip
from tests.cli import config_file_cases


def _helper_load(text: str) -> object:
    """``text`` as a config reader reads it (``config_files.parse_yaml``)."""
    return config_files.parse_yaml(text, "test", as_dict=False)


@pytest.mark.parametrize(
    ("intended", "written"),
    [
        pytest.param("# note\na: 1  # one\n", "a: 1\n", id="comments"),
        pytest.param("a: {b: 'x', c: \"y\"}\n", "a:\n  b: x\n  c: y\n", id="flow-style-and-quotes"),
        pytest.param("a: 0x10\nb: 1_000\nc: 0o7\n", "a: 16\nb: 1000\nc: 7\n", id="integer-forms"),
        pytest.param(
            "a: &x [1, {b: 2}]\nc: *x\n",
            "a: [1, {b: 2}]\nc: [1, {b: 2}]\n",
            id="anchor-and-alias-against-copies",
        ),
        pytest.param(
            "a: .nan\nb: -0.0\nc: -.inf\n", "a: .NaN\nb: -0.0\nc: -.Inf\n", id="nan-zero-infinity"
        ),
        pytest.param(
            "a: 2026-01-01T00:00:00+01:00\nb: 2026-01-01\n",
            "a: 2026-01-01 00:00:00 +01:00\nb: 2026-01-01\n",
            id="timestamp-and-date-forms",
        ),
        pytest.param("a: !custom 'x y'\n", 'a: !custom "x y"\n', id="tagged-scalar-quotes"),
        pytest.param("a: !custom {b: 1}\n", "a: !custom\n  b: 1\n", id="tagged-mapping-style"),
        pytest.param("a: !custom [1]\n", "a: !custom\n- 1\n", id="tagged-list-style"),
        pytest.param("a: !!omap [{b: 1}, {c: 2}]\n", "a: !!omap\n- b: 1\n- c: 2\n", id="omap"),
        pytest.param("a: !!set {b, c}\n", "a: !!set\n  ? b\n  ? c\n", id="set"),
        pytest.param("a: !!pairs [{b: 1}, {b: 2}]\n", "a: !!pairs\n- b: 1\n- b: 2\n", id="pairs"),
        pytest.param("a: !!pairs []\n", "a: !!pairs [ ]\n", id="empty-pairs"),
        pytest.param(
            "a: &p !!pairs []\nb: *p\n",
            "a: !!pairs []\nb: !!pairs []\n",
            id="empty-pairs-and-their-alias",
        ),
        pytest.param("a: !!binary aGVsbG8=\n", "a: !!binary |\n  aGVsbG8=\n", id="binary"),
        pytest.param("? [a, b]\n: 1\n", "[a, b]: 1\n", id="key-written-as-a-list"),
        pytest.param("? {a: 1}\n: 1\n", "{a: 1}: 1\n", id="key-written-as-a-mapping"),
        pytest.param("a: &t true\nb: *t\n", "a: true\nb: true\n", id="anchored-boolean"),
    ],
)
def test_same_meaning_ignores_how_the_text_writes_a_document(intended: str, written: str) -> None:
    """Comments, spacing, quoting, flow or block style, the way an integer or a timestamp is
    written, and anchors and aliases are not meaning; NaN means NaN, and tagged scalars, which
    Python equality tells apart by identity, mean the same with the same tag and text."""
    assert round_trip.same_meaning(_helper_load(intended), _helper_load(written))


@pytest.mark.parametrize(
    ("intended", "written"),
    [
        pytest.param("a: true\n", "a: 1\n", id="boolean-is-not-an-integer"),
        pytest.param("a: 1\n", "a: 1.0\n", id="integer-is-not-a-float"),
        pytest.param("a: 1\n", "a: '1'\n", id="integer-is-not-text"),
        pytest.param("a: null\n", "a: ''\n", id="null-is-not-text"),
        pytest.param("a: 0.0\n", "a: -0.0\n", id="sign-of-zero"),
        pytest.param("a: .nan\n", "a: .inf\n", id="nan-is-not-infinity"),
        pytest.param("1: a\n", "true: a\n", id="integer-key-is-not-a-boolean-key"),
        pytest.param("a: !!pairs [{b: 1}]\n", "a: [[b, 1]]\n", id="pair-is-not-a-list"),
        pytest.param("a: !!pairs []\n", "a: []\n", id="empty-pairs-are-not-an-empty-list"),
        pytest.param("a: !!set {b: null}\n", "a: {b: null}\n", id="set-is-not-a-mapping"),
        pytest.param("a: !!omap [{b: 1}]\n", "a: {b: 1}\n", id="omap-is-not-a-mapping"),
        pytest.param("a: {b: 1, c: 2}\n", "a: {c: 2, b: 1}\n", id="key-order"),
        pytest.param("a: !!str x\n", "a: x\n", id="str-tagged-value-is-not-text"),
        pytest.param("a: !one x\n", "a: !two x\n", id="tag"),
        pytest.param("a: !custom x\n", "a: !custom y\n", id="tagged-text"),
        pytest.param("a: !custom {b: 1}\n", "a: {b: 1}\n", id="mapping-tag"),
        pytest.param("a: !custom [1]\n", "a: [1]\n", id="list-tag"),
        pytest.param(
            "a: 2026-01-01 00:00:00 +01:00\n",
            "a: 2025-12-31 23:00:00 Z\n",
            id="timestamp-offset-at-one-instant",
        ),
        pytest.param("a: 2026-01-01\n", "a: 2026-01-01 00:00:00\n", id="date-is-not-a-timestamp"),
        pytest.param("a: !!binary aGVsbG8=\n", "a: hello\n", id="binary-is-not-text"),
        pytest.param("a: 's3://u:o ne@b/x'\n", "a: 's3://u:t wo@b/x'\n", id="credentials"),
        pytest.param("a: [1, 2]\n", "a: [1, 2, 3]\n", id="list-length"),
        pytest.param("a: {b: [1, {c: 2}]}\n", "a: {b: [1, {c: 3}]}\n", id="value-at-depth"),
        pytest.param("a: 1\n", "b: 1\n", id="key"),
    ],
)
def test_same_meaning_tells_apart_documents_that_hold_other_data(
    intended: str, written: str
) -> None:
    """Each kind YAML reads, each tag, each key's place and each value counts: a boolean is not
    a number, pairs are not a list, with no pair as with many, an ordered map or a set is not a
    mapping, a value tagged `!!str` is not plain text, a timestamp keeps its offset, and
    credentials that a redacted display would show alike differ."""
    assert not round_trip.same_meaning(_helper_load(intended), _helper_load(written))


def test_same_meaning_reads_python_values_by_their_yaml_kind() -> None:
    """A document an edit holds mixes Python's values with ruamel's: a `list` and a `str` mean
    what a `CommentedSeq` and a ruamel string mean, while `True` is not `1`, which Python
    equality takes for it."""
    written = _helper_load("a: [copy]\nb: true\nc: 'x'\n")

    assert round_trip.same_meaning({"a": ["copy"], "b": True, "c": "x"}, written)
    assert not round_trip.same_meaning({"a": ["copy"], "b": 1, "c": "x"}, written)


def test_same_meaning_reads_a_str_tagged_value_as_tagged() -> None:
    """A value tagged `!!str` stays a tagged value, whatever its text."""
    tagged = _helper_load("k: !!str a\n")

    assert not round_trip.same_meaning(tagged, _helper_load("k: a\n"))
    assert round_trip.same_meaning(tagged, _helper_load("k: !!str a\n"))


def test_same_meaning_orders_a_merging_mapping_own_keys_first() -> None:
    """A mapping that holds a merge key (`<<`) is read with its own keys first, then the keys it
    inherits: a key an edit adds after the inherited ones means what the text, which a read
    gives among the own keys, means. Its own keys keep their order."""
    intended = config_files.require_mapping(_helper_load("d: &d {foo: 1}\n<<: *d\n"), "test")
    intended["cache"] = {"dir": "y"}
    written = _helper_load("d: &d {foo: 1}\n<<: *d\ncache:\n  dir: y\n")

    assert round_trip.same_meaning(intended, written)
    assert not round_trip.same_meaning(
        _helper_load("d: &d {foo: 1}\n<<: *d\nb: 1\nc: 2\n"),
        _helper_load("d: &d {foo: 1}\n<<: *d\nc: 2\nb: 1\n"),
    )


def test_same_meaning_of_a_value_of_no_yaml_kind_is_never_the_same() -> None:
    """A value no YAML kind reads is never taken to mean what anything means, itself included."""
    value = object()

    assert not round_trip.same_meaning({"a": value}, {"a": value})


@pytest.mark.parametrize(
    ("written", "same"),
    [
        pytest.param(config_file_cases.mappings_doubled(40), True, id="same-graph"),
        pytest.param(
            config_file_cases.mappings_doubled(40).replace("{v: 1}", "{v: 2}"),
            False,
            id="graph-with-another-leaf",
        ),
    ],
)
def test_same_meaning_compares_each_pair_of_shared_mappings_once(written: str, same: bool) -> None:
    """Mappings whose aliases double at each of 40 levels, 2^39 paths to the first, compare in
    time that grows with the file: each pair of mappings is compared once."""
    intended = _helper_load(config_file_cases.mappings_doubled(40))

    start = time.monotonic()
    answer = round_trip.same_meaning(intended, _helper_load(written))
    took = time.monotonic() - start

    assert answer is same
    assert took < 5, f"the comparison took {took:.1f} s"
