from collections.abc import Callable

import pytest

from pivot import fingerprint


def _stage_with_reassigned_default(keys: tuple[str, ...] = ("a", "b")) -> int:
    return len(keys)


def _stage_with_int_tuple_default(keys: tuple[float, ...] = (1, 2)) -> int:
    return len(keys)


def _stage_with_accumulating_default(
    # The stage appends to its own literal default on purpose: that mutation is the case.
    seen: list[int] = [],  # noqa: B006  # pyright: ignore[reportCallInDefaultInitializer]
) -> int:
    seen.append(1)
    return len(seen)


def _stage_with_scalar_tuple_default(
    items: tuple[str, int, bool, None, bytes] = ("a", 1, True, None, b"x"),
) -> int:
    return len(items)


def _stage_with_list_literal_default(
    # A mutable literal default the stage only reads.
    cols: list[str] = ["a", "b"],  # noqa: B006  # pyright: ignore[reportCallInDefaultInitializer]
) -> int:
    return len(cols)


def _stage_with_dict_literal_default(
    # A mutable literal default the stage only reads.
    table: dict[str, list[int] | float] = (
        {"a": [1, 2], "b": 0.5}  # noqa: B006  # pyright: ignore[reportCallInDefaultInitializer]
    ),
) -> int:
    return len(table)


def _stage_with_set_literal_default(
    # A mutable literal default the stage only reads.
    names: set[str] = {"a", "b"},  # noqa: B006  # pyright: ignore[reportCallInDefaultInitializer]
) -> int:
    return len(names)


def _stage_with_tuple_set_literal_default(
    # A mutable literal default the stage only reads.
    pairs: set[tuple[int, int]] = (
        {(1, 2), (3, 4)}  # noqa: B006  # pyright: ignore[reportCallInDefaultInitializer]
    ),
) -> int:
    return len(pairs)


def _stage_with_signed_zero_default(signs: tuple[float, float] = (0.0, -0.0)) -> int:
    return len(signs)


def _stage_with_nested_dict_literal_default(
    # A mutable literal default the stage only reads.
    tree: dict[str, dict[str, None]] = (
        {"outer": {"inner": None}}  # noqa: B006  # pyright: ignore[reportCallInDefaultInitializer]
    ),
) -> int:
    return len(tree)


def _stage_with_complex_default(scale: complex = 1 + 2j) -> float:
    return abs(scale)


def _stage_with_keyword_tuple_default(*, keys: tuple[str, ...] = ("a", "b")) -> int:
    return len(keys)


@pytest.mark.parametrize(
    ("func", "key", "assigned"),
    [
        pytest.param(
            _stage_with_reassigned_default,
            f"default:{__name__}._stage_with_reassigned_default.keys",
            ("x",),
            id="other-value",
        ),
        pytest.param(
            _stage_with_int_tuple_default,
            f"default:{__name__}._stage_with_int_tuple_default.keys",
            (1.0, 2),
            id="equal-value-other-type",
        ),
    ],
)
def test_a_literal_default_reassigned_after_load_is_recorded(
    monkeypatch: pytest.MonkeyPatch,
    func: Callable[..., object],
    key: str,
    assigned: tuple[object, ...],
) -> None:
    """A default no longer equal to the literal its `def` writes, with the same types at every
    level, is recorded by value: `(1.0, 2)` is `==` to the literal `(1, 2)` and still recorded."""
    before = fingerprint.get_stage_fingerprint(func)
    assert key not in before, "a default equal to its literal is covered by the AST hash"

    monkeypatch.setattr(func, "__defaults__", (assigned,))
    after = fingerprint.get_stage_fingerprint(func)

    assert after != before, "a default assigned after load changes the manifest"
    assert key in after, "the assigned default is recorded under its parameter"


def test_a_literal_default_its_function_mutates_is_recorded_after_each_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A function that appends to its own literal list default is fingerprinted by the value
    the list holds now, not by the `[]` its `def` writes."""
    key = f"default:{__name__}._stage_with_accumulating_default.seen"
    monkeypatch.setattr(_stage_with_accumulating_default, "__defaults__", (list[int](),))
    fresh = fingerprint.get_stage_fingerprint(_stage_with_accumulating_default)
    assert key not in fresh, "an empty list equals its literal `[]`"

    _stage_with_accumulating_default()
    once = fingerprint.get_stage_fingerprint(_stage_with_accumulating_default)
    assert once != fresh, "the first append changes the manifest"
    assert key in once, "the mutated default is recorded under its parameter"

    _stage_with_accumulating_default()
    twice = fingerprint.get_stage_fingerprint(_stage_with_accumulating_default)
    assert twice != once, "the second append changes the manifest again"


@pytest.mark.parametrize(
    ("func", "key"),
    [
        pytest.param(
            _stage_with_scalar_tuple_default,
            f"default:{__name__}._stage_with_scalar_tuple_default.items",
            id="tuple-of-scalars",
        ),
        pytest.param(
            _stage_with_list_literal_default,
            f"default:{__name__}._stage_with_list_literal_default.cols",
            id="list",
        ),
        pytest.param(
            _stage_with_dict_literal_default,
            f"default:{__name__}._stage_with_dict_literal_default.table",
            id="dict-with-list-and-float",
        ),
        pytest.param(
            _stage_with_set_literal_default,
            f"default:{__name__}._stage_with_set_literal_default.names",
            id="set",
        ),
        pytest.param(
            _stage_with_tuple_set_literal_default,
            f"default:{__name__}._stage_with_tuple_set_literal_default.pairs",
            id="set-of-tuples",
        ),
        pytest.param(
            _stage_with_signed_zero_default,
            f"default:{__name__}._stage_with_signed_zero_default.signs",
            id="signed-zeros",
        ),
        pytest.param(
            _stage_with_nested_dict_literal_default,
            f"default:{__name__}._stage_with_nested_dict_literal_default.tree",
            id="nested-dict-with-none",
        ),
        pytest.param(
            _stage_with_complex_default,
            f"default:{__name__}._stage_with_complex_default.scale",
            id="complex",
        ),
        pytest.param(
            _stage_with_keyword_tuple_default,
            f"default:{__name__}._stage_with_keyword_tuple_default.keys",
            id="keyword-only-tuple",
        ),
    ],
)
def test_an_unchanged_literal_default_records_nothing(
    func: Callable[..., object], key: str
) -> None:
    """A default equal to its literal, types included, keeps the manifest it has today."""
    manifest = fingerprint.get_stage_fingerprint(func)

    assert key not in manifest, "a default equal to its literal is covered by the AST hash"
