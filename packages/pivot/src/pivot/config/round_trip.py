import collections.abc
import datetime
import enum
import math
from typing import cast

import ruamel.yaml.comments
import ruamel.yaml.scalarbool
import ruamel.yaml.tag

from pivot import config_files


class _Kind(enum.Enum):
    """What YAML reads a value as, whichever Python class ruamel builds for it."""

    NULL = enum.auto()
    BOOLEAN = enum.auto()
    INTEGER = enum.auto()
    FLOAT = enum.auto()
    TEXT = enum.auto()
    BINARY = enum.auto()
    TIMESTAMP = enum.auto()
    DATE = enum.auto()
    TAGGED = enum.auto()
    MAPPING = enum.auto()
    ORDERED_MAPPING = enum.auto()
    SEQUENCE = enum.auto()
    PAIRS = enum.auto()
    PAIR = enum.auto()
    SET = enum.auto()
    UNKNOWN = enum.auto()


_COLLECTIONS = frozenset(
    {_Kind.MAPPING, _Kind.ORDERED_MAPPING, _Kind.SEQUENCE, _Kind.PAIRS, _Kind.PAIR, _Kind.SET}
)


def same_meaning(intended: object, written: object) -> bool:
    """Whether the config document ``written`` means what ``intended`` means, as a config reader
    (``config_files.parse_yaml``) reads them.

    Two values mean the same when YAML reads them as one kind (``_kind``), not one Python class: a
    ``list`` and a ``CommentedSeq`` are both a list, a ``str`` and a ruamel string both text, while
    a boolean is not a number, pairs (``!!pairs``) are not a list, with no pair as with many, and
    a mapping is not an ordered map (``!!omap``). A list, pairs, a pair, a set or a mapping means
    the same as another of its kind under the same tag (``_tag``) with as many members, each
    meaning the same as the other's in its place: a mapping's keys and values in the order a
    reader gets them (``_entries``), each pair of pairs, a pair's key then its value, a set's
    members in their order. A value tagged ``!!str`` stays a tagged value. A scalar means the same
    as another of its kind with the same value (``_same_scalar``).
    Comments, spacing, quoting, flow or block style, the way an integer is written, and whether
    a value is written as an anchor and its aliases are not meaning: ``intended`` and
    ``written`` are compared object by object, never by ``==``, which takes ``True`` for ``1``
    and two equal tagged values for different ones.

    One walk with a stack of its own compares each pair of a list, pair, set or mapping of
    ``intended`` and one of ``written`` once, however many aliases share either, so documents
    whose aliases double at each level compare in time that grows with their files, and a
    document nested deeper than Python's stack cannot overflow the walk.
    """
    compared = set[tuple[int, int]]()
    pending: list[tuple[object, object]] = [(intended, written)]
    while pending:
        left, right = pending.pop()
        kind = _kind(left)
        if kind is not _kind(right):
            return False
        if kind not in _COLLECTIONS:
            if not _same_scalar(kind, left, right):
                return False
            continue
        pair = (id(left), id(right))
        if pair in compared:
            continue
        compared.add(pair)
        left_members, right_members = _members(kind, left), _members(kind, right)
        if _tag(left) != _tag(right) or len(left_members) != len(right_members):
            return False
        pending += zip(left_members, right_members, strict=True)
    return True


def _kind(value: object) -> _Kind:
    """The kind YAML reads ``value`` as. A ruamel boolean, an integer subclass, is a boolean; a
    timestamp, a date subclass, is a timestamp; an ordered map, a mapping subclass, is an
    ordered map; pairs (``config_files.Pairs``), a list subclass, are pairs."""
    match value:
        case None:
            return _Kind.NULL
        case bool() | ruamel.yaml.scalarbool.ScalarBoolean():
            return _Kind.BOOLEAN
        case int():
            return _Kind.INTEGER
        case float():
            return _Kind.FLOAT
        case str():
            return _Kind.TEXT
        case bytes():
            return _Kind.BINARY
        case datetime.datetime():
            return _Kind.TIMESTAMP
        case datetime.date():
            return _Kind.DATE
        case ruamel.yaml.comments.TaggedScalar():
            return _Kind.TAGGED
        case ruamel.yaml.comments.CommentedOrderedMap():
            return _Kind.ORDERED_MAPPING
        case collections.abc.Mapping():
            return _Kind.MAPPING
        case config_files.Pairs():
            return _Kind.PAIRS
        case list():
            return _Kind.SEQUENCE
        case tuple():
            return _Kind.PAIR
        case collections.abc.Set():
            return _Kind.SET
        case _:
            return _Kind.UNKNOWN


def _same_scalar(kind: _Kind, left: object, right: object) -> bool:
    """Whether the scalars ``left`` and ``right``, both of ``kind``, hold one value: a float's
    sign of zero counts and NaN is NaN; a timestamp's offset from UTC counts, not only the
    instant; a tagged value's tag and text. A value of no kind YAML reads is never the same."""
    match kind:
        case _Kind.NULL:
            return True
        case _Kind.BOOLEAN:
            return bool(left) == bool(right)
        case _Kind.INTEGER:
            return int(cast("int", left)) == int(cast("int", right))
        case _Kind.FLOAT:
            return _same_float(float(cast("float", left)), float(cast("float", right)))
        case _Kind.TEXT:
            return str(left) == str(right)
        case _Kind.BINARY:
            return bytes(cast("bytes", left)) == bytes(cast("bytes", right))
        case _Kind.TIMESTAMP:
            return _timestamp_fields(cast("datetime.datetime", left)) == _timestamp_fields(
                cast("datetime.datetime", right)
            )
        case _Kind.DATE:
            return cast("datetime.date", left) == cast("datetime.date", right)
        case _Kind.TAGGED:
            left_tagged = cast("ruamel.yaml.comments.TaggedScalar", left)
            right_tagged = cast("ruamel.yaml.comments.TaggedScalar", right)
            same_tag = _tag(left_tagged) == _tag(right_tagged)
            return same_tag and left_tagged.value == right_tagged.value
        case _:
            return False


def _same_float(left: float, right: float) -> bool:
    if math.isnan(left) or math.isnan(right):
        return math.isnan(left) and math.isnan(right)
    return left == right and math.copysign(1.0, left) == math.copysign(1.0, right)


def _timestamp_fields(
    value: datetime.datetime,
) -> tuple[int, int, int, int, int, int, int, datetime.timedelta | None]:
    """A timestamp's date and time as written, and its offset from UTC (None for none)."""
    return (
        value.year,
        value.month,
        value.day,
        value.hour,
        value.minute,
        value.second,
        value.microsecond,
        value.utcoffset(),
    )


def _tag(value: object) -> str | None:
    """The tag ``value`` was read under, or None for none. ruamel's ``tag`` property gives a
    value it writes an empty tag, whose ``trval`` is None, so it is read here, not created."""
    tag = getattr(value, ruamel.yaml.tag.Tag.attrib, None)
    return None if tag is None else cast("ruamel.yaml.tag.Tag", tag).trval


def _members(kind: _Kind, value: object) -> list[object]:
    """The members of the list, pairs, pair, set or mapping ``value`` of ``kind``, in order: a
    mapping's key then value of each entry (``_entries``), each pair of pairs, every item of a
    tuple (a pair, or a key written as a list, which can have any length), a set's members, a
    list's items."""
    match kind:
        case _Kind.MAPPING | _Kind.ORDERED_MAPPING:
            mapping = cast("collections.abc.Mapping[object, object]", value)
            return [member for entry in _entries(mapping) for member in entry]
        case _:
            return list(cast("collections.abc.Iterable[object]", value))


def _entries(mapping: collections.abc.Mapping[object, object]) -> list[tuple[object, object]]:
    """The entries of ``mapping`` in the order a reader gets them. A mapping that holds a merge
    key (``<<``) gives its own entries, in order, then those it inherits: ruamel keeps an entry an
    edit adds to such a mapping after the inherited ones, and reads it back among its own. Any
    other mapping gives its entries in its order."""
    if not getattr(mapping, ruamel.yaml.comments.merge_attrib, None):
        return list(mapping.items())
    merging = cast("ruamel.yaml.comments.CommentedMap", mapping)
    own = list(merging.non_merged_items())
    # The mapping's own keys, matched as the mapping matches its keys
    own_keys = {key for key, _ in own}
    return own + [(key, item) for key, item in merging.items() if key not in own_keys]
