"""Tests for pivot.names — stage name display and the one resolution of target names."""

from __future__ import annotations

import pytest

from pivot import exceptions, names

# =============================================================================
# display_stage_name
# =============================================================================


def test_display_stage_name_strips_prefix() -> None:
    assert names.display_stage_name("horizon/train", "horizon") == "train"


def test_display_stage_name_no_strip_when_none() -> None:
    assert names.display_stage_name("horizon/train", None) == "horizon/train"


def test_display_stage_name_no_strip_when_different_prefix() -> None:
    assert names.display_stage_name("horizon/train", "other") == "horizon/train"


def test_display_stage_name_no_strip_partial_prefix() -> None:
    """Don't strip 'hor' from 'horizon/train' — must match full prefix."""
    assert names.display_stage_name("horizon/train", "hor") == "horizon/train"


def test_display_stage_name_bare_name_unchanged() -> None:
    """Stage without any slash is returned as-is."""
    assert names.display_stage_name("train", "horizon") == "train"


# =============================================================================
# resolve_target, resolve_targets
# =============================================================================

_STAGES = ("horizon/train", "horizon/eval", "lib/sub/part", "root/part", "root/shard")
_TEMPLATES = ("lib/sub/cut", "lib/sub/shard")
_INSTANCES = ("lib/sub/cut@a", "lib/sub/cut@b")


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        pytest.param("horizon/train", "horizon/train", id="qualified_stage"),
        pytest.param("train", "horizon/train", id="bare_stage"),
        pytest.param("sub/part", "lib/sub/part", id="partly_qualified_stage"),
        pytest.param("lib/sub/cut", "lib/sub/cut", id="qualified_mapped_stage"),
        pytest.param("cut", "lib/sub/cut", id="bare_mapped_stage"),
        pytest.param("lib/sub/cut@a", "lib/sub/cut@a", id="qualified_instance"),
        pytest.param("cut@a", "lib/sub/cut@a", id="bare_instance"),
        pytest.param("sub/cut@zz", "lib/sub/cut@zz", id="partly_qualified_instance"),
        pytest.param("part", None, id="two_stages"),
        pytest.param("shard", None, id="stage_and_mapped_stage"),
        pytest.param("missing", None, id="unknown"),
        pytest.param("ut@a", None, id="tail_not_after_a_slash"),
        pytest.param("cut@a.b/c", None, id="key_a_variant_name_refuses"),
    ],
)
@pytest.mark.parametrize("expanded", [(), _INSTANCES], ids=["not_expanded", "expanded"])
def test_resolve_target_names_one_stage_mapped_stage_or_instance(
    target: str, expected: str | None, expanded: tuple[str, ...]
) -> None:
    """A name, qualified or the part of one after a ``/``, names one stage, mapped stage or
    instance whether or not the mapped stage's instances are registered, and a name naming none
    or several names nothing."""
    stages = dict.fromkeys([*_STAGES, *expanded])
    assert names.resolve_target(target, stages, _TEMPLATES) == expected


def test_resolve_target_takes_a_whole_name_over_a_longer_one_it_ends() -> None:
    stages = dict.fromkeys(["train", "horizon/train"])
    assert names.resolve_target("train", stages, ()) == "train"


def test_resolve_targets_refuses_every_target_naming_nothing_or_several() -> None:
    with pytest.raises(exceptions.StageNotFoundError) as refused:
        names.resolve_targets(["train", "part", "missing"], dict.fromkeys(_STAGES), _TEMPLATES)
    message = refused.value.format_user_message()
    assert "part, missing" in message, message
    assert "train" not in message.splitlines()[0], message


def test_resolve_targets_suggests_the_same_whatever_was_expanded() -> None:
    """An instance an earlier expansion left registered is no suggestion, so a target that
    names nothing is refused with one message before and after an expansion."""
    messages = list[str]()
    for expanded in ((), _INSTANCES):
        stages = dict.fromkeys([*_STAGES, *expanded])
        with pytest.raises(exceptions.StageNotFoundError) as refused:
            names.resolve_targets(["lib/sub/cut@"], stages, _TEMPLATES)
        messages.append(refused.value.format_user_message())
    assert messages[0] == messages[1], messages
