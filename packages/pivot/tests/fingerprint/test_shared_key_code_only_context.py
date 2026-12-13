from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import pytest
from tests.fingerprint import test_shared_key_relations as relations

from pivot import api

if TYPE_CHECKING:
    import pathlib

_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")

_LABEL_LEAVES = b'def a(): return "a"\ndef b(): return "b"\ndef c(): return "c"\n'
_LABEL_FORWARDER = b"LEAF = None\n\ndef helper():\n    return LEAF()\n"


@pytest.mark.parametrize("container", ["set", "frozenset", "tuple"])
def test_code_only_label_context_preserves_value_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    container: str,
) -> None:
    leaves = relations._helper_modules(same_stat_project, monkeypatch, "labels", _LABEL_LEAVES, 1)[
        0
    ]
    labels = relations._helper_modules(
        same_stat_project, monkeypatch, "held_label", _LABEL_FORWARDER
    )
    values = relations._helper_modules(
        same_stat_project, monkeypatch, "held_value", relations._VALUE_SOURCE
    )
    members = relations._helper_modules(
        same_stat_project, monkeypatch, "held", relations._INTERMEDIATE_SOURCE
    )
    for name, label, value, member in zip("abc", labels, values, members, strict=True):
        monkeypatch.setattr(label, "LEAF", getattr(leaves, name))
        monkeypatch.setattr(member, "LABEL_FN", label.helper)
        monkeypatch.setattr(member, "VALUE_FN", value.helper)
    module, info = relations._helper_pipeline(same_stat_project, monkeypatch)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(
            module._helper_collect,
            relations._helper_container(container, [member.helper for member in members]),
        ),
    )
    relations._helper_values(values, (1, 2, 3), monkeypatch)
    assert info["func"]() == [("a", 1), ("b", 2), ("c", 3)]
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert not any(key.startswith("unreadable-source:") for key in before)
    assert "values:const:held_value.VALUE" in before

    relations._helper_values(values, (1, 3, 2), monkeypatch)
    assert info["func"]() == [("a", 1), ("b", 3), ("c", 2)]
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert before != after, "Code-only label context must distinguish the paired scalar values"
