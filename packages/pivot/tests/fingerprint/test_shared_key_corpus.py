from __future__ import annotations

import json
import pathlib
import sys
from typing import cast

import pytest
import xxhash
from tests import helpers
from tests.fingerprint import shared_key_corpus

_REPO = pathlib.Path(__file__).resolve().parents[4]
_SCRIPT = pathlib.Path(shared_key_corpus.__file__)
_PROJECTS = tuple(sorted(shared_key_corpus.expected_stages(_REPO)))


def _helper_command(root: pathlib.Path, home: pathlib.Path, *args: str) -> str:
    proc = helpers.run_cli(root, home, sys.executable, str(_SCRIPT), *args)
    helpers.ok(proc)
    return proc.stdout


def test_the_corpus_holds_every_project_and_stage(tmp_path: pathlib.Path) -> None:
    work = tmp_path / "projects"
    expected = shared_key_corpus.build(_REPO, work, helpers.PIVOT)
    assert set(expected) == set(shared_key_corpus._gen(_REPO).PROJECTS) | {
        "v0_11_3",
        "row7-closures",
        "row7-property",
        "row7-singledispatchmethod",
        "no-shared-key",
        "cached-helper",
        "extra-keyword-default",
        "owner-two-sites",
    }
    assert {path.name for path in work.iterdir() if path.is_dir()} == set(expected)
    for name, stages in expected.items():
        found = json.loads(
            _helper_command(work / name, tmp_path / "home", "capture", str(work / name), "cold")
        )
        assert sorted(found) == stages, name


@pytest.mark.parametrize("project", _PROJECTS, ids=_PROJECTS)
def test_corpus_manifests_agree_cold_warm_and_replayed(
    tmp_path: pathlib.Path, project: str
) -> None:
    work = tmp_path / "projects"
    expected = shared_key_corpus.build(_REPO, work, helpers.PIVOT, names={project})
    root = work / project
    home = tmp_path / "home"
    captures = [
        cast(
            "dict[str, dict[str, str]]",
            json.loads(_helper_command(root, home, "capture", str(root), mode)),
        )
        for mode in ("cold", "warm", "replay")
    ]
    twice = cast(
        "dict[str, list[dict[str, str]]]",
        json.loads(_helper_command(root, home, "twice", str(root))),
    )
    cold, warm, replay = captures
    assert sorted(cold) == expected[project]
    assert warm == cold
    assert replay == cold
    assert sorted(twice) == expected[project]
    for stage, manifests in twice.items():
        assert len(manifests) == 3, stage
        assert all(manifest == cold[stage] for manifest in manifests), stage
    expected_owners = dict[str, str]()
    owner_objects = (
        shared_key_corpus.OWNER_OBJECTS[project]
        if project in shared_key_corpus.OWNER_OBJECTS
        else {}
    )
    for key, expressions in owner_objects.items():
        digests = cast(
            "list[str]",
            json.loads(_helper_command(root, home, "digests", str(root), *expressions)),
        )
        expected_owners[key] = xxhash.xxh64(
            json.dumps(sorted(digests), separators=(",", ":")).encode()
        ).hexdigest()
    for capture in [*captures, {stage: m for stage, ms in twice.items() for m in ms}]:
        owners = {
            key: value
            for manifest in capture.values()
            for key, value in manifest.items()
            if key.startswith("owner:")
        }
        assert owners == expected_owners
        for manifest in capture.values():
            assert not any(key.startswith("values:") or ":values:" in key for key in manifest)
