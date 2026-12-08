from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib

_BOOLEAN_CONFIG = (
    b"core: {unsafe_fingerprinting: &a false}\nfoo: [*a, true]\nbar: {&b true: 1}\nbaz: &c true\n"
)
_CONTAINER_CONFIG = (
    b"foo: !!set {&a true: null, false: null}\n"
    b"bar: !!pairs [{&b true: &c false}, {k: *b}]\n"
    b"qux: !!omap [{&d true: 1}]\nquux: [{&e false: *e}]\n"
    b"remotes: {&f true: s3://good/y}\n"
)
_SCOPES = ["local", "global"]
_READS = [
    pytest.param("local", ("--local",), id="project-scoped"),
    pytest.param("local", (), id="project-merged"),
    pytest.param("global", ("--global",), id="global-scoped"),
    pytest.param("global", (), id="global-merged"),
]


def _helper_project(
    tmp_path: pathlib.Path, scope: str, before: bytes
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": b"", scope: before})
    return root, home, paths[scope]


@pytest.mark.parametrize("scope", _SCOPES)
@pytest.mark.parametrize(
    ("before", "expected"),
    [
        pytest.param(
            _BOOLEAN_CONFIG,
            "bar.True = 1 ({scope})\nbaz = True ({scope})\n"
            + "core.unsafe_fingerprinting = False ({scope})\nfoo = False, True ({scope})\n",
            id="scalars-and-aliases",
        ),
        pytest.param(
            _CONTAINER_CONFIG,
            "bar = (True, False), ('k', True) ({scope})\nfoo = {{True, False}} ({scope})\n"
            + "quux = {{False: False}} ({scope})\nqux.True = 1 ({scope})\n"
            + "remotes.True = s3://good/y ({scope})\n",
            id="sets-pairs-ordered-maps-and-remote-names",
        ),
        pytest.param(
            b"remotes: {origin: &a true}\n",
            "remotes.origin = True ({scope})\n",
            id="remote-value",
        ),
    ],
)
def test_config_list_displays_anchored_booleans_as_plain_booleans(
    tmp_path: pathlib.Path, scope: str, before: bytes, expected: str
) -> None:
    root, home, path = _helper_project(tmp_path, scope, before)

    proc = helpers.run_pivot(root, home, "config", "list", f"--{scope}")

    assert (proc.returncode, proc.stdout, proc.stderr) == (0, expected.format(scope=scope), "")
    assert path.read_bytes() == before


@pytest.mark.parametrize("scope", _SCOPES)
@pytest.mark.parametrize(
    ("before", "expected"),
    [
        pytest.param(
            _BOOLEAN_CONFIG,
            '{"core":{"unsafe_fingerprinting":false},"foo":[false,true],'
            + '"bar":{"true":1},"baz":true}',
            id="scalars-and-aliases",
        ),
        pytest.param(
            _CONTAINER_CONFIG,
            '{"foo":"{True, False}","bar":[["true",false],["k",true]],'
            + '"qux":{"true":1},"quux":[{"false":false}],"remotes":{"true":"s3://good/y"}}',
            id="sets-pairs-ordered-maps-and-remote-names",
        ),
        pytest.param(
            b"remotes: {origin: &a true}\n",
            '{"remotes":{"origin":true}}',
            id="remote-value",
        ),
        pytest.param(
            b"bar: {&b true: 1, 'true': 2}\n",
            '{"bar":{"true:1":1,"true":2}}',
            id="true-text-key-reserves-its-name",
        ),
        pytest.param(
            b"bar: {&b false: 1, 'false': 2}\n",
            '{"bar":{"false:1":1,"false":2}}',
            id="false-text-key-reserves-its-name",
        ),
        pytest.param(
            b"foo: [0, 1, false, true]\nbar: {0: zero, 1: one}\n",
            '{"foo":[0,1,false,true],"bar":{"0":"zero","1":"one"}}',
            id="integers-and-plain-booleans-unchanged",
        ),
    ],
)
def test_config_list_json_displays_anchored_booleans_as_json_booleans(
    tmp_path: pathlib.Path, scope: str, before: bytes, expected: str
) -> None:
    root, home, path = _helper_project(tmp_path, scope, before)

    proc = helpers.run_pivot(root, home, "config", "list", f"--{scope}", "--json")

    assert (proc.returncode, proc.stderr) == (0, ""), proc.stdout + proc.stderr
    actual = json.dumps(json.loads(proc.stdout), sort_keys=True, separators=(",", ":"))
    expected = json.dumps(json.loads(expected), sort_keys=True, separators=(",", ":"))
    assert actual == expected
    assert path.read_bytes() == before


@pytest.mark.parametrize(("scope", "scope_args"), _READS)
def test_config_get_displays_an_anchored_boolean_as_a_plain_boolean(
    tmp_path: pathlib.Path, scope: str, scope_args: tuple[str, ...]
) -> None:
    root, home, path = _helper_project(tmp_path, scope, _BOOLEAN_CONFIG)

    proc = helpers.run_pivot(root, home, "config", "get", *scope_args, "core.unsafe_fingerprinting")

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        0,
        f"core.unsafe_fingerprinting = False ({scope})\n",
        "",
    )
    assert path.read_bytes() == _BOOLEAN_CONFIG


@pytest.mark.parametrize(("scope", "scope_args"), _READS)
def test_config_get_json_displays_an_anchored_boolean_as_a_json_boolean(
    tmp_path: pathlib.Path, scope: str, scope_args: tuple[str, ...]
) -> None:
    root, home, path = _helper_project(tmp_path, scope, _BOOLEAN_CONFIG)

    proc = helpers.run_pivot(
        root, home, "config", "get", *scope_args, "--json", "core.unsafe_fingerprinting"
    )

    assert (proc.returncode, proc.stderr) == (0, ""), proc.stdout + proc.stderr
    assert json.loads(proc.stdout) == {
        "key": "core.unsafe_fingerprinting",
        "value": False,
        "source": scope,
    }
    assert json.loads(proc.stdout)["value"] is False
    assert path.read_bytes() == _BOOLEAN_CONFIG


@pytest.mark.parametrize("scope", _SCOPES)
def test_merged_config_list_keeps_the_models_boolean(tmp_path: pathlib.Path, scope: str) -> None:
    root, home, path = _helper_project(tmp_path, scope, _BOOLEAN_CONFIG)

    plain = helpers.run_pivot(root, home, "config", "list")
    encoded = helpers.run_pivot(root, home, "config", "list", "--json")

    assert (plain.returncode, plain.stderr) == (0, ""), plain.stdout + plain.stderr
    assert f"core.unsafe_fingerprinting = False ({scope})\n" in plain.stdout
    assert (encoded.returncode, encoded.stderr) == (0, ""), encoded.stdout + encoded.stderr
    assert json.loads(encoded.stdout)["core"]["unsafe_fingerprinting"] is False
    assert path.read_bytes() == _BOOLEAN_CONFIG


@pytest.mark.parametrize("scope", _SCOPES)
@pytest.mark.parametrize("command", [("status",), ("config", "list")], ids=["status", "list"])
@pytest.mark.parametrize(
    ("before", "unanchored", "clause"),
    [
        pytest.param(
            b"resources: {&a true: 1}\n",
            b"resources: {true: 1}\n",
            "True; expected Input should be a valid string",
            id="resource-key",
        ),
        pytest.param(
            b"remotes: {origin: &a true}\n",
            b"remotes: {origin: true}\n",
            "a boolean; expected Input should be a valid string",
            id="remote-value",
        ),
        pytest.param(
            b"remotes: {&a false: s3://good/x}\n",
            b"remotes: {false: s3://good/x}\n",
            "a boolean; expected Input should be a valid string",
            id="remote-name",
        ),
    ],
)
def test_merged_config_refuses_anchored_booleans_like_unanchored_booleans(
    tmp_path: pathlib.Path,
    scope: str,
    command: tuple[str, ...],
    before: bytes,
    unanchored: bytes,
    clause: str,
) -> None:
    root, home, path = _helper_project(tmp_path, scope, before)

    anchored = helpers.run_pivot(root, home, *command)
    assert path.read_bytes() == before
    path.write_bytes(unanchored)
    plain = helpers.run_pivot(root, home, *command)

    assert (anchored.returncode, anchored.stdout) == (1, ""), anchored.stderr
    assert (plain.returncode, plain.stdout) == (1, ""), plain.stderr
    assert clause in anchored.stderr
    assert anchored.stderr == plain.stderr


@pytest.mark.parametrize(
    ("scope", "scope_args"),
    [pytest.param("local", (), id="project"), pytest.param("global", ("--global",), id="global")],
)
def test_config_set_preserves_boolean_anchors_and_aliases_byte_for_byte(
    tmp_path: pathlib.Path, scope: str, scope_args: tuple[str, ...]
) -> None:
    root, home, path = _helper_project(tmp_path, scope, _BOOLEAN_CONFIG)

    proc = helpers.run_pivot(root, home, "config", "set", "cache.dir", "y", *scope_args)

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        0,
        f"Set cache.dir = y in {scope} config\n",
        "",
    )
    assert path.read_bytes() == _BOOLEAN_CONFIG + b"cache:\n  dir: y\n"
