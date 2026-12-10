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
# Keys written as sequences: an anchored boolean member, a False one beside an integer, and an
# integer beside an anchored boolean
_SEQUENCE_KEY_CONFIG = b"foo: {? [&a true, x] : 1, ? [&b false, 0] : 2, ? [1, &c true] : 3}\n"
_SEQUENCE_KEY_RESOURCES = b"resources: {? [&a true] : 1, ? [&b false, 0] : 2}\n"
# Keys written as mappings: an anchored boolean as a value, as a key, and as a False key beside an
# integer
_MAPPING_KEY_CONFIG = b"foo: {? {k: &a true} : 1, ? {&b true: x} : 2, ? {&c false: 0} : 3}\n"
_MAPPING_KEY_RESOURCES = b"resources: {? {k: &a true} : 1, ? {&b false: 0} : 2}\n"
# Keys written as mappings whose own key is written as a sequence, or as a mapping
_NESTED_SEQUENCE_KEY_CONFIG = b"foo: {? {? [&a true] : 1} : 2}\n"
_NESTED_MAPPING_KEY_CONFIG = b"foo: {? {? {k: &a true} : 1} : 2}\n"
# Remote names written as sequences: an anchored boolean member, and a False one beside integers;
# the same names unanchored; one whose shown text a text name holds; and one whose shown text
# the remote name rule hides
_SEQUENCE_KEY_REMOTES = (
    b"remotes: {? [&a true, x] : s3://good/y, ? [&b false, 0, 1] : s3://good/z}\n"
)
_UNANCHORED_SEQUENCE_KEY_REMOTES = (
    b"remotes: {? [true, x] : s3://good/y, ? [false, 0, 1] : s3://good/z}\n"
)
_SEQUENCE_KEY_REMOTE_BESIDE_ITS_TEXT = (
    b"remotes: {? [&a true, x] : s3://good/y, \"(True, 'x')\": s3://good/z}\n"
)
_SEQUENCE_KEY_REMOTE_HIDDEN = b"remotes: {? [&a true, 'u:pw@h'] : s3://good/y}\n"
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
        pytest.param(
            _SEQUENCE_KEY_CONFIG,
            "foo.(1, True) = 3 ({scope})\nfoo.(False, 0) = 2 ({scope})\n"
            + "foo.(True, 'x') = 1 ({scope})\n",
            id="sequence-key-members",
        ),
        pytest.param(
            _MAPPING_KEY_CONFIG,
            "foo.ordereddict({{'k': True}}) = 1 ({scope})\n"
            + "foo.ordereddict({{False: 0}}) = 3 ({scope})\n"
            + "foo.ordereddict({{True: 'x'}}) = 2 ({scope})\n",
            id="mapping-key-members",
        ),
        pytest.param(
            _NESTED_SEQUENCE_KEY_CONFIG,
            "foo.ordereddict({{(True,): 1}}) = 2 ({scope})\n",
            id="sequence-key-in-a-mapping-key",
        ),
        pytest.param(
            _NESTED_MAPPING_KEY_CONFIG,
            "foo.ordereddict({{ordereddict({{'k': True}}): 1}}) = 2 ({scope})\n",
            id="mapping-key-in-a-mapping-key",
        ),
        pytest.param(
            _SEQUENCE_KEY_REMOTES,
            "remotes.(True, 'x') = s3://good/y ({scope})\n"
            + "remotes.(False, 0, 1) = s3://good/z ({scope})\n",
            id="sequence-key-remote-names",
        ),
        pytest.param(
            _UNANCHORED_SEQUENCE_KEY_REMOTES,
            "remotes.(True, 'x') = s3://good/y ({scope})\n"
            + "remotes.(False, 0, 1) = s3://good/z ({scope})\n",
            id="unanchored-sequence-key-remote-names-unchanged",
        ),
        pytest.param(
            _SEQUENCE_KEY_REMOTE_BESIDE_ITS_TEXT,
            "remotes.(True, 'x') = s3://good/y ({scope})\n"
            + "remotes.(True, 'x') = s3://good/z ({scope})\n",
            id="sequence-key-remote-name-beside-its-text",
        ),
        pytest.param(
            _SEQUENCE_KEY_REMOTE_HIDDEN,
            "remotes.***:1 = s3://good/y ({scope})\n",
            id="sequence-key-remote-name-hidden",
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
        pytest.param(
            _SEQUENCE_KEY_CONFIG,
            '{"foo":{"(True, \'x\')":1,"(False, 0)":2,"(1, True)":3}}',
            id="sequence-key-members",
        ),
        pytest.param(
            _MAPPING_KEY_CONFIG,
            '{"foo":{"ordereddict({\'k\': True})":1,"ordereddict({True: \'x\'})":2,'
            + '"ordereddict({False: 0})":3}}',
            id="mapping-key-members",
        ),
        pytest.param(
            _NESTED_SEQUENCE_KEY_CONFIG,
            '{"foo":{"ordereddict({(True,): 1})":2}}',
            id="sequence-key-in-a-mapping-key",
        ),
        pytest.param(
            _NESTED_MAPPING_KEY_CONFIG,
            '{"foo":{"ordereddict({ordereddict({\'k\': True}): 1})":2}}',
            id="mapping-key-in-a-mapping-key",
        ),
        pytest.param(
            _SEQUENCE_KEY_REMOTES,
            '{"remotes":{"(True, \'x\')":"s3://good/y","(False, 0, 1)":"s3://good/z"}}',
            id="sequence-key-remote-names",
        ),
        pytest.param(
            _UNANCHORED_SEQUENCE_KEY_REMOTES,
            '{"remotes":{"(True, \'x\')":"s3://good/y","(False, 0, 1)":"s3://good/z"}}',
            id="unanchored-sequence-key-remote-names-unchanged",
        ),
        pytest.param(
            _SEQUENCE_KEY_REMOTE_BESIDE_ITS_TEXT,
            '{"remotes":{"(True, \'x\')":"s3://good/y","***:2":"s3://good/z"}}',
            id="sequence-key-remote-name-beside-its-text",
        ),
        pytest.param(
            _SEQUENCE_KEY_REMOTE_HIDDEN,
            '{"remotes":{"***:1":"s3://good/y"}}',
            id="sequence-key-remote-name-hidden",
        ),
    ],
)
def test_config_list_json_displays_anchored_booleans_as_json_booleans(
    tmp_path: pathlib.Path, scope: str, before: bytes, expected: str
) -> None:
    root, home, path = _helper_project(tmp_path, scope, before)

    proc = helpers.run_pivot(root, home, "config", "list", f"--{scope}", "--json")

    assert (proc.returncode, proc.stderr) == (0, ""), proc.stdout + proc.stderr
    actual_json = json.dumps(json.loads(proc.stdout), sort_keys=True, separators=(",", ":"))
    expected_json = json.dumps(json.loads(expected), sort_keys=True, separators=(",", ":"))
    assert actual_json == expected_json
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


@pytest.mark.parametrize(
    ("scope", "scope_args"),
    [
        pytest.param("local", ("--local",), id="project-scoped"),
        pytest.param("global", ("--global",), id="global-scoped"),
    ],
)
@pytest.mark.parametrize(
    ("before", "shown"),
    [
        pytest.param(_SEQUENCE_KEY_RESOURCES, "{(True,): 1, (False, 0): 2}", id="sequence-keys"),
        pytest.param(
            _MAPPING_KEY_RESOURCES,
            "{ordereddict({'k': True}): 1, ordereddict({False: 0}): 2}",
            id="mapping-keys",
        ),
    ],
)
def test_config_get_displays_anchored_booleans_in_complex_keys_as_plain_booleans(
    tmp_path: pathlib.Path, scope: str, scope_args: tuple[str, ...], before: bytes, shown: str
) -> None:
    root, home, path = _helper_project(tmp_path, scope, before)

    proc = helpers.run_pivot(root, home, "config", "get", *scope_args, "resources")

    assert (proc.returncode, proc.stdout, proc.stderr) == (
        0,
        f"resources = {shown} ({scope})\n",
        "",
    )
    assert path.read_bytes() == before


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
            _SEQUENCE_KEY_RESOURCES,
            b"resources: {? [true] : 1, ? [false, 0] : 2}\n",
            "(True,); expected Input should be a valid string",
            id="resource-sequence-keys",
        ),
        pytest.param(
            _MAPPING_KEY_RESOURCES,
            b"resources: {? {k: true} : 1, ? {false: 0} : 2}\n",
            "ordereddict({'k': True}); expected Input should be a valid string",
            id="resource-mapping-keys",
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
