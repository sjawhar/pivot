from __future__ import annotations

import ast
import collections.abc
import functools
import itertools
import json
import re
import subprocess
import textwrap
import traceback
from typing import TYPE_CHECKING, Any, cast

import click.testing
import pytest
import ruamel.yaml.comments

import conftest
from pivot import cli, config_files, exceptions, state_dir
from pivot.cli import completion
from pivot.config import round_trip
from pivot.remote import config as remote_config
from tests import helpers
from tests.cli import config_file_cases

if TYPE_CHECKING:
    import pathlib

# A reader's outcome: its exit status, stdout and stderr, each temporary path shown as `<tmp>`
type _Outcome = tuple[int, str, str]

# -----------------------------------------------------------------------------
# The counter of key hashes computed from their items
# -----------------------------------------------------------------------------


class _RepeatedKeyHash(BaseException):
    """A key object computed its hash from its items a second time. Not an ``Exception``, so no
    handler of Pivot's (``_ConfigConstructor.construct_object``, ``with_error_handling``,
    completion's), of click's or of the CLI runner's turns it into an outcome."""


class _KeyHashCounter:
    """Each computation of a mapping key's or list key's hash from its items, by the key's
    ``id()``: the second for one key is recorded in ``repeats`` (its class name and count) and
    raised as ``_RepeatedKeyHash``. The record also holds a repeat that ruamel's bare ``except:``
    clauses (``construct_unknown``, ``CommentedMap.get``) swallow."""

    _computations: dict[int, int]
    # Each counted key, so that no id is given to another object while the test runs
    _keys: list[object]
    repeats: list[tuple[str, int]]

    def __init__(self) -> None:
        self._computations = dict[int, int]()
        self._keys = list[object]()
        self.repeats = list[tuple[str, int]]()

    def computations(self, key: object) -> int:
        """How many times ``key`` computed its hash from its items."""
        return self._computations.get(id(key), 0)

    def count(self, key: object) -> None:
        """Count a computation of ``key``'s hash; record and raise the second and later."""
        computations = self.computations(key) + 1
        if computations == 1:
            self._keys.append(key)
        self._computations[id(key)] = computations
        if computations > 1:
            self.repeats.append((type(key).__name__, computations))
            raise _RepeatedKeyHash(f"{type(key).__name__} computed its hash {computations} times")


def _counted_hash(
    key: object, counter: _KeyHashCounter, original: collections.abc.Callable[[Any], int]
) -> int:
    """``original(key)``, the hash of ``key`` from its items, counted by ``counter``."""
    counter.count(key)
    return original(key)


@pytest.fixture
def key_hash_counter(monkeypatch: pytest.MonkeyPatch) -> _KeyHashCounter:
    """A ``_KeyHashCounter`` of every computation of a ``CommentedKeyMap``'s or
    ``CommentedKeySeq``'s hash from its items in this test: ruamel's own ``__hash__`` of
    ``CommentedKeyMap``, and the ``tuple.__hash__`` that ``CommentedKeySeq`` inherits, each
    counted, so a subclass that computes its hash through ``super().__hash__()`` is counted too."""
    counter = _KeyHashCounter()
    key_map = ruamel.yaml.comments.CommentedKeyMap
    monkeypatch.setattr(
        key_map, "__hash__", functools.partialmethod(_counted_hash, counter, key_map.__hash__)
    )
    monkeypatch.setattr(
        ruamel.yaml.comments.CommentedKeySeq,
        "__hash__",
        functools.partialmethod(_counted_hash, counter, tuple.__hash__),
    )
    return counter


# -----------------------------------------------------------------------------
# The files
# -----------------------------------------------------------------------------


def _row1(n: int) -> str:
    """Row 1: `k0: &k0 {flag: true}`, then `k<i>: &k<i> {? *k<i-1> : 1}` for i = 1 to ``n``, so
    the key of `k<n>` holds mapping keys ``n - 1`` deep, each an alias."""
    return "k0: &k0 {flag: true}\n" + "".join(
        f"k{i}: &k{i} {{? *k{i - 1} : 1}}\n" for i in range(1, n + 1)
    )


def _written_out_key(n: int, innermost: str = "{flag: true}") -> str:
    """``n`` flow mappings, each the key of the next, around ``innermost``, with no anchor."""
    return "{? " * n + innermost + " : 1}" * n


def _row2(n: int) -> str:
    """Row 2: row 1's `k<n>` written out under `k`, with no anchor."""
    return f"k: {_written_out_key(n)}\n"


def _row3(n: int) -> str:
    """Row 3: a mapping key nested ``n`` deep whose innermost key is the list key `[a, b]`."""
    return f"k: {_written_out_key(n + 1, '[a, b]')}\n"


def _row4b(n: int) -> str:
    """Row 4b: a list key holding row 2's mapping, which no list key can hold."""
    return f"k:\n  ? [{_written_out_key(n)}]\n  : 1\n"


def _p1_resources(n: int) -> str:
    """P1: row 2's mapping as a key of `resources`, which the model reads."""
    return f"resources:\n  ? {_written_out_key(n)}\n  : 1\n"


def _p1_remotes(n: int) -> str:
    """P1: row 2's mapping as a remote name, under `remotes`."""
    return f"remotes:\n  ? {_written_out_key(n)}\n  : s3://b/x\n"


def _p3(text: str) -> str:
    """P3: ``text`` with `cache.dir` and the remote `origin`, so that `config unset cache.dir`
    and `remove_remote("origin")` reach the comparison and the dump of their write."""
    return text + "cache:\n  dir: x\nremotes:\n  origin: s3://b/x\n"


def _chain_under(key: str, n: int) -> str:
    """Row 1's chain of ``n`` levels as the value of the top-level key ``key``: `k0` on line 2."""
    return f"{key}:\n" + textwrap.indent(_row1(n), "  ")


def _row14(layout: str, n: int) -> dict[str, str]:
    """Row 14's files of ``layout`` at depth ``n``, by scope."""
    deep_resource = f"resources:\n  ? *k{n}\n  : 1\n"
    deep_remote = f"remotes:\n  ? *k{n}\n  : s3://b/x\n"
    deep_top_level_key = f"? *k{n}\n: 1\n"
    match layout:
        case "a":
            return {"local": _row1(n)}
        case "a-prime":
            return {"global": _row1(n)}
        case "b":
            return {"local": _row1(n) + deep_resource}
        case "c":
            return {"local": _chain_under("x", n)}
        case "d":
            return {"local": _chain_under("x", n) + deep_top_level_key}
        case "d-list":
            # (d) with the chain's anchors as the items of a list under `x:`: a listing walks a
            # list's items only after it renders every top-level key, so it meets the top-level
            # deep key first
            items = "".join(f"- &k{i} {{? *k{i - 1} : 1}}\n" for i in range(1, n + 1))
            return {"local": "x:\n- &k0 {flag: true}\n" + items + deep_top_level_key}
        case "e":
            return {"local": _row1(n), "global": _row1(n)}
        case "g":
            return {"local": _chain_under("remotes", n) + f"  ? *k{n}\n  : s3://b/x\n"}
        case "h":
            return dict.fromkeys(("local", "global"), _chain_under("x", n) + deep_resource)
        case "i":
            return dict.fromkeys(("local", "global"), _chain_under("x", n) + deep_remote)
        case "j1":
            return {
                "local": _chain_under("y", n) + deep_top_level_key,
                "global": _chain_under("x", n) + deep_top_level_key,
            }
        case "j2":
            # Two top-level keys of equal hash, as `hash(-1) == hash(-2)`
            return {
                "local": _chain_under("y", n) + f"? {{? *k{n - 1} : -2}}\n: 1\n",
                "global": _chain_under("x", n) + f"? {{? *k{n - 1} : -1}}\n: 1\n",
            }
        case "k":
            # Row 1's chain as the first item of a list under `a.b.c`, the deep key as its second
            chain = textwrap.indent(_row1(n), "      ").removeprefix("      ")
            text = f"a:\n  b:\n    c:\n    - {chain}    - ? *k{n}\n      : 1\n"
            return dict.fromkeys(("local", "global"), text)
        case "l1":
            # Row 1's chain as the pairs of a `!!pairs` value under `a.b`
            pairs = textwrap.indent(_row1(n), "  - ")
            return dict.fromkeys(("local", "global"), f"a:\n  b: !!pairs\n{pairs}")
        case "l2":
            # `z: 1` before `p:`, so the plain listing, whose rows sort by their key, and the JSON
            # listing, in the file's order, show the two keys in two orders
            pairs = textwrap.indent(_row1(n), "- ")
            return dict.fromkeys(("local", "global"), f"z: 1\np: !!pairs\n{pairs}")
        case _:
            raise ValueError(layout)


def _key_repr(levels: int) -> str:
    """The text a row shows for row 1's `k<levels>` used as a key, which holds ``levels`` mapping
    keys, each shown as ruamel shows a mapping key, with no anchor."""
    return "ordereddict({" * levels + "ordereddict({'flag': True})" + ": 1})" * levels


def _row1_listing(n: int) -> str:
    """`config list --local` of row 1's file at depth ``n``: a row for each top-level key, in
    the order of their text (`k10` before `k2`)."""
    rows = [f"k{i}.{_key_repr(i - 1)} = 1 (local)\n" for i in range(1, n + 1)]
    return "".join(sorted(["k0.flag = True (local)\n", *rows]))


def _row1_json(n: int) -> collections.abc.Mapping[str, object]:
    """`config list --local --json` of row 1's file at depth ``n``, as a document."""
    return {"k0": {"flag": True}} | {f"k{i}": {_key_repr(i - 1): 1} for i in range(1, n + 1)}


def _with_origin(layout: str, files: collections.abc.Mapping[str, str]) -> dict[str, str]:
    """Row 14's ``files`` of ``layout`` with the remote `origin` in the project file, for
    `remove_remote("origin")` to remove: in the `remotes` block (g) and (i) end with."""
    entry = "remotes:\n  origin: s3://b/x\n"
    if layout in ("g", "i"):
        entry = "  origin: s3://b/x\n"
    return {**files, "local": files.get("local", "") + entry}


# P7: an empty mapping key, a key under a tag YAML does not define, a key holding a merge key and
# an ordered map as a key
_P7_FILES = {
    "p7-empty-key": "k: {? {} : 1}\n",
    "p7-tagged-key": "? !custom {a: 1}\n: 1\n",
    "p7-merge-inside-a-key": "base: &b {a: 1}\n? {<<: *b, c: 2}\n: 1\n",
    "p7-ordered-map-key": "? !!omap [{a: 1}]\n: 1\n",
}
# The files of rows 1 to 3, 4b and P1 at n = 2, then P7's, by name
_N2_FILES = {
    "row1-n2": _row1(2),
    "row2-n2": _row2(2),
    "row3-n2": _row3(2),
    "row4b-n2": _row4b(2),
    "p1-resources-n2": _p1_resources(2),
    "p1-remotes-n2": _p1_remotes(2),
    **_P7_FILES,
}
# Row 4a: a list key holding a mapping, which YAML cannot hash
_ROW4A = "k:\n  ? [{a: 1}]\n  : 1\n"
# Row 5: two mapping keys with equal items in one order in one mapping, written out, then as
# aliases of two anchors
_ROW5_FILES = {
    "in-one-mapping": "k:\n  ? {a: 1, b: 2}\n  : x\n  ? {a: 1, b: 2}\n  : y\n",
    "as-aliases-of-two-anchors": (
        "a: &a {a: 1, b: 2}\nb: &b {a: 1, b: 2}\nk:\n  ? *a\n  : x\n  ? *b\n  : y\n"
    ),
}
# Row 6: two mapping keys with equal items in two orders
_ROW6 = "k:\n  ? {a: 1, b: 2}\n  : x\n  ? {b: 2, a: 1}\n  : y\n"
# Row 7: files that hold no mapping key or list key, a mapping as the key of a pair included
_ROW7_FILES = {
    "timestamps": config_file_cases.TIMESTAMPS.decode(),
    "url-key-resources": config_file_cases.URL_KEY_RESOURCES.decode(),
    "shared-mapping": config_file_cases.SHARED_MAPPING.decode(),
    "tagged-keys-inside-a-value": config_file_cases.TAGGED_KEYS_INSIDE_A_VALUE.decode(),
    "pair-with-a-mapping-key": "foo: !!pairs\n- ? {k: v}\n  : 5\n",
    "ordered-map": "foo: !!omap\n- a: 1\n",
    "set": "foo: !!set {a, b}\n",
}
# P8: a block mapping key after a comment line
_P8 = "foo:\n  # before key\n  ? a: 1\n    b: 2\n  : x\n"
# P9: a mapping key holding a list, which cannot be hashed, in a flow mapping over two lines and
# in a block mapping
_P9_FILES = {
    "flow-mapping": "foo: {x: 1,\n  ? {a: [1]} : 1}\n",
    "block-mapping": "foo:\n  x: 1\n  ? {a: [1]}\n  : 1\n",
}


# -----------------------------------------------------------------------------
# The reader inventory of R1
# -----------------------------------------------------------------------------

# The arguments of `config set` and `config unset` that name the file of each scope
_WRITE_SCOPE_FLAGS = {"local": (), "global": ("--global",)}


def _cli_readers(scope: str) -> dict[str, tuple[str, ...]]:
    """Each `pivot` command of the reader inventory that reads the config file of ``scope``, by
    name: the readers of ``config_file_cases.config_readers`` (`config list` and `config get
    core.state_dir`, scoped and merged, plain and `--json`, and `status`), `config get
    resources`, scoped and merged, plain and `--json` when merged, `remote list`, and `config set
    cache.dir y` and `config unset cache.dir` in that scope."""
    resources = config_file_cases.config_readers(scope, "resources")
    return {
        **config_file_cases.config_readers(scope),
        "scoped-config-get-resources": resources["scoped-config-get"],
        "merged-config-get-resources": resources["merged-config-get"],
        "merged-config-get-resources-json": resources["merged-config-get-json"],
        "remote-list": ("remote", "list"),
        "config-set": ("config", "set", *_WRITE_SCOPE_FLAGS[scope], "cache.dir", "y"),
        "config-unset": ("config", "unset", *_WRITE_SCOPE_FLAGS[scope], "cache.dir"),
    }


def _helper_parse_project_file(root: pathlib.Path) -> object:
    """``config_files.parse_yaml`` of the text of the project file at ``root``, from `src`."""
    text = (root / ".pivot" / "config.yaml").read_text()
    return config_files.parse_yaml(text, "src", as_dict=False)


def _helper_add_remote(root: pathlib.Path) -> object:
    """Add the remote `backup` to the project file."""
    return remote_config.add_remote("backup", "s3://b/y")


def _helper_remove_remote(root: pathlib.Path) -> object:
    """Remove the remote `origin` from the project file."""
    return remote_config.remove_remote("origin")


def _helper_completed_config_keys(root: pathlib.Path) -> object:
    """The config keys shell completion offers, which it reads from both config files."""
    return list(completion._get_config_keys())


def _helper_state_dir_is_configured(root: pathlib.Path) -> object:
    """Whether the project file at ``root`` sets `core.state_dir`."""
    return state_dir.state_dir_is_configured(root)


# Each reader of the inventory that is a call of Pivot's library, by name
_LIBRARY_READERS: dict[str, collections.abc.Callable[[pathlib.Path], object]] = {
    "parse-yaml": _helper_parse_project_file,
    "add-remote": _helper_add_remote,
    "remove-remote": _helper_remove_remote,
    "completion": _helper_completed_config_keys,
    "state-dir-is-configured": _helper_state_dir_is_configured,
}
# Every reader of the inventory: the library's and the commands'. `pivot import <source>
# some/path` reads the config of a source repository, not of the project, and has cases of its own
_READERS = (*_LIBRARY_READERS, *_cli_readers("local"))
# The readers that write a config file
_WRITERS = ("config-set", "config-unset", "add-remote", "remove-remote")
# The readers of the project file alone: `parse_yaml` of its text (the same text in the global
# file parses the same) and `state_dir_is_configured`
_PROJECT_FILE_READERS = ("parse-yaml", "state-dir-is-configured")


def _scope_readers(scope: str) -> tuple[str, ...]:
    """The readers of the inventory that read the config file of ``scope``: every reader for the
    project file, and every reader but the project file's own for the global file."""
    match scope:
        case "local":
            return _READERS
        case "global":
            return tuple(reader for reader in _READERS if reader not in _PROJECT_FILE_READERS)
        case _:
            raise ValueError(scope)


def _helper_write_files(
    root: pathlib.Path, files: collections.abc.Mapping[str, str]
) -> dict[str, pathlib.Path]:
    """Write ``files``, by scope, as the project file of the project at ``root`` (`local`), the
    global file under ``HOME`` (`global`) and the config of the source repository of `pivot
    import` at `<root>/source` (`source`); the path of each scope's file."""
    paths = {
        "local": root / ".pivot" / "config.yaml",
        "global": config_files.get_global_config_path(),
        "source": root / "source" / ".pivot" / "config.yaml",
    }
    for scope, text in files.items():
        paths[scope].parent.mkdir(parents=True, exist_ok=True)
        paths[scope].write_text(text)
    return paths


def _helper_error_text(error: BaseException) -> str:
    """``error`` as its class name and words, then the class of its cause and of its context,
    when it has one."""
    text = f"{type(error).__name__}: {error}"
    if error.__cause__ is not None:
        text += f"\ncause: {type(error.__cause__).__name__}"
    if error.__context__ is not None:
        text += f"\ncontext: {type(error.__context__).__name__}"
    return text


def _helper_command(reader: str, scope: str, root: pathlib.Path) -> tuple[str, ...]:
    """The `pivot` arguments of the command ``reader`` on the file of ``scope``. For `pivot
    import`, the source repository at `<root>/source` is made first, holding its config file."""
    if reader != "pivot-import":
        return _cli_readers(scope)[reader]
    source = root / "source"
    conftest.init_git_repo(source)
    for args in (
        ("config", "uploadArchive.allowUnreachable", "true"),
        ("checkout", "-q", "-b", "main"),
        ("add", "."),
        ("commit", "-q", "-m", "source"),
    ):
        subprocess.run(["git", *args], cwd=source, check=True, capture_output=True)
    return ("import", str(source), "some/path")


def _helper_run(
    reader: str, scope: str, root: pathlib.Path, *, show_results: bool = True
) -> _Outcome:
    """The outcome of ``reader`` on the config file of ``scope`` in the project at ``root``, in
    this process: a command's exit status, stdout and stderr, which must end with no traceback;
    or a library call's return value as its ``repr()`` (empty without ``show_results``, for a
    value too deep to show), exit status 0, or the ``PivotError`` it raises
    (``_helper_error_text``), exit status 1. Each temporary path shows as `<tmp>`."""
    if reader in _LIBRARY_READERS:
        try:
            result = _LIBRARY_READERS[reader](root)
        except exceptions.PivotError as error:
            outcome = (1, "", _helper_error_text(error))
        else:
            outcome = (0, repr(result) if show_results else "", "")
    else:
        command = _helper_command(reader, scope, root)
        invoked = click.testing.CliRunner().invoke(cli.cli, list(command))
        assert invoked.exception is None or isinstance(invoked.exception, SystemExit), "".join(
            traceback.format_exception(invoked.exception)
        )
        outcome = (invoked.exit_code, invoked.stdout, invoked.stderr)
    exit_status, stdout, stderr = outcome
    return exit_status, _helper_placeholder(stdout, root), _helper_placeholder(stderr, root)


def _helper_placeholder(text: str, root: pathlib.Path) -> str:
    """``text`` with each temporary path under ``root`` shown as `<tmp>`."""
    return text.replace(str(root.resolve()), "<tmp>").replace(str(root), "<tmp>")


def _helper_held_types(document: object) -> list[str]:
    """The class of ``document`` and of each object it holds at any depth (each key and value of
    a mapping, each item of a list, tuple or set), by module and name, each once, sorted."""
    names = set[str]()
    seen = set[int]()
    pending = [document]
    while pending:
        held = pending.pop()
        if id(held) in seen:
            continue
        seen.add(id(held))
        names.add(f"{type(held).__module__}.{type(held).__qualname__}")
        if isinstance(held, collections.abc.Mapping):
            for key, value in cast("collections.abc.Mapping[object, object]", held).items():
                pending += [key, value]
        elif isinstance(held, (list, tuple, collections.abc.Set)):
            pending += cast("collections.abc.Iterable[object]", held)
    return sorted(names)


def _helper_refusal(outcome: _Outcome) -> tuple[str, int] | None:
    """The scope of the file and the line R4's refusal names, when ``outcome`` is that refusal
    alone: exit status 1, no stdout, and the one stderr line `Error: Invalid YAML in <file>:
    cannot build the value at line <n>`, for the project or the global file."""
    exit_status, stdout, stderr = outcome
    refused = _TOO_DEEP.fullmatch(stderr)
    if exit_status != 1 or stdout or refused is None or refused["file"] not in _SHOWN_FILES:
        return None
    return _SHOWN_FILES[refused["file"]], int(refused["line"])


def _helper_shown(outcome: _Outcome) -> str:
    """``outcome`` for a failure's message, each stream cut to its first 2,000 characters."""
    exit_status, stdout, stderr = outcome
    return f"exit {exit_status}, stdout {stdout[:2_000]!r}, stderr {stderr[:2_000]!r}"


def _helper_mapping_outcome(reader: str, outcome: _Outcome) -> _Outcome:
    """Compare mapping behavior, not successful global key/default inventories."""
    if outcome[0] == 0 and reader in (
        "completion",
        "merged-config-list",
        "merged-config-list-json",
    ):
        return outcome[0], "", outcome[2]
    return outcome


def _helper_p7_payload(reader: str, stdout: str, scope: str) -> object:
    """Check the reader's payload shape and authored setting without pinning defaults."""
    match reader:
        case "completion":
            parsed: object = ast.literal_eval(stdout)
            assert isinstance(parsed, list), "Completion must return a list of keys"
            keys = cast("list[object]", parsed)
            assert all(isinstance(key, str) and key for key in keys), keys
            assert "core.max_workers" in keys, keys
            assert len(keys) == len(set(cast("list[str]", keys))), "Duplicate completion keys"
            return keys
        case "merged-config-list-json":
            parsed_json: object = json.loads(stdout)
            assert isinstance(parsed_json, dict), "Config JSON must be an object"
            document = cast("dict[str, object]", parsed_json)
            core = document["core"]
            assert isinstance(core, dict), "Config JSON must have a core object"
            assert cast("dict[str, object]", core)["max_workers"] == 7, core
            return document
        case "merged-config-list":
            rows = dict[str, tuple[str, str]]()
            for line in stdout.splitlines():
                row = re.fullmatch(r"(\S+) = (.*) \((default|local|global)\)", line)
                assert row is not None, f"Malformed config row: {line!r}"
                assert row[1] not in rows, f"Duplicate config row: {row[1]}"
                rows[row[1]] = row[2], row[3]
            assert rows["core.max_workers"] == ("7", scope), rows
            return rows
        case _:
            raise ValueError(reader)


# R4's refusal, and the file of each scope as its words show it
_TOO_DEEP = re.compile(
    r"Error: Invalid YAML in (?P<file>\S+): cannot build the value at line (?P<line>\d+)\n"
)
_SHOWN_FILES = {
    "<tmp>/.pivot/config.yaml": "local",
    "<tmp>/home/.config/pivot/config.yaml": "global",
}


@pytest.fixture
def config_project(set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """The project at ``set_project_root``, the working directory, with ``HOME`` at `home`
    inside it, so the global config file shows as `<tmp>/home/.config/pivot/config.yaml`."""
    home = set_project_root / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(set_project_root)
    return set_project_root


# -----------------------------------------------------------------------------
# The base's outcomes
# -----------------------------------------------------------------------------
#
# Each table below holds what the base commit 5e3ce12b gives. Success stdout containing only
# global key/default inventories is omitted; the status and stderr still count.
# The original outputs were captured with
# `git archive 5e3ce12b packages/pivot/src | tar -x -C <new directory>`, then a
# script run by this checkout's `.venv/bin/python` under `prlimit --as=2147483648`, with
# `PYTHONPATH=<new directory>/packages/pivot/src`. The script refuses to run unless `pivot`
# imports from that directory, imports `conftest` for the suite's shell isolation, and runs this
# file's files and readers through `_helper_run`, each case in a new project as `config_project`
# makes one, `<tmp>` standing for its directory. Each table names the script's table that printed
# it. No file deeper than n = 13 ran at the base.

# Captured at the base as above (table `n2`, the outcomes its files share): the outcome of each
# reader whose run does not depend on the file's scope, on a file every reader reads to its end
_BASE_SCOPE_FREE: dict[str, _Outcome] = {
    "add-remote": (0, "None", ""),
    "remove-remote": (1, "", "RemoteNotFoundError: Remote 'origin' not found"),
    "completion": (0, "", ""),
    "merged-config-get": (0, "core.state_dir = .pivot (default)\n", ""),
    "merged-config-get-json": (
        0,
        '{"key": "core.state_dir", "value": ".pivot", "source": "default"}\n',
        "",
    ),
    "merged-config-list": (0, "", ""),
    "merged-config-list-json": (0, "", ""),
    "status": (
        0,
        "Pipeline Status\n  No stages registered\n\nTracked Files\n  No tracked files\n",
        "",
    ),
    "merged-config-get-resources": (0, "resources = {} (default)\n", ""),
    "merged-config-get-resources-json": (
        0,
        '{"key": "resources", "value": {}, "source": "default"}\n',
        "",
    ),
    "remote-list": (
        0,
        "No remotes configured.\nUse 'pivot config set remotes.<name> <url>' to add one.\n",
        "",
    ),
}
# The same, with each reader whose run depends on the file's scope, by scope
_BASE_SHARED: dict[str, dict[str, _Outcome]] = {
    "local": _BASE_SCOPE_FREE
    | {
        "state-dir-is-configured": (0, "False", ""),
        "scoped-config-get": (0, "core.state_dir = (not set) (local)\n", ""),
        "scoped-config-get-json": (
            0,
            '{"key": "core.state_dir", "value": null, "source": "local"}\n',
            "",
        ),
        "scoped-config-get-resources": (0, "resources = (not set) (local)\n", ""),
        "config-set": (0, "Set cache.dir = y in local config\n", ""),
        "config-unset": (0, "Key cache.dir not set in local config\n", ""),
    },
    "global": _BASE_SCOPE_FREE
    | {
        "scoped-config-get": (0, "core.state_dir = (not set) (global)\n", ""),
        "scoped-config-get-json": (
            0,
            '{"key": "core.state_dir", "value": null, "source": "global"}\n',
            "",
        ),
        "scoped-config-get-resources": (0, "resources = (not set) (global)\n", ""),
        "config-set": (0, "Set cache.dir = y in global config\n", ""),
        "config-unset": (0, "Key cache.dir not set in global config\n", ""),
    },
}
# Captured at the base as above (table `n2`): row 4b's refusal, by scope, which each command and
# each library call that reads the file gives (a library call through its `ConfigError`, from
# the parse's error)
_ROW4B_REFUSAL = {
    "local": "Invalid YAML in <tmp>/.pivot/config.yaml: cannot build the value at line 2",
    "global": (
        "Invalid YAML in <tmp>/home/.config/pivot/config.yaml: cannot build the value at line 2"
    ),
}
_BUILD_ERROR_CHAIN = "\ncause: _BuildError\ncontext: _BuildError"
# Captured at the base as above (table `n2`): the model's refusal of P1's key, by file and
# scope, which the readers of the merged model give
_P1_REFUSAL = {
    ("p1-resources-n2", "local"): (
        "Error: Invalid config resources in <tmp>/.pivot/config.yaml: "
        "ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1}); expected Input "
        "should be a valid string\n"
    ),
    ("p1-resources-n2", "global"): (
        "Error: Invalid config resources in <tmp>/home/.config/pivot/config.yaml: "
        "ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1}); expected Input "
        "should be a valid string\n"
    ),
    ("p1-remotes-n2", "local"): (
        "Error: Invalid config remotes in <tmp>/.pivot/config.yaml: a value of type "
        "CommentedKeyMap; expected Input should be a valid string\n"
    ),
    ("p1-remotes-n2", "global"): (
        "Error: Invalid config remotes in <tmp>/home/.config/pivot/config.yaml: a value "
        "of type CommentedKeyMap; expected Input should be a valid string\n"
    ),
}
# The readers that check the merged model
_MODEL_READERS = ("merged-config-list", "merged-config-list-json", "status", "remote-list")
# Captured at the base as above (table `n2`): each outcome of rows 1 to 3, 4b and P1 at n = 2
# and of P7's files that is not `_BASE_SHARED`'s, by file and scope
_BASE_N2: dict[tuple[str, str], dict[str, _Outcome]] = {
    ("row1-n2", "local"): {
        "parse-yaml": (
            0,
            (
                "{'k0': {'flag': True}, 'k1': {ordereddict({'flag': True}): 1}, 'k2': "
                "{ordereddict({ordereddict({'flag': True}): 1}): 1}}"
            ),
            "",
        ),
        "scoped-config-list": (
            0,
            (
                "k0.flag = True (local)\n"
                "k1.ordereddict({'flag': True}) = 1 (local)\n"
                "k2.ordereddict({ordereddict({'flag': True}): 1}) = 1 (local)\n"
            ),
            "",
        ),
        "scoped-config-list-json": (
            0,
            (
                "{\n"
                '  "k0": {\n'
                '    "flag": true\n'
                "  },\n"
                '  "k1": {\n'
                "    \"ordereddict({'flag': True})\": 1\n"
                "  },\n"
                '  "k2": {\n'
                "    \"ordereddict({ordereddict({'flag': True}): 1})\": 1\n"
                "  }\n"
                "}\n"
            ),
            "",
        ),
    },
    ("row1-n2", "global"): {
        "scoped-config-list": (
            0,
            (
                "k0.flag = True (global)\n"
                "k1.ordereddict({'flag': True}) = 1 (global)\n"
                "k2.ordereddict({ordereddict({'flag': True}): 1}) = 1 (global)\n"
            ),
            "",
        ),
        "scoped-config-list-json": (
            0,
            (
                "{\n"
                '  "k0": {\n'
                '    "flag": true\n'
                "  },\n"
                '  "k1": {\n'
                "    \"ordereddict({'flag': True})\": 1\n"
                "  },\n"
                '  "k2": {\n'
                "    \"ordereddict({ordereddict({'flag': True}): 1})\": 1\n"
                "  }\n"
                "}\n"
            ),
            "",
        ),
    },
    ("row2-n2", "local"): {
        "parse-yaml": (0, "{'k': {ordereddict({ordereddict({'flag': True}): 1}): 1}}", ""),
        "scoped-config-list": (
            0,
            "k.ordereddict({ordereddict({'flag': True}): 1}) = 1 (local)\n",
            "",
        ),
        "scoped-config-list-json": (
            0,
            '{\n  "k": {\n    "ordereddict({ordereddict({\'flag\': True}): 1})": 1\n  }\n}\n',
            "",
        ),
    },
    ("row2-n2", "global"): {
        "scoped-config-list": (
            0,
            "k.ordereddict({ordereddict({'flag': True}): 1}) = 1 (global)\n",
            "",
        ),
        "scoped-config-list-json": (
            0,
            '{\n  "k": {\n    "ordereddict({ordereddict({\'flag\': True}): 1})": 1\n  }\n}\n',
            "",
        ),
    },
    ("row3-n2", "local"): {
        "parse-yaml": (0, "{'k': {ordereddict({ordereddict({('a', 'b'): 1}): 1}): 1}}", ""),
        "scoped-config-list": (
            0,
            "k.ordereddict({ordereddict({('a', 'b'): 1}): 1}) = 1 (local)\n",
            "",
        ),
        "scoped-config-list-json": (
            0,
            "{\n  \"k\": {\n    \"ordereddict({ordereddict({('a', 'b'): 1}): 1})\": 1\n  }\n}\n",
            "",
        ),
    },
    ("row3-n2", "global"): {
        "scoped-config-list": (
            0,
            "k.ordereddict({ordereddict({('a', 'b'): 1}): 1}) = 1 (global)\n",
            "",
        ),
        "scoped-config-list-json": (
            0,
            "{\n  \"k\": {\n    \"ordereddict({ordereddict({('a', 'b'): 1}): 1})\": 1\n  }\n}\n",
            "",
        ),
    },
    ("row4b-n2", "local"): dict.fromkeys(
        _cli_readers("local"), (1, "", f"Error: {_ROW4B_REFUSAL['local']}\n")
    )
    | dict.fromkeys(
        ("add-remote", "remove-remote", "state-dir-is-configured"),
        (1, "", f"ConfigError: {_ROW4B_REFUSAL['local']}{_BUILD_ERROR_CHAIN}"),
    )
    | {
        "parse-yaml": (
            1,
            "",
            (
                "ConfigError: Invalid YAML in src: cannot build the value at line 2"
                f"{_BUILD_ERROR_CHAIN}"
            ),
        )
    },
    ("row4b-n2", "global"): dict.fromkeys(
        _cli_readers("global"), (1, "", f"Error: {_ROW4B_REFUSAL['global']}\n")
    )
    | {
        "remove-remote": (
            1,
            "",
            f"ConfigError: {_ROW4B_REFUSAL['global']}{_BUILD_ERROR_CHAIN}",
        )
    },
    ("p1-resources-n2", "local"): dict.fromkeys(
        _MODEL_READERS, (1, "", _P1_REFUSAL[("p1-resources-n2", "local")])
    )
    | {
        "parse-yaml": (
            0,
            "{'resources': {ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1}): 1}}",
            "",
        ),
        "scoped-config-list": (
            0,
            (
                "resources.ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1}) = 1 "
                "(local)\n"
            ),
            "",
        ),
        "scoped-config-list-json": (
            0,
            (
                "{\n"
                '  "resources": {\n'
                "    \"ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1})\": 1\n"
                "  }\n"
                "}\n"
            ),
            "",
        ),
        "scoped-config-get-resources": (
            0,
            (
                "resources = {ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1}): 1} "
                "(local)\n"
            ),
            "",
        ),
        "merged-config-get-resources": (
            0,
            (
                "resources = {ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1}): 1} "
                "(local)\n"
            ),
            "",
        ),
        "merged-config-get-resources-json": (
            0,
            (
                '{"key": "resources", "value": {"ordereddict({ordereddict({ordereddict({\'flag\': '
                'True}): 1}): 1})": 1}, "source": "local"}\n'
            ),
            "",
        ),
    },
    ("p1-resources-n2", "global"): dict.fromkeys(
        _MODEL_READERS, (1, "", _P1_REFUSAL[("p1-resources-n2", "global")])
    )
    | {
        "scoped-config-list": (
            0,
            (
                "resources.ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1}) = 1 "
                "(global)\n"
            ),
            "",
        ),
        "scoped-config-list-json": (
            0,
            (
                "{\n"
                '  "resources": {\n'
                "    \"ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1})\": 1\n"
                "  }\n"
                "}\n"
            ),
            "",
        ),
        "scoped-config-get-resources": (
            0,
            (
                "resources = {ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1}): 1} "
                "(global)\n"
            ),
            "",
        ),
        "merged-config-get-resources": (
            0,
            (
                "resources = {ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1}): 1} "
                "(global)\n"
            ),
            "",
        ),
        "merged-config-get-resources-json": (
            0,
            (
                '{"key": "resources", "value": {"ordereddict({ordereddict({ordereddict({\'flag\': '
                'True}): 1}): 1})": 1}, "source": "global"}\n'
            ),
            "",
        ),
    },
    ("p1-remotes-n2", "local"): dict.fromkeys(
        _MODEL_READERS, (1, "", _P1_REFUSAL[("p1-remotes-n2", "local")])
    )
    | {
        "parse-yaml": (
            0,
            (
                "{'remotes': {ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1}): "
                "'s3://b/x'}}"
            ),
            "",
        ),
        "scoped-config-list": (0, "remotes.***:1 = s3://b/x (local)\n", ""),
        "scoped-config-list-json": (
            0,
            '{\n  "remotes": {\n    "***:1": "s3://b/x"\n  }\n}\n',
            "",
        ),
    },
    ("p1-remotes-n2", "global"): dict.fromkeys(
        _MODEL_READERS, (1, "", _P1_REFUSAL[("p1-remotes-n2", "global")])
    )
    | {
        "scoped-config-list": (0, "remotes.***:1 = s3://b/x (global)\n", ""),
        "scoped-config-list-json": (
            0,
            '{\n  "remotes": {\n    "***:1": "s3://b/x"\n  }\n}\n',
            "",
        ),
    },
    ("p7-empty-key", "local"): {
        "parse-yaml": (0, "{'k': {ordereddict(): 1}}", ""),
        "scoped-config-list": (0, "k.ordereddict() = 1 (local)\n", ""),
        "scoped-config-list-json": (0, '{\n  "k": {\n    "ordereddict()": 1\n  }\n}\n', ""),
    },
    ("p7-empty-key", "global"): {
        "scoped-config-list": (0, "k.ordereddict() = 1 (global)\n", ""),
        "scoped-config-list-json": (0, '{\n  "k": {\n    "ordereddict()": 1\n  }\n}\n', ""),
    },
    ("p7-tagged-key", "local"): {
        "parse-yaml": (0, "{ordereddict({'a': 1}): 1}", ""),
        "scoped-config-list": (0, "ordereddict({'a': 1}) = 1 (local)\n", ""),
        "scoped-config-list-json": (0, "{\n  \"ordereddict({'a': 1})\": 1\n}\n", ""),
    },
    ("p7-tagged-key", "global"): {
        "scoped-config-list": (0, "ordereddict({'a': 1}) = 1 (global)\n", ""),
        "scoped-config-list-json": (0, "{\n  \"ordereddict({'a': 1})\": 1\n}\n", ""),
    },
    ("p7-merge-inside-a-key", "local"): {
        "parse-yaml": (0, "{'base': {'a': 1}, ordereddict({'c': 2, 'a': 1}): 1}", ""),
        "scoped-config-list": (
            0,
            "base.a = 1 (local)\nordereddict({'c': 2, 'a': 1}) = 1 (local)\n",
            "",
        ),
        "scoped-config-list-json": (
            0,
            '{\n  "base": {\n    "a": 1\n  },\n  "ordereddict({\'c\': 2, \'a\': 1})": 1\n}\n',
            "",
        ),
    },
    ("p7-merge-inside-a-key", "global"): {
        "scoped-config-list": (
            0,
            "base.a = 1 (global)\nordereddict({'c': 2, 'a': 1}) = 1 (global)\n",
            "",
        ),
        "scoped-config-list-json": (
            0,
            '{\n  "base": {\n    "a": 1\n  },\n  "ordereddict({\'c\': 2, \'a\': 1})": 1\n}\n',
            "",
        ),
    },
    ("p7-ordered-map-key", "local"): {
        "parse-yaml": (0, "{ordereddict({'a': 1}): 1}", ""),
        "scoped-config-list": (0, "ordereddict({'a': 1}) = 1 (local)\n", ""),
        "scoped-config-list-json": (0, "{\n  \"ordereddict({'a': 1})\": 1\n}\n", ""),
    },
    ("p7-ordered-map-key", "global"): {
        "scoped-config-list": (0, "ordereddict({'a': 1}) = 1 (global)\n", ""),
        "scoped-config-list-json": (0, "{\n  \"ordereddict({'a': 1})\": 1\n}\n", ""),
    },
}
# Captured at the base as above (table `n2`): `pivot import` of a source repository whose config
# is each of those files
_BASE_N2_IMPORT: dict[str, _Outcome] = {
    "row1-n2": (1, "", "Error: Remote config has no remotes\n"),
    "row2-n2": (1, "", "Error: Remote config has no remotes\n"),
    "row3-n2": (1, "", "Error: Remote config has no remotes\n"),
    "row4b-n2": (
        1,
        "",
        "Error: Invalid YAML in remote config: cannot build the value at line 2\n",
    ),
    "p1-resources-n2": (1, "", "Error: Remote config has no remotes\n"),
    "p1-remotes-n2": (
        1,
        "",
        "Using source remote: s3://b/x\nError: Remote repo has no .pivot/stages directory\n",
    ),
    "p7-empty-key": (1, "", "Error: Remote config has no remotes\n"),
    "p7-tagged-key": (1, "", "Error: Remote config has no remotes\n"),
    "p7-merge-inside-a-key": (1, "", "Error: Remote config has no remotes\n"),
    "p7-ordered-map-key": (1, "", "Error: Remote config has no remotes\n"),
}
# Rows 1 and 2 at n = 12, whose scoped listings the base reads in seconds
_N12_FILES = {"row1-n12": _row1(12), "row2-n12": _row2(12)}
# Captured at the base as above (table `n12-listings`): `config list --local`, plain and
# `--json`, of rows 1 and 2 at n = 12
_BASE_N12_LISTINGS: dict[tuple[str, str], _Outcome] = {
    ("row1-n12", "scoped-config-list"): (
        0,
        (
            "k0.flag = True (local)\n"
            "k1.ordereddict({'flag': True}) = 1 (local)\n"
            "k10.ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({"
            "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({'flag': "
            "True}): 1}): 1}): 1}): 1}): 1}): 1}): 1}): 1}): 1}) = 1 (local)\n"
            "k11.ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({"
            "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({"
            "ordereddict({'flag': True}): 1}): 1}): 1}): 1}): 1}): 1}): 1}): 1}): 1}): "
            "1}) = 1 (local)\n"
            "k12.ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({"
            "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({"
            "ordereddict({ordereddict({'flag': True}): 1}): 1}): 1}): 1}): 1}): 1}): 1}): "
            "1}): 1}): 1}): 1}) = 1 (local)\n"
            "k2.ordereddict({ordereddict({'flag': True}): 1}) = 1 (local)\n"
            "k3.ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1}) = 1 "
            "(local)\n"
            "k4.ordereddict({ordereddict({ordereddict({ordereddict({'flag': True}): 1}): "
            "1}): 1}) = 1 (local)\n"
            "k5.ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({'flag': "
            "True}): 1}): 1}): 1}): 1}) = 1 (local)\n"
            "k6.ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({"
            "ordereddict({'flag': True}): 1}): 1}): 1}): 1}): 1}) = 1 (local)\n"
            "k7.ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({"
            "ordereddict({ordereddict({'flag': True}): 1}): 1}): 1}): 1}): 1}): 1}) = 1 "
            "(local)\n"
            "k8.ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({"
            "ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1}): 1}): 1}): "
            "1}): 1}): 1}) = 1 (local)\n"
            "k9.ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({"
            "ordereddict({ordereddict({ordereddict({ordereddict({'flag': True}): 1}): "
            "1}): 1}): 1}): 1}): 1}): 1}): 1}) = 1 (local)\n"
        ),
        "",
    ),
    ("row1-n12", "scoped-config-list-json"): (
        0,
        (
            "{\n"
            '  "k0": {\n'
            '    "flag": true\n'
            "  },\n"
            '  "k1": {\n'
            "    \"ordereddict({'flag': True})\": 1\n"
            "  },\n"
            '  "k2": {\n'
            "    \"ordereddict({ordereddict({'flag': True}): 1})\": 1\n"
            "  },\n"
            '  "k3": {\n'
            "    \"ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1})\": 1\n"
            "  },\n"
            '  "k4": {\n'
            "    \"ordereddict({ordereddict({ordereddict({ordereddict({'flag': True}): "
            '1}): 1}): 1})": 1\n'
            "  },\n"
            '  "k5": {\n'
            '    "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({'
            "'flag': True}): 1}): 1}): 1}): 1})\": 1\n"
            "  },\n"
            '  "k6": {\n'
            '    "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({'
            "ordereddict({'flag': True}): 1}): 1}): 1}): 1}): 1})\": 1\n"
            "  },\n"
            '  "k7": {\n'
            '    "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({'
            "ordereddict({ordereddict({'flag': True}): 1}): 1}): 1}): 1}): 1}): 1})\": "
            "1\n"
            "  },\n"
            '  "k8": {\n'
            '    "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({'
            "ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1}): 1}): 1}): "
            '1}): 1}): 1})": 1\n'
            "  },\n"
            '  "k9": {\n'
            '    "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({'
            "ordereddict({ordereddict({ordereddict({ordereddict({'flag': True}): 1}): "
            '1}): 1}): 1}): 1}): 1}): 1}): 1})": 1\n'
            "  },\n"
            '  "k10": {\n'
            '    "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({'
            "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({'flag': "
            'True}): 1}): 1}): 1}): 1}): 1}): 1}): 1}): 1}): 1})": 1\n'
            "  },\n"
            '  "k11": {\n'
            '    "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({'
            "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({"
            "ordereddict({'flag': True}): 1}): 1}): 1}): 1}): 1}): 1}): 1}): 1}): 1}): "
            '1})": 1\n'
            "  },\n"
            '  "k12": {\n'
            '    "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({'
            "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({"
            "ordereddict({ordereddict({'flag': True}): 1}): 1}): 1}): 1}): 1}): 1}): 1}): "
            '1}): 1}): 1}): 1})": 1\n'
            "  }\n"
            "}\n"
        ),
        "",
    ),
    ("row2-n12", "scoped-config-list"): (
        0,
        (
            "k.ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({"
            "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({"
            "ordereddict({ordereddict({'flag': True}): 1}): 1}): 1}): 1}): 1}): 1}): 1}): "
            "1}): 1}): 1}): 1}) = 1 (local)\n"
        ),
        "",
    ),
    ("row2-n12", "scoped-config-list-json"): (
        0,
        (
            "{\n"
            '  "k": {\n'
            '    "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({'
            "ordereddict({ordereddict({ordereddict({ordereddict({ordereddict({"
            "ordereddict({ordereddict({'flag': True}): 1}): 1}): 1}): 1}): 1}): 1}): 1}): "
            '1}): 1}): 1}): 1})": 1\n'
            "  }\n"
            "}\n"
        ),
        "",
    ),
}
# Captured at the base as above (tables `p3-n12-row1` to `p3-n12-row3`): the text each of P3's
# writes at n = 12 gives the file's keys, which it writes in flow style, by row
_BASE_P3_N12_KEYS = {
    "row1": (
        "k0: {flag: true}\n"
        "k1: {{flag: true}: 1}\n"
        "k2: {{{flag: true}: 1}: 1}\n"
        "k3: {{{{flag: true}: 1}: 1}: 1}\n"
        "k4: {{{{{flag: true}: 1}: 1}: 1}: 1}\n"
        "k5: {{{{{{flag: true}: 1}: 1}: 1}: 1}: 1}\n"
        "k6: {{{{{{{flag: true}: 1}: 1}: 1}: 1}: 1}: 1}\n"
        "k7: {{{{{{{{flag: true}: 1}: 1}: 1}: 1}: 1}: 1}: 1}\n"
        "k8: {{{{{{{{{flag: true}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}\n"
        "k9: {{{{{{{{{{flag: true}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}\n"
        "k10: {{{{{{{{{{{flag: true}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}\n"
        "k11: {{{{{{{{{{{{flag: true}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}\n"
        "k12: {{{{{{{{{{{{{flag: true}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}\n"
    ),
    "row2": "k: {{{{{{{{{{{{{flag: true}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}\n",
    "row3": "k: {{{{{{{{{{{{{[a, b]: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}: 1}\n",
}
# The same: each write's outcome, and the text it leaves after the keys, the same for each row
_BASE_P3_N12_WRITES: dict[str, tuple[_Outcome, str]] = {
    "config-set": (
        (0, "Set cache.dir = y in local config\n", ""),
        "cache:\n  dir: y\nremotes:\n  origin: s3://b/x\n",
    ),
    "config-unset": (
        (0, "Removed cache.dir from local config\n", ""),
        "remotes:\n  origin: s3://b/x\n",
    ),
    "add-remote": (
        (0, "None", ""),
        "cache:\n  dir: x\nremotes:\n  origin: s3://b/x\n  backup: s3://b/y\n",
    ),
    "remove-remote": ((0, "None", ""), "cache:\n  dir: x\n"),
}
_CANNOT_WRITE = (
    "Cannot write <tmp>/.pivot/config.yaml without changing what it means; the file is unchanged"
)
_CANNOT_WRITE_OUTCOMES: dict[str, _Outcome] = {
    "config-set": (1, "", f"Error: {_CANNOT_WRITE}\n"),
    "config-unset": (1, "", f"Error: {_CANNOT_WRITE}\n"),
    "add-remote": (1, "", f"ConfigError: {_CANNOT_WRITE}"),
    "remove-remote": (1, "", f"ConfigError: {_CANNOT_WRITE}"),
}
# Captured at the base as above (table `row14-n2`): `config get core.state_dir` and `config get
# resources`, scoped and merged, of row 14's files at n = 2 where they are not
# `_BASE_SHARED`'s, by layout and by scope or `merged`
_ROW14_N2_RESOURCE = "{ordereddict({ordereddict({ordereddict({'flag': True}): 1}): 1}): 1}"
_BASE_ROW14_N2_GETS: dict[str, dict[tuple[str, str], _Outcome]] = {
    "a": {},
    "a-prime": {},
    "b": {
        ("local", "scoped-config-get-resources"): (
            0,
            f"resources = {_ROW14_N2_RESOURCE} (local)\n",
            "",
        ),
        ("merged", "merged-config-get-resources"): (
            0,
            f"resources = {_ROW14_N2_RESOURCE} (local)\n",
            "",
        ),
    },
    "c": {},
    "d": {},
    "d-list": {},
    "e": {},
    "g": {},
    "h": {
        ("local", "scoped-config-get-resources"): (
            0,
            f"resources = {_ROW14_N2_RESOURCE} (local)\n",
            "",
        ),
        ("global", "scoped-config-get-resources"): (
            0,
            f"resources = {_ROW14_N2_RESOURCE} (global)\n",
            "",
        ),
    },
    "i": {},
    "j1": {},
    "j2": {},
    "k": {},
    "l1": {},
    "l2": {},
}
# Captured at the base as above (table `small`): rows 4a, 5 and 6 through `parse_yaml` and
# `config list --local`
_BASE_ROW4A: dict[str, _Outcome] = {
    "parse-yaml": (
        1,
        "",
        f"ConfigError: Invalid YAML in src: cannot build the value at line 2{_BUILD_ERROR_CHAIN}",
    ),
    "scoped-config-list": (
        1,
        "",
        "Error: Invalid YAML in <tmp>/.pivot/config.yaml: cannot build the value at line 2\n",
    ),
}
_BASE_ROW5: dict[tuple[str, str], _Outcome] = {
    ("in-one-mapping", "parse-yaml"): (
        1,
        "",
        (
            "ConfigError: Invalid YAML in src: duplicate key (a mapping) at lines 2 and 4\n"
            "cause: _DuplicateKeyError\n"
            "context: _DuplicateKeyError"
        ),
    ),
    ("in-one-mapping", "scoped-config-list"): (
        1,
        "",
        (
            "Error: Invalid YAML in <tmp>/.pivot/config.yaml: duplicate key (a mapping) at lines 2 "
            "and 4\n"
        ),
    ),
    ("as-aliases-of-two-anchors", "parse-yaml"): (
        1,
        "",
        (
            "ConfigError: Invalid YAML in src: duplicate key (a mapping) at lines 1 and 2\n"
            "cause: _DuplicateKeyError\n"
            "context: _DuplicateKeyError"
        ),
    ),
    ("as-aliases-of-two-anchors", "scoped-config-list"): (
        1,
        "",
        (
            "Error: Invalid YAML in <tmp>/.pivot/config.yaml: duplicate key (a mapping) at lines 1 "
            "and 2\n"
        ),
    ),
}
_BASE_ROW6: dict[str, _Outcome] = {
    "parse-yaml": (
        0,
        "{'k': {ordereddict({'a': 1, 'b': 2}): 'x', ordereddict({'b': 2, 'a': 1}): 'y'}}",
        "",
    ),
    "scoped-config-list": (
        0,
        (
            "k.ordereddict({'a': 1, 'b': 2}) = x (local)\n"
            "k.ordereddict({'b': 2, 'a': 1}) = y (local)\n"
        ),
        "",
    ),
}
# Captured at the base as above (table `row7`): row 7's files through `parse_yaml` and `config
# list --local`, plain and `--json`, and the class of each object `parse_yaml`'s document holds
_BASE_ROW7: dict[str, tuple[dict[str, _Outcome], list[str]]] = {
    "timestamps": (
        {
            "parse-yaml": (
                0,
                (
                    "{'remotes': {'a': TimeStamp(2026, 1, 1, 0, 0, "
                    "tzinfo=datetime.timezone(datetime.timedelta(0), 'Z'))}, 'foo': "
                    "TimeStamp(2026, 1, 1, 0, 0, tzinfo=datetime.timezone(datetime.timedelta(0), "
                    "'Z'))}"
                ),
                "",
            ),
            "scoped-config-list": (
                0,
                (
                    "foo = 2026-01-01T00:00:00+00:00 (local)\n"
                    "remotes.a = 2026-01-01T00:00:00+00:00 (local)\n"
                ),
                "",
            ),
            "scoped-config-list-json": (
                0,
                (
                    "{\n"
                    '  "remotes": {\n'
                    '    "a": "2026-01-01T00:00:00+00:00"\n'
                    "  },\n"
                    '  "foo": "2026-01-01T00:00:00+00:00"\n'
                    "}\n"
                ),
                "",
            ),
        },
        ["builtins.str", "ruamel.yaml.comments.CommentedMap", "ruamel.yaml.timestamp.TimeStamp"],
    ),
    "url-key-resources": (
        {
            "parse-yaml": (0, "{'resources': {'https://someuser@h': 1}}", ""),
            "scoped-config-list": (0, "resources.https://*** = 1 (local)\n", ""),
            "scoped-config-list-json": (
                0,
                '{\n  "resources": {\n    "https://***": 1\n  }\n}\n',
                "",
            ),
        },
        ["builtins.int", "builtins.str", "ruamel.yaml.comments.CommentedMap"],
    ),
    "shared-mapping": (
        {
            "parse-yaml": (0, "{'d': {'a': 1}, 'x': {'a': 1}, 'y': {'a': 1}}", ""),
            "scoped-config-list": (0, "d.a = 1 (local)\nx.a = 1 (local)\ny.a = 1 (local)\n", ""),
            "scoped-config-list-json": (
                0,
                (
                    "{\n"
                    '  "d": {\n'
                    '    "a": 1\n'
                    "  },\n"
                    '  "x": {\n'
                    '    "a": 1\n'
                    "  },\n"
                    '  "y": {\n'
                    '    "a": 1\n'
                    "  }\n"
                    "}\n"
                ),
                "",
            ),
        },
        ["builtins.int", "builtins.str", "ruamel.yaml.comments.CommentedMap"],
    ),
    "tagged-keys-inside-a-value": (
        {
            "parse-yaml": (
                0,
                (
                    "{'resources': {'inner': [set(odict_keys([TaggedScalar(value='s3://u:SEC "
                    "RET@b/x', style=\"'\", tag=Tag('!custom'))]))], 'b': "
                    "[{TaggedScalar(value='s3://u:SEC RET@b/y', style=\"'\", "
                    "tag=Tag('!custom')): 1}]}}"
                ),
                "",
            ),
            "scoped-config-list": (
                0,
                "resources.b = {'s3://***': 1} (local)\nresources.inner = {'s3://***'} (local)\n",
                "",
            ),
            "scoped-config-list-json": (
                0,
                (
                    "{\n"
                    '  "resources": {\n'
                    '    "inner": [\n'
                    "      \"{'s3://***'}\"\n"
                    "    ],\n"
                    '    "b": [\n'
                    "      {\n"
                    '        "s3://***": 1\n'
                    "      }\n"
                    "    ]\n"
                    "  }\n"
                    "}\n"
                ),
                "",
            ),
        },
        [
            "builtins.int",
            "builtins.str",
            "ruamel.yaml.comments.CommentedMap",
            "ruamel.yaml.comments.CommentedSeq",
            "ruamel.yaml.comments.CommentedSet",
            "ruamel.yaml.comments.TaggedScalar",
        ],
    ),
    "pair-with-a-mapping-key": (
        {
            "parse-yaml": (0, "{'foo': [({'k': 'v'}, 5)]}", ""),
            "scoped-config-list": (0, "foo = ({'k': 'v'}, 5) (local)\n", ""),
            "scoped-config-list-json": (
                0,
                "{\n  \"foo\": [\n    [\n      \"{'k': 'v'}\",\n      5\n    ]\n  ]\n}\n",
                "",
            ),
        },
        [
            "builtins.int",
            "builtins.str",
            "builtins.tuple",
            "pivot.config_files.Pairs",
            "ruamel.yaml.comments.CommentedMap",
        ],
    ),
    "ordered-map": (
        {
            "parse-yaml": (0, "{'foo': {'a': 1}}", ""),
            "scoped-config-list": (0, "foo.a = 1 (local)\n", ""),
            "scoped-config-list-json": (0, '{\n  "foo": {\n    "a": 1\n  }\n}\n', ""),
        },
        [
            "builtins.int",
            "builtins.str",
            "ruamel.yaml.comments.CommentedMap",
            "ruamel.yaml.comments.CommentedOrderedMap",
        ],
    ),
    "set": (
        {
            "parse-yaml": (0, "{'foo': set(odict_keys(['a', 'b']))}", ""),
            "scoped-config-list": (0, "foo = {'a', 'b'} (local)\n", ""),
            "scoped-config-list-json": (0, "{\n  \"foo\": \"{'a', 'b'}\"\n}\n", ""),
        },
        ["builtins.str", "ruamel.yaml.comments.CommentedMap", "ruamel.yaml.comments.CommentedSet"],
    ),
}
# Captured at the base as above (table `writes`): row 9's `config set cache.dir y` then `config
# unset cache.dir`, by scope, and P8's `config set cache.dir y`: each command's outcome and the
# file's text after it
_ROW9_N2_DUMPED = "k0: {flag: true}\nk1: {{flag: true}: 1}\nk2: {{{flag: true}: 1}: 1}\n"
_BASE_WRITES: dict[str, tuple[dict[str, str], str, list[tuple[str, _Outcome, str]]]] = {
    "row9-local": (
        {"local": _row1(2)},
        "local",
        [
            (
                "config-set",
                (0, "Set cache.dir = y in local config\n", ""),
                _ROW9_N2_DUMPED + "cache:\n  dir: y\n",
            ),
            ("config-unset", (0, "Removed cache.dir from local config\n", ""), _ROW9_N2_DUMPED),
        ],
    ),
    "row9-global": (
        {"global": _row1(2)},
        "global",
        [
            (
                "config-set",
                (0, "Set cache.dir = y in global config\n", ""),
                _ROW9_N2_DUMPED + "cache:\n  dir: y\n",
            ),
            ("config-unset", (0, "Removed cache.dir from global config\n", ""), _ROW9_N2_DUMPED),
        ],
    ),
    "p8-comment-and-block-key": (
        {"local": _P8},
        "local",
        [
            (
                "config-set",
                (0, "Set cache.dir = y in local config\n", ""),
                "foo:\n  # before key\n  ? a: 1\n    b: 2\n  : x\ncache:\n  dir: y\n",
            )
        ],
    ),
}
# Captured at the base as above (table `p9`): `parse_yaml`'s refusal of P9's files
_BASE_P9 = {
    "flow-mapping": "Invalid YAML in src: cannot build the value at line 1",
    "block-mapping": "Invalid YAML in src: cannot build the value at line 2",
}

# -----------------------------------------------------------------------------
# The cases of each test
# -----------------------------------------------------------------------------

# Each file of a counted row (rows 1, 2, 3, 4b and P1) by its row, with the depths it runs at
_COUNTED_FILES: dict[str, tuple[collections.abc.Callable[[int], str], tuple[int, ...]]] = {
    "row1": (_row1, (1, 12, 30)),
    "row2": (_row2, (1, 12, 30)),
    "row3": (_row3, (12, 30)),
    "row4b": (_row4b, (12, 30)),
    "p1-resources": (_p1_resources, (12, 30)),
    "p1-remotes": (_p1_remotes, (12, 30)),
}
# The part of an outcome a counted row compares with the base's at n = 2: the whole outcome, or
# its exit status alone where the base's shows a mapping key (`ordereddict(`), whose text grows
# with the depth
_WHOLE_OUTCOME = slice(None)
_EXIT_STATUS = slice(1)


def _inventory_params() -> list[Any]:
    """The inventory test's cases: each reader but the writers and `pivot import` (row 10) on
    each file of rows 1 to 3, 4b and P1 (P4 and P5 among them), in each scope it reads; then the
    writers on P3's files at n = 12."""
    params = list[Any]()
    for row, (builder, depths) in _COUNTED_FILES.items():
        for n, scope in itertools.product(depths, ("local", "global")):
            base = _BASE_SHARED[scope] | _BASE_N2[(f"{row}-n2", scope)]
            files = {scope: builder(n)}
            for reader in (r for r in _scope_readers(scope) if r not in _WRITERS):
                expected = base[reader]
                compared = (
                    _EXIT_STATUS if "ordereddict(" in expected[1] + expected[2] else _WHOLE_OUTCOME
                )
                params.append(
                    pytest.param(
                        files,
                        scope,
                        reader,
                        expected,
                        compared,
                        files,
                        id=f"{row}-n{n}-{scope}-{reader}",
                    )
                )
    for row in ("row1", "row2", "row3"):
        builder = _COUNTED_FILES[row][0]
        at_12 = {"local": _p3(builder(12))}
        for reader in _WRITERS:
            outcome, rest = _BASE_P3_N12_WRITES[reader]
            params.append(
                pytest.param(
                    at_12,
                    "local",
                    reader,
                    outcome,
                    _WHOLE_OUTCOME,
                    {"local": _BASE_P3_N12_KEYS[row] + rest},
                    id=f"p3-{row}-n12-local-{reader}",
                )
            )
    return params


def _p3_n30_params() -> list[Any]:
    """The writers on P3's files of rows 1 to 3 at n = 30, whose keys are too long for ruamel's
    line width."""
    return [
        pytest.param(row, reader, id=f"p3-{row}-n30-local-{reader}")
        for row in ("row1", "row2", "row3")
        for reader in _WRITERS
    ]


def _base_output_params() -> list[Any]:
    """The base-output test's cases: each reader on each file of rows 1 to 3, 4b and P1 at n = 2
    and of P7, in each scope it reads, `pivot import` of each as a source config, and the scoped
    listings of rows 1 and 2 at n = 12."""
    params = list[Any]()
    for (layout, scope), outcomes in _BASE_N2.items():
        expected = _BASE_SHARED[scope] | outcomes
        files = {scope: _N2_FILES[layout]}
        params += [
            pytest.param(files, scope, reader, expected[reader], id=f"{layout}-{scope}-{reader}")
            for reader in _scope_readers(scope)
            if not (
                reader in ("completion", "merged-config-list", "merged-config-list-json")
                and expected[reader][0] == 0
            )
        ]
    params += [
        pytest.param(
            {"source": _N2_FILES[layout]},
            "source",
            "pivot-import",
            outcome,
            id=f"{layout}-source-pivot-import",
        )
        for layout, outcome in _BASE_N2_IMPORT.items()
    ]
    params += [
        pytest.param(
            {"local": _N12_FILES[layout]}, "local", reader, outcome, id=f"{layout}-local-{reader}"
        )
        for (layout, reader), outcome in _BASE_N12_LISTINGS.items()
    ]
    return params


# Row 14's depth, its layouts, and those whose scoped listings and merged readers it asserts
_DEPTH = 1000
_ROW14_LAYOUTS = (
    "a",
    "a-prime",
    "b",
    "c",
    "d",
    "d-list",
    "e",
    "g",
    "h",
    "i",
    "j1",
    "j2",
    "k",
    "l1",
    "l2",
)
_ROW14_LISTED = ("a", "a-prime", "b", "c", "d", "d-list", "e", "g", "k", "l1", "l2")
_ROW14_MERGED = ("a", "a-prime", "b", "e", "h", "i", "j1", "j2")
# The one line each scoped listing names, by layout, where row 14 asserts one (any line of the
# file elsewhere): line 2, where the deep key's top-level value starts in (c)'s chain under `x`
# and in (g)'s under `remotes`
_ROW14_LISTING_LINES = {
    "c": {"scoped-config-list": 2, "scoped-config-list-json": 2},
    "g": {"scoped-config-list": 2, "scoped-config-list-json": 2},
}
# Each scoped listing of (k), (l1) and (l2), by layout and by scope and reader. One displayed
# value holds the whole chain and each deep key: the list under `a.b.c`, or the `!!pairs` value
# under `a.b` or `p`. Through keys it shows in full, it holds a mapping of the chain more than
# once, so it shows by its kind. Plain rows sort by their key; JSON entries keep the file's order
_ROW14_KIND_LISTINGS: dict[str, dict[tuple[str, str], _Outcome]] = {
    "k": {
        ("local", "scoped-config-list"): (0, "a.b.c = a list (local)\n", ""),
        ("local", "scoped-config-list-json"): (
            0,
            '{\n  "a": {\n    "b": {\n      "c": "a list"\n    }\n  }\n}\n',
            "",
        ),
        ("global", "scoped-config-list"): (0, "a.b.c = a list (global)\n", ""),
        ("global", "scoped-config-list-json"): (
            0,
            '{\n  "a": {\n    "b": {\n      "c": "a list"\n    }\n  }\n}\n',
            "",
        ),
    },
    "l1": {
        ("local", "scoped-config-list"): (0, "a.b = a list (local)\n", ""),
        ("local", "scoped-config-list-json"): (0, '{\n  "a": {\n    "b": "a list"\n  }\n}\n', ""),
        ("global", "scoped-config-list"): (0, "a.b = a list (global)\n", ""),
        ("global", "scoped-config-list-json"): (0, '{\n  "a": {\n    "b": "a list"\n  }\n}\n', ""),
    },
    "l2": {
        ("local", "scoped-config-list"): (0, "p = a list (local)\nz = 1 (local)\n", ""),
        ("local", "scoped-config-list-json"): (0, '{\n  "z": 1,\n  "p": "a list"\n}\n', ""),
        ("global", "scoped-config-list"): (0, "p = a list (global)\nz = 1 (global)\n", ""),
        ("global", "scoped-config-list-json"): (0, '{\n  "z": 1,\n  "p": "a list"\n}\n', ""),
    },
}
_MERGED_LISTINGS = ("merged-config-list", "merged-config-list-json")
# The line where the project file's `resources:` or `remotes:` value starts in (h) and (i): the
# `x:` chain's lines, then the field's key, then its value
_ROW14_FIELD_LINE = _chain_under("x", _DEPTH).count("\n") + 2
# Merged `config get resources` on (h), which refuses as (h)'s merged listings do
_ROW14_GET_AT_FIELD = ("h", "merged-config-get-resources")

type _Refusals = frozenset[tuple[str, int]]


def _lines(files: collections.abc.Mapping[str, str], scope: str) -> _Refusals:
    """Each line of the file of ``scope`` in ``files``, as a refusal names it."""
    return frozenset((scope, line) for line in range(1, files[scope].count("\n") + 1))


def _row14_merged(
    layout: str, files: collections.abc.Mapping[str, str], reader: str
) -> tuple[tuple[_Outcome, ...], _Refusals]:
    """The outcomes row 14 accepts from the merged reader ``reader`` on its files of
    ``layout``: the base's at n = 2 where one file holds keys the model ignores; else R4's
    refusal naming the project file, at the line where its `resources:` or `remotes:` value
    starts for the merged listings of (h) and (i) (W4), at any of its lines otherwise."""
    match layout:
        case "a" | "a-prime":
            return (_BASE_SCOPE_FREE[reader],), frozenset()
        case "h" | "i" if reader in _MERGED_LISTINGS:
            return (), frozenset({("local", _ROW14_FIELD_LINE)})
        case _:
            return (), _lines(files, "local")


def _row14_listing(
    layout: str, files: collections.abc.Mapping[str, str], reader: str, scope: str
) -> tuple[tuple[_Outcome, ...], _Refusals]:
    if layout in _ROW14_KIND_LISTINGS:
        return (_ROW14_KIND_LISTINGS[layout][(scope, reader)],), frozenset()
    if layout in _ROW14_LISTING_LINES:
        return (), frozenset({(scope, _ROW14_LISTING_LINES[layout][reader])})
    return (), _lines(files, scope)


def _row14_cases() -> list[tuple[str, dict[str, str], str, str, tuple[_Outcome, ...], _Refusals]]:
    """Row 14's cases: (layout, files, reader, scope, the outcomes it accepts, the refusals it
    accepts, by file and line), and (c)'s scoped listings with its file as the global file."""
    cases = list[tuple[str, dict[str, str], str, str, tuple[_Outcome, ...], _Refusals]]()
    for layout in _ROW14_LAYOUTS:
        files = _row14(layout, _DEPTH)
        first = next(iter(files))
        any_line = frozenset[tuple[str, int]]().union(*(_lines(files, scope) for scope in files))
        gets = _BASE_ROW14_N2_GETS[layout]
        for scope in files:
            if layout in _ROW14_LISTED:
                for reader in ("scoped-config-list", "scoped-config-list-json"):
                    listing = _row14_listing(layout, files, reader, scope)
                    cases.append((layout, files, reader, scope, *listing))
            for reader in ("scoped-config-get", "scoped-config-get-resources"):
                normal = gets.get((scope, reader), _BASE_SHARED[scope][reader])
                cases.append((layout, files, reader, scope, (normal,), any_line))
        if layout in _ROW14_MERGED:
            for reader in _MODEL_READERS:
                cases.append((layout, files, reader, first, *_row14_merged(layout, files, reader)))
        for reader in ("merged-config-get", "merged-config-get-resources"):
            if (layout, reader) == _ROW14_GET_AT_FIELD:
                at_field = frozenset({("local", _ROW14_FIELD_LINE)})
                cases.append((layout, files, reader, first, (), at_field))
            else:
                normal = gets.get(("merged", reader), _BASE_SCOPE_FREE[reader])
                cases.append((layout, files, reader, first, (normal,), any_line))
    # (c)'s file as the global file alone: its scoped listings refuse there at the same line
    global_c = {"global": _row14("c", _DEPTH)["local"]}
    for reader in ("scoped-config-list", "scoped-config-list-json"):
        listing = _row14_listing("c", global_c, reader, "global")
        cases.append(("c", global_c, reader, "global", *listing))
    return cases


_ROW14_CASES = _row14_cases()


def _r4_params() -> list[Any]:
    """The R4 test's cases: each reader of the inventory on each file of row 14 that row 14's test
    leaves out, a reader whose run does not depend on the scope once, `remove_remote` with the
    remote `origin` in the project file, and `pivot import` of (a) and (g) as a source config."""
    asserted = {(layout, reader, scope) for layout, _, reader, scope, _, _ in _ROW14_CASES}
    params = list[Any]()
    for layout in _ROW14_LAYOUTS:
        files = _row14(layout, _DEPTH)
        first = next(iter(files))
        for scope in files:
            for reader in _scope_readers(scope):
                if (layout, reader, scope) in asserted or (
                    reader in _BASE_SCOPE_FREE and scope != first
                ):
                    continue
                read = _with_origin(layout, files) if reader == "remove-remote" else files
                params.append(
                    pytest.param(read, reader, scope, id=f"row14-{layout}-n1000-{scope}-{reader}")
                )
    params += [
        pytest.param(
            {"source": _row14(layout, _DEPTH)["local"]},
            "pivot-import",
            "source",
            id=f"row14-{layout}-n1000-source-pivot-import",
        )
        for layout in ("a", "g")
    ]
    return params


# Row 15's file: row 1's chain at n = 1000 and a block `cache:` holding `dir: x`
_ROW15 = _row1(_DEPTH) + "cache:\n  dir: x\n"
# Row 4a's file and row 4b's at n = 2, 12 and 30
_ROW4_FILES = {
    "row4a": _ROW4A,
    "row4b-n2": _row4b(2),
    "row4b-n12": _row4b(12),
    "row4b-n30": _row4b(30),
}

# -----------------------------------------------------------------------------
# The counter
# -----------------------------------------------------------------------------


def test_the_counter_records_each_computation_of_a_key_hash_from_its_items(
    key_hash_counter: _KeyHashCounter,
) -> None:
    """The counter raises at the second computation of a ``CommentedKeyMap``'s and a
    ``CommentedKeySeq``'s hash from its items and records each; a mapping key and a list key that
    ``parse_yaml`` builds compute their hash once, through ruamel's own ``__hash__``, however
    often they are hashed after the parse, and add nothing to the record."""
    mapping_key = ruamel.yaml.comments.CommentedKeyMap({"a": 1})
    list_key = ruamel.yaml.comments.CommentedKeySeq((1, 2))
    for key in (mapping_key, list_key):
        hash(key)
        with pytest.raises(_RepeatedKeyHash):
            hash(key)
    repeats = [("CommentedKeyMap", 2), ("CommentedKeySeq", 2)]
    assert key_hash_counter.repeats == repeats

    document = config_files.parse_yaml("k: {? {a: 1} : 1, ? [a, b] : 2}\n", "src", as_dict=False)
    parsed = list(document["k"])
    for key in parsed:
        hash(key)
        hash(key)

    assert [type(key).__name__ for key in parsed] == ["CommentedKeyMap", "CommentedKeySeq"]
    assert [key_hash_counter.computations(key) for key in parsed] == [1, 1]
    assert key_hash_counter.repeats == repeats


# -----------------------------------------------------------------------------
# R1: each key object computes its hash from its items at most once
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("files", "scope", "reader", "expected", "compared", "after"), _inventory_params()
)
def test_each_config_reader_computes_each_key_hash_from_its_items_once(
    config_project: pathlib.Path,
    key_hash_counter: _KeyHashCounter,
    files: dict[str, str],
    scope: str,
    reader: str,
    expected: _Outcome,
    compared: slice[Any, Any, Any],
    after: dict[str, str],
) -> None:
    """Each reader of the inventory, in this process, computes the hash of each mapping key and
    list key of the file from its items at most once: rows 1 to 3 (mapping keys 1, 12 or 30 deep,
    through aliases or written out, around a list key in row 3), row 4b (a list key holding
    them), P1 (them as a resource's or a remote's name), P4 (completion) and P5
    (`state_dir_is_configured`), each ending as the base ends at n = 2 (in full where that
    outcome shows no key, else in its exit status) and writing nothing; and P3's writes at
    n = 12, which give the base's outcome and bytes."""
    paths = _helper_write_files(config_project, files)

    outcome = _helper_run(reader, scope, config_project)

    assert key_hash_counter.repeats == [], key_hash_counter.repeats
    assert _helper_mapping_outcome(reader, outcome)[compared] == expected[compared], _helper_shown(
        outcome
    )
    assert {scope: paths[scope].read_text() for scope in after} == after


@pytest.mark.parametrize(("row", "reader"), _p3_n30_params())
def test_a_write_beside_keys_30_deep_hashes_each_once_and_keeps_what_they_mean(
    config_project: pathlib.Path, key_hash_counter: _KeyHashCounter, row: str, reader: str
) -> None:
    """P3's writes on rows 1 to 3 at n = 30, whose keys do not fit on one line, compute the hash
    of each mapping key and list key from their items at most once, give the outcome the base
    gives at n = 12, and leave a file that reads as the keys of the file before the write, then
    the text the base writes after them at n = 12: the keys keep what they mean and the write
    makes its own edit, in whatever text it writes the keys."""
    keys = _COUNTED_FILES[row][0](30)
    _helper_write_files(config_project, {"local": _p3(keys)})
    outcome, rest = _BASE_P3_N12_WRITES[reader]

    got = _helper_run(reader, "local", config_project)

    assert key_hash_counter.repeats == [], key_hash_counter.repeats
    assert got == outcome, _helper_shown(got)
    written = _helper_parse_project_file(config_project)
    intended = config_files.parse_yaml(keys + rest, "src", as_dict=False)
    assert round_trip.same_meaning(written, intended), "The write changed what the file means"


@pytest.mark.parametrize("n", [pytest.param(n, id=f"row10-n{n}") for n in (2, 12, 30)])
def test_pivot_import_reads_a_source_config_holding_nested_mapping_keys(
    config_project: pathlib.Path, key_hash_counter: _KeyHashCounter, n: int
) -> None:
    """Row 10: `pivot import <source> some/path` of a source repository (branch `main`, one
    commit, archives of any commit allowed) whose config holds row 2's key 2, 12 or 30 deep
    reads that config, computing each key object's hash from its items at most once, and fails
    as the base fails at n = 2: `Error: Remote config has no remotes`, exit 1."""
    _helper_write_files(config_project, {"source": _row2(n)})

    outcome = _helper_run("pivot-import", "source", config_project)

    assert key_hash_counter.repeats == [], key_hash_counter.repeats
    assert outcome == _BASE_N2_IMPORT["row2-n2"], _helper_shown(outcome)


# -----------------------------------------------------------------------------
# R2: everything else stays as at the base
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(("files", "scope", "reader", "expected"), _base_output_params())
def test_each_config_reader_prints_what_the_base_prints_for_mapping_keys(
    config_project: pathlib.Path,
    files: dict[str, str],
    scope: str,
    reader: str,
    expected: _Outcome,
) -> None:
    """Rows 8, P2 and P7: readers preserve authored mapping output and refusals byte for byte.

    R1 covers counted-row inventories; P7 compares them with a simple control config.
    Scoped/get output, source-config imports and mapping-key serialization remain compared
    on rows 1 to 3, 4b, P1 and P7 at n = 2 and scoped rows 1 and 2 at n = 12."""
    _helper_write_files(config_project, files)

    outcome = _helper_run(reader, scope, config_project)

    assert outcome == expected, _helper_shown(outcome)


@pytest.mark.parametrize("text", _P7_FILES.values(), ids=list(_P7_FILES))
@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize("reader", ["completion", "merged-config-list", "merged-config-list-json"])
def test_p7_unknown_mapping_keys_preserve_merged_reader_payloads(
    config_project: pathlib.Path, text: str, scope: str, reader: str
) -> None:
    """P7's ignored mapping keys leave valid completion/config payloads and the file unchanged."""
    control_text = "core:\n  max_workers: 7\n"
    path = _helper_write_files(config_project, {scope: control_text})[scope]
    control = _helper_run(reader, scope, config_project)
    assert (control[0], control[2]) == (0, ""), _helper_shown(control)
    expected = _helper_p7_payload(reader, control[1], scope)
    assert path.read_text() == control_text, "The control read rewrote config"
    path.write_text(text + control_text)

    outcome = _helper_run(reader, scope, config_project)

    assert (outcome[0], outcome[2]) == (0, ""), _helper_shown(outcome)
    assert _helper_p7_payload(reader, outcome[1], scope) == expected, _helper_shown(outcome)
    assert path.read_text() == text + control_text, "The P7 read rewrote config"


def test_a_parsed_key_hashes_and_equals_as_ruamels_own_key() -> None:
    """P6: a mapping key, a list key and a mapping key holding a mapping key with an anchored
    boolean, as ``parse_yaml`` builds them, hash and compare equal as ruamel's own key built from
    the same items does, show ruamel's class names, and are instances of ruamel's classes."""
    document = config_files.parse_yaml(
        "k: {? {a: 1} : 1, ? [a, b] : 2, ? {? {b: &t true} : 1} : 3}\n", "src", as_dict=False
    )
    mapping_key, list_key, nested_key = list(document["k"])

    for key in (mapping_key, nested_key):
        built = ruamel.yaml.comments.CommentedKeyMap(key)
        assert hash(key) == hash(built), key
        assert key == built, key
    assert hash(list_key) == hash(tuple(list_key))
    assert list_key == ("a", "b")
    names = [type(key).__name__ for key in (mapping_key, list_key, nested_key)]
    assert names == ["CommentedKeyMap", "CommentedKeySeq", "CommentedKeyMap"]
    assert isinstance(mapping_key, ruamel.yaml.comments.CommentedKeyMap)
    assert isinstance(list_key, ruamel.yaml.comments.CommentedKeySeq)
    assert isinstance(nested_key, ruamel.yaml.comments.CommentedKeyMap)


@pytest.mark.parametrize(
    ("text", "reader", "expected"),
    [
        pytest.param(_ROW5_FILES[layout], reader, outcome, id=f"row5-{layout}-{reader}")
        for (layout, reader), outcome in _BASE_ROW5.items()
    ],
)
def test_two_keys_with_equal_items_in_one_order_are_one_key_held_twice(
    config_project: pathlib.Path, text: str, reader: str, expected: _Outcome
) -> None:
    """Row 5: two mapping keys of one mapping with equal items in one order, written out or as
    aliases of two anchors, are one key held twice, which `parse_yaml` and `config list --local`
    refuse as the base does: `duplicate key (a mapping) at lines <a> and <b>`, exit 1."""
    _helper_write_files(config_project, {"local": text})

    assert _helper_run(reader, "local", config_project) == expected


@pytest.mark.parametrize(
    ("reader", "expected"),
    [pytest.param(reader, outcome, id=f"row6-{reader}") for reader, outcome in _BASE_ROW6.items()],
)
def test_two_keys_with_equal_items_in_two_orders_are_two_keys(
    config_project: pathlib.Path, reader: str, expected: _Outcome
) -> None:
    """Row 6: two mapping keys with equal items in two orders are two keys, kept in file order by
    `parse_yaml` and listed by `config list --local` as the base lists them, exit 0."""
    _helper_write_files(config_project, {"local": _ROW6})

    assert _helper_run(reader, "local", config_project) == expected


@pytest.mark.parametrize("reader", ["parse-yaml", "scoped-config-list"])
@pytest.mark.parametrize(
    "text", [pytest.param(text, id=layout) for layout, text in _ROW4_FILES.items()]
)
def test_a_list_key_that_holds_a_mapping_cannot_be_built(
    config_project: pathlib.Path, text: str, reader: str
) -> None:
    """Rows 4a and 4b: a list key that holds a mapping, `{a: 1}` or row 2's key 2, 12 or 30 deep,
    is refused by `parse_yaml` and `config list --local` as the base refuses row 4a: `cannot
    build the value at line 2`, exit 1."""
    _helper_write_files(config_project, {"local": text})

    assert _helper_run(reader, "local", config_project) == _BASE_ROW4A[reader]


@pytest.mark.parametrize(
    ("text", "outcomes", "held"),
    [
        pytest.param(_ROW7_FILES[layout], outcomes, held, id=f"row7-{layout}")
        for layout, (outcomes, held) in _BASE_ROW7.items()
    ],
)
def test_a_config_without_key_objects_reads_as_at_the_base(
    config_project: pathlib.Path,
    text: str,
    outcomes: dict[str, _Outcome],
    held: list[str],
) -> None:
    """Row 7: a file with no mapping key or list key (timestamps, a URL key, a shared mapping,
    tagged keys inside a value, a pair whose key is a mapping, an ordered map, a set) reads as at
    the base through `parse_yaml` and `config list --local`, plain and `--json`, and the document
    holds objects of the base's classes alone: no new key class, the pair's key a
    ``CommentedMap``."""
    _helper_write_files(config_project, {"local": text})

    got = {reader: _helper_run(reader, "local", config_project) for reader in outcomes}

    assert got == outcomes
    assert _helper_held_types(config_files.parse_yaml(text, "src", as_dict=False)) == held


@pytest.mark.parametrize(
    ("files", "scope", "steps"),
    [pytest.param(*case, id=name) for name, case in _BASE_WRITES.items()],
)
def test_config_set_and_unset_write_the_bytes_the_base_writes(
    config_project: pathlib.Path,
    files: dict[str, str],
    scope: str,
    steps: list[tuple[str, _Outcome, str]],
) -> None:
    """Rows 9 and P8: `config set cache.dir y`, then `config unset cache.dir`, on row 1's file at
    n = 2 in each scope, and `config set cache.dir y` on a block mapping key after a comment line,
    each print what the base prints and leave the bytes the base leaves (the base writes each
    mapping key in flow style, its anchors dropped, and keeps the comment and the block key)."""
    paths = _helper_write_files(config_project, files)

    for reader, outcome, text in steps:
        assert _helper_run(reader, scope, config_project) == outcome, reader
        assert paths[scope].read_text() == text, reader


@pytest.mark.parametrize(
    ("text", "words"),
    [
        pytest.param(_P9_FILES[layout], words, id=f"p9-{layout}")
        for layout, words in _BASE_P9.items()
    ],
)
def test_an_unhashable_key_names_the_line_the_base_names(text: str, words: str) -> None:
    """P9: a mapping key holding a list, whose hash fails, is refused by `parse_yaml` at the
    line the base names: the mapping's line in a flow mapping, the key's in a block mapping."""
    with pytest.raises(exceptions.ConfigError) as raised:
        config_files.parse_yaml(text, "src", as_dict=False)

    assert str(raised.value) == words


@pytest.mark.parametrize(
    ("text", "reader", "expected"),
    [
        pytest.param(
            _row2(120),
            "parse-yaml",
            (0, f"{{'k': {{{_key_repr(119)}: 1}}}}", ""),
            id="p10-row2-n120-parse-yaml",
        ),
        pytest.param(
            _row2(120),
            "scoped-config-list",
            (0, f"k.{_key_repr(119)} = 1 (local)\n", ""),
            id="p10-row2-n120-scoped-config-list",
        ),
        # The composer's refusal of a file nested too deep, which ends the parse before any key
        # is built, as at the base (which no test runs at this depth)
        pytest.param(
            _row2(200),
            "parse-yaml",
            (
                1,
                "",
                (
                    "ConfigError: Invalid YAML in src: cannot build the value at line 1"
                    f"{_BUILD_ERROR_CHAIN}"
                ),
            ),
            id="p10-row2-n200-parse-yaml",
        ),
        pytest.param(
            _row2(200),
            "scoped-config-list",
            (
                1,
                "",
                (
                    "Error: Invalid YAML in <tmp>/.pivot/config.yaml: cannot build the value at "
                    "line 1\n"
                ),
            ),
            id="p10-row2-n200-scoped-config-list",
        ),
        *(
            pytest.param(
                _row1(n),
                "scoped-config-list",
                (0, _row1_listing(n), ""),
                id=f"p11-row1-n{n}-scoped-config-list",
            )
            for n in (200, 400)
        ),
        *(
            pytest.param(
                _row1(n),
                "scoped-config-list-json",
                (0, json.dumps(_row1_json(n), indent=2) + "\n", ""),
                id=f"p11-row1-n{n}-scoped-config-list-json",
            )
            for n in (200, 400)
        ),
    ],
)
def test_a_deep_key_lists_or_is_refused_as_at_the_base(
    config_project: pathlib.Path, text: str, reader: str, expected: _Outcome
) -> None:
    """P10 and P11: row 2's key 120 deep is built and listed, and 200 deep is refused by the
    composer as the base refuses it; row 1's chain 200 and 400 deep lists in full, plain and
    `--json`, each key shown as at n = 2 and 12 at the base (`_row1_listing`)."""
    _helper_write_files(config_project, {"local": text})

    outcome = _helper_run(reader, "local", config_project)

    assert outcome == expected, _helper_shown(outcome)


# -----------------------------------------------------------------------------
# R4: a key nested deeper than the stack gets Pivot's own refusal
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options", [pytest.param((), id="plain"), pytest.param(("--json",), id="json")]
)
def test_scoped_listing_keeps_original_entry_line(
    tmp_path: pathlib.Path, options: tuple[str, ...]
) -> None:
    """A deep key keeps its value's source line when that value is shown by kind."""
    raw_config = (
        _chain_under("default_remote", _DEPTH) + f"? *k{_DEPTH}\n: {{a: &m {{x: 1}}, b: *m}}\n"
    ).encode()
    root, home, paths = helpers.git_project_with_config(tmp_path, {"local": raw_config})
    path = paths["local"]

    listing = helpers.run_pivot(root, home, "config", "list", "--local", *options, timeout=30)

    assert path.read_bytes() == raw_config, "Inspection rewrote config"
    assert (listing.returncode, listing.stdout, listing.stderr) == (
        1,
        "",
        f"Error: Invalid YAML in {path}: cannot build the value at line 1004\n",
    )


@pytest.mark.parametrize(
    ("files", "reader", "scope", "normal", "refusals"),
    [
        pytest.param(
            files, reader, scope, normal, refusals, id=f"row14-{layout}-n1000-{scope}-{reader}"
        )
        for layout, files, reader, scope, normal, refusals in _ROW14_CASES
    ],
)
def test_a_key_deeper_than_the_stack_is_refused_as_a_value_too_deep_is(
    config_project: pathlib.Path,
    files: dict[str, str],
    reader: str,
    scope: str,
    normal: tuple[_Outcome, ...],
    refusals: _Refusals,
) -> None:
    """Row 14: on row 1's chain 1,000 deep, in either file or both, under a top-level key, as the
    items of a list under one, under `resources:` or `remotes:`, or used as a top-level key or a
    remote name, the scoped listings, plain and `--json`, refuse with the one stderr line `Error:
    Invalid YAML in <file>: cannot build the value at line <n>`. `_ROW14_LISTING_LINES` holds the
    exact line asserted for each layout it names, where the deep key's top-level value starts:
    for (c), whose deep key is part of a row's key path, in the project file and in the global
    file; any line of the file passes for the others. In (k), (l1) and (l2), one displayed value
    holds the whole chain and each deep key, as a list's items under nested keys (k) or the pairs
    of a `!!pairs` value under nested keys (l1) or at the top level (l2), and through keys it
    shows in full it holds a mapping of the chain more than once, so their scoped listings show it
    by its kind, `a list`, with exit status 0 and no stderr (`_ROW14_KIND_LISTINGS`). The merged
    readers end as the base ends at
    n = 2 where one file holds keys the model ignores, and otherwise refuse so, naming the
    project file; `config get` ends as at n = 2 at the base or refuses so. No output says
    `Unexpected`, no command ends with a traceback, and no file changes."""
    paths = _helper_write_files(config_project, files)

    outcome = _helper_run(reader, scope, config_project)

    assert "Unexpected" not in outcome[1] + outcome[2], _helper_shown(outcome)
    assert (
        _helper_mapping_outcome(reader, outcome) in normal or _helper_refusal(outcome) in refusals
    ), _helper_shown(outcome)
    assert {scope: paths[scope].read_text() for scope in files} == files, "A read rewrote config"


@pytest.mark.parametrize(
    ("text", "reader"),
    [
        pytest.param(_ROW15, "config-set", id="row15-n1000-config-set"),
        pytest.param(_ROW15, "config-unset", id="row15-n1000-config-unset"),
        pytest.param(
            _ROW15 + "remotes:\n  origin: s3://b/x\n", "add-remote", id="row15-n1000-add-remote"
        ),
        pytest.param(
            _ROW15 + "remotes:\n  origin: s3://b/x\n",
            "remove-remote",
            id="row15-n1000-remove-remote",
        ),
    ],
)
def test_a_write_of_a_key_deeper_than_the_stack_is_refused_and_leaves_the_file(
    config_project: pathlib.Path, text: str, reader: str
) -> None:
    """Row 15: on row 1's chain 1,000 deep with `cache.dir` (and the remote `origin`), `config
    set cache.dir y` and `config unset cache.dir` exit 1 with `Error: Cannot write <file> without
    changing what it means; the file is unchanged`, and `add_remote` and `remove_remote` raise
    that ``ConfigError`` with no cause or context; the file's bytes stay as they were."""
    paths = _helper_write_files(config_project, {"local": text})

    outcome = _helper_run(reader, "local", config_project, show_results=False)

    assert outcome == _CANNOT_WRITE_OUTCOMES[reader], _helper_shown(outcome)
    assert paths["local"].read_text() == text


@pytest.mark.parametrize(("files", "reader", "scope"), _r4_params())
def test_no_reader_shows_an_unexpected_recursion_error_for_a_key_deeper_than_the_stack(
    config_project: pathlib.Path, files: dict[str, str], reader: str, scope: str
) -> None:
    """R4: every other reader of the inventory on each file of row 14, `pivot import` of (a) and
    (g) as a source config among them, ends with exit status 0 or 1, no traceback, and no
    output that says `Unexpected`."""
    _helper_write_files(config_project, files)

    outcome = _helper_run(reader, scope, config_project, show_results=False)

    assert outcome[0] in (0, 1), _helper_shown(outcome)
    assert "Unexpected" not in outcome[1] + outcome[2], _helper_shown(outcome)
