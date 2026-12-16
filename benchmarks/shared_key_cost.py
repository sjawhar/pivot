"""Time one cold fingerprint of stages whose same-named helpers share a value key.

Usage: python benchmarks/shared_key_cost.py <python> <output dir> [axis ...]

A manual tool: the labelled Benchmark workflow (.github/workflows/benchmark.yaml) does not run
it. Each axis (by default every one) is a shape built at two sizes, N and 4N. For each size, a
cell, the script writes a project <output dir>/<axis>-<n> and runs `git init` and `pivot init`
in it. Its `pipeline.py` binds one stage, through `functools.partial`, to a container that holds
the shape and two functions both named `_helper`, with different defaults and `tag` attributes.
Their defaults share a value key, so the stage's manifest gets a `values:` entry.

Two fresh processes of <python> each run this file to take one cold
`pivot.api.stage_fingerprint` of the stage, with the manifest cache off. The first records the
fingerprint's wall and CPU seconds, the manifest's `values:` keys or the error it raised, and
the count of non-deterministic fallback warnings. The second records the peak bytes Python
allocated during the fingerprint, from `tracemalloc`: the process's resident peak is no
measure, as under gVisor it counts Pivot's LMDB map, about 10 GiB. A process that prints no
result is recorded by its exit code and the end of its stderr; one still running after 900 s is
stopped and recorded as a timeout. Each cell prints one line and rewrites
<output dir>/report.json.

Both <python> and the interpreter that runs the script import pivot, and the `pivot` command
must be beside <python>. The processes inherit the environment, so PYTHONPATH can point them at
a source tree.

The shapes: many copies of one value; cycles through the container; a dict of N entries of one
function, walked or in `typing.Annotated` metadata, and metadata holding N parts of one
function; a tuple nested N deep as a value, a key or a set member, or beside the helpers in
metadata; nests of frozensets, dicts and `Box()` instances around the helpers; sets of N equal
`functools.partial` members; and one table of N entries under each helper.
"""

import argparse
import enum
import json
import logging
import pathlib
import subprocess
import sys
import time
import tracemalloc
from typing import NamedTuple, final, override

from pivot import api, discovery


class _Axis(NamedTuple):
    """A shape and the two sizes it is built at."""

    kind: str  # a key of _DEFAULTS: the helpers' defaults
    prelude: str  # module code, formatted with the size `n`
    container: str  # the expression `_BOUND` binds
    sizes: tuple[int, int]  # (N, 4N)


class _Mode(enum.StrEnum):
    """What one fingerprint process measures."""

    TIME = "time"
    MEMORY = "memory"


_CHILD_FLAG = "--child"
_TIMEOUT_SECONDS = 900
_HOLDERS = (
    "def _helper(x={a}):\n    return x\n\n\n_helper.tag = 'left'\n_H0 = _helper\n\n\n"
    + "def _helper(x={b}):\n    return x\n\n\n_helper.tag = 'right'\n_H1 = _helper\n\n\n"
)
_DEFAULTS = {"int": ("1", "2"), "fs": ("frozenset({1})", "frozenset({2})")}
_DEEP = "D = 0\nfor _ in range({n}):\n    D = (D,)\n"
_DEEP_PAIR = "D = 0\nfor _ in range({n}):\n    D = (D, 1)\n"
_FROZEN = "D = 0\nfor _ in range({n}):\n    D = frozenset((D,))\n"
_CHAIN = (
    "class Box:\n    pass\n\n\n_B = [Box() for _ in range({n})]\n"
    + "for _a, _b in zip(_B, _B[1:]):\n    _a.next = _b\n"
)
_CYCLIC = "class Box:\n    pass\n\n\n_L = Box()\nW = {{(i, _L): i for i in range({n})}}\n"
_WIDE = "def _leaf():\n    return 0\n\n\nREG = {{f'k{{i}}': _leaf for i in range({n})}}\n"
_WIDE_META = (
    "import typing\n\n"
    + _WIDE
    + "\n\ndef _meta(hs):\n    reg = dict(REG, h0=hs[0], h1=hs[1])\n\n"
    + "    def read() -> typing.Annotated[int, reg]:\n        return 0\n\n    return read\n"
)
_PAIRS_META = (
    "import typing\n\n"
    + _DEEP
    + "\n\ndef _meta(h0, h1, deep):\n"
    + "    def read() -> typing.Annotated[int, (frozenset(((1, h0), (2, h1))), deep)]:\n"
    + "        return 0\n\n    return read\n"
)
_TRIPLES_META = (
    "import typing\n\n"
    + _DEEP_PAIR
    + "\n\ndef _meta(hs, deep):\n"
    + "    def read() -> typing.Annotated[int, "
    + "frozenset((h.__defaults__[0], h, deep) for h in hs)]:\n"
    + "        return 0\n\n    return read\n"
)
_EQUAL = "def _leaf(index):\n    return index\n\n\nN = {n}\n"
_EQUAL_META = (
    "import typing\n\n"
    + _EQUAL
    + "\n\ndef _meta(hs):\n"
    + "    m = frozenset((*(functools.partial(_leaf, 0) for _ in range(N)), *hs))\n\n"
    + "    def read() -> typing.Annotated[int, m]:\n        return 0\n\n    return read\n"
)
# Metadata parts: N entries that name one function, with the two helpers among them.
_WIDE_PARTS = {
    "fs-of-fs": (
        "frozenset([frozenset((i, _leaf)) for i in range({n})]"
        + " + [frozenset(('h0', hs[0])), frozenset(('h1', hs[1]))])"
    ),
    "list-of-dicts": (
        "[{{'k': i, 'f': _leaf}} for i in range({n})]"
        + " + [{{'k': 'h0', 'f': hs[0]}}, {{'k': 'h1', 'f': hs[1]}}]"
    ),
    "fs-pairs": "frozenset([(i, _leaf) for i in range({n})] + [('h0', hs[0]), ('h1', hs[1])])",
    "dict-of-fs": (
        "{{'outer': frozenset([(i, _leaf) for i in range({n})]"
        + " + [('h0', hs[0]), ('h1', hs[1])])}}"
    ),
}
_NEST_META = (
    "import typing\n\n"
    + _FROZEN
    + "\n\ndef _meta(hs):\n    nest = frozenset(hs)\n"
    + "    for _ in range({n}):\n        nest = frozenset((nest, _))\n\n"
    + "    def read() -> typing.Annotated[int, nest]:\n        return 0\n\n    return read\n"
)
_WIDE_PARTS_META = (
    "import typing\n\n\ndef _leaf():\n    return 0\n\n\ndef _meta(hs):\n    parts = {parts}\n\n"
    + "    def read() -> typing.Annotated[int, parts]:\n        return 0\n\n    return read\n"
)
# Nests N deep around the two helpers: dicts, and frozensets whose every level holds two
# equal-form `Box()` instances beside the inner set.
_DICT_NEST = (
    "def _dict_nest(hs):\n    nest = {{'a': hs[0], 'b': hs[1]}}\n    for i in range({n}):\n"
    + "        nest = {{'n': nest, 'i': i}}\n    return nest\n"
)
_BOX_NEST = (
    "class Box:\n    pass\n\n\ndef _box_nest(hs):\n    nest = frozenset(hs)\n"
    + "    for i in range({n}):\n        nest = frozenset((nest, Box(), Box(), i))\n"
    + "    return nest\n"
)
_NESTED_META = (
    "\n\ndef _meta(hs):\n    nest = {nest}(hs)\n\n    def read() -> typing.Annotated[int, nest]:\n"
    + "        return 0\n\n    return read\n"
)
_TABLE = "TABLE = tuple((i, (i * 2, str(i))) for i in range({n}))\n"
_HELPERS = (
    "def _collect(items):\n    return len(items)\n\n\n"
    + "def _cyc(h0, h1):\n    d = {('A', _B[0]): h0, ('B', _B[0]): h1}\n"
    + "    _B[-1].next = d\n    return d\n\n\n"
    + "def _wide_cycle(h0, h1):\n    W[('A', _L)] = h0\n    W[('B', _L)] = h1\n"
    + "    _L.ref = W\n    return W\n\n\n"
)
AXES = {
    "copies-list-int": _Axis("int", "C = [1] * {n}\n", "{_H0: C, _H1: 0}", (1250, 5000)),
    "copies-list-fs": _Axis(
        "fs", "C = [frozenset({{1}})] * {n}\n", "{_H0: C, _H1: 0}", (1250, 5000)
    ),
    "copy-keys-int": _Axis(
        "int", "C = {{(1, i): i for i in range({n})}}\n", "{_H0: C, _H1: 0}", (1250, 5000)
    ),
    "cyclic-chain": _Axis("int", _CHAIN, "_cyc(_H0, _H1)", (100, 400)),
    "cyclic-chain-long": _Axis("int", _CHAIN, "_cyc(_H0, _H1)", (250, 1000)),
    "cyclic-dict": _Axis("int", _CYCLIC, "_wide_cycle(_H0, _H1)", (250, 1000)),
    "wide-walk": _Axis("int", _WIDE, "{'REG': dict(REG, h0=_H0, h1=_H1)}", (5000, 20000)),
    "wide-metadata": _Axis(
        "int", _WIDE_META, "(frozenset((_H0, _H1)), _meta((_H0, _H1)))", (5000, 20000)
    ),
    "holder-keys-deep-value": _Axis("int", _DEEP, "{_H0: D, _H1: 0}", (750, 3000)),
    "deep-key-beside-holders": _Axis("int", _DEEP, "{D: _H0, 0: _H1}", (750, 3000)),
    "frozenset-deep-member": _Axis("int", _DEEP, "frozenset((_H0, _H1, D))", (750, 3000)),
    "metadata-pairs-beside-deep": _Axis(
        "int", _PAIRS_META, "(frozenset((_H0, _H1)), _meta(_H0, _H1, D))", (750, 3000)
    ),
    "metadata-fs-triples-deep": _Axis(
        "fs", _TRIPLES_META, "(frozenset((_H0, _H1)), _meta((_H0, _H1), D))", (375, 1500)
    ),
    "frozenset-nest": _Axis("int", _FROZEN, "frozenset((_H0, _H1, D))", (500, 2000)),
    "frozenset-nest-cells": _Axis("int", _FROZEN, "frozenset((_H0, _H1, D))", (1500, 3000)),
    "fs-equal-partials": _Axis(
        "int",
        _EQUAL,
        "frozenset((*(functools.partial(_leaf, 0) for _ in range(N)), _H0, _H1))",
        (500, 2000),
    ),
    "labelled-sets-of-equal": _Axis(
        "int",
        _EQUAL,
        "{'A': frozenset((_H0, *(functools.partial(_leaf, 0) for _ in range(N)))), "
        + "'B': frozenset((_H1, *(functools.partial(_leaf, 0) for _ in range(N))))}",
        (500, 2000),
    ),
    "meta-fs-equal-partials": _Axis(
        "int", _EQUAL_META, "(frozenset((_H0, _H1)), _meta((_H0, _H1)))", (500, 2000)
    ),
    "meta-fs-of-fs": _Axis(
        "int",
        _WIDE_PARTS_META.replace("{parts}", _WIDE_PARTS["fs-of-fs"]),
        "(frozenset((_H0, _H1)), _meta((_H0, _H1)))",
        (5000, 20000),
    ),
    "meta-fs-pairs": _Axis(
        "int",
        _WIDE_PARTS_META.replace("{parts}", _WIDE_PARTS["fs-pairs"]),
        "(frozenset((_H0, _H1)), _meta((_H0, _H1)))",
        (5000, 20000),
    ),
    "meta-dict-of-fs": _Axis(
        "int",
        _WIDE_PARTS_META.replace("{parts}", _WIDE_PARTS["dict-of-fs"]),
        "(frozenset((_H0, _H1)), _meta((_H0, _H1)))",
        (5000, 20000),
    ),
    "meta-frozenset-nest": _Axis(
        "int", _NEST_META, "(frozenset((_H0, _H1)), _meta((_H0, _H1)))", (750, 3000)
    ),
    "dict-nest-walk": _Axis("int", _DICT_NEST, "_dict_nest((_H0, _H1))", (750, 3000)),
    "meta-dict-nest": _Axis(
        "int",
        "import typing\n\n" + _DICT_NEST + _NESTED_META.replace("{nest}", "_dict_nest"),
        "(frozenset((_H0, _H1)), _meta((_H0, _H1)))",
        (750, 3000),
    ),
    "box-nest-walk": _Axis("int", _BOX_NEST, "_box_nest((_H0, _H1))", (250, 1000)),
    "meta-box-nest": _Axis(
        "int",
        "import typing\n\n" + _BOX_NEST + _NESTED_META.replace("{nest}", "_box_nest"),
        "(frozenset((_H0, _H1)), _meta((_H0, _H1)))",
        (250, 1000),
    ),
    "p4wx-table": _Axis("int", _TABLE, "{_H0: TABLE, _H1: TABLE}", (5000, 20000)),
    "meta-list-of-dicts": _Axis(
        "int",
        _WIDE_PARTS_META.replace("{parts}", _WIDE_PARTS["list-of-dicts"]),
        "(frozenset((_H0, _H1)), _meta((_H0, _H1)))",
        (5000, 20000),
    ),
}


@final
class _Capture(logging.Handler):
    """The messages of the records that reach it."""

    def __init__(self) -> None:
        super().__init__()
        self.messages = list[str]()

    @override
    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _fingerprint(root: pathlib.Path, mode: _Mode) -> None:
    """Take one cold fingerprint of the stage at `root` and print what `mode` measures as JSON."""
    capture = _Capture()
    logger = logging.getLogger("pivot")
    logger.addHandler(capture)
    logger.setLevel(logging.WARNING)
    result = dict[str, object]()
    with api.project_scope(root):
        pipeline = discovery.discover_pipeline(
            project_root=root, all_pipelines=True, strict_all=True
        )
        if pipeline is None:
            raise RuntimeError(f"no pipeline found at {root}")
        info = pipeline.get_stage("probe/result")
        if mode is _Mode.MEMORY:
            tracemalloc.start()
        start, cpu = time.perf_counter(), time.process_time()
        # Any failure of the fingerprint, a RecursionError included, is the cell's result.
        try:
            manifest = api.stage_fingerprint(
                "probe/result", info, use_manifest_cache=False
            ).manifest
            result["values_keys"] = sorted(key for key in manifest if key.startswith("values:"))
        except BaseException as error:
            result["error"] = f"{type(error).__name__}: {str(error)[:300]}"
        result["seconds"] = round(time.perf_counter() - start, 3)
        result["cpu_seconds"] = round(time.process_time() - cpu, 3)
        if mode is _Mode.MEMORY:
            result = {"peak_bytes": tracemalloc.get_traced_memory()[1]}
    result["fallback_warnings"] = sum(
        "non-deterministic fallback" in message for message in capture.messages
    )
    print(json.dumps(result))


def _pipeline_source(axis: _Axis, n: int) -> str:
    """Return a cell's `pipeline.py`: one stage bound to the axis's container, after its prelude."""
    left, right = _DEFAULTS[axis.kind]
    return (
        "import functools\n\nfrom pivot import Pipeline, stage\n\n"
        + axis.prelude.format(n=n)
        + "\n\n"
        + _HOLDERS.format(a=left, b=right)
        + _HELPERS
        + f"_BOUND = functools.partial(_collect, {axis.container})\n\n\n"
        + "@stage\ndef result() -> str:\n    return str(_BOUND())\n\n\n"
        + 'with Pipeline("probe") as pipeline:\n    result()\n'
    )


def _measure(python: str, root: pathlib.Path, mode: _Mode) -> dict[str, object]:
    """Run `_fingerprint` on the stage at `root` in a fresh process of `python`."""
    try:
        proc = subprocess.run(
            [python, __file__, _CHILD_FLAG, str(root), mode],
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return {f"{mode}_error": f"timeout after {_TIMEOUT_SECONDS} s"}
    line = next((text for text in reversed(proc.stdout.splitlines()) if text.startswith("{")), None)
    if line is None:
        return {f"{mode}_rc": proc.returncode, f"{mode}_stderr": proc.stderr[-600:]}
    return json.loads(line)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("python", help="interpreter that imports the pivot under test")
    parser.add_argument("out_dir", metavar="output_dir", type=pathlib.Path)
    parser.add_argument("axes", nargs="*", choices=tuple(AXES), metavar="axis")
    args = parser.parse_args(argv)
    python: str = args.python
    out_dir: pathlib.Path = args.out_dir
    names: list[str] = args.axes or list(AXES)

    pivot = str(pathlib.Path(python).with_name("pivot"))
    out_dir.mkdir(parents=True, exist_ok=True)
    report = dict[str, dict[str, object]]()
    for axis_name in names:
        axis = AXES[axis_name]
        for n in axis.sizes:
            name = f"{axis_name}-{n}"
            root = out_dir / name
            root.mkdir()
            (root / "pipeline.py").write_text(_pipeline_source(axis, n))
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run([pivot, "init"], cwd=root, check=True, capture_output=True)
            cell: dict[str, object] = {"axis": axis_name, "n": n}
            for mode in _Mode:
                cell.update(_measure(python, root, mode))
            report[name] = cell
            print(name, json.dumps(cell), flush=True)
            (out_dir / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == [_CHILD_FLAG]:
        _fingerprint(pathlib.Path(sys.argv[2]), _Mode(sys.argv[3]))
    else:
        main()
