from __future__ import annotations

import json
import pathlib
from typing import TYPE_CHECKING

import compare

if TYPE_CHECKING:
    from collections.abc import Mapping

BENCHMARKS = pathlib.Path(__file__).parent

SCENARIO = "chain-10/pipeline/cold"
WARM = "chain-10/pipeline/warm"


def rows(
    wall: list[float],
    cpu: list[float],
    *,
    scenario: str = SCENARIO,
    exit_codes: list[int] | None = None,
    cpu_count: int = 4,
) -> list[dict[str, object]]:
    codes = exit_codes if exit_codes is not None else [0] * len(wall)
    return [
        {
            "scenario": scenario,
            "variant": "v",
            "rep": rep,
            "wall_s": w,
            "cpu_s": c,
            "exit_code": code,
            "load1": 0.5,
            "cpu_count": cpu_count,
            "ran": 10,
            "cached": 0,
            "leftover_procs": 0,
        }
        for rep, (w, c, code) in enumerate(zip(wall, cpu, codes, strict=True))
    ]


def jsonl(rows: list[dict[str, object]]) -> str:
    return "".join(json.dumps(row) + "\n" for row in rows)


ROWS = jsonl(rows([1.0] * 6, [2.0] * 6))
_LIMITS = json.dumps({SCENARIO: {"wall_pct": 10, "cpu_pct": 10}})
_CALIBRATION = json.dumps({"samples": [{"changes": {SCENARIO: {"wall_pct": 1, "cpu_pct": 1}}}]})
COMPARE_ARGV = ("base.jsonl", "head.jsonl", "--threshold-file", "threshold.json")
DERIVE_ARGV = ("--derive-threshold", "--calibration", "calibration.json")


def write_files(tmp_path: pathlib.Path, files: Mapping[str, str | bytes]) -> None:
    """Write valid result, threshold and calibration files in `tmp_path`, overlaid with `files`."""
    defaults = {
        "base.jsonl": ROWS,
        "head.jsonl": ROWS,
        "threshold.json": _LIMITS,
        "calibration.json": _CALIBRATION,
    }
    for name, data in {**defaults, **files}.items():
        (tmp_path / name).write_bytes(data.encode() if isinstance(data, str) else data)


def run_main(tmp_path: pathlib.Path, argv: tuple[str, ...]) -> int:
    """Run compare.py with each file name in `argv` resolved under `tmp_path`."""
    return compare.main([str(tmp_path / arg) if "." in arg else arg for arg in argv])


def run_compare(
    tmp_path: pathlib.Path,
    base: list[dict[str, object]],
    head: list[dict[str, object]],
    *extra: str,
    limits: Mapping[str, Mapping[str, float]] | None = None,
) -> int:
    threshold = _LIMITS if limits is None else json.dumps(limits)
    files = {"base.jsonl": jsonl(base), "head.jsonl": jsonl(head)}
    write_files(tmp_path, {**files, "threshold.json": threshold})
    return run_main(tmp_path, ("base.jsonl", "head.jsonl", *extra) if extra else COMPARE_ARGV)


def vary(centre: float, n: int = 48) -> list[float]:
    """Vary about an exactly representable median without changing the intended effect."""
    return [centre + (rep - (n - 1) / 2) / 4096 for rep in range(n)]


# 48 base wall times, in rep order, from run 39531104040's fan-100/pipeline/touch: two clusters,
# 29 reps at 2.5654-2.9167 s and 19 at 3.3242-3.5885 s.
TWO_CLUSTER_BASE = [
    3.4788, 2.803, 2.6493, 2.7654, 2.6445, 2.6971, 2.6471, 3.3751,
    3.3989, 3.4298, 3.4075, 3.4097, 3.4259, 3.5547, 3.5885, 2.6731,
    2.7271, 2.6318, 2.6324, 2.5991, 2.9167, 2.594, 2.5655, 2.7168,
    2.6047, 3.3266, 3.464, 3.3441, 3.4536, 3.4816, 3.3693, 2.7162,
    2.5851, 2.6148, 2.7203, 2.6281, 2.5904, 2.6322, 2.703, 3.3857,
    3.3242, 2.5654, 2.6122, 2.6271, 2.5722, 2.7263, 3.3286, 3.4334,
]  # fmt: skip
