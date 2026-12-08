"""A real project whose state moved from `.pivot` to a configured state directory."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests import helpers

if TYPE_CHECKING:
    import pathlib

TWO_INPUTS = """\
from pivot import Pipeline, stage


@stage
def a(value: str) -> str:
    return value.upper()


@stage
def b(value: str) -> str:
    return value + "b"


with Pipeline("test") as pipeline:
    a(pipeline.input("a.txt", t=str))
    b(pipeline.input("b.txt", t=str))
"""


def upgraded(tmp_path: pathlib.Path, *, edit: tuple[str, ...]) -> tuple[pathlib.Path, pathlib.Path]:
    """A project reproduced under `.pivot`, then under `core.state_dir: s1` after `edit` changed."""
    home = tmp_path / "home"
    root = (tmp_path / "project").resolve()
    root.mkdir()
    assert helpers.run_cli(root, home, "git", "init", "-q").returncode == 0
    assert helpers.run_pivot(root, home, "init").returncode == 0
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    for name in ("a", "b"):
        (raw / f"{name}.txt").write_text(f"first {name}\n")
    (root / "pipeline.py").write_text(TWO_INPUTS)
    first = helpers.run_pivot(root, home, "repro")
    assert first.returncode == 0, first.stdout + first.stderr
    (root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: s1\n")
    for name in edit:
        (raw / f"{name}.txt").write_text(f"second {name}\n")
    second = helpers.run_pivot(root, home, "repro")
    assert second.returncode == 0, second.stdout + second.stderr
    return home, root
