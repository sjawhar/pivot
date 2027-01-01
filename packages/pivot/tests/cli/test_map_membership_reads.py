"""What a committed skip pays to keep a stage's membership (`instance_of`) current.

As a committed run skips a stage, `settle.record_membership` writes the membership the pipeline
gives the stage into its lock and its `nocommit:` records. A stage whose name holds no `@` is no
instance of a mapped stage and no stage of an instance's name, so neither its lock nor any
record of it can hold the field: nothing is read for it. A stage whose name holds one reads its
record through the state database the skip already holds open, inside the thread call that
decided the skip. So a warm run reads no record for a plain stage, opens the same number of
state databases whatever the number of instances, and hands no membership work to a thread of
its own: membership adds no thread hop to any skipped stage, plain or instance.

Each test counts what a warm `pivot repro` does, in process; each control shows the counter
sees what it counts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import anyio.to_thread
import pytest
import yaml

from conftest import isolated_pivot_dir
from pivot import cli
from pivot.executor import settle
from pivot.storage import state

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    import click.testing

_PLAIN = """\
from pivot import Pipeline, stage


@stage
def first(text: str) -> str:
    return text + "1"


@stage
def second(text: str) -> str:
    return text + "2"


@stage
def third(text: str) -> str:
    return text + "3"


with Pipeline("p") as pipeline:
    third(second(first(pipeline.input("seed.txt"))))
"""

_MAPPED = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def cut(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"] * 2}


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
"""


def _build(root: pathlib.Path, source: str, raw: dict[str, str]) -> None:
    (root / "pipeline.py").write_text(source)
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, text in raw.items():
        (raw_dir / name).write_text(text)


def _skipped_run_reads(
    runner: click.testing.CliRunner, monkeypatch: pytest.MonkeyPatch, stages: int
) -> list[str]:
    """The stages whose `nocommit:` record a warm `pivot repro` reads for its membership."""
    read = list[str]()
    real = state.record_instance_of

    def counting(
        state_dir: pathlib.Path,
        stage_name: str,
        instance_of: str | None,
        *,
        reader: state.StateDB | None = None,
    ) -> None:
        read.append(stage_name)
        real(state_dir, stage_name, instance_of, reader=reader)

    monkeypatch.setattr(state, "record_instance_of", counting)
    warm = runner.invoke(cli.cli, ["repro"])
    assert warm.exit_code == 0, warm.output
    assert f"0 ran, {stages} cached" in warm.output, warm.output
    return read


def test_a_warm_run_reads_no_record_for_a_stage_that_cannot_be_an_instance(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as root:
        _build(root, _PLAIN, {"seed.txt": "seed"})
        built = runner.invoke(cli.cli, ["repro"])
        assert built.exit_code == 0, built.output
        assert "3 ran" in built.output, built.output

        read = _skipped_run_reads(runner, monkeypatch, stages=3)

        assert read == [], f"a record was read for a stage that can hold no membership: {read}"


def test_a_warm_run_still_reads_the_record_of_an_instance(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The control: the counter sees a read where one belongs, so an empty list above means
    no read, not a blind counter."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _build(root, _MAPPED, {"plan.yaml": yaml.safe_dump({"a": 1, "b": 2})})
        built = runner.invoke(cli.cli, ["repro"])
        assert built.exit_code == 0, built.output
        assert "3 ran" in built.output, built.output

        read = _skipped_run_reads(runner, monkeypatch, stages=3)

        assert {"p/cut@a", "p/cut@b"} <= set(read), f"the instances' records: {read}"


def _skipped_run_opens(
    runner: click.testing.CliRunner, monkeypatch: pytest.MonkeyPatch, stages: int
) -> int:
    """How many state databases a warm `pivot repro` opens."""
    opened = list[str]()
    real = state.StateDB.__init__

    def counting(self: state.StateDB, state_dir: pathlib.Path, **kwargs: object) -> None:
        opened.append(str(state_dir))
        real(self, state_dir, **kwargs)  # pyright: ignore[reportArgumentType] - the real keywords

    monkeypatch.setattr(state.StateDB, "__init__", counting)
    warm = runner.invoke(cli.cli, ["repro"])
    monkeypatch.undo()
    assert warm.exit_code == 0, warm.output
    assert f"0 ran, {stages} cached" in warm.output, warm.output
    return len(opened)


@pytest.mark.parametrize(
    ("keys", "stages"), [pytest.param(2, 3, id="two"), pytest.param(8, 9, id="eight")]
)
def test_a_warm_run_opens_no_state_database_per_skipped_instance(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    keys: int,
    stages: int,
) -> None:
    """A skip reads an instance's record through the database it already holds open, so a warm
    run of two instances and one of eight open the same number of databases. Opening one per
    skipped stage is what the benchmark's warm runs measured."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        plan = {f"k{index}": index for index in range(keys)}
        _build(root, _MAPPED, {"plan.yaml": yaml.safe_dump(plan)})
        built = runner.invoke(cli.cli, ["repro"])
        assert built.exit_code == 0, built.output
        assert f"{stages} ran" in built.output, built.output

        opens = _skipped_run_opens(runner, monkeypatch, stages=stages)

        assert opens == _WARM_RUN_OPENS, f"{opens} databases opened for {keys} instances"


# One of them is held for the whole run, to read the forms of its lock files (``storage.lock_forms``)
_WARM_RUN_OPENS = 7


def _skipped_run_hops(
    runner: click.testing.CliRunner, monkeypatch: pytest.MonkeyPatch, stages: int
) -> tuple[int, int]:
    """The thread hops a warm `pivot repro` makes (`anyio.to_thread.run_sync`), and how many of
    them carry `settle.record_membership` alone."""
    calls = list[object]()
    real = anyio.to_thread.run_sync

    async def counting(func: Callable[..., object], *args: object, **kwargs: Any) -> object:
        calls.append(func)
        return await real(func, *args, **kwargs)

    monkeypatch.setattr(anyio.to_thread, "run_sync", counting)
    warm = runner.invoke(cli.cli, ["repro"])
    monkeypatch.undo()
    assert warm.exit_code == 0, warm.output
    assert f"0 ran, {stages} cached" in warm.output, warm.output
    return len(calls), sum(1 for func in calls if func is settle.record_membership)


def _plain(count: int) -> str:
    """A pipeline of ``count`` plain stages, each reading the input."""
    functions = "".join(
        f"@stage\ndef s{index}(text: str) -> str:\n    return text + {str(index)!r}\n\n\n"
        for index in range(count)
    )
    calls = "".join(f"    s{index}(seed)\n" for index in range(count))
    return (
        "from pivot import Pipeline, stage\n\n\n"
        + functions
        + 'with Pipeline("p") as pipeline:\n    seed = pipeline.input("seed.txt")\n'
        + calls
    )


def test_a_skip_takes_no_thread_hop_for_membership(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A warm run of plain stages, and one of a mapped stage's instances, makes exactly the
    thread hops the skips themselves need (`anyio.to_thread.run_sync` calls, counted whatever
    they carry): the membership write runs inside the thread call that decided the skip, so it
    adds no hop to any skipped stage, directly or through a wrapper. None of the hops carries
    `settle.record_membership`."""
    hops = dict[str, tuple[int, int]]()
    for name, source, raw, stages in (
        ("plain-2", _plain(2), {"seed.txt": "seed"}, 2),
        ("plain-8", _plain(8), {"seed.txt": "seed"}, 8),
        ("mapped-2", _MAPPED, {"plan.yaml": yaml.safe_dump({"a": 1, "b": 2})}, 3),
        ("mapped-8", _MAPPED, {"plan.yaml": yaml.safe_dump({f"k{i}": i for i in range(8)})}, 9),
    ):
        (tmp_path / name).mkdir()
        with isolated_pivot_dir(runner, tmp_path / name) as root:
            _build(root, source, raw)
            built = runner.invoke(cli.cli, ["repro"])
            assert built.exit_code == 0, built.output
            hops[name] = _skipped_run_hops(runner, monkeypatch, stages=stages)

    assert {name: total for name, (total, _) in hops.items()} == _WARM_RUN_HOPS, hops
    assert {name: membership for name, (_, membership) in hops.items()} == dict.fromkeys(hops, 0)


_WARM_RUN_HOPS = {"plain-2": 4, "plain-8": 16, "mapped-2": 8, "mapped-8": 20}
"""Thread hops of these warm runs, where the coordinator settles each stage in one thread call
(``executor.settle``) and expands a mapped stage in one (``expansion.plan_reached``), and the run
removes old instances in one only where its plan holds any: one more per skipped stage is what a
membership write handed to a thread of its own costs (6, 24, 11 and 29)."""
