from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast

import pytest
import xxhash
import yaml
from tests import helpers
from tests.fingerprint import source_races

from pivot import skip

if TYPE_CHECKING:
    import pathlib

# Opt out of package-wide test-module bootstrap: these regressions build fresh projects and
# isolate loaded-source state to exercise real loaders and unknown-code failure paths.
_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")


_CLI_IMPORT_PATH = {
    "project": "",
    "zip": "sys.path.insert(0, str(pathlib.Path('reload_helper.zip').resolve()))\n",
}
_CLI_REWRITE = {
    "project": "pathlib.Path('reload_helper.py').write_bytes(NEW_SOURCE)\n",
    "zip": (
        "with zipfile.ZipFile('reload_helper.zip', 'w') as archive:\n"
        + "    archive.writestr('reload_helper.py', NEW_SOURCE)\n"
    ),
}
_CLI_CALL = {
    "function": "reload_helper.value()",
    "class": "reload_helper.Worker().value()",
    **dict.fromkeys(source_races.NO_FIRSTLINE_SOURCES, "reload_helper.Worker.MARK"),
}


@pytest.mark.parametrize("route", source_races.ROUTES)
@pytest.mark.parametrize("case_name", ["function", "class", *source_races.NO_FIRSTLINE_SOURCES])
def test_new_only_stage_after_a_complete_reload_is_cached_by_the_next_repro(
    tmp_path: pathlib.Path, route: str, case_name: str
) -> None:
    case = source_races.CACHE_CASES[case_name]
    root = tmp_path / "project"
    root.mkdir()
    home = tmp_path / "home"
    helper = source_races.Route(root, "reload_helper", route)
    helper.write(case.before)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "seed.txt").write_text("seed")
    (root / "pipeline.py").write_text(
        "import importlib\n"
        + "import pathlib\n"
        + "import sys\n"
        + "import zipfile\n"
        + "from pivot import Pipeline, stage\n\n"
        + _CLI_IMPORT_PATH[route]
        + "import reload_helper\n\n"
        + f"NEW_SOURCE = {case.after!r}\n"
        + _CLI_REWRITE[route]
        + "importlib.invalidate_caches()\n"
        + "importlib.reload(reload_helper)\n\n\n"
        + "@stage\n"
        + "def build(seed: str) -> str:\n"
        + f"    return {_CLI_CALL[case_name]} + ':' + seed\n\n\n"
        + "with Pipeline('reload') as pipeline:\n"
        + "    build(pipeline.input('seed.txt', t=str))\n"
    )
    _helper_cli_project(root, home)

    assert _helper_repro_statuses(root, home)["reload/build"] == "ran"
    output = root / "data" / "reload" / "build.txt"
    assert output.read_text() == "new:seed"
    first_manifest = _helper_lock_manifest(root, "build")
    assert not any(
        key.startswith((skip.UNREADABLE_SOURCE_KEY_PREFIX, skip.EDITED_SOURCE_KEY_PREFIX))
        for key in first_manifest
    ), first_manifest

    assert _helper_repro_statuses(root, home)["reload/build"] == "cached"
    assert output.read_text() == "new:seed"
    assert _helper_lock_manifest(root, "build") == first_manifest


def _helper_cli_project(root: pathlib.Path, home: pathlib.Path) -> None:
    initialized = helpers.run_cli(root, home, "git", "init", "-q")
    assert initialized.returncode == 0, initialized.stdout + initialized.stderr
    for arguments in (("init",), ("config", "set", "core.max_workers", "1")):
        configured = helpers.run_pivot(root, home, *arguments)
        assert configured.returncode == 0, configured.stdout + configured.stderr


def _helper_repro_statuses(root: pathlib.Path, home: pathlib.Path) -> dict[str, str]:
    """Run `pivot repro --json`; return the last status it reported for each stage."""
    done = helpers.run_pivot(root, home, "repro", "--json")
    assert done.returncode == 0, done.stdout + done.stderr
    statuses = dict[str, str]()
    for line in done.stdout.splitlines():
        if not line.startswith("{"):
            continue
        event = cast("dict[str, object]", json.loads(line))
        if "stage" in event and "status" in event:
            statuses[str(event["stage"])] = str(event["status"])
    return statuses


def _helper_lock_manifest(root: pathlib.Path, stage: str) -> dict[str, str]:
    lock = root / ".pivot" / "stages" / "reload" / f"{stage}.lock"
    data = cast("dict[str, Any]", yaml.safe_load(lock.read_text()))
    return cast("dict[str, str]", data["code_manifest"])


_UNKNOWN_KEPT_PIPELINE = (
    "import importlib\n"
    + "import pathlib\n"
    + "import sys\n"
    + "import types\n\n"
    + "from pivot import Pipeline, stage\n\n"
    + f"OLD_SOURCE = {source_races.OLD!r}\n"
    + "_path = pathlib.Path(__file__).with_name('reload_helper.py')\n"
    + "_helper = types.ModuleType('reload_helper')\n"
    + "_helper.__file__ = str(_path)\n"
    + "# Run A: code no Pivot recorder saw compile, under the helper's own file name.\n"
    + "exec(compile(OLD_SOURCE, str(_path), 'exec'), vars(_helper))\n"
    + "sys.modules['reload_helper'] = _helper\n"
    + "from reload_helper import value\n\n"
    + "# Run B: the same module object again, through Pivot's recorder.\n"
    + "importlib.reload(_helper)\n\n\n"
    + "@stage\n"
    + "def kept(seed: str) -> str:\n"
    + "    return value() + ':' + seed\n\n\n"
    + "@stage\n"
    + "def clean(seed: str) -> str:\n"
    + "    return 'clean:' + seed\n\n\n"
    + "with Pipeline('reload') as pipeline:\n"
    + "    seed = pipeline.input('seed.txt', t=str)\n"
    + "    kept(seed)\n"
    + "    clean(seed)\n"
)


def test_identical_native_unreadable_fingerprints_run_on_every_repro(
    tmp_path: pathlib.Path,
) -> None:
    """`kept` reaches code whose compiling run Pivot never recorded, so every fingerprint of it
    carries the same native mark and its lock records exactly that manifest. Each later repro
    still runs it; `clean`, which reaches none of it, is cached."""
    root = tmp_path / "project"
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "seed.txt").write_text("seed")
    (root / "reload_helper.py").write_bytes(source_races.NEW)
    (root / "pipeline.py").write_text(_UNKNOWN_KEPT_PIPELINE)
    home = tmp_path / "home"
    _helper_cli_project(root, home)

    assert _helper_repro_statuses(root, home) == {"reload/kept": "ran", "reload/clean": "ran"}
    output = root / "data" / "reload" / "kept.txt"
    assert output.read_text() == "old:seed"
    first_manifest = _helper_lock_manifest(root, "kept")
    assert [key for key in first_manifest if key.startswith(skip.UNREADABLE_SOURCE_KEY_PREFIX)] == [
        source_races.NATIVE_MARK
    ], first_manifest
    assert not any(
        key.startswith((skip.EDITED_SOURCE_KEY_PREFIX, skip.UNCOVERED_IMPORT_KEY_PREFIX))
        for key in first_manifest
    ), first_manifest

    for _ in range(2):
        statuses = _helper_repro_statuses(root, home)

        assert statuses == {"reload/kept": "ran", "reload/clean": "cached"}
        assert output.read_text() == "old:seed"
        assert _helper_lock_manifest(root, "kept") == first_manifest


_NO_FINGERPRINT_PIPELINE = (
    "import importlib\n"
    + "import pathlib\n\n"
    + "import reload_helper\n"
    + "from pivot import Pipeline, no_fingerprint, stage\n\n"
    + "# Each process runs the helper's module object a second time.\n"
    + f"pathlib.Path('reload_helper.py').write_bytes({source_races.NEW!r})\n"
    + "importlib.invalidate_caches()\n"
    + "importlib.reload(reload_helper)\n\n\n"
    + "@stage\n"
    + "@no_fingerprint(code_deps=['reload_helper.py'])\n"
    + "def build(seed: str) -> str:\n"
    + "    return reload_helper.value() + ':' + seed\n\n\n"
    + "with Pipeline('reload') as pipeline:\n"
    + "    build(pipeline.input('seed.txt', t=str))\n"
)


def test_a_no_fingerprint_stage_whose_declared_module_ran_twice_runs_on_every_repro(
    tmp_path: pathlib.Path,
) -> None:
    """Row 23's cost: `pipeline.py` runs `reload_helper`'s module object twice in every process,
    so Pivot cannot show that the code of `reload_helper.py` the stage runs is its record's. Each
    repro takes the native unreadable-source path for that file and runs the stage, also with
    nothing changed, and its lock records the same marked manifest."""
    root = tmp_path / "project"
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "seed.txt").write_text("seed")
    (root / "reload_helper.py").write_bytes(source_races.OLD)
    (root / "pipeline.py").write_text(_NO_FINGERPRINT_PIPELINE)
    home = tmp_path / "home"
    _helper_cli_project(root, home)

    assert _helper_repro_statuses(root, home) == {"reload/build": "ran"}
    output = root / "data" / "reload" / "build.txt"
    assert output.read_text() == "new:seed"
    first_manifest = _helper_lock_manifest(root, "build")
    assert source_races.native_unreadable(first_manifest) == {"reload_helper"}, first_manifest
    assert first_manifest["file:reload_helper.py"] == "", first_manifest

    for _ in range(2):
        assert _helper_repro_statuses(root, home) == {"reload/build": "ran"}
        assert output.read_text() == "new:seed"
        assert _helper_lock_manifest(root, "build") == first_manifest


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_row23_file_hash_of_one_import_is_cached_by_the_second_cli_run(
    tmp_path: pathlib.Path, route: str
) -> None:
    root = tmp_path / "project"
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "seed.txt").write_text("seed")
    home = tmp_path / "home"
    helper = source_races.Route(root, "reload_helper", route)
    helper.write(source_races.NEW)
    declared = str(helper.path.relative_to(root))
    (root / "pipeline.py").write_text(
        "import pathlib\nimport sys\n"
        + "from pivot import Pipeline, no_fingerprint, stage\n\n"
        + _CLI_IMPORT_PATH[route]
        + "import reload_helper\n\n\n"
        + "@stage\n"
        + f"@no_fingerprint(code_deps=[{declared!r}])\n"
        + "def build(seed: str) -> str:\n"
        + "    return reload_helper.value() + ':' + seed\n\n\n"
        + "with Pipeline('reload') as pipeline:\n"
        + "    build(pipeline.input('seed.txt', t=str))\n"
    )
    _helper_cli_project(root, home)

    assert _helper_repro_statuses(root, home) == {"reload/build": "ran"}
    output = root / "data" / "reload" / "build.txt"
    assert output.read_text() == "new:seed"
    first = _helper_lock_manifest(root, "build")
    assert first[f"file:{declared}"] == xxhash.xxh64(source_races.NEW).hexdigest()
    assert not any(skip.rerun_mark_reason({key: ""}) for key in first), first

    assert _helper_repro_statuses(root, home) == {"reload/build": "cached"}
    assert output.read_text() == "new:seed"
    assert _helper_lock_manifest(root, "build") == first
