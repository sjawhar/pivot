"""An older pipeline object must not certify new source code."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pytest
from tests import helpers

if TYPE_CHECKING:
    import pathlib


_PIPELINE = """\
from pivot import Pipeline, no_fingerprint, stage
{imports}
{decorators}def generate() -> str:
    return {value}

with Pipeline("sample") as pipeline:
    generate()
"""

_DRIVER = """\
import sys
from pathlib import Path
from pivot import discovery, exceptions, executor


def main():
    original = discovery.discover_pipeline()
    assert original is not None
    if sys.argv[1]:
        path = Path(sys.argv[1])
        path.write_text(path.read_text().replace('"one"', '"new value"'))
    if sys.argv[2] == "failed":
        config = Path("pipeline.py")
        source = config.read_text()
        config.write_text('raise ValueError("refused pipeline")\\n')
        try:
            discovery.discover_pipeline()
        except discovery.DiscoveryError:
            pass
        else:
            raise AssertionError("The invalid second load succeeded")
        finally:
            config.write_text(source)
    else:
        latest = discovery.discover_pipeline()
        assert latest is not None and latest is not original
    try:
        result = executor.run(pipeline=original, parallel=False)
    except exceptions.PivotError:
        assert sys.argv[1], "An unchanged reload must not refuse the original pipeline"
        assert not Path("data/sample/generate.txt").exists()
        assert not Path(".pivot/stages/sample/generate.lock").exists()
    else:
        assert result["sample/generate"]["status"] == "ran", result
        assert Path("data/sample/generate.txt").read_text() == "one"


if __name__ == "__main__":
    main()
"""


@pytest.mark.parametrize(
    ("imports", "decorators", "value", "edited_file", "reload"),
    [
        pytest.param("", "@stage\n", '"one"', "pipeline.py", "success", id="ast"),
        pytest.param(
            "", "@no_fingerprint()\n@stage\n", '"one"', "pipeline.py", "success", id="file"
        ),
        pytest.param(
            "import stage_helper",
            "@stage\n",
            "stage_helper.value()",
            "stage_helper.py",
            "success",
            id="ast-helper",
        ),
        pytest.param(
            "import stage_helper",
            '@no_fingerprint(code_deps=["stage_helper.py"])\n@stage\n',
            "stage_helper.value()",
            "stage_helper.py",
            "success",
            id="file-helper",
        ),
        pytest.param("", "@stage\n", '"one"', "", "success", id="same-source"),
        pytest.param("", "@stage\n", '"one"', "pipeline.py", "failed", id="failed-reload"),
    ],
)
def test_running_the_original_pipeline_after_reload_does_not_cache_an_old_output(
    tmp_path: pathlib.Path, imports: str, decorators: str, value: str, edited_file: str, reload: str
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    (root / ".git").mkdir()
    home = tmp_path / "home"
    home.mkdir()
    init = helpers.run_pivot(root, home, "init")
    assert init.returncode == 0, init.stderr
    (root / "pipeline.py").write_text(
        _PIPELINE.format(imports=imports, decorators=decorators, value=value)
    )
    (root / "stage_helper.py").write_text('def value() -> str:\n    return "one"\n')
    (root / "reload_driver.py").write_text(_DRIVER)

    old_run = helpers.run_cli(root, home, sys.executable, "reload_driver.py", edited_file, reload)
    assert old_run.returncode == 0, old_run.stderr
    fresh = helpers.run_pivot(root, home, "repro", "--jsonl")
    assert fresh.returncode == 0, fresh.stderr
    expected = "new value" if edited_file else "one"
    assert (root / "data" / "sample" / "generate.txt").read_text() == expected, fresh.stdout
