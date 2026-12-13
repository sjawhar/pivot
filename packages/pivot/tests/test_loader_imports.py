from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    import pathlib


_LOADER_IMPORTS = """\
import importlib
import json
import os
import pathlib
import sys
import warnings
from pivot import loaders

name, direction, mode, folder = sys.argv[1:]
folder = pathlib.Path(folder)
loader = getattr(loaders, name)()
source = folder / "source"
output = folder / "output.png"
warnings.simplefilter("ignore", RuntimeWarning)
contents = {
    "CSV": b"n\\n1\\n",
    "JSON": b'{"n": 1}',
    "YAML": b"n: 1\\n",
    "Text": b"value",
    "JSONL": b'{"n": 1}\\n',
    "DataFrameJSONL": b'{"n": 1}\\n',
    "Pickle": b"I1\\n.",
    "PathOnly": b"value",
    "MatplotlibFigure": b"",
}
source.write_bytes(contents[name])

def names():
    result = set()
    for module_name, module in list(sys.modules.items()):
        if "." in module_name or module_name in ("__main__", "__mp_main__"):
            continue
        spec = getattr(module, "__spec__", None)
        if getattr(spec, "origin", None) in ("built-in", "frozen"):
            continue
        if isinstance(getattr(module, "__file__", None), str) or getattr(module, "__path__", None):
            result.add(module_name)
    return result

before = names()
if mode == "attributes":
    attribute = "imports_on_load" if direction == "load" else "imports_on_save"
    modules = getattr(loader, attribute)
    assert isinstance(modules, frozenset)
    assert all(isinstance(module, str) for module in modules)
    for module in sorted(modules):
        importlib.import_module(module)
elif direction == "load":
    loader.load(source)
else:
    if name in ("CSV", "DataFrameJSONL"):
        value = importlib.import_module("pandas").DataFrame({"n": [1]})
    elif name == "MatplotlibFigure":
        value = importlib.import_module("matplotlib.figure").Figure()
    elif name == "PathOnly":
        value = source
    elif name == "Text":
        value = "value"
    elif name == "JSONL":
        value = [{"n": 1}]
    else:
        value = {"n": 1}
    loader.save(value, output)
    assert output.is_file()
    if isinstance(loader, loaders.Loader):
        try:
            loader.empty()
        except NotImplementedError:
            assert name in ("Pickle", "PathOnly")
print(json.dumps({"new": sorted(names() - before), "held": sorted(names())}))
"""


@pytest.mark.parametrize(
    ("loader", "direction", "must_import"),
    [
        pytest.param("CSV", "load", {"pandas", "numpy"}, id="CSV-load"),
        pytest.param("CSV", "save", {"pandas", "numpy"}, id="CSV-save-empty"),
        pytest.param("JSON", "load", set[str](), id="JSON-load"),
        pytest.param("JSON", "save", set[str](), id="JSON-save-empty"),
        pytest.param("YAML", "load", set[str](), id="YAML-load"),
        pytest.param("YAML", "save", {"pandas", "numpy"}, id="YAML-save-empty"),
        pytest.param("Text", "load", set[str](), id="Text-load"),
        pytest.param("Text", "save", set[str](), id="Text-save-empty"),
        pytest.param("JSONL", "load", set[str](), id="JSONL-load"),
        pytest.param("JSONL", "save", set[str](), id="JSONL-save-empty"),
        pytest.param("DataFrameJSONL", "load", {"pandas", "numpy"}, id="DataFrameJSONL-load"),
        pytest.param("DataFrameJSONL", "save", {"pandas", "numpy"}, id="DataFrameJSONL-save-empty"),
        pytest.param("Pickle", "load", set[str](), id="Pickle-load"),
        pytest.param("Pickle", "save", set[str](), id="Pickle-save-empty"),
        pytest.param("PathOnly", "load", set[str](), id="PathOnly-load"),
        pytest.param("PathOnly", "save", set[str](), id="PathOnly-save-empty"),
        pytest.param("MatplotlibFigure", "save", {"matplotlib"}, id="MatplotlibFigure-save"),
    ],
)
def test_a_loaders_declared_imports_cover_its_direction_in_fresh_interpreters(
    tmp_path: pathlib.Path, loader: str, direction: str, must_import: set[str]
) -> None:
    """Row 23's loader premise: load or save/empty imports no undeclared top-level module."""
    reports = dict[str, dict[str, list[str]]]()
    for mode in ("operations", "attributes"):
        folder = tmp_path / mode
        folder.mkdir()
        proc = subprocess.run(
            [sys.executable, "-c", _LOADER_IMPORTS, loader, direction, mode, str(folder)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        reports[mode] = cast("dict[str, list[str]]", json.loads(proc.stdout))
    imported = set(reports["operations"]["new"])
    declared = set(reports["attributes"]["held"])
    assert must_import <= imported, (loader, direction, sorted(imported))
    assert imported - declared == set(), (loader, direction, sorted(imported - declared))
