import pathlib
import subprocess

import pytest
from tests import helpers

from pivot import api, exceptions, fingerprint

_HEADER = "from typing import Annotated\n\nfrom pivot import Pipeline, StageParams, metric, stage\n"
_WORDS = "alpha beta\ngamma delta epsilon\nzeta\n"
_STAGE = "p/count"
_LIMIT_KEY = "const:pipeline.LIMIT"
_SCALAR_LIMIT = "\nLIMIT = 3\n"

# A stage named like the `str` method that the stage `count` calls.
_SPLIT_STAGE = '\n\n@stage\ndef split(text: str) -> str:\n    return "\\n".join(text.split())\n'
_BOTH_STAGES = "    split(text)\n    count(text)\n"

# The stage `count` returns the sum of a function `per_line` over the lines of its input.
_TOTAL_PER_LINE = '    return {"total": sum(map(per_line, text.splitlines()))}\n'

# The three forms of code nested in the stage `count`, each its own code object, applying
# `{expr}` to every line `w` of its input: a generator expression, a lambda, a nested function.
_FORMS = (
    ("generator", '    return {"total": sum({expr} for w in text.splitlines())}\n'),
    ("lambda", "    per_line = lambda w: {expr}\n" + _TOTAL_PER_LINE),
    ("nested-def", "    def per_line(w: str) -> int:\n        return {expr}\n\n" + _TOTAL_PER_LINE),
)

_PARAMS_LIMIT = (
    "\n\nclass CountParams(StageParams):\n    LIMIT: int = 2\n"
    + "\n\n# Unrelated to the field of the same name.\nLIMIT = 3\n"
)
_PARAMS_CALL = "    count(text, params=CountParams())\n"
_PARAMS_SIGNATURE = "text: str, params: CountParams"

_SCALE_MODULE = {"ncg_scale.py": "def scale(n: int) -> int:\n    return n * 2\n"}


def _helper_pipeline(top: str, count: str, calls: str = "    count(text)\n") -> str:
    """`pipeline.py` with `top` at module level and the stage `count` (`_helper_count`), whose
    pipeline `p` runs `calls` on the text of the input `words.txt`."""
    return (
        _HEADER
        + top
        + "\n\n"
        + count
        + '\n\nwith Pipeline("p") as pipeline:\n'
        + '    text = pipeline.input("words.txt", t=str)\n'
        + calls
    )


def _helper_count(body: str, signature: str = "text: str") -> str:
    """The stage `count` with the parameters `signature` and the body `body`."""
    return f"@stage\ndef count({signature}) -> Annotated[dict, metric]:\n{body}"


def _helper_discover(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_text: str,
    files: dict[str, str] | None = None,
) -> api.RegistryStageInfo:
    """The registry entry of the stage `p/count` of the project `pipeline_text` and `files`
    make."""
    project_files = {"data/raw/words.txt": _WORDS, **(files or {})}
    pipeline = helpers.discover_project(tmp_path, monkeypatch, project_files, pipeline_text)
    return pipeline.get_stage(_STAGE)


def _helper_walked(info: api.RegistryStageInfo) -> dict[str, str]:
    """The manifest of the stage `p/count`, walked whatever the manifest cache holds."""
    return api.stage_fingerprint(_STAGE, info, use_manifest_cache=False).manifest


def _helper_cached(info: api.RegistryStageInfo) -> dict[str, str]:
    """The manifest of the stage `p/count` as a run computes it, the manifest cache included;
    the cache row that a miss computes is written to the state directory before it returns."""
    manifest = api.stage_fingerprint(_STAGE, info).manifest
    fingerprint.flush_and_close()
    return manifest


def _helper_edit_global(
    info: api.RegistryStageInfo, monkeypatch: pytest.MonkeyPatch, name: str, value: object
) -> None:
    """Bind the global `name` of `pipeline.py` to `value`, editing no source."""
    namespace = info["func"].__globals__
    assert namespace["__name__"] == "pipeline", "the stage's globals must be pipeline.py's"
    assert name in namespace, f"pipeline.py must define {name}"
    monkeypatch.setitem(namespace, name, value)


def _helper_dependencies(manifest: dict[str, str]) -> set[str]:
    """The keys of `manifest` that name a dependency of the stage's code."""
    return {
        key for key in manifest if key.startswith(("func:", "const:", "class:", "ext:", "module:"))
    }


def _helper_status(tmp_path: pathlib.Path, pipeline_text: str) -> subprocess.CompletedProcess[str]:
    """`pivot status` in a git repository that holds `pipeline_text` as its `pipeline.py` and the
    input `words.txt`, after `pivot init`."""
    home = tmp_path / "home"
    project = tmp_path / "project"
    (project / "data" / "raw").mkdir(parents=True)
    (project / "data" / "raw" / "words.txt").write_text(_WORDS)
    (project / "pipeline.py").write_text(pipeline_text)
    subprocess.run(["git", "init", "-q"], cwd=project, check=True)
    init = helpers.run_pivot(project, home, "init")
    assert init.returncode == 0, init.stdout + init.stderr
    return helpers.run_pivot(project, home, "status")


# An attribute that nested code reads names no global ---------------------------------------------


_ATTRIBUTE_FORMS = [
    pytest.param(text.replace("{expr}", "len(w.split())"), id=f"{row}-{name}")
    for row, (name, text) in zip(("N1", "N2", "N3"), _FORMS, strict=True)
]


@pytest.mark.parametrize("body", _ATTRIBUTE_FORMS)
def test_an_attribute_read_in_nested_code_adds_no_edge_to_the_global_of_its_name(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    """N1-N3: `pipeline.py` defines the stage `split`, and the code nested in the stage `count`
    calls the method `w.split()`. The stage fingerprints, and no entry names `split`: the
    attribute is not the global, whose stage wrapper Pivot would refuse."""
    info = _helper_discover(
        tmp_path,
        monkeypatch,
        _helper_pipeline(_SPLIT_STAGE, _helper_count(body), _BOTH_STAGES),
    )

    manifest = _helper_walked(info)

    assert [key for key in manifest if "split" in key] == [], manifest
    assert "self:count" in manifest, manifest


@pytest.mark.parametrize("body", _ATTRIBUTE_FORMS)
def test_status_of_a_stage_whose_nested_code_reads_an_attribute_named_like_a_stage(
    tmp_path: pathlib.Path, body: str
) -> None:
    """N1-N3 through the installed `pivot`: `pivot status` of that project succeeds and refuses
    no variable that the stage `split` captures."""
    status = _helper_status(
        tmp_path, _helper_pipeline(_SPLIT_STAGE, _helper_count(body), _BOTH_STAGES)
    )

    message = status.stdout + status.stderr
    assert status.returncode == 0, message
    assert "captures non-scalar variable" not in message, message
    assert "p/count" in status.stdout, message


def test_an_attribute_read_in_the_stages_own_body_adds_no_edge_to_the_global_of_its_name(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N4: the stage `count` calls `text.split()` in its own body, beside the stage `split`: no
    entry names `split`."""
    info = _helper_discover(
        tmp_path,
        monkeypatch,
        _helper_pipeline(
            _SPLIT_STAGE,
            _helper_count('    return {"total": len(text.split())}\n'),
            _BOTH_STAGES,
        ),
    )

    manifest = _helper_walked(info)

    assert [key for key in manifest if "split" in key] == [], manifest
    assert "self:count" in manifest, manifest


_PARAMS_FORMS = [
    pytest.param(text.replace("{expr}", "min(len(w), params.LIMIT)"), id=f"N8-{name}")
    for name, text in _FORMS
]


@pytest.mark.parametrize("body", _PARAMS_FORMS)
def test_an_attribute_named_like_a_scalar_global_records_no_constant_and_no_change(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    """N8, walked: the nested code reads the field `params.LIMIT`, and `pipeline.py` also binds
    an unrelated `LIMIT = 3`. No `const:` entry names the global, and a new value of it leaves
    the manifest as it was."""
    info = _helper_discover(
        tmp_path,
        monkeypatch,
        _helper_pipeline(_PARAMS_LIMIT, _helper_count(body, _PARAMS_SIGNATURE), _PARAMS_CALL),
    )
    before = _helper_walked(info)
    _helper_edit_global(info, monkeypatch, "LIMIT", 4)

    after = _helper_walked(info)

    assert _LIMIT_KEY not in before, before
    assert after == before, "a global that the stage does not read must not change its manifest"


@pytest.mark.parametrize("body", _PARAMS_FORMS)
def test_an_attribute_named_like_a_scalar_global_keeps_the_manifest_cache_hit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    """N8, through the manifest cache: after a first fingerprint wrote the cache row, a new
    value of the unrelated global `LIMIT` gives the same manifest, as the row records no read of
    it."""
    info = _helper_discover(
        tmp_path,
        monkeypatch,
        _helper_pipeline(_PARAMS_LIMIT, _helper_count(body, _PARAMS_SIGNATURE), _PARAMS_CALL),
    )
    before = _helper_cached(info)
    _helper_edit_global(info, monkeypatch, "LIMIT", 4)

    after = _helper_cached(info)

    assert _LIMIT_KEY not in before, before
    assert after == before, "a global that the stage does not read must not change its manifest"


# Globals that nested code reads by name ----------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(text.replace("{expr}", "min(len(w), LIMIT)"), id=f"N5-{name}")
        for name, text in _FORMS
    ],
)
def test_a_scalar_global_nested_code_reads_is_recorded_by_its_value(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    """N5: the nested code reads the scalar `LIMIT = 3`. The manifest records it by value, and
    after it becomes 4 both a walk and a manifest-cache lookup, whose row read 3, record 4."""
    info = _helper_discover(
        tmp_path, monkeypatch, _helper_pipeline(_SCALAR_LIMIT, _helper_count(body))
    )
    before = _helper_cached(info)
    _helper_edit_global(info, monkeypatch, "LIMIT", 4)

    walked = _helper_walked(info)
    cached = _helper_cached(info)

    assert before.get(_LIMIT_KEY) == "3", before
    assert walked.get(_LIMIT_KEY) == "4", walked
    assert cached == walked, "the cache row read the old value, so the lookup must miss"


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(text.replace("{expr}", "TABLE.get(w, 0)"), id=f"N6-{name}")
        for name, text in _FORMS
    ],
)
def test_a_mutable_global_nested_code_reads_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    """N6: the nested code reads the dict `TABLE`, which Pivot refuses, naming it."""
    info = _helper_discover(
        tmp_path,
        monkeypatch,
        _helper_pipeline('\nTABLE = {"zeta": 1}\n', _helper_count(body)),
    )

    with pytest.raises(exceptions.PivotError, match="'TABLE'"):
        _helper_walked(info)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            "    class Cap:\n        size = LIMIT\n\n"
            + '    return {"total": min(len(text.splitlines()), Cap.size)}\n',
            id="N7-class-body",
        ),
        pytest.param(
            "    class Cap[T]:\n        size = LIMIT\n\n"
            + '    return {"total": min(len(text.splitlines()), Cap.size)}\n',
            id="N7-generic-class-body",
        ),
        pytest.param(
            "    class Cap:\n        type Bound = list[LIMIT]\n\n"
            + "    size = Cap.Bound.__value__.__args__[0]\n"
            + '    return {"total": min(len(text.splitlines()), size)}\n',
            id="N7-type-alias-in-class-body",
        ),
        pytest.param(
            "    class Cap:\n"
            + "        def first[T](self, item: T) -> list[LIMIT]:\n"
            + "            return [item]\n\n"
            + '    size = Cap.first.__annotations__["return"].__args__[0]\n'
            + '    return {"total": min(len(text.splitlines()), size)}\n',
            id="N7-generic-method-annotation",
        ),
    ],
)
def test_a_global_a_nested_class_body_or_annotation_scope_reads_is_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    """N7: a class body nested in the stage reads `LIMIT` by `LOAD_NAME` (also inside the code of
    a generic class's parameters), and an annotation scope inside a class body (a `type` alias, a
    generic method's annotations) reads it by `LOAD_FROM_DICT_OR_GLOBALS`. The manifest records
    it, and then its new value."""
    info = _helper_discover(
        tmp_path, monkeypatch, _helper_pipeline(_SCALAR_LIMIT, _helper_count(body))
    )
    before = _helper_walked(info)
    _helper_edit_global(info, monkeypatch, "LIMIT", 4)

    after = _helper_walked(info)

    assert before.get(_LIMIT_KEY) == "3", before
    assert after.get(_LIMIT_KEY) == "4", after


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(text.replace("{expr}", "len(split(w).splitlines())"), id=f"N9-{name}")
        for name, text in _FORMS
    ],
)
def test_nested_code_that_calls_a_stage_by_name_is_refused_through_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    """N9: the nested code calls the stage function `split` by name, a genuine reference: the
    walk reaches the stage wrapper and refuses what it captures."""
    info = _helper_discover(
        tmp_path,
        monkeypatch,
        _helper_pipeline(_SPLIT_STAGE, _helper_count(body), _BOTH_STAGES),
    )

    with pytest.raises(exceptions.PivotError) as refused:
        _helper_walked(info)

    message = str(refused.value)
    assert "'_active_pipeline'" in message, message
    assert "Reached through: global 'split' -> global '_active_pipeline'" in message, message


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(text.replace("{expr}", "min(_width(w), LIMIT)"), id=f"N10-{name}")
        for name, text in _FORMS
    ],
)
def test_nested_code_reading_no_attribute_records_its_helper_and_constant(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    """N10: the nested code names no attribute: it calls the helper `_width`, reads `LIMIT` and
    calls the builtin `min`. The stage's dependencies are the helper, the constant and the
    module that binds them, and no entry names the builtin."""
    info = _helper_discover(
        tmp_path,
        monkeypatch,
        _helper_pipeline(
            _SCALAR_LIMIT + "\n\ndef _width(line: str) -> int:\n    return len(line)\n",
            _helper_count(body),
        ),
    )

    manifest = _helper_walked(info)

    assert _helper_dependencies(manifest) == {
        "func:pipeline._width",
        "const:pipeline.LIMIT",
        "module:pipeline",
    }, manifest
    assert manifest[_LIMIT_KEY] == "3", manifest
    width = info["func"].__globals__["_width"]
    assert manifest["func:pipeline._width"] == api.manifest_value("func:pipeline._width", width)


@pytest.mark.parametrize(
    "assignment",
    [
        pytest.param("        MARK = len(w)\n", id="N11-store"),
        pytest.param("        MARK = len(w)\n        del MARK\n", id="N11-store-and-delete"),
    ],
)
def test_a_global_nested_code_only_assigns_or_deletes_is_not_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, assignment: str
) -> None:
    """N11: a nested function declares `global MARK` and only assigns or deletes it, never
    reading it: the manifest records no `MARK = 1`."""
    body = (
        "    def per_line(w: str) -> int:\n        global MARK\n"
        + assignment
        + "        return len(w)\n\n"
        + _TOTAL_PER_LINE
    )
    info = _helper_discover(
        tmp_path, monkeypatch, _helper_pipeline("\nMARK = 1\n", _helper_count(body))
    )

    manifest = _helper_walked(info)

    assert [key for key in manifest if key.endswith(".MARK")] == [], manifest
    assert "self:count" in manifest, manifest


def test_a_global_nested_code_reads_before_assigning_is_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N11, read: the nested function assigns `MARK = MARK + len(w)`, which reads the global, and
    the manifest records it by value."""
    body = (
        "    def per_line(w: str) -> int:\n        global MARK\n"
        + "        MARK = MARK + len(w)\n        return len(w)\n\n"
        + _TOTAL_PER_LINE
    )
    info = _helper_discover(
        tmp_path, monkeypatch, _helper_pipeline("\nMARK = 1\n", _helper_count(body))
    )

    manifest = _helper_walked(info)

    assert manifest.get("const:pipeline.MARK") == "1", manifest


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            "    def per_line(w: str) -> int:\n        from ncg_scale import scale\n\n"
            + "        return scale(len(w))\n\n"
            + _TOTAL_PER_LINE,
            id="N12-from-import",
        ),
        pytest.param(
            "    def per_line(w: str) -> int:\n        import ncg_scale\n\n"
            + "        return ncg_scale.scale(len(w))\n\n"
            + _TOTAL_PER_LINE,
            id="N12-import",
        ),
    ],
)
def test_a_project_module_a_nested_function_imports_stays_tracked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    """N12: a nested function imports the project module `ncg_scale`, which `pipeline.py` also
    imports, and calls its `scale`: the walk of the stage's body imports records the module and
    the helper, and nothing else."""
    info = _helper_discover(
        tmp_path,
        monkeypatch,
        _helper_pipeline("import ncg_scale\n", _helper_count(body)),
        _SCALE_MODULE,
    )

    manifest = _helper_walked(info)

    assert _helper_dependencies(manifest) == {"func:ncg_scale.scale", "module:ncg_scale"}, manifest
    scale = info["func"].__globals__["ncg_scale"].scale
    assert manifest["func:ncg_scale.scale"] == api.manifest_value("func:ncg_scale.scale", scale)
