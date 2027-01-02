"""``pivot.api``: the stable programmatic interface, each function through what it promises.

The fingerprint functions are checked against what Pivot's own walk records, so a function that
drifts from a lock's value fails here; the hooks are checked through a real ``pivot repro`` and
``pivot run`` in a subprocess, as an embedder runs the command line.
"""

import collections.abc
import contextlib
import importlib
import importlib.util
import inspect
import json
import os
import pathlib
import sys
import textwrap
import types
from typing import Any, cast

import pytest
import yaml

from pivot import (
    api,
    compose,
    config,
    discovery,
    fingerprint,
    installed_distributions,
    loaded_source,
    loaders,
    project,
    registry,
    source_compilation,
    stage_def,
)
from pivot import exceptions as pivot_exceptions
from tests import helpers, installed_dists
from tests.fingerprint import source_races

_MODULE = "api_keys"

# One object behind each kind of code-manifest key a stage walk records.
_KEYS_SOURCE = """\
import dataclasses
import functools
import enum
import re
from math import floor

from pivot import stage_def

SCALE = 3
NAMES = ("a", "b")
WORD = re.compile(r"\\w+")


class Color(enum.Enum):
    RED = "red"


class Shape:
    SIDES = 4
    TONE = Color.RED

    @property
    def area(self) -> int:
        return self.SIDES * SCALE

    @functools.cached_property
    def perimeter(self) -> int:
        return self.SIDES * 4


@dataclasses.dataclass(frozen=True)
class Part:
    owner: int = 7


@dataclasses.dataclass(frozen=True)
class Bolt(Part):
    length: int = 2


@dataclasses.dataclass(frozen=True)
class Washer:
    size: int


class Opts(stage_def.StageParams):
    n: int = 1


def mark(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)

    return wrapper


def mark_scaled(func):
    @functools.wraps(func)
    def wrapper(x, scale=10):
        return func(x)

    return wrapper


@mark
def decorated(x, scale=SCALE):
    return x * scale


@mark_scaled
def rescaled(x, scale=SCALE):
    return x * scale


def helper(x, scale=SCALE, names=NAMES, opts=Opts(), listed=[1], literal=("x", "y")):
    return x * scale + len(names) + opts.n + len(listed) + len(literal)


@functools.lru_cache(maxsize=8)
def cached(x):
    return x


def use(x):
    return (
        helper(x)
        + SCALE
        + len(NAMES)
        + bool(WORD.match("a"))
        + Shape.SIDES
        + (Shape.TONE is Color.RED)
        + Part().owner
        + Bolt().length
        + Washer(1).size
        + Shape().area
        + Shape().perimeter
        + decorated(x)
        + rescaled(x)
        + floor(1.5)
        + cached(x)
    )
"""


def _keys_module(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    (root / ".pivot").mkdir()
    path = root / f"{_MODULE}.py"
    path.write_text(_KEYS_SOURCE)
    spec = importlib.util.spec_from_file_location(
        _MODULE, path, loader=discovery._ProjectSourceLoader(_MODULE, str(path))
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _MODULE, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(project, "_project_root_cache", root)
    return module


def _referent(module: types.ModuleType, ref: str) -> object:
    """The object ``ref`` (``api_keys.Shape.SIDES``) names, read attribute by attribute; the
    walk's ``<wrapper>`` segment names a decorated function's wrapper, the object it follows."""
    head, *parts = ref.split(".")
    assert head == module.__name__, ref
    found: object = module
    for part in parts:
        if part != "<wrapper>":
            found = getattr(found, part)
    return found


def test_manifest_value_gives_each_object_key_as_the_walk_records_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _keys_module(tmp_path, monkeypatch)
    manifest = fingerprint.get_stage_fingerprint(module.use)

    checked = dict[str, str]()
    walk_only = list[str]()
    for key, recorded in manifest.items():
        kind, _, ref = key.partition(":")
        if kind not in ("func", "class", "const", "default", "ext", "schema"):
            continue
        # A `default:` key is read from the function or dataclass that owns the default.
        obj = _referent(module, ref.rpartition(".")[0] if kind == "default" else ref)
        if kind == "default" and ref.rpartition(".")[2] == "cache_parameters":
            # Documented: only a walk computes an lru_cache's settings.
            with pytest.raises(ValueError, match="no object gives"):
                api.manifest_value(key, obj)
            walk_only.append(key)
            continue
        assert api.manifest_value(key, obj) == recorded, key
        checked[key] = recorded

    # Every kind and form of value this fixture makes the walk record was compared.
    assert walk_only == [f"default:{_MODULE}.cached.cache_parameters"], sorted(manifest)
    assert {key.partition(":")[0] for key in checked} == {
        "func",
        "class",
        "const",
        "default",
        "ext",
        "schema",
    }
    for key in (
        f"const:{_MODULE}.SCALE",  # a scalar
        f"const:{_MODULE}.NAMES",  # a tuple of scalars
        f"const:{_MODULE}.WORD",  # a compiled regex
        f"const:{_MODULE}.Shape.TONE",  # a member of a user Enum
        f"default:{_MODULE}.helper.scale",  # a scalar parameter default: its repr
        f"default:{_MODULE}.helper.names",  # a tuple parameter default: its text
        f"default:{_MODULE}.helper.opts",  # a StageParams default: its form's digest
        f"default:{_MODULE}.Part.owner",  # a dataclass field: its form's digest, not a repr
        f"default:{_MODULE}.Bolt.length",  # the field a subclass declares itself
        f"func:{_MODULE}.Shape.area",  # a property: its getter's hash
        f"func:{_MODULE}.Shape.perimeter",  # a cached_property: its function's hash
        f"func:{_MODULE}.decorated",  # a decorated function: the wrapped function's hash
        f"ext:{_MODULE}.floor",
        f"schema:{_MODULE}.Opts",
    ):
        assert key in checked, (key, sorted(manifest))
    assert checked[f"default:{_MODULE}.Part.owner"] != "7"


def test_manifest_value_is_none_where_pivot_records_no_text(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _keys_module(tmp_path, monkeypatch)

    assert api.manifest_value(f"const:{_MODULE}.LISTED", [1, 2]) is None
    manifest = fingerprint.get_stage_fingerprint(module.use)
    # Literal defaults, which the code hash covers and the walk records no key for.
    for parameter in ("listed", "literal"):
        assert api.manifest_value(f"default:{_MODULE}.helper.{parameter}", module.helper) is None
        assert f"default:{_MODULE}.helper.{parameter}" not in manifest
    # A field a base class declares: its key is that base's, so the subclass records none.
    assert api.manifest_value(f"default:{_MODULE}.Bolt.owner", module.Bolt) is None
    assert f"default:{_MODULE}.Bolt.owner" not in manifest
    assert f"default:{_MODULE}.Part.owner" in manifest
    # A field with no default: the walk records no `default:` key, and the value is None.
    assert api.manifest_value(f"default:{_MODULE}.Washer.size", module.Washer) is None
    assert not any(key.startswith(f"default:{_MODULE}.Washer.") for key in manifest)


def test_manifest_value_raises_lookup_error_for_a_default_its_owner_lacks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _keys_module(tmp_path, monkeypatch)

    with pytest.raises(LookupError, match="has no default 'x'"):
        api.manifest_value(f"default:{_MODULE}.helper.x", module.helper)
    with pytest.raises(LookupError, match="has no field 'gone'"):
        api.manifest_value(f"default:{_MODULE}.Part.gone", module.Part)


def test_manifest_value_reads_a_decorated_functions_default_through_its_wrapper(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The walk keys the wrapped function's default; a wrapper whose own parameter of the same
    name has another default (`scale=10`) does not change what that key holds."""
    module = _keys_module(tmp_path, monkeypatch)
    manifest = fingerprint.get_stage_fingerprint(module.use)

    for name in ("decorated", "rescaled"):
        key = f"default:{_MODULE}.{name}.scale"
        assert manifest[key] == "3", (key, sorted(manifest))
        assert api.manifest_value(key, getattr(module, name)) == "3", key
        assert api.manifest_value(key, inspect.unwrap(getattr(module, name))) == "3", key
    wrapper_key = f"default:{_MODULE}.rescaled.<wrapper>.scale"
    assert manifest[wrapper_key] == "10", sorted(manifest)
    assert api.manifest_value(wrapper_key, module.rescaled) == "10"


@pytest.mark.parametrize(
    "key",
    [
        "self:use",
        "wire:data",
        "dist:fix-lib",
        "module:api_keys",
        "byname:math",
        "dep:data:loader:pivot.loaders.JSON:config",
        "out:result:tag",
        "partial:api_keys.helper.args",
        "default:api_keys.Model.model_config",
        # A loader's keys other than its methods', whatever the dependency or output is named:
        # a name that is itself a kind would make the inner key ambiguous.
        "dep:const:func:pipeline.helper",
        "dep:data:func:pipeline.helper",
        "out:demo/make:schema:const:pipeline.SCALE",
        "out:keyed/make:left:func:pipeline.decorate",
        # A loader method's key with a newline after it is no loader method's key
        "dep:data:loader:pivot.loaders.JSON:load\n",
        "dep:data:loader:pivot.loaders.JSON:save\n",
        "dep:data:loader:pivot.loaders.JSON:empty\n",
    ],
)
def test_manifest_value_refuses_a_key_no_object_gives(key: str) -> None:
    with pytest.raises(ValueError, match="no object gives"):
        api.manifest_value(key, object())


def test_stage_fingerprint_is_the_manifest_a_run_records(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _keys_module(tmp_path, monkeypatch)
    info = helpers.registry_stage_info(module.use)

    found = api.stage_fingerprint("api/use", info)

    assert found == registry.compute_fingerprint("api/use", info)
    assert found.unsafe is False
    loader_keys = {
        key: value
        for key, value in found.manifest.items()
        if key.startswith("dep:data:loader:")
        and key.rpartition(":")[2] in ("load", "save", "empty")
    }
    assert loader_keys, sorted(found.manifest)
    for key, value in loader_keys.items():
        method = getattr(loaders.JSON, key.rpartition(":")[2])
        assert api.manifest_value(key, method) == value, key


def test_stage_fingerprint_without_the_manifest_cache_walks_the_stage(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _keys_module(tmp_path, monkeypatch)
    info = helpers.registry_stage_info(module.use)
    walked = api.stage_fingerprint("api/use", info).manifest

    def cached(stage_name: str, func: object) -> dict[str, str]:
        return {"self:use": "from the manifest cache"}

    monkeypatch.setattr(fingerprint, "get_stage_fingerprint_cached", cached)

    assert api.stage_fingerprint("api/use", info).manifest["self:use"] == "from the manifest cache"
    assert api.stage_fingerprint("api/use", info, use_manifest_cache=False).manifest == walked


def _project(root: pathlib.Path, config_text: str = "") -> pathlib.Path:
    (root / ".pivot").mkdir(parents=True)
    if config_text:
        (root / ".pivot" / "config.yaml").write_text(config_text)
    return root


def test_project_scope_reads_another_project_and_puts_back_the_first(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _project(tmp_path / "first", "core:\n  max_workers: 2\n")
    other = _project(tmp_path / "other", "core:\n  max_workers: 3\n")
    monkeypatch.setattr(project, "_project_root_cache", first)
    before = config.get_merged_config()
    assert before.core.max_workers == 2

    with api.project_scope(other):
        assert project.get_project_root() == other
        assert config.get_merged_config().core.max_workers == 3

    assert project.get_project_root() == first
    assert config.get_merged_config() is before


def test_project_scope_reads_a_relative_root_resolved_and_refuses_a_non_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = _project(tmp_path / "other")
    (tmp_path / "plain").mkdir()
    monkeypatch.chdir(tmp_path)

    with api.project_scope(pathlib.Path("other")):
        assert project.get_project_root() == other.resolve()
    with (
        pytest.raises(pivot_exceptions.ProjectNotInitializedError),
        api.project_scope(pathlib.Path("plain")),
    ):
        pass


def test_project_scope_puts_back_the_first_project_when_the_block_raises(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _project(tmp_path / "first")
    other = _project(tmp_path / "other")
    monkeypatch.setattr(project, "_project_root_cache", first)

    with pytest.raises(RuntimeError, match="inside"), api.project_scope(other):
        raise RuntimeError("inside")

    assert project.get_project_root() == first


def test_cache_files_dir_is_where_the_project_keeps_its_cache_objects(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PIVOT_CACHE_DIR", raising=False)
    plain = _project(tmp_path / "plain")
    configured = _project(tmp_path / "configured", f"cache:\n  dir: {tmp_path / 'objects'}\n")

    with api.project_scope(plain):
        assert api.cache_files_dir() == plain / ".pivot" / "cache" / "files"
    with api.project_scope(configured):
        assert api.cache_files_dir() == tmp_path / "objects" / "files"


def test_handle_pipeline_is_the_pipeline_that_made_the_handle(tmp_path: pathlib.Path) -> None:
    with compose.Pipeline("made", root=tmp_path) as made:
        handle = made.input("numbers.csv")
    other = compose.Pipeline("other", root=tmp_path)

    assert isinstance(handle, compose.ArtifactHandle)
    assert api.handle_pipeline(handle) is made
    assert api.handle_pipeline(handle) is not other


def test_is_user_module_and_find_module_spec_import_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _project(tmp_path)
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    path = tmp_path / "api_user_module.py"
    path.write_text("raise RuntimeError('imported')\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    assert api.is_user_module("api_user_module") is True
    assert api.is_user_module("json") is False
    spec = api.find_module_spec("api_user_module")
    assert spec is not None and spec.origin == str(path)
    assert api.find_module_spec("api_no_such_module") is None
    assert "api_user_module" not in sys.modules


def _install(site: pathlib.Path, name: str, *, direct_url: str | None) -> pathlib.Path:
    """An install of distribution ``name`` laid out by hand in ``site``: a package, and a
    ``.dist-info`` whose RECORD lists its files; ``direct_url`` is its ``direct_url.json``."""
    package = site / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(f"NAME = {name!r}\n")
    info = site / f"{name}-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1\n\n")
    listed = [f"{name}/__init__.py", f"{info.name}/METADATA", f"{info.name}/RECORD"]
    if direct_url is not None:
        (info / "direct_url.json").write_text(direct_url)
        listed.append(f"{info.name}/direct_url.json")
    (info / "RECORD").write_text("".join(f"{path},,\n" for path in listed))
    return package / "__init__.py"


def _local_directory(source: pathlib.Path) -> str:
    return json.dumps({"url": source.as_uri(), "dir_info": {}})


def test_distribution_key_values_give_each_install_the_key_a_stage_reaching_it_records(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = tmp_path / "one" / "lib" / "site-packages"
    second = tmp_path / "two" / "lib" / "site-packages"
    module = _install(site, "apifixlib", direct_url=_local_directory(tmp_path / "src"))
    _install(second, "apifixlib", direct_url=_local_directory(tmp_path / "src2"))
    _install(site, "apiindexlib", direct_url=None)
    pivot_dirs = (str(installed_dists.pivot_package_dir()),)
    reached = {"apifixlib": installed_dists.module_loaded_from(module)}
    alone = _key_a_stage_records(reached, site, pivot_dirs)

    monkeypatch.syspath_prepend(str(site))
    assert api.distribution_key_values("apifixlib") == [alone]
    # An install of a form Pivot gives no key (from a package index), and no install at all.
    assert api.distribution_key_values("apiindexlib") == [None]
    assert api.distribution_key_values("api-not-installed") == []

    monkeypatch.syspath_prepend(str(second))
    values = api.distribution_key_values("apifixlib")
    assert len(values) == 2 and alone in values and None not in values


def _key_a_stage_records(
    reached: dict[str, installed_distributions.ReachedModule],
    site: pathlib.Path,
    pivot_dirs: tuple[str, ...],
) -> str:
    """The value of ``dist:apifixlib`` a stage that reaches the module records, by Pivot's own
    computation for a stage (``installed_distributions.distribution_keys``)."""
    found = installed_distributions.distribution_keys(
        reached, [str(site)], pivot_dirs, foresee=None
    )
    assert found.refusals == [], found
    return found.keys["dist:apifixlib"]


def test_the_install_that_is_pivots_own_gives_no_key_as_a_stage_records_none(
    tmp_path: pathlib.Path,
) -> None:
    """An install whose files are pivot's own package directories gets no `dist:` key from the
    walk (`decide`'s first rule), so its value is None; the same install, when those directories
    are not pivot's, gets the key a stage records."""
    site = tmp_path / "one" / "lib" / "site-packages"
    module = _install(site, "apifixlib", direct_url=_local_directory(tmp_path / "src"))
    reached = {"apifixlib": installed_dists.module_loaded_from(module)}
    own = (str((site / "apifixlib").resolve()),)
    other = (str(installed_dists.pivot_package_dir()),)

    as_own = installed_distributions.distribution_keys(reached, [str(site)], own, foresee=None)
    installed_distributions.reset()
    as_other = installed_distributions.distribution_keys(reached, [str(site)], other, foresee=None)

    assert as_own.refusals == [] and "dist:apifixlib" not in as_own.keys, as_own
    assert installed_distributions.install_key_values(
        "apifixlib", [str(site)], own, foresee=None
    ) == [None]
    assert installed_distributions.install_key_values(
        "apifixlib", [str(site)], other, foresee=None
    ) == [as_other.keys["dist:apifixlib"]]


_PIVOT_PACKAGE = pathlib.Path(__file__).resolve().parents[1]

_OWN_PIPELINE = """\
import fixlib

from pivot import Pipeline, project, stage


@stage
def make() -> str:
    return f"{fixlib.value()} {project.get_project_root().name}"


with Pipeline("own") as pipeline:
    make()
"""

_OWN_ASK = """\
import json
import pathlib

import yaml

from pivot import api

(lock,) = pathlib.Path(".pivot/stages").rglob("make.lock")
manifest = yaml.safe_load(lock.read_text())["code_manifest"]
print(json.dumps({
    "lock": {key: value for key, value in manifest.items() if key.startswith("dist:")},
    "fixlib": api.distribution_key_values("fixlib"),
    "pivot": api.distribution_key_values("pivot"),
}))
"""


@pytest.mark.skipif(not os.environ.get("CI"), reason="installs pivot into a fresh venv; runs in CI")
def test_distribution_key_values_of_pivot_installed_from_a_directory_match_a_real_lock(
    tmp_path: pathlib.Path,
) -> None:
    """With pivot installed from a local directory (a form Pivot keys) and a stage that reaches
    both pivot and a library installed so too, the stage's lock records `dist:fixlib` and no
    `dist:pivot`: `distribution_key_values` gives the lock's value for the library and None for
    pivot."""
    library = tmp_path / "fixlib"
    (library / "src" / "fixlib").mkdir(parents=True)
    (library / "src" / "fixlib" / "__init__.py").write_text("def value() -> int:\n    return 1\n")
    (library / "pyproject.toml").write_text(
        '[project]\nname = "fixlib"\nversion = "0.1"\nrequires-python = ">=3.13"\n\n'
        + '[build-system]\nrequires = ["uv_build>=0.13.0,<0.14.0"]\nbuild-backend = "uv_build"\n'
    )
    pivot = pathlib.Path(
        helpers.venv_pivot(
            tmp_path / "venv", str(_PIVOT_PACKAGE), str(library), *helpers.engine_requirements()
        )
    )
    root, home = tmp_path / "project", tmp_path / "home"
    root.mkdir()
    home.mkdir()
    assert helpers.run_cli(root, home, "git", "init", "-q").returncode == 0
    assert helpers.run_cli(root, home, str(pivot), "init").returncode == 0
    (root / "pipeline.py").write_text(_OWN_PIPELINE)
    (root / "ask.py").write_text(_OWN_ASK)
    built = helpers.run_cli(root, home, str(pivot), "repro")
    assert built.returncode == 0, built.stdout + built.stderr

    asked = helpers.run_cli(root, home, str(pivot.parent / "python"), "ask.py")

    assert asked.returncode == 0, asked.stdout + asked.stderr
    found = json.loads(asked.stdout)
    assert set(found["lock"]) == {"dist:fixlib"}, found
    assert found["fixlib"] == [found["lock"]["dist:fixlib"]], found
    assert found["pivot"] == [None], found


# A project of three stages, `third` reading `first`'s output, run through `pivot.api.main` by
# `drive.py`: its hooks log what they see to `hooks.log`, and its first argument picks the plan.
_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def first() -> str:
    return "one"


@stage
def second() -> str:
    return "two"


@stage
def third(text: str) -> str:
    return text + "!"


with Pipeline("demo") as pipeline:
    third(first())
    second()
"""

_DRIVE = """\
import contextlib
import json
import pathlib
import sys

from pivot import api

LOG = pathlib.Path("hooks.log")
ALL = ["demo/first", "demo/second", "demo/third"]
# Each plan: (kept, refused). `hooked` refuses `second`; `overlap` keeps and refuses `first`;
# `dependency` keeps `third` and refuses `first`, which `third` reads; `all` refuses everything;
# `tuple` is `hooked` with its targets as a tuple, which is no list and no "whole pipeline".
PLANS = {
    "hooked": (["demo/first", "demo/third"], ["demo/second"]),
    "overlap": (ALL, ["demo/first"]),
    "dependency": (["demo/third"], ["demo/first"]),
    "all": ([], ALL),
    "tuple": (("demo/first", "demo/third"), ["demo/second"]),
}
# Plans returned as they are, whatever the request: `none-refused` refuses `second` beside the
# whole pipeline; `none` names no targets; `added` adds `second` to the request's targets;
# `empty` keeps and refuses nothing; `empty-tuple` keeps an empty tuple and refuses `second`.
FIXED = {
    "none-refused": (None, ["demo/second"]),
    "none": (None, []),
    "added": (["demo/first", "demo/second"], []),
    "empty": ([], []),
    "empty-tuple": ((), ["demo/second"]),
}


def note(*words):
    with LOG.open("a") as log:
        log.write(" ".join(words) + "\\n")


@contextlib.contextmanager
def around_load():
    note("load-start")
    yield
    note("load-end")


def after_load(pipeline):
    note("after-load", pipeline.name)


def before_run(request):
    note("before-run", json.dumps(request, sort_keys=True))
    if MODE == "passthrough":
        return api.RunPlan(targets=request["targets"], refused={})
    if MODE in FIXED:
        kept, refused = FIXED[MODE]
        return api.RunPlan(targets=kept, refused={name: "it would build here" for name in refused})
    kept, refused = PLANS[MODE]
    if request["targets"] is not None:
        kept = type(kept)(target for target in kept if target in request["targets"])
    return api.RunPlan(targets=kept, refused={name: "it would build here" for name in refused})


# Pivot's workers import the main module, so the command starts under the guard alone.
if __name__ == "__main__":
    MODE = sys.argv.pop(1)
    sys.argv[0] = "pivot"
    hooks = api.Hooks(around_load=around_load, after_load=after_load, before_run=before_run)
    api.main(None if MODE == "plain" else hooks)
"""


def _driven_project(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    root, home = tmp_path / "project", tmp_path / "home"
    root.mkdir()
    home.mkdir()
    assert helpers.run_cli(root, home, "git", "init", "-q").returncode == 0
    assert helpers.run_pivot(root, home, "init").returncode == 0
    (root / "pipeline.py").write_text(_PIPELINE)
    (root / "drive.py").write_text(_DRIVE)
    return root, home


def _drive(root: pathlib.Path, home: pathlib.Path, *args: str) -> tuple[int, str, str, list[str]]:
    done = helpers.run_cli(root, home, sys.executable, "drive.py", *args)
    log = root / "hooks.log"
    lines = log.read_text().splitlines() if log.exists() else []
    log.unlink(missing_ok=True)
    return done.returncode, done.stdout, done.stderr, lines


def _outputs(root: pathlib.Path) -> set[str]:
    data = root / "data"
    return {path.stem for path in data.rglob("*") if path.is_file()} if data.exists() else set()


def test_main_runs_repro_with_each_hook_and_reports_a_refused_target_failed(
    tmp_path: pathlib.Path,
) -> None:
    root, home = _driven_project(tmp_path)

    code, stdout, stderr, log = _drive(root, home, "hooked", "repro")

    assert code == 1, stdout + stderr
    assert "demo/second: refused: it would build here" in stderr, stderr
    # The run's own summary counts the refused target
    assert "2 ran, 0 cached, 0 blocked, 1 failed" in stdout + stderr, stdout + stderr
    assert _outputs(root) == {"first", "third"}, sorted(_outputs(root))
    request = {"force": False, "single_stage": False, "targets": None}
    assert log == [
        "load-start",
        "load-end",
        "after-load demo",
        f"before-run {json.dumps(request, sort_keys=True)}",
    ], log

    code, stdout, stderr, log = _drive(root, home, "hooked", "repro", "--json", "--force")

    assert code == 1, stdout + stderr
    events = helpers.jsonl_events(stdout)
    assert events[0]["type"] == "schema_version", events
    assert events[-1]["type"] == "execution_result", events
    assert events[-1]["failed"] == 1 and events[-1]["failed_stages"] == ["demo/second"], events
    completed = helpers.completed_stages(stdout)
    assert completed["demo/first"]["status"] == "ran", completed
    assert completed["demo/second"]["status"] == "failed", completed
    assert completed["demo/second"]["reason"] == "it would build here", completed
    assert '"force": true' in log[-1], log


def test_main_runs_run_with_the_hooks_and_single_stage_targets(tmp_path: pathlib.Path) -> None:
    root, home = _driven_project(tmp_path)

    code, stdout, stderr, log = _drive(root, home, "hooked", "run", "demo/first", "demo/second")

    assert code == 1, stdout + stderr
    assert "demo/second: refused: it would build here" in stderr, stderr
    assert _outputs(root) == {"first"}, sorted(_outputs(root))
    request = {"force": False, "single_stage": True, "targets": ["demo/first", "demo/second"]}
    assert log[-1] == f"before-run {json.dumps(request, sort_keys=True)}", log


@pytest.mark.parametrize(
    ("mode", "command", "refusal"),
    [
        ("overlap", ["repro"], "both kept and refused ['demo/first']"),
        ("dependency", ["repro"], "refused ['demo/first'], which a target it kept depends on"),
        ("none-refused", ["repro"], "names no targets beside refusing ['demo/second']"),
        ("none", ["run", "demo/first"], "names no targets for 'pivot run'"),
        ("added", ["repro", "demo/first"], "added targets ['demo/second']"),
    ],
)
def test_main_refuses_a_plan_that_would_still_run_a_refused_target(
    tmp_path: pathlib.Path, mode: str, command: list[str], refusal: str
) -> None:
    """Each plan that would run a target it refused, or one the command did not name, is an
    error before anything runs: a target kept and refused, a refused dependency of a kept
    target, refusals beside the whole pipeline (`targets=None`), a `run` plan with no target
    list, and a target the request did not name."""
    root, home = _driven_project(tmp_path)

    code, stdout, stderr, _ = _drive(root, home, mode, *command)

    assert code == 1, stdout + stderr
    assert refusal in stderr, stderr
    assert _outputs(root) == set(), sorted(_outputs(root))


@pytest.mark.parametrize(
    ("mode", "command", "code"),
    [
        ("empty", ["run", "demo/first"], 0),
        ("empty-tuple", ["repro"], 1),
    ],
)
def test_main_with_an_empty_plan_runs_nothing(
    tmp_path: pathlib.Path, mode: str, command: list[str], code: int
) -> None:
    """An empty plan runs nothing: `pivot run` whose plan keeps no target, and a plan whose
    targets are an empty tuple beside a refusal, which is no list and no "whole pipeline"."""
    root, home = _driven_project(tmp_path)

    exit_code, stdout, stderr, _ = _drive(root, home, mode, *command)

    assert exit_code == code, stdout + stderr
    assert _outputs(root) == set(), sorted(_outputs(root))


def test_main_with_every_target_refused_runs_nothing_and_keeps_the_jsonl_protocol(
    tmp_path: pathlib.Path,
) -> None:
    root, home = _driven_project(tmp_path)

    code, stdout, stderr, _ = _drive(root, home, "all", "repro", "--json")

    assert code == 1, stdout + stderr
    events = helpers.jsonl_events(stdout)
    assert [event["type"] for event in events] == [
        "schema_version",
        "stage_complete",
        "stage_complete",
        "stage_complete",
        "execution_result",
    ], events
    assert events[-1]["failed"] == 3, events
    assert _outputs(root) == set(), sorted(_outputs(root))


def test_main_with_no_hooks_runs_every_target_and_locks_what_stage_fingerprint_gives(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The control: the same project and driver with no hooks run every stage and log nothing.
    Each lock it writes records the manifest `stage_fingerprint` computes for its stage."""
    root, home = _driven_project(tmp_path)

    code, stdout, stderr, log = _drive(root, home, "plain", "repro")

    assert code == 0, stdout + stderr
    assert _outputs(root) == {"first", "second", "third"}, sorted(_outputs(root))
    assert log == []
    monkeypatch.chdir(root)
    monkeypatch.setattr(project, "_project_root_cache", root)
    pipeline = discovery.discover_pipeline(root)
    assert pipeline is not None
    for name in ("demo/first", "demo/third"):
        (lock,) = (root / ".pivot" / "stages").rglob(f"{name.split('/')[1]}.lock")
        recorded = yaml.safe_load(lock.read_text())["code_manifest"]
        assert api.stage_fingerprint(name, pipeline.get_stage(name)).manifest == recorded, name


def test_main_refuses_a_hook_it_does_not_have(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["pivot", "--help"])
    misspelled = cast("api.Hooks", cast("object", {"befor_run": print}))

    with pytest.raises(TypeError, match="No such Pivot hook: \\['befor_run'\\]"):
        api.main(misspelled)


def test_hooks_are_set_only_for_the_cli_run_main_starts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A load outside `main`, before or after it, sees no hook."""
    loads = list[str]()

    @contextlib.contextmanager
    def around_load() -> collections.abc.Iterator[None]:
        loads.append("load")
        yield

    root = _project(tmp_path / "p")
    (root / "pipeline.py").write_text(textwrap.dedent(_PIPELINE))
    monkeypatch.chdir(root)
    monkeypatch.setattr(project, "_project_root_cache", root)
    monkeypatch.setattr(sys, "argv", ["pivot", "list"])

    assert discovery.discover_pipeline(root) is not None
    assert loads == []
    with pytest.raises(SystemExit) as exited:
        api.main(api.Hooks(around_load=around_load))
    assert exited.value.code == 0
    assert loads == ["load"]

    assert discovery.discover_pipeline(root) is not None
    assert loads == ["load"]


def test_a_plan_whose_targets_are_a_tuple_still_runs_only_what_it_kept(
    tmp_path: pathlib.Path,
) -> None:
    """A hook may return any sequence; a tuple must not read as "the whole pipeline"."""
    root, home = _driven_project(tmp_path)

    code, stdout, stderr, _ = _drive(root, home, "tuple", "repro")

    assert code == 1, stdout + stderr
    assert "demo/second: refused: it would build here" in stderr, stderr
    assert _outputs(root) == {"first", "third"}, sorted(_outputs(root))


# A pipeline mapped over a producer's files: `p/cut@a` and `p/cut@b` are siblings, and a run of
# one runs neither the other nor its chain.
_MAPPED_PIPELINE = """\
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

# Modes: `instance` keeps `p/cut@a` and refuses its sibling `p/cut@b`, which is a valid plan;
# `template` keeps the mapped stage, which does run every instance, and refuses one.
_MAPPED_DRIVE = """\
import sys

from pivot import api

PLANS = {
    "instance": ["p/cut@a"],
    "template": ["p/cut"],
}


def before_run(request):
    return api.RunPlan(targets=PLANS[MODE], refused={"p/cut@b": "it would build here"})


if __name__ == "__main__":
    MODE = sys.argv.pop(1)
    sys.argv[0] = "pivot"
    api.main(None if MODE == "plain" else api.Hooks(before_run=before_run))
"""


def _mapped_project(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    root, home = tmp_path / "project", tmp_path / "home"
    root.mkdir()
    home.mkdir()
    assert helpers.run_cli(root, home, "git", "init", "-q").returncode == 0
    assert helpers.run_pivot(root, home, "init").returncode == 0
    (root / "pipeline.py").write_text(_MAPPED_PIPELINE)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "plan.yaml").write_text(yaml.safe_dump({"a": 1, "b": 2}))
    (root / "drive.py").write_text(_MAPPED_DRIVE)
    return root, home


def test_a_plan_may_refuse_one_instance_of_a_mapped_stage_and_keep_its_sibling(
    tmp_path: pathlib.Path,
) -> None:
    """A run of `p/cut@a` runs no other instance, so refusing `p/cut@b` beside it is valid.
    Its control: keeping the mapped stage itself runs every instance, so the same refusal is
    a plan that would run what it refused."""
    root, home = _mapped_project(tmp_path)
    assert helpers.run_cli(root, home, sys.executable, "drive.py", "plain", "repro").returncode == 0

    code, stdout, stderr, _ = _drive(root, home, "instance", "repro", "--force")

    assert code == 1, stdout + stderr
    assert "p/cut@b: refused: it would build here" in stderr, stderr
    # `p/plan` and the kept instance ran; the refused sibling did not, and is counted failed
    assert "✓ p/cut@a" in stdout and "p/cut@b done" not in stdout, stdout
    assert "2 ran, 0 cached, 0 blocked, 1 failed" in stdout + stderr, stdout + stderr

    code, stdout, stderr, _ = _drive(root, home, "template", "repro", "--force")

    assert code == 1, stdout + stderr
    assert "refused ['p/cut@b'], which a target it kept depends on" in stderr, stderr


# A pipeline a command names by its path and whose own stages are empty, beside the project's
# `demo` pipeline: without hooks it runs the project, as it did before `pivot.api`.
_EMPTY_PIPELINE = 'from pivot import Pipeline\n\nwith Pipeline("sub") as pipeline:\n    pass\n'


def test_a_pipeline_file_target_with_no_stages_runs_the_project_without_hooks(
    tmp_path: pathlib.Path,
) -> None:
    root, home = _driven_project(tmp_path)
    (root / "sub").mkdir()
    (root / "sub" / "pipeline.py").write_text(_EMPTY_PIPELINE)

    code, stdout, stderr, log = _drive(root, home, "plain", "repro", "sub/pipeline.py")

    assert code == 0, stdout + stderr
    assert _outputs(root) == {"first", "second", "third"}, sorted(_outputs(root))
    assert log == []


def test_a_hook_passing_an_empty_request_through_runs_nothing(tmp_path: pathlib.Path) -> None:
    """Documented in `pivot.api.main`: `repro <dir>/pipeline.py` whose pipeline has no stage of
    its own asks with `targets: []`, and a plan's empty list runs nothing, so a hook that passes
    the request through runs nothing where the command without a hook runs the project."""
    root, home = _driven_project(tmp_path)
    (root / "sub").mkdir()
    (root / "sub" / "pipeline.py").write_text(_EMPTY_PIPELINE)

    code, stdout, stderr, log = _drive(root, home, "passthrough", "repro", "sub/pipeline.py")

    assert code == 0, stdout + stderr
    request = {"force": False, "single_stage": False, "targets": []}
    assert f"before-run {json.dumps(request, sort_keys=True)}" in log, log
    assert _outputs(root) == set(), sorted(_outputs(root))


# A stage of several outputs named after kinds (`schema`, `default`), written by a user loader
# whose `save` reads a helper and a constant, and a stage whose dependency is named after a kind
# (`const`): each loader's keys are recorded under `out:<producer>:<key>:` and `dep:<name>:`.
_KEYED_OUTPUT_PIPELINE = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, loaders, stage

SHOUT = "!"


def decorate(text: str) -> str:
    return text + SHOUT


class Shout(loaders.Loader[str, str]):
    extension = ".txt"

    def save(self, value: str, path) -> None:
        path.write_text(decorate(value))

    def load(self, path) -> str:
        return path.read_text()


class Both(TypedDict):
    schema: Annotated[str, Shout()]
    default: Annotated[str, Shout()]


@stage
def make() -> Both:
    return {"schema": "s", "default": "d"}


@stage
def consume(const: Annotated[str, Shout()]) -> Annotated[str, Shout()]:
    return const + "?"


with Pipeline("keyed") as pipeline:
    consume(make()["schema"])
"""


def test_manifest_value_reads_loader_methods_under_kind_named_dependencies_and_outputs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dependency's or an output's name may be a kind (`dep:const:`, `out:<stage>:schema:`),
    so only the loader-method keys, whose form is anchored at the key's end, are read; each
    equals the real lock's. Every other key under a dependency or an output raises
    `ValueError`, never a wrong value."""
    root, home = tmp_path / "project", tmp_path / "home"
    root.mkdir()
    home.mkdir()
    assert helpers.run_cli(root, home, "git", "init", "-q").returncode == 0
    assert helpers.run_pivot(root, home, "init").returncode == 0
    (root / "pipeline.py").write_text(_KEYED_OUTPUT_PIPELINE)
    done = helpers.run_pivot(root, home, "repro")
    assert done.returncode == 0, done.stdout + done.stderr

    monkeypatch.chdir(root)
    monkeypatch.setattr(project, "_project_root_cache", root)
    path = root / "pipeline.py"
    spec = importlib.util.spec_from_file_location(
        "pipeline", path, loader=discovery._ProjectSourceLoader("pipeline", str(path))
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "pipeline", module)
    spec.loader.exec_module(module)
    methods = {"load": module.Shout.load, "save": module.Shout.save}

    read, refused = list[str](), list[str]()
    for lock in sorted((root / ".pivot" / "stages").rglob("*.lock")):
        for key, value in yaml.safe_load(lock.read_text())["code_manifest"].items():
            if not key.startswith(("dep:", "out:")) or key.endswith(":tag"):
                continue
            method = key.rpartition(":")[2]
            if ":loader:pipeline.Shout:" in key and method in methods:
                assert api.manifest_value(key, methods[method]) == value, key
                read.append(key)
            elif ":loader:" not in key:
                with pytest.raises(ValueError, match="no object gives"):
                    api.manifest_value(key, module.decorate)
                refused.append(key)

    assert {
        "dep:const:loader:pipeline.Shout:load",
        "out:keyed/make:schema:loader:pipeline.Shout:save",
        "out:keyed/make:default:loader:pipeline.Shout:save",
    } <= set(read), read
    assert {
        "dep:const:func:pipeline.decorate",
        "out:keyed/make:schema:func:pipeline.decorate",
        "out:keyed/make:default:const:pipeline.SHOUT",
    } <= set(refused), refused


def _helper_decision_value() -> str:
    return "old"


def _helper_decision_read(raw: str) -> str:
    return raw.upper()


_SEEDED_RUN = "seeded-run.jsonl"
"""The stdout of the run that seeds ``_seeded_decision_project``, kept beside the project."""


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "api-decision-projects")


def _build_decision_project(directory: pathlib.Path) -> None:
    root, _ = helpers.git_project(directory)
    helpers.create_pipeline_py(
        [_helper_decision_value, _helper_decision_read],
        path=root,
        names={"_helper_decision_value": "value", "_helper_decision_read": "read"},
        args={"read": {"raw": "value_out"}},
    )


def _build_seeded_decision_project(directory: pathlib.Path) -> None:
    """``_build_decision_project``, then `pivot repro --jsonl` once, its stdout kept beside the
    project (``_SEEDED_RUN``)."""
    _build_decision_project(directory)
    seeded = helpers.run_pivot(directory / "project", directory / "home", "repro", "--jsonl")
    helpers.ok(seeded)
    (directory / _SEEDED_RUN).write_text(seeded.stdout)


def _decision_project(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """A git project of test/value and test/read, which reads test/value's output, as
    ``helpers.git_project`` lays it out in ``tmp_path``: its root and home. Built once a
    session (``helpers.SharedProjects``)."""
    return projects.git_project("decision", _build_decision_project, tmp_path)


def _seeded_decision_project(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path, dict[str, str]]:
    """``_decision_project`` after one `pivot repro`, built once a session, and the run key of
    each stage that run reported."""
    root, home = projects.git_project("decision-seeded", _build_seeded_decision_project, tmp_path)
    return root, home, helpers.run_keys((tmp_path / _SEEDED_RUN).read_text())


class _ChainParams(stage_def.StageParams):
    value: str = "a"


_CHAIN_PARAMS_CODE = 'class _ChainParams(stage_def.StageParams):\n    value: str = "a"\n'


def _helper_chain_value(params: _ChainParams) -> str:
    return params.value


def _helper_chain_tail(raw: str) -> str:
    return raw + "!"


def _build_seeded_chain_project(directory: pathlib.Path) -> None:
    """test/a, whose output test/b reads, whose output test/c reads, after one `pivot repro`."""
    root, home = helpers.git_project(directory)
    helpers.create_pipeline_py(
        [_helper_chain_value, _helper_decision_read, _helper_chain_tail],
        path=root,
        names={"_helper_chain_value": "a", "_helper_decision_read": "b", "_helper_chain_tail": "c"},
        extra_code=_CHAIN_PARAMS_CODE,
        args={"b": {"raw": "a_out"}, "c": {"raw": "b_out"}},
    )
    helpers.ok(helpers.run_pivot(root, home, "repro"))


def _decisions(
    pipeline: api.PipelineLike, targets: list[str] | None = None, **options: Any
) -> list[dict[str, Any]]:
    decide = cast("collections.abc.Callable[..., list[dict[str, Any]]]", api.stage_decisions)
    return decide(pipeline, targets, **options)


def _load_decision_pipeline(root: pathlib.Path) -> api.PipelineLike:
    pipeline = discovery.discover_pipeline(project_root=root)
    assert pipeline is not None
    return pipeline


def _assert_reload_refusal(message: str, changed: pathlib.Path) -> None:
    """The refusal ``message`` names the source file ``changed``, whose loaded code no longer
    matches the disk, and tells the caller to load the pipeline again."""
    assert str(changed) in message, message
    assert "load the pipeline again" in message.lower(), message


def _assert_status_reports_code_changed(
    root: pathlib.Path, home: pathlib.Path, env: dict[str, str]
) -> None:
    """A fresh ``pivot status --json`` reports the one stage stale because its code changed."""
    fresh = helpers.run_pivot(root, home, "status", "--json", extra_env=env)
    helpers.ok(fresh)
    (row,) = json.loads(fresh.stdout)["stages"]
    assert (row["name"], row["status"], row["reason"]) == ("held/value", "stale", "Code changed")


def _damage(path: pathlib.Path, damage: str) -> None:
    """Remove the source file ``path``; ``unreadable`` puts a directory in its place, ``fifo`` a
    FIFO."""
    path.unlink()
    if damage == "unreadable":
        path.mkdir()
    if damage == "fifo":
        os.mkfifo(path)


@pytest.mark.parametrize("damage", ["removed", "unreadable", "fifo"])
def test_a_pipeline_held_across_a_removed_or_unreadable_source_is_refused(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, damage: str
) -> None:
    root, _, _ = _seeded_decision_project(projects, tmp_path)
    with api.project_scope(root):
        pipeline = _load_decision_pipeline(root)
        assert [row["outcome"] for row in _decisions(pipeline)] == ["skip", "skip"]
        changed = root / "pipeline.py"
        assert loaded_source.digest(str(changed)) is not None
        _damage(changed, damage)
        with pytest.raises(pivot_exceptions.PipelineConfigError) as refused:
            helpers.call_without_waiting(
                lambda: _decisions(pipeline), lambda: helpers.free_fifo(changed), timeout=10
            )
        _assert_reload_refusal(str(refused.value), changed)


def test_a_source_edited_between_load_and_the_first_call_is_refused(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, _home = _decision_project(projects, tmp_path)
    with api.project_scope(root):
        pipeline = _load_decision_pipeline(root)
        changed = root / "pipeline.py"
        assert loaded_source.digest(str(changed)) is not None
        changed.write_text(changed.read_text().replace('return "old"', 'return "new body"'))
        with pytest.raises(pivot_exceptions.PipelineConfigError) as refused:
            _decisions(pipeline)
        _assert_reload_refusal(str(refused.value), changed)


def _helper_remembered(root: pathlib.Path, spelling: str) -> tuple[compose.Pipeline, str]:
    """The pipeline of ``root``, to whose sources a caller adds ``pipeline.py``'s identity
    (``Pipeline.remember_source_files``) under its name followed by ``spelling``, with the digest
    of its bytes now; and that name."""
    pipeline = _load_decision_pipeline(root)
    assert isinstance(pipeline, compose.Pipeline)
    source = root / "pipeline.py"
    named = str(source) + spelling
    pipeline.remember_source_files(
        frozenset({(named, source_compilation.digest_of(source.read_bytes()))})
    )
    return pipeline, named


def test_a_source_remembered_by_a_name_that_spells_a_directory_is_refused(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    """A caller names `pipeline.py` with a trailing slash among its pipeline's sources: that is a
    directory's name, which a read cannot open as the file (`ENOTDIR`), so the source check after
    the decisions finds that source unreadable and refuses them, naming it as remembered, until
    the pipeline is loaded again."""
    root, _home = _decision_project(projects, tmp_path)
    with api.project_scope(root):
        pipeline, named = _helper_remembered(root, "/")
        with pytest.raises(pivot_exceptions.PipelineConfigError) as refused:
            _decisions(pipeline)

    assert f"older load of {named}." in str(refused.value), refused.value
    _assert_reload_refusal(str(refused.value), root / "pipeline.py")


def test_a_source_remembered_by_its_file_name_and_current_digest_is_decided(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    """The control of the row above: `pipeline.py` remembered by its own name, with the digest of
    its bytes now, matches the disk, and the decisions come back."""
    root, _home = _decision_project(projects, tmp_path)
    with api.project_scope(root):
        pipeline, _named = _helper_remembered(root, "")
        decided = [row["stage"] for row in _decisions(pipeline)]

    assert sorted(decided) == ["test/read", "test/value"]


_VALUE_STAGE = "from pivot import stage\n\n@stage\ndef value() -> str:\n    return 'old'\n"
_VALUE_HELPER = "def helper() -> str:\n    return 'old'\n"
_IMPORTS_VALUE = "from {module} import value\n"
_CALLS_HELPER = (
    "import {module}\nfrom pivot import stage\n\n"
    + "@stage\ndef value() -> str:\n    return {module}.helper()\n"
)
_VALUE_CONSTANT = "VALUE = 'old'\n"
_READS_CONSTANT = (
    "import {module}\nfrom pivot import stage\n\n"
    + "@stage\ndef value() -> str:\n    return {module}.VALUE\n"
)
"""A stage that reads a module's constant, which its manifest names: the stage calls no code of
that module."""
_FIRST_CALL_MODULES = [
    pytest.param("project", "first_call_local", _VALUE_STAGE, _IMPORTS_VALUE, id="local_stage"),
    pytest.param(
        "external", "first_call_external", _VALUE_STAGE, _IMPORTS_VALUE, id="external_stage"
    ),
    pytest.param(
        "external", "first_call_helper", _VALUE_HELPER, _CALLS_HELPER, id="external_helper"
    ),
]


def _first_call_project(
    tmp_path: pathlib.Path, place: str, module: str, text: str, reach: str
) -> tuple[pathlib.Path, pathlib.Path]:
    """Build the same pipeline with its stage or helper inside or outside the project."""
    root = tmp_path / "project"
    for directory in (root / ".pivot", root / ".git", tmp_path / place):
        directory.mkdir(parents=True, exist_ok=True)
    changed = tmp_path / place / f"{module}.py"
    changed.write_text(text)
    (root / "pipeline.py").write_text(
        "from pivot import Pipeline\n"
        + reach.format(module=module)
        + '\nwith Pipeline("held") as pipeline:\n    value()\n'
    )
    return root, changed


def _importable(monkeypatch: pytest.MonkeyPatch, changed: pathlib.Path) -> None:
    """Keep temporary source modules from leaking between parametrized cases."""
    monkeypatch.syspath_prepend(str(changed.parent))
    monkeypatch.setitem(sys.modules, changed.stem, None)
    monkeypatch.delitem(sys.modules, changed.stem)


def _held_project(
    tmp_path: pathlib.Path, place: str, module: str, text: str, reach: str
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path, dict[str, str]]:
    """``_first_call_project`` as a git project that ``pivot repro`` has run once, so its stage
    has a lock: its root, its home, the module's file and the environment that finds it."""
    home = helpers.git_project(tmp_path)[1]
    root, changed = _first_call_project(tmp_path, place, module, text, reach)
    env = {"PYTHONPATH": str(changed.parent)}
    helpers.ok(helpers.run_pivot(root, home, "repro", extra_env=env))
    return root, home, changed, env


_HELD_MODULES = [
    pytest.param("project", "held_local", _VALUE_STAGE, _IMPORTS_VALUE, id="local_stage"),
    pytest.param("external", "held_external", _VALUE_STAGE, _IMPORTS_VALUE, id="external_stage"),
    pytest.param("external", "held_helper", _VALUE_HELPER, _CALLS_HELPER, id="external_helper"),
]


@pytest.mark.parametrize(("place", "module", "text", "reach"), _HELD_MODULES)
def test_a_pipeline_held_across_a_source_edit_is_refused(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    place: str,
    module: str,
    text: str,
    reach: str,
) -> None:
    """The stage's module lies in the project root or in a directory outside it on the import
    path, or the stage calls a helper of a module outside it, and `pipeline.py`'s own import
    statement loads that module as discovery loads the pipeline. An edit of that module after a
    decision is refused, naming it, and a fresh `pivot status` reports the stage's code changed."""
    root, home, changed, env = _held_project(tmp_path, place, module, text, reach)
    _importable(monkeypatch, changed)
    with api.project_scope(root):
        pipeline = _load_decision_pipeline(root)
        assert loaded_source.digest(str(changed)) is not None
        first = _decisions(pipeline)
        assert [(row["stage"], row["outcome"]) for row in first] == [("held/value", "skip")]
        changed.write_text(text.replace("'old'", "'new body'"))
        with pytest.raises(pivot_exceptions.PipelineConfigError) as refused:
            _decisions(pipeline)
    _assert_reload_refusal(str(refused.value), changed)
    _assert_status_reports_code_changed(root, home, env)


@pytest.mark.parametrize(("place", "module", "text", "reach"), _FIRST_CALL_MODULES)
def test_a_module_edited_between_load_and_the_first_call_is_refused(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    place: str,
    module: str,
    text: str,
    reach: str,
) -> None:
    """Discovery's ordinary pipeline imports retain the loaded bytes, even before any decision."""
    root, changed = _first_call_project(tmp_path, place, module, text, reach)
    _importable(monkeypatch, changed)
    with api.project_scope(root):
        pipeline = _load_decision_pipeline(root)
        assert loaded_source.digest(str(changed)) is not None
        changed.write_text(text.replace("'old'", "'new body'"))
        with pytest.raises(pivot_exceptions.PipelineConfigError) as refused:
            _decisions(pipeline)
    _assert_reload_refusal(str(refused.value), changed)


@pytest.mark.parametrize(("place", "module", "text", "reach"), _FIRST_CALL_MODULES)
def test_an_unchanged_module_is_decided_on_the_first_call(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    place: str,
    module: str,
    text: str,
    reach: str,
) -> None:
    """An unchanged module must not cause a false source-change refusal."""
    root, changed = _first_call_project(tmp_path, place, module, text, reach)
    _importable(monkeypatch, changed)
    with api.project_scope(root):
        pipeline = _load_decision_pipeline(root)
        assert loaded_source.digest(str(changed)) is not None
        decided = _decisions(pipeline)
    assert [(row["stage"], row["outcome"]) for row in decided] == [("held/value", "run")]


@pytest.mark.parametrize("damage", ["removed", "unreadable", "fifo"])
def test_a_pipeline_held_across_a_removed_or_unreadable_external_helper_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """A helper module outside the project root, which the stage calls, removed or made
    unreadable after the pipeline was loaded and decided: ``stage_decisions`` refuses, naming
    the helper's file."""
    root, changed = _first_call_project(
        tmp_path, "external", "damaged_helper", _VALUE_HELPER, _CALLS_HELPER
    )
    _importable(monkeypatch, changed)
    with api.project_scope(root):
        pipeline = _load_decision_pipeline(root)
        assert loaded_source.digest(str(changed)) is not None
        assert [(row["stage"], row["outcome"]) for row in _decisions(pipeline)] == [
            ("held/value", "run")
        ]
        _damage(changed, damage)
        with pytest.raises(pivot_exceptions.PipelineConfigError) as refused:
            helpers.call_without_waiting(
                lambda: _decisions(pipeline), lambda: helpers.free_fifo(changed), timeout=10
            )
    _assert_reload_refusal(str(refused.value), changed)


_BESIDE_A_BROKEN_MAPPED_STAGE = """\
from typing import Annotated

from beside_broken import value
from pivot import Pipeline, directory, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a"}


@stage
def cut(entry: str) -> str:
    return entry + str(len(globals()))


with Pipeline("held") as pipeline:
    cut(pipeline.map(plan()))
    value()
"""
"""`held/cut`, mapped over `held/plan`'s files, calls ``globals()``, so fingerprinting it
raises; `held/value` comes from the module `beside_broken` outside the project."""

_BESIDE_A_BROKEN_PLAIN_STAGE = """\
from beside_broken import value
from pivot import Pipeline, stage


@stage
def plan() -> str:
    return "a"


@stage
def cut(entry: str) -> str:
    return entry + str(len(globals()))


with Pipeline("held") as pipeline:
    cut(plan())
    value()
"""
"""`held/cut`, a plain stage reading `held/plan`'s output, calls ``globals()``, so
fingerprinting it raises; `held/value` comes from the module `beside_broken` outside the
project."""


def _helper_template_info(pipeline: api.PipelineLike, name: str) -> registry.RegistryStageInfo:
    return pipeline.get_template(name)["info"]


def _helper_stage_info(pipeline: api.PipelineLike, name: str) -> registry.RegistryStageInfo:
    return pipeline.get_stage(name)


@pytest.mark.parametrize(
    ("pipeline_text", "info_of"),
    [
        pytest.param(_BESIDE_A_BROKEN_MAPPED_STAGE, _helper_template_info, id="mapped"),
        pytest.param(_BESIDE_A_BROKEN_PLAIN_STAGE, _helper_stage_info, id="plain"),
    ],
)
def test_a_stage_whose_fingerprint_raises_leaves_every_other_stage_held_to_its_source(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_text: str,
    info_of: collections.abc.Callable[[api.PipelineLike, str], registry.RegistryStageInfo],
) -> None:
    """A decided stage whose fingerprinting raises does not keep any other decided stage from its
    check: `held/value`'s module, edited after the load, is refused, naming its file, beside the
    stage `held/cut` whose fingerprint raises, a mapped stage or a plain one."""
    root, changed = _first_call_project(
        tmp_path, "external", "beside_broken", _VALUE_STAGE, _IMPORTS_VALUE
    )
    (root / "pipeline.py").write_text(pipeline_text)
    _importable(monkeypatch, changed)
    with api.project_scope(root):
        pipeline = _load_decision_pipeline(root)
        with pytest.raises(pivot_exceptions.PivotError, match="globals"):
            api.stage_fingerprint("held/cut", info_of(pipeline, "held/cut"))
        changed.write_text(_VALUE_STAGE.replace("'old'", "'new body'"))
        with pytest.raises(pivot_exceptions.PipelineConfigError) as refused:
            _decisions(pipeline)
    _assert_reload_refusal(str(refused.value), changed)


_REFUSED_STAGE = (
    "from pivot import stage\n\nTABLE = dict(v='old')\n\n"
    + "@stage\ndef value() -> str:\n    return TABLE['v']\n"
)
_REFUSED_CALLS_HELPER = (
    "import {module}\nfrom pivot import stage\n\nTABLE = dict(v=1)\n\n"
    + "@stage\ndef value() -> str:\n    return {module}.helper() + str(TABLE)\n"
)
_REFUSED_MODULES = [
    pytest.param("refused_external", _REFUSED_STAGE, _IMPORTS_VALUE, id="external_stage"),
    pytest.param("refused_helper", _VALUE_HELPER, _REFUSED_CALLS_HELPER, id="external_helper"),
]
"""A stage whose fingerprint Pivot refuses, because it reads a module-level dict: the stage's
module lies outside the project, or the stage, in `pipeline.py`, calls a helper of a module outside
it."""


@pytest.mark.parametrize(("module", "text", "reach"), _REFUSED_MODULES)
def test_an_external_source_of_a_stage_whose_fingerprint_raises_edited_after_a_decision_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, module: str, text: str, reach: str
) -> None:
    """The module outside the project that the refused stage's fingerprint read, edited after
    the stage was decided `cannot_run`: the next ``stage_decisions`` call refuses, naming its
    file."""
    root, changed = _first_call_project(tmp_path, "external", module, text, reach)
    _importable(monkeypatch, changed)
    with api.project_scope(root):
        pipeline = _load_decision_pipeline(root)
        assert [(row["stage"], row["outcome"]) for row in _decisions(pipeline)] == [
            ("held/value", "cannot_run")
        ]
        changed.write_text(text.replace("'old'", "'new body'"))
        with pytest.raises(pivot_exceptions.PipelineConfigError) as refused:
            _decisions(pipeline)
    _assert_reload_refusal(str(refused.value), changed)


@pytest.mark.parametrize(("module", "text", "reach"), _REFUSED_MODULES)
def test_unchanged_external_sources_of_a_stage_whose_fingerprint_raises_are_decided_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, module: str, text: str, reach: str
) -> None:
    """With no source file changed, a second ``stage_decisions`` call decides the refused stage
    `cannot_run` again and raises nothing."""
    root, changed = _first_call_project(tmp_path, "external", module, text, reach)
    _importable(monkeypatch, changed)
    with api.project_scope(root):
        pipeline = _load_decision_pipeline(root)
        first = _decisions(pipeline)
        second = _decisions(pipeline)
    assert [(row["stage"], row["outcome"]) for row in first] == [("held/value", "cannot_run")]
    assert second == first


_BROKEN_BETWEEN = """\
from pivot import Pipeline, stage


@stage
def first() -> str:
    return "first"


@stage
def broken(first: str) -> str:
    return first + str(len(globals()))


@stage
def below(broken: str) -> str:
    return broken


@stage
def apart() -> str:
    return "apart"


with Pipeline("p") as pipeline:
    below(broken=broken(first=first()))
    apart()
"""
"""`p/broken` reads ``globals()``, which fingerprinting refuses; `p/first` is above it,
`p/below` reads its output and `p/apart` reads nothing."""


def test_a_stage_whose_fingerprint_raises_waits_below_a_stage_that_runs_then_fails_alone(
    tmp_path: pathlib.Path,
) -> None:
    """Below `p/first`, which runs, `stage_decisions` decides `p/broken`, whose fingerprint
    raises, waits on it, and `p/below` waits on `p/broken`; `p/apart` runs. `pivot repro
    --keep-going` runs `p/first` and `p/apart`, fails `p/broken` alone with its fingerprint error,
    cannot_run with no run key, blocks `p/below` behind it, and exits 1. Then `stage_decisions` and
    `pivot status --json` name `p/broken` cannot_run with the run's reason, and `p/below` waits on
    it."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_BROKEN_BETWEEN)

    with api.project_scope(root):
        before = _decisions(_load_decision_pipeline(root))
    ran = helpers.run_pivot(root, home, "repro", "--keep-going", "--json")
    shown = helpers.run_pivot(root, home, "status", "--json")
    with api.project_scope(root):
        after = _decisions(_load_decision_pipeline(root))

    def outcomes(rows: list[dict[str, Any]]) -> dict[str, tuple[str, bool, list[str]]]:
        return {
            row["stage"]: (row["outcome"], row["run_key"] is None, row["waits_on"]) for row in rows
        }

    assert [row["stage"] for row in before] == ["p/first", "p/broken", "p/below", "p/apart"]
    assert outcomes(before) == {
        "p/first": ("run", False, []),
        "p/broken": ("waits", True, ["p/first"]),
        "p/below": ("waits", True, ["p/broken"]),
        "p/apart": ("run", False, []),
    }, before
    assert ran.returncode == 1, ran.stdout + ran.stderr
    completed = helpers.completed_stages(ran.stdout)
    assert {name: event["status"] for name, event in completed.items()} == {
        "p/first": "ran",
        "p/broken": "failed",
        "p/below": "blocked",
        "p/apart": "ran",
    }, completed
    broken = completed["p/broken"]
    assert (broken["outcome"], broken["run_key"]) == ("cannot_run", None), completed
    reason = broken["reason"]
    assert isinstance(reason, str), broken
    assert "Stage 'p/broken': fingerprinting failed" in reason, broken
    assert outcomes(after) == {
        "p/first": ("skip", False, []),
        "p/broken": ("cannot_run", True, []),
        "p/below": ("waits", True, ["p/broken"]),
        "p/apart": ("skip", False, []),
    }, after
    assert {row["stage"]: row for row in after}["p/broken"]["reason"] == reason, after
    helpers.ok(shown)
    statuses = {row["name"]: row for row in json.loads(shown.stdout)["stages"]}
    assert statuses["p/broken"]["reason"] == reason, statuses


_PRE_IMPORTED_MODULES = [
    pytest.param(_VALUE_STAGE, _IMPORTS_VALUE, id="external_stage"),
    pytest.param(_VALUE_HELPER, _CALLS_HELPER, id="external_helper"),
    pytest.param(_VALUE_CONSTANT, _READS_CONSTANT, id="external_constant"),
]


def _pre_import(monkeypatch: pytest.MonkeyPatch, changed: pathlib.Path) -> None:
    """Import the module ``changed`` by its name before discovery, as a program that runs Pivot
    does with a plain ``sys.path`` import: no recorder sees it compile, so discovery reads its
    bytes from the disk. The process start is placed after the file's last change, as for a
    program started after the module was written."""
    _importable(monkeypatch, changed)
    importlib.import_module(changed.stem)
    source_races.started_now(monkeypatch)


@pytest.mark.parametrize(("text", "reach"), _PRE_IMPORTED_MODULES)
def test_a_module_imported_before_discovery_and_edited_before_the_first_call_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, text: str, reach: str
) -> None:
    """A program imports a module outside the project the ordinary way, after ``pivot`` and
    before discovery, so Pivot reads its bytes from the disk when it discovers the project. The
    module is edited before the first ``stage_decisions`` call, which refuses, naming its file."""
    root, changed = _first_call_project(tmp_path, "external", "pre_imported", text, reach)
    _pre_import(monkeypatch, changed)
    with api.project_scope(root):
        pipeline = _load_decision_pipeline(root)
        assert loaded_source.digest(str(changed)) is not None
        changed.write_text(text.replace("'old'", "'new body'"))
        with pytest.raises(pivot_exceptions.PipelineConfigError) as refused:
            _decisions(pipeline)
    _assert_reload_refusal(str(refused.value), changed)


@pytest.mark.parametrize(("text", "reach"), _PRE_IMPORTED_MODULES)
def test_a_module_imported_before_discovery_and_edited_after_a_decision_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, text: str, reach: str
) -> None:
    """A program imports a module outside the project the ordinary way, after ``pivot`` and
    before discovery, so discovery's own imports are not what records its bytes, and decides the
    stages of the pipeline it loads, which a run has made current. The module is edited: the
    next ``stage_decisions`` call on the pipeline it still holds refuses, naming its file, and a
    fresh `pivot status` reports the stage's code changed."""
    root, home, changed, env = _held_project(tmp_path, "external", "pre_imported", text, reach)
    _pre_import(monkeypatch, changed)
    with api.project_scope(root):
        pipeline = _load_decision_pipeline(root)
        assert loaded_source.digest(str(changed)) is not None
        first = _decisions(pipeline)
        assert [(row["stage"], row["outcome"]) for row in first] == [("held/value", "skip")]
        changed.write_text(text.replace("'old'", "'new body'"))
        with pytest.raises(pivot_exceptions.PipelineConfigError) as refused:
            _decisions(pipeline)
    _assert_reload_refusal(str(refused.value), changed)
    _assert_status_reports_code_changed(root, home, env)


def test_stage_decisions_names_a_current_stage_skip(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, _, run_keys = _seeded_decision_project(projects, tmp_path)
    with api.project_scope(root):
        (row,) = _decisions(_load_decision_pipeline(root), ["test/value"])
    assert row == {
        "stage": "test/value",
        "outcome": "skip",
        "source": "local",
        "reason": "unchanged",
        "run_key": run_keys["test/value"],
        "waits_on": [],
    }


def test_stage_decisions_names_a_hand_edited_output_restore(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, _, run_keys = _seeded_decision_project(projects, tmp_path)
    output = root / "data/test/value.txt"
    output.unlink()
    output.write_text("hand edited")
    with api.project_scope(root):
        (row,) = _decisions(_load_decision_pipeline(root), ["test/value"])
    assert row == {
        "stage": "test/value",
        "outcome": "restore",
        "source": "local",
        "reason": "restore outputs from cache",
        "run_key": run_keys["test/value"],
        "waits_on": [],
    }
    assert output.read_text() == "hand edited", "a prediction must not restore the output"


def test_stage_decisions_names_a_row_hit_run_cache(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, home = _decision_project(projects, tmp_path)
    raw = root / "data/raw/input.txt"
    raw.parent.mkdir(parents=True)
    raw.write_text("a")
    helpers.create_pipeline_py(
        [_helper_decision_read],
        path=root,
        names={"_helper_decision_read": "read"},
        args={"read": {"raw": "pipeline.input('input.txt')"}},
    )
    first = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(first)
    key = helpers.run_keys(first.stdout)["test/read"]
    raw.write_text("b")
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    raw.write_text("a")
    with api.project_scope(root):
        (row,) = _decisions(_load_decision_pipeline(root))
    assert row == {
        "stage": "test/read",
        "outcome": "run_cache",
        "source": "local",
        "reason": "local run cache",
        "run_key": key,
        "waits_on": [],
    }


def test_stage_decisions_names_a_changed_stage_run(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, home, _ = _seeded_decision_project(projects, tmp_path)
    path = root / "pipeline.py"
    path.write_text(path.read_text().replace('return "old"', 'return "new body"'))
    with api.project_scope(root):
        (row,) = _decisions(_load_decision_pipeline(root), ["test/value"])
    assert (row["stage"], row["outcome"], row["source"], row["reason"], row["waits_on"]) == (
        "test/value",
        "run",
        None,
        "Code changed",
        [],
    )
    ran = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(ran)
    assert row["run_key"] == helpers.run_keys(ran.stdout)["test/value"]


def test_stage_decisions_names_a_missing_dependency_cannot_run(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, _home = _decision_project(projects, tmp_path)
    helpers.create_pipeline_py(
        [_helper_decision_read],
        path=root,
        names={"_helper_decision_read": "read"},
        args={"read": {"raw": "pipeline.input('data/raw/absent.txt', path='data/raw/absent.txt')"}},
    )
    with api.project_scope(root):
        (row,) = _decisions(_load_decision_pipeline(root))
    assert row == {
        "stage": "test/read",
        "outcome": "cannot_run",
        "source": None,
        "reason": "Missing deps: data/raw/absent.txt",
        "run_key": None,
        "waits_on": [],
    }


def test_stage_decisions_names_a_stage_below_a_change_waits(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, _home = _decision_project(projects, tmp_path)
    with api.project_scope(root):
        rows = _decisions(_load_decision_pipeline(root))
    assert [(row["stage"], row["outcome"], row["waits_on"]) for row in rows] == [
        ("test/value", "run", []),
        ("test/read", "waits", ["test/value"]),
    ]
    assert rows[1]["run_key"] is None
    assert rows[1]["reason"] == "Upstream stale (test/value)"


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        pytest.param(
            {"test/a": {"value": "new"}},
            [
                ("test/a", "run", list[str]()),
                ("test/b", "waits", ["test/a"]),
                ("test/c", "waits", ["test/b"]),
            ],
            id="first-stage-runs",
        ),
        pytest.param(
            None,
            [(stage, "skip", list[str]()) for stage in ("test/a", "test/b", "test/c")],
            id="unchanged",
        ),
    ],
)
def test_stage_decisions_single_stage_with_no_targets_decides_as_a_run_naming_every_stage(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    params: dict[str, dict[str, str]] | None,
    expected: list[tuple[str, str, list[str]]],
) -> None:
    """With no targets, `stage_decisions(single_stage=True)` decides the chain test/a, test/b,
    test/c as with every stage named, as `pivot run` of all three decides it: below a test/a
    that runs, its params changed, test/b waits on it and test/c on test/b, though the workspace
    still holds the output test/b's lock records; in the unchanged chain each skips."""
    root, _home = projects.git_project("chain-seeded", _build_seeded_chain_project, tmp_path)
    if params is not None:
        (root / "params.yaml").write_text(yaml.safe_dump(params))
    with api.project_scope(root):
        pipeline = _load_decision_pipeline(root)
        unnamed = _decisions(pipeline, single_stage=True)
        named = _decisions(pipeline, ["test/a", "test/b", "test/c"], single_stage=True)

    assert [(row["stage"], row["outcome"], row["waits_on"]) for row in unnamed] == expected
    assert unnamed == named


def test_stage_decisions_lists_the_execution_order_with_a_mapped_stage_in_place(
    tmp_path: pathlib.Path,
) -> None:
    root, _home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(helpers.MAPPED_FILE_PIPELINE)
    with api.project_scope(root):
        rows = _decisions(_load_decision_pipeline(root))
    assert [(row["stage"], row["outcome"], row["waits_on"]) for row in rows] == [
        ("p/plan", "run", []),
        ("p/cut", "waits", ["p/plan"]),
    ]
    assert rows[1]["run_key"] is None


# p/plan writes a file per letter of p/source's output, and p/cut is mapped over them
_UPSTREAM_MAPPED_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def source() -> str:
    return "ab"


@stage
def plan(source: str) -> Annotated[dict[str, str], directory]:
    return {f"{letter}.txt": letter for letter in source}


@stage
def cut(entry: str) -> str:
    return entry


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan(source())))
"""


def test_stage_decisions_single_stage_expands_a_mapped_stage_once_its_producer_is_current(
    tmp_path: pathlib.Path,
) -> None:
    """p/source's code changes but not its output. `stage_decisions(single_stage=True)` with no
    targets decides as `pivot run` naming every stage: p/source runs, p/plan, which reads its
    output, waits on it, and p/cut waits on p/plan, unexpanded. Named alone, p/plan reads
    p/source's output from the workspace and skips, as `pivot run p/plan --dry-run` decides it.
    Once `pivot commit` has recorded p/source, which makes p/plan current with its upstream, the
    call with no targets expands p/cut, each instance decided as `stage_decisions` decides it."""
    root, home = helpers.git_project(tmp_path)
    path = root / "pipeline.py"
    path.write_text(_UPSTREAM_MAPPED_PIPELINE)
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    path.write_text(path.read_text().replace('return "ab"', 'return "a" + "b"'))

    with api.project_scope(root):
        every = _decisions(_load_decision_pipeline(root), single_stage=True)
    with api.project_scope(root):
        alone = _decisions(_load_decision_pipeline(root), ["p/plan"], single_stage=True)
    run_plan = helpers.run_pivot(root, home, "run", "p/plan", "--dry-run", "--json")
    helpers.ok(run_plan)
    helpers.ok(helpers.run_pivot(root, home, "commit"))
    with api.project_scope(root):
        expanded = _decisions(_load_decision_pipeline(root), single_stage=True)
    with api.project_scope(root):
        committed = _decisions(_load_decision_pipeline(root))

    assert [(row["stage"], row["outcome"], row["waits_on"]) for row in every] == [
        ("p/source", "run", []),
        ("p/plan", "waits", ["p/source"]),
        ("p/cut", "waits", ["p/plan"]),
    ], every
    assert [(row["stage"], row["outcome"]) for row in alone] == [("p/plan", "skip")], alone
    assert json.loads(run_plan.stdout)["stages"]["p/plan"]["would_run"] is False, run_plan.stdout
    assert [(row["stage"], row["outcome"]) for row in expanded] == [
        ("p/source", "skip"),
        ("p/plan", "skip"),
        ("p/cut@a", "skip"),
        ("p/cut@b", "skip"),
    ], expanded
    assert [row for row in expanded if row["stage"].startswith("p/cut")] == [
        row for row in committed if row["stage"].startswith("p/cut")
    ], committed


def test_stage_decisions_refuses_the_remote_with_single_stage(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, _home = _decision_project(projects, tmp_path)
    with api.project_scope(root), pytest.raises(ValueError) as refused:
        _decisions(_load_decision_pipeline(root), single_stage=True, remote_run_cache=True)
    message = str(refused.value)
    assert "remote_run_cache" in message, message
    assert "single_stage" in message, message


def test_stage_decisions_refuses_a_moved_state_dir(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, _home = _decision_project(projects, tmp_path)
    with api.project_scope(root):
        pipeline = _load_decision_pipeline(root)
    (root / ".pivot/config.yaml").write_text("core:\n  state_dir: moved\n")
    with pytest.raises(pivot_exceptions.PipelineConfigError, match="Load the pipeline again"):
        _decisions(pipeline)
