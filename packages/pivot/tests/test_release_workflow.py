"""The Release workflow releases the commit its ``Tests`` run passed, while main moves on.

``.github/workflows/release.yaml`` runs when a ``Tests`` run on main passes and checks out that
run's commit. ``scripts/release_gate.py`` then decides whether the commit releases now: not when
a ``v*`` tag already contains it, and not while ``.github/known-regressions`` holds releases.
semantic-release runs ``version --no-commit``: it writes the version into the working tree for
the build, tags the tested commit and pushes only the tag. The command before it committed the
version and pushed that commit to main, which semantic-release refuses once another pull request
has merged during the ``Tests`` run, and one usually has.

The gate tests run everywhere. The semantic-release tests need uv and PyPI, so they run in CI,
which names uv in ``PIVOT_TEST_UV``. Every test works on a temporary repository and a bare
remote, with no GitHub variable or token in its environment: nothing reaches GitHub or PyPI.
"""

from __future__ import annotations

import io
import os
import pathlib
import shlex
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from typing import TYPE_CHECKING, Any, TypedDict

import pytest
import yaml

from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Mapping

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_GATE = _REPO_ROOT / "scripts" / "release_gate.py"
_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "release.yaml"
_REGRESSIONS = ".github/known-regressions"
_REGRESSIONS_HEADER = "# Known regressions on main, one line each.\n"
_A_REGRESSION = "pivot status crashes on an empty lock file (#900); fix in #901\n"
_HEAD_SHA = "${{ github.event.workflow_run.head_sha }}"

_NEEDS_UV = pytest.mark.skipif(
    not os.environ.get("CI"), reason="runs semantic-release and builds wheels; runs in CI"
)

# What semantic-release and its build command read: the version files, the two packages the build
# makes wheels of, the script that writes pivot-tui's bound, and the third member of the workspace,
# which the build leaves out (the Release workflow builds it in jobs of its own).
_RELEASE_FILES = (
    "pyproject.toml",
    "packages/incremental-python/pyproject.toml",
    "scripts/set_tui_pivot_bound.py",
    "packages/pivot/pyproject.toml",
    "packages/pivot/README.md",
    "packages/pivot/LICENSE",
    "packages/pivot/src/pivot",
    "packages/pivot-tui/pyproject.toml",
    "packages/pivot-tui/README.md",
    "packages/pivot-tui/LICENSE",
    "packages/pivot-tui/src/pivot_tui",
)
# A module whose text differs between the tested commit and main's head, so a wheel shows which
# of the two it was built from.
_PROBE = "packages/pivot/src/pivot/_release_probe.py"


@pytest.fixture
def git_env(tmp_path: pathlib.Path) -> dict[str, str]:
    """This process's environment without the developer's git config, any ``GIT_*`` variable,
    any GitHub variable or any token, so semantic-release finds no GitHub repository to reach.

    Dropping ``GIT_*`` drops the ``maintenance.auto`` entry the conftest adds through
    ``GIT_CONFIG_COUNT``, so the config file turns it off itself: these tests commit, and git
    2.47 and later start ``git maintenance run --auto`` in the background after a commit."""
    config = tmp_path / "gitconfig"
    config.write_text(
        "[user]\n\tname = test\n\temail = test@example.invalid\n[init]\n\tdefaultBranch = main\n"
        + "[maintenance]\n\tauto = false\n",
        encoding="utf-8",
    )
    env = {
        key: value
        for key, value in helpers.clean_env().items()
        if not key.startswith(("GIT_", "GITHUB_", "GH_")) and "TOKEN" not in key
    }
    env["GIT_CONFIG_GLOBAL"] = str(config)
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def _git(cwd: pathlib.Path, env: Mapping[str, str], *args: str) -> str:
    ran = subprocess.run(
        ["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=False
    )
    assert ran.returncode == 0, f"git {shlex.join(args)}: {ran.stdout}{ran.stderr}"
    return ran.stdout.strip()


def _commit(
    work: pathlib.Path,
    env: Mapping[str, str],
    message: str,
    *,
    regressions: str = "",
    files: Mapping[str, str] | None = None,
) -> str:
    """Commit ``files`` and a ``.github/known-regressions`` recording ``regressions``; return the
    commit."""
    for rel, text in {_REGRESSIONS: _REGRESSIONS_HEADER + regressions, **(files or {})}.items():
        path = work / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(work, env, "add", "--all")
    _git(work, env, "commit", "--quiet", "--allow-empty", "-m", message)
    return _git(work, env, "rev-parse", "HEAD")


class _Moved(TypedDict):
    origin: pathlib.Path
    work: pathlib.Path
    tested: str
    head: str


def _main_moved_past_the_tested_commit(
    tmp_path: pathlib.Path,
    env: Mapping[str, str],
    *,
    tested_regressions: str = "",
    head_regressions: str = "",
    files: Mapping[str, str] | None = None,
    released: str = "v0.1.0",
) -> _Moved:
    """A bare ``origin`` whose main has a release tagged ``released``, the tested commit, and a
    commit merged during the tested commit's ``Tests`` run (main's head)."""
    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    _git(tmp_path, env, "init", "--quiet", "--bare", str(origin))
    _git(tmp_path, env, "init", "--quiet", str(work))
    _git(work, env, "remote", "add", "origin", str(origin))
    _commit(work, env, "chore: the tree of the last release", files=files)
    _git(work, env, "tag", released)
    tested = _commit(
        work,
        env,
        "fix: the commit whose Tests run passed",
        regressions=tested_regressions,
        files={_PROBE: "COMMIT = 'tested'\n"},
    )
    head = _commit(
        work,
        env,
        "fix: a pull request merged during that Tests run",
        regressions=head_regressions,
        files={_PROBE: "COMMIT = 'head'\n"},
    )
    _git(work, env, "push", "--quiet", "origin", "main", released)
    return _Moved(origin=origin, work=work, tested=tested, head=head)


def _release_checkout(
    tmp_path: pathlib.Path, env: Mapping[str, str], origin: pathlib.Path, commit: str
) -> pathlib.Path:
    """A clone of ``origin`` at ``commit`` on a branch named main, as the Release job makes it."""
    checkout = tmp_path / "release-checkout"
    _git(tmp_path, env, "clone", "--quiet", str(origin), str(checkout))
    _git(checkout, env, "checkout", "--quiet", commit)
    _git(checkout, env, "checkout", "--quiet", "-B", "main")
    return checkout


def _outputs(path: pathlib.Path) -> dict[str, str]:
    """The single-line step outputs a command appended to the ``GITHUB_OUTPUT`` file ``path``.
    semantic-release writes its one multi-line output, ``release_notes``, after all of them."""
    outputs = dict[str, str]()
    for line in path.read_text("utf-8").splitlines():
        key, _, value = line.partition("=")
        if "<<" in key:
            break
        outputs[key] = value
    return outputs


def _run_gate(
    checkout: pathlib.Path, env: Mapping[str, str], commit: str
) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
    output = checkout.parent / "gate-output"
    output.write_text("", encoding="utf-8")
    ran = subprocess.run(
        [sys.executable, str(_GATE), commit],
        cwd=checkout,
        env={**env, "GITHUB_OUTPUT": str(output)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    return ran, _outputs(output)


# =============================================================================
# The gate
# =============================================================================


def test_the_gate_releases_a_commit_main_moved_past(
    tmp_path: pathlib.Path, git_env: dict[str, str]
) -> None:
    """The control for each hold below: main moved past the tested commit, no tag contains it and
    ``.github/known-regressions`` records nothing, so the commit releases."""
    moved = _main_moved_past_the_tested_commit(tmp_path, git_env)
    checkout = _release_checkout(tmp_path, git_env, moved["origin"], moved["tested"])

    _, outputs = _run_gate(checkout, git_env, moved["tested"])

    assert outputs == {"release": "true"}


@pytest.mark.parametrize("tagged", ["tested", "head"], ids=["rerun_of_its_tests", "later_release"])
def test_the_gate_names_the_tag_that_already_contains_the_commit(
    tmp_path: pathlib.Path, git_env: dict[str, str], tagged: str
) -> None:
    """``Tests`` runs finish out of order, and a re-run of an old one starts a Release too. A
    commit a tag contains must not release again: semantic-release would tag it with a version
    below the release that contains it. The tag reaches ``origin`` after the job's checkout, as a
    release that finished while this run waited would."""
    moved = _main_moved_past_the_tested_commit(tmp_path, git_env)
    checkout = _release_checkout(tmp_path, git_env, moved["origin"], moved["tested"])
    _git(moved["work"], git_env, "tag", "v0.1.1", moved["head" if tagged == "head" else "tested"])
    _git(moved["work"], git_env, "push", "--quiet", "origin", "v0.1.1")

    ran, outputs = _run_gate(checkout, git_env, moved["tested"])

    assert outputs == {"release": "false"}
    assert "v0.1.1" in ran.stdout, ran.stdout


def test_the_gate_holds_a_commit_tested_before_a_known_regression_was_recorded(
    tmp_path: pathlib.Path, git_env: dict[str, str]
) -> None:
    """Main's head records a regression the tested commit's copy does not: the commit waits for
    the release of the commit that deletes the line."""
    moved = _main_moved_past_the_tested_commit(tmp_path, git_env, head_regressions=_A_REGRESSION)
    checkout = _release_checkout(tmp_path, git_env, moved["origin"], moved["tested"])

    ran, outputs = _run_gate(checkout, git_env, moved["tested"])

    assert outputs == {"release": "false"}
    assert _REGRESSIONS in ran.stdout, ran.stdout


def test_the_gate_holds_a_commit_tested_before_a_known_regression_was_removed(
    tmp_path: pathlib.Path, git_env: dict[str, str]
) -> None:
    """Main's head records nothing, but the tested commit's copy differs from it: only the rule
    that compares the two copies holds this commit."""
    moved = _main_moved_past_the_tested_commit(tmp_path, git_env, tested_regressions=_A_REGRESSION)
    checkout = _release_checkout(tmp_path, git_env, moved["origin"], moved["tested"])

    ran, outputs = _run_gate(checkout, git_env, moved["tested"])

    assert outputs == {"release": "false"}
    assert _REGRESSIONS in ran.stdout, ran.stdout


def test_the_gate_holds_a_commit_while_main_records_a_regression_it_records_too(
    tmp_path: pathlib.Path, git_env: dict[str, str]
) -> None:
    """Both copies record the same regression: only the rule that reads main's copy holds this
    commit, whatever the commit's own ``Tests`` run reported."""
    moved = _main_moved_past_the_tested_commit(
        tmp_path, git_env, tested_regressions=_A_REGRESSION, head_regressions=_A_REGRESSION
    )
    checkout = _release_checkout(tmp_path, git_env, moved["origin"], moved["tested"])

    ran, outputs = _run_gate(checkout, git_env, moved["tested"])

    assert outputs == {"release": "false"}
    assert _REGRESSIONS in ran.stdout, ran.stdout


def test_the_gate_holds_a_commit_tested_before_a_line_that_main_has_since_deleted(
    tmp_path: pathlib.Path, git_env: dict[str, str]
) -> None:
    """During the tested commit's ``Tests`` run a regression line lands on main, and the fix's
    pull request deletes it again, so main's copy equals the tested commit's byte for byte. The
    commit was tested before the line and before its removal, and it does not contain the fix:
    it waits, and the release of the fix contains it."""
    moved = _main_moved_past_the_tested_commit(tmp_path, git_env, head_regressions=_A_REGRESSION)
    fix = _commit(moved["work"], git_env, "fix: the regression's fix deletes its line")
    _git(moved["work"], git_env, "push", "--quiet", "origin", "main")
    checkout = _release_checkout(tmp_path, git_env, moved["origin"], moved["tested"])
    copies = {
        _git(checkout, git_env, "rev-parse", f"{commit}:{_REGRESSIONS}")
        for commit in (moved["tested"], fix)
    }
    assert len(copies) == 1, "the fix must restore the tested commit's copy byte for byte"

    ran, outputs = _run_gate(checkout, git_env, moved["tested"])

    assert outputs == {"release": "false"}, ran.stdout
    assert _REGRESSIONS in ran.stdout, ran.stdout


def _commit_without_regressions_file(
    work: pathlib.Path, env: Mapping[str, str], message: str, *, remove: bool = False
) -> str:
    """Commit a change to an unrelated file, after ``git rm``-ing ``.github/known-regressions``
    when ``remove`` is set; ``_commit`` writes that file on every commit."""
    if remove:
        _git(work, env, "rm", "--quiet", _REGRESSIONS)
    (work / "unrelated.txt").write_text(message, encoding="utf-8")
    _git(work, env, "add", "--all")
    _git(work, env, "commit", "--quiet", "-m", message)
    return _git(work, env, "rev-parse", "HEAD")


@pytest.mark.parametrize(
    ("tested", "released"),
    [("before", False), ("after", True)],
    ids=["tested_before_the_change", "tested_after_the_change"],
)
def test_the_gate_holds_a_commit_tested_before_main_changed_a_workflow(
    tmp_path: pathlib.Path, git_env: dict[str, str], tested: str, released: bool
) -> None:
    """GitHub refuses a ``GITHUB_TOKEN`` push of a tag whose commit carries workflow files that
    no branch carries, so a commit tested before main changed ``.github/workflows`` waits for a
    later release. A commit tested after the change, with main moved past it too, is the
    control: it releases."""
    moved = _main_moved_past_the_tested_commit(tmp_path, git_env)
    _commit(
        moved["work"],
        git_env,
        "ci: change a workflow",
        files={".github/workflows/ci.yaml": "on: push\n"},
    )
    after = _commit_without_regressions_file(moved["work"], git_env, "fix: after the change")
    _commit_without_regressions_file(moved["work"], git_env, "fix: main moved past it")
    _git(moved["work"], git_env, "push", "--quiet", "origin", "main")
    commit = moved["tested"] if tested == "before" else after
    checkout = _release_checkout(tmp_path, git_env, moved["origin"], commit)

    ran, outputs = _run_gate(checkout, git_env, commit)

    assert outputs == {"release": "true" if released else "false"}, ran.stdout
    if not released:
        assert ".github/workflows" in ran.stdout, ran.stdout


def test_the_gate_holds_a_commit_while_main_has_no_known_regressions_file(
    tmp_path: pathlib.Path, git_env: dict[str, str]
) -> None:
    """Without main's copy the gate cannot tell whether main records a regression: it holds the
    commit and names the missing file. The tested commit is the one that deleted it, so no other
    rule holds it."""
    moved = _main_moved_past_the_tested_commit(tmp_path, git_env)
    removal = _commit_without_regressions_file(
        moved["work"], git_env, "chore: delete the file", remove=True
    )
    _commit_without_regressions_file(moved["work"], git_env, "fix: main moved past it")
    _git(moved["work"], git_env, "push", "--quiet", "origin", "main")
    checkout = _release_checkout(tmp_path, git_env, moved["origin"], removal)

    ran, outputs = _run_gate(checkout, git_env, removal)

    assert outputs == {"release": "false"}, ran.stdout
    assert _REGRESSIONS in ran.stdout, ran.stdout


# =============================================================================
# The workflow
# =============================================================================


def _workflow() -> dict[str, Any]:
    return yaml.safe_load(_WORKFLOW.read_text("utf-8"))


def _job(name: str) -> dict[str, Any]:
    return _workflow()["jobs"][name]


def _release_job() -> dict[str, Any]:
    return _job("release")


def _step(step_id: str, job: str = "release") -> dict[str, Any]:
    return next(step for step in _job(job)["steps"] if step.get("id") == step_id)


def test_the_release_job_tags_and_publishes_only_what_the_gate_lets_through() -> None:
    """The gate's rules hold only if the job runs it before it tags, and publishes only the tag
    it made. Only a ``Tests`` run that passed on a push to main of this repository releases: the
    three conditions must all hold for the plan, which every other job needs, and the release job
    runs only where the plan's gate let the commit through. The PyPI upload skips the files PyPI
    already has, for a re-run after a partial upload, once the tag and its GitHub release are
    deleted."""
    assert _job("plan")["if"] == (
        "github.event.workflow_run.conclusion == 'success' && "
        "github.event.workflow_run.event == 'push' && "
        "github.event.workflow_run.head_repository.full_name == github.repository"
    ), _job("plan")["if"]
    jobs = _workflow()["jobs"]
    needs = {name: job["needs"] for name, job in jobs.items() if name != "plan"}
    assert all("plan" in ([named] if isinstance(named, str) else named) for named in needs.values())
    job = _release_job()
    assert "needs.plan.outputs.release == 'true'" in job["if"], job["if"]
    steps = job["steps"]
    order = [step.get("id") for step in steps]
    assert steps[0]["with"]["ref"] == _HEAD_SHA, steps[0]
    assert order.index("gate") < order.index("version") < order.index("publish")
    assert order.index("version") < order.index("pypi")
    gate = {key: value for key, value in _step("gate").items() if key != "id"}
    assert {key: value for key, value in _step("gate", "plan").items() if key != "id"} == gate

    version, publish, pypi = (_step(name) for name in ("version", "publish", "pypi"))
    assert version["if"] == "steps.gate.outputs.release == 'true'", version
    released = "steps.version.outputs.released == 'true'"
    assert publish["if"] == released and pypi["if"] == released, (publish, pypi)
    assert publish["env"]["TAG"] == "${{ steps.version.outputs.tag }}", publish
    assert shlex.split(publish["run"])[-3:] == ["publish", "--tag", "$TAG"], publish
    assert shlex.split(pypi["run"]) == [
        "uv",
        "publish",
        "--check-url",
        "https://pypi.org/simple/",
    ], pypi


def test_pypi_has_the_pinned_engine_before_the_release_and_only_its_upload_may_write() -> None:
    """Where PyPI lacks the version of ``incremental-python`` that the commit pins, jobs that hold
    no token that writes and none for PyPI build it from ``packages/incremental-python``, one job
    that runs nothing they made uploads the files. Where PyPI has it, none of these runs. In both
    cases a check installs that version from PyPI, and the release job tags only once it passed:
    also in the run after one whose check failed. One run at a time, so two runs never build and
    upload one version."""
    build, upload, installs = (
        _job(name) for name in ("recorder-build", "recorder-publish", "recorder-installs")
    )
    assert build["needs"] == "plan", build["needs"]
    assert build["if"] == (
        "needs.plan.outputs.release == 'true' && needs.plan.outputs.published == 'false'"
    ), build["if"]
    assert build["permissions"] == {"contents": "read"} and "environment" not in build, build
    checkout = build["steps"][0]
    assert checkout["with"] == {"ref": _HEAD_SHA, "persist-credentials": False}, checkout
    assert "secrets." not in str(build) and "github.token" not in str(build), build
    made = {(one["kind"], one["machine"]) for one in build["strategy"]["matrix"]["include"]}
    machines = ["ubuntu-24.04", "ubuntu-24.04-arm", "macos-15"]
    assert made == {*(("wheel", machine) for machine in machines), ("sdist", "ubuntu-24.04")}

    assert upload["needs"] == ["plan", "recorder-build"] and "if" not in upload, upload
    assert upload["environment"] == "pypi", upload
    assert upload["permissions"] == {"contents": "read", "id-token": "write"}, upload
    (run,) = [step["run"] for step in upload["steps"] if "run" in step]
    assert "uv publish --check-url https://pypi.org/simple/" in run, run
    assert not any(word in str(upload) for word in ("rustup", "maturin", "uvx", "wheel.sh"))

    assert installs["needs"] == ["plan", "recorder-publish"], installs["needs"]
    assert installs["if"] == (
        "!cancelled() && needs.plan.outputs.release == 'true' && "
        "(needs.plan.outputs.published == 'true' || needs.recorder-publish.result == 'success')"
    ), installs["if"]
    assert installs["strategy"]["matrix"]["machine"] == machines, installs
    (run,) = [step["run"] for step in installs["steps"] if "run" in step]
    assert '"incremental-python==$VERSION"' in run and "--only-binary incremental-python" in run

    release = _release_job()
    assert release["needs"] == ["plan", "recorder-installs"], release["needs"]
    assert release["if"] == (
        "!cancelled() && needs.plan.outputs.release == 'true' && "
        "needs.recorder-installs.result == 'success'"
    ), release["if"]
    assert _workflow()["concurrency"] == {"group": "release", "queue": "max"}
    assert not any("concurrency" in job for job in _workflow()["jobs"].values())


def test_the_gate_step_runs_the_gate_of_the_workflows_own_commit(
    tmp_path: pathlib.Path, git_env: dict[str, str]
) -> None:
    """GitHub runs the workflow file of main's head on a checkout of the tested commit, which can
    predate the gate script: here, a release commit of the release flow before this one, already
    tagged. The gate step, run as the workflow writes it, must run the gate of the workflow's own
    commit, and skip the tagged commit."""
    moved = _main_moved_past_the_tested_commit(tmp_path, git_env)
    _git(moved["work"], git_env, "tag", "v0.1.1", moved["tested"])
    workflow_commit = _commit(
        moved["work"],
        git_env,
        "ci: add the release gate",
        files={"scripts/release_gate.py": _GATE.read_text("utf-8")},
    )
    _git(moved["work"], git_env, "push", "--quiet", "origin", "main", "v0.1.1")
    checkout = _release_checkout(tmp_path, git_env, moved["origin"], moved["tested"])
    assert not (checkout / "scripts" / "release_gate.py").exists()
    step = _step("gate")
    expressions = {_HEAD_SHA: moved["tested"], "${{ github.workflow_sha }}": workflow_commit}
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    output = tmp_path / "gate-step-output"
    output.write_text("", encoding="utf-8")

    ran = subprocess.run(
        ["bash", "-e", "-c", step["run"]],  # GitHub runs a `run` with `bash -e {0}`
        cwd=checkout,
        env={
            **git_env,
            **{name: expressions[value] for name, value in step["env"].items()},
            "GITHUB_OUTPUT": str(output),
            "RUNNER_TEMP": str(runner_temp),
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert _outputs(output) == {"release": "false"}
    assert "v0.1.1" in ran.stdout, ran.stdout


# =============================================================================
# semantic-release
# =============================================================================


def _semantic_release(*args: str) -> list[str]:
    """``semantic-release args``, from the version the version step pins, through ``uv tool
    run`` (which is what ``uvx`` runs)."""
    pin = next(a for a in shlex.split(_step("version")["run"]) if a.startswith("--from="))
    return [helpers.uv_executable(), "tool", "run", pin, "semantic-release", *args]


def _version_step_command() -> list[str]:
    """The version step's command, with ``--no-vcs-release``: these tests make no GitHub
    release."""
    argv = shlex.split(_step("version")["run"])
    assert argv[0] == "uvx" and argv[2] == "semantic-release" and "--vcs-release" in argv, argv
    return _semantic_release(
        *("--no-vcs-release" if arg == "--vcs-release" else arg for arg in argv[3:])
    )


def _copy_release_files() -> dict[str, str]:
    files = dict[str, str]()
    for rel in _RELEASE_FILES:
        source = _REPO_ROOT / rel
        paths = sorted(source.rglob("*")) if source.is_dir() else [source]
        for path in paths:
            if path.is_file() and "__pycache__" not in path.parts:
                files[str(path.relative_to(_REPO_ROOT))] = path.read_text("utf-8")
    return files


def _tree_version() -> str:
    path = _REPO_ROOT / "packages" / "pivot" / "pyproject.toml"
    pyproject = tomllib.loads(path.read_text("utf-8"))
    return pyproject["project"]["version"]


def _next_patch(version: str) -> str:
    major, minor, patch = version.split(".")
    return f"{major}.{minor}.{int(patch) + 1}"


class _Release(TypedDict):
    moved: _Moved
    checkout: pathlib.Path
    ran: subprocess.CompletedProcess[str]
    outputs: dict[str, str]
    version: str


def _release_after_main_moved(
    tmp_path: pathlib.Path, env: Mapping[str, str], command: list[str]
) -> _Release:
    """Run ``command`` at the tested commit of a copy of this tree's release files, tagged with
    the version the tree carries, after a ``fix:`` commit merged during its ``Tests`` run."""
    moved = _main_moved_past_the_tested_commit(
        tmp_path,
        env,
        files=_copy_release_files(),
        released=f"v{_tree_version()}",
    )
    checkout = _release_checkout(tmp_path, env, moved["origin"], moved["tested"])
    output = tmp_path / "version-output"
    output.write_text("", encoding="utf-8")
    uv_dir = str(pathlib.Path(helpers.uv_executable()).parent)
    ran = subprocess.run(
        command,
        cwd=checkout,
        env={
            **env,
            # The build command runs uv, which CI's test step takes off PATH.
            "PATH": f"{uv_dir}{os.pathsep}{env['PATH']}",
            "GITHUB_OUTPUT": str(output),
            # The output's release link needs a repository name; no token, so no request.
            "GITHUB_REPOSITORY": "example/pivot",
        },
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    return _Release(
        moved=moved,
        checkout=checkout,
        ran=ran,
        outputs=_outputs(output),
        version=_next_patch(_tree_version()),
    )


@_NEEDS_UV
def test_the_command_it_replaced_fails_when_main_moved(
    tmp_path: pathlib.Path, git_env: dict[str, str]
) -> None:
    """The control for the test below: committing the version and pushing it to main fails once
    a pull request merged during the ``Tests`` run, and tags nothing."""
    release = _release_after_main_moved(
        tmp_path, git_env, _semantic_release("version", "--skip-build", "--no-vcs-release")
    )

    assert release["ran"].returncode != 0, release["ran"].stdout
    assert "Upstream branch 'origin/main' has changed" in release["ran"].stderr
    origin = release["moved"]["origin"]
    assert not _git(origin, git_env, "tag", "--list", f"v{release['version']}")
    assert _git(origin, git_env, "rev-parse", "main") == release["moved"]["head"]


@_NEEDS_UV
def test_the_release_tags_the_tested_commit_after_main_moved(
    tmp_path: pathlib.Path, git_env: dict[str, str]
) -> None:
    """The version step tags the tested commit, pushes only the tag, and leaves main and the
    checkout's history as they were."""
    release = _release_after_main_moved(tmp_path, git_env, _version_step_command())

    ran = release["ran"]
    assert ran.returncode == 0, ran.stdout + ran.stderr
    tag = f"v{release['version']}"
    moved = release["moved"]
    origin = moved["origin"]
    assert _git(origin, git_env, "rev-parse", f"{tag}^{{commit}}") == moved["tested"]
    assert _git(origin, git_env, "rev-parse", "main") == moved["head"]
    assert _git(release["checkout"], git_env, "rev-parse", "HEAD") == moved["tested"]
    outputs = release["outputs"]
    assert (outputs["released"], outputs["tag"], outputs["commit_sha"]) == (
        "true",
        tag,
        moved["tested"],
    ), outputs


@_NEEDS_UV
def test_the_release_wheels_carry_the_tested_tree_and_the_released_version(
    tmp_path: pathlib.Path, git_env: dict[str, str]
) -> None:
    """The tree keeps the last committed version; the wheels carry the released one. The pivot
    wheel's ``pivot/`` files are the tagged commit's ``packages/pivot/src/pivot``, and pivot-tui
    requires the pivot released beside it."""
    release = _release_after_main_moved(tmp_path, git_env, _version_step_command())
    assert release["ran"].returncode == 0, release["ran"].stdout + release["ran"].stderr
    version = release["version"]
    dist = release["checkout"] / "dist"

    with zipfile.ZipFile(dist / f"pivot-{version}-py3-none-any.whl") as wheel:
        metadata = wheel.read(f"pivot-{version}.dist-info/METADATA").decode()
        built = {
            name: wheel.read(name)
            for name in wheel.namelist()
            if name.startswith("pivot/") and not name.endswith("/")
        }
    archive = subprocess.run(
        ["git", "archive", "--format=tar", f"v{version}", "packages/pivot/src/pivot"],
        cwd=release["checkout"],
        env=git_env,
        capture_output=True,
        check=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tagged = dict[str, bytes]()
        for member in tar.getmembers():
            extracted = tar.extractfile(member)
            if extracted is not None:  # None for a directory
                tagged[member.name.removeprefix("packages/pivot/src/")] = extracted.read()
    assert f"\nVersion: {version}\n" in metadata, metadata
    assert built == tagged
    assert built["pivot/_release_probe.py"] == b"COMMIT = 'tested'\n"

    with zipfile.ZipFile(dist / f"pivot_tui-{version}-py3-none-any.whl") as wheel:
        tui_metadata = wheel.read(f"pivot_tui-{version}.dist-info/METADATA").decode()
    assert f"\nRequires-Dist: pivot>={version}\n" in tui_metadata, tui_metadata
    # The tagged tree keeps the version it had; only the wheels carry the released one.
    committed = _git(
        release["checkout"], git_env, "show", f"v{version}:packages/pivot/pyproject.toml"
    )
    assert tomllib.loads(committed)["project"]["version"] == _tree_version()
