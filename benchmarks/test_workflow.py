"""The pull-request benchmark must run when it should and measure the pull request's own change.

The bench tests run the workflow's own bench steps, up to and including the base checkout, against
a local origin. actions/checkout is simulated with git, and `${{ }}` expressions are evaluated in a
pull_request context like the one GitHub builds: `github.sha` is the merge commit of
`refs/pull/N/merge`, the commit whose workflow file GitHub runs. The trigger test evaluates the
jobs' `if`s and the concurrency group for each kind of event.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
from typing import Any, cast

import pytest
import yaml

import run

_WORKFLOW = pathlib.Path(__file__).parents[1] / ".github" / "workflows" / "benchmark.yaml"
_THRESHOLDS = pathlib.Path(__file__).parent / "threshold.json"
_GIT_ENV = {
    "PATH": os.environ["PATH"],
    "HOME": os.environ.get("HOME", "/"),
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "bench",
    "GIT_AUTHOR_EMAIL": "bench@example.com",
    "GIT_COMMITTER_NAME": "bench",
    "GIT_COMMITTER_EMAIL": "bench@example.com",
}
_TOKEN = re.compile(r"\s*('(?:[^']|'')*'|\|\||&&|==|!=|\(|\)|,|-?\d+(?:\.\d+)?|[A-Za-z_][\w.*-]*)")
_EXPRESSION = re.compile(r"\$\{\{(.*?)\}\}", re.DOTALL)
_CHECKOUT_PATH = re.compile(r"(?:^|\s)((?:head|base)/\S+)")
_STATUS_FUNCTION = re.compile(r"\b(?:success|always|failure|cancelled)\s*\(")


def _helper_git(cwd: pathlib.Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, env=_GIT_ENV, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _helper_commit(repo: pathlib.Path, name: str, files: tuple[str, ...] = ()) -> str:
    for path in files or (f"{name}.txt",):
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(name)
        _helper_git(repo, "add", path)
    _helper_git(repo, "commit", "-q", "-m", name)
    return _helper_git(repo, "rev-parse", "HEAD")


def _helper_items(value: object) -> list[object]:
    """What GitHub's object filter reads: an array's items, or an object's values."""
    if isinstance(value, list):
        return cast("list[object]", value)
    if isinstance(value, dict):
        return list(cast("dict[str, object]", value).values())
    return []


def _helper_lookup(context: dict[str, Any], path: str) -> object:
    """Resolve a property path. A `*` part maps the rest of the path over a collection, as
    GitHub's object filter does: `labels.*.name` is the list of the label names, and
    `needs.*.result` the list of the needed jobs' results."""
    values: list[object] = [context]
    mapped = False
    for part in path.split("."):
        if part == "*":
            mapped = True
            values = [item for value in values for item in _helper_items(value)]
            continue
        values = [
            cast("dict[str, object]", value).get(part) if isinstance(value, dict) else None
            for value in values
        ]
    return values if mapped else values[0]


def _helper_equal(left: object, right: object) -> bool:
    """GitHub's `==`: strings compare ignoring case."""
    if isinstance(left, str) and isinstance(right, str):
        return left.casefold() == right.casefold()
    return left == right


def _helper_contains(haystack: object, needle: object) -> bool:
    """GitHub's `contains()`: an element of an array, or else a substring, ignoring case."""
    if isinstance(haystack, list):
        return any(_helper_equal(item, needle) for item in cast("list[object]", haystack))
    return str(needle).casefold() in ("" if haystack is None else str(haystack)).casefold()


def _helper_evaluate_expression(text: str, context: dict[str, Any]) -> object:
    """Evaluate the `||`, `&&`, `==`, `!=`, `contains()`, `fromJSON()`, `always()`, literal and
    property subset of GitHub expressions: `&&` binds tighter than `||`, and each returns one of
    its operands. `always()` is true, as it is in a job's `if`; which jobs a condition lets run
    then follows from `needs.<job>.result` in the context."""
    tokens: list[str] = _TOKEN.findall(text)
    if "".join(tokens).replace(" ", "") != re.sub(r"\s", "", text):
        raise NotImplementedError(f"unsupported expression: {text!r}")
    position = 0

    def take(expected: str) -> None:
        nonlocal position
        if position >= len(tokens) or tokens[position] != expected:
            raise NotImplementedError(f"expected {expected!r} at token {position} of {text!r}")
        position += 1

    def primary() -> object:
        nonlocal position
        token = tokens[position]
        position += 1
        if token == "(":
            value = either()
            take(")")
            return value
        if token.startswith("'"):
            return token[1:-1].replace("''", "'")
        if re.fullmatch(r"-?\d+(?:\.\d+)?", token):
            return float(token) if "." in token else int(token)
        if token in ("true", "false", "null"):
            return {"true": True, "false": False, "null": None}[token]
        if position < len(tokens) and tokens[position] == "(":
            take("(")
            if token == "always":
                take(")")
                return True
            if token == "fromJSON":
                value = either()
                take(")")
                return json.loads(str(value))
            if token != "contains":
                raise NotImplementedError(f"function {token}() in {text!r}")
            haystack = either()
            take(",")
            needle = either()
            take(")")
            return _helper_contains(haystack, needle)
        return _helper_lookup(context, token)

    def comparison() -> object:
        nonlocal position
        left = primary()
        if position < len(tokens) and tokens[position] in ("==", "!="):
            operator = tokens[position]
            position += 1
            right = primary()
            return _helper_equal(left, right) == (operator == "==")
        return left

    def both() -> object:
        nonlocal position
        value = comparison()
        while position < len(tokens) and tokens[position] == "&&":
            position += 1
            right = comparison()
            value = right if value else value
        return value

    def either() -> object:
        nonlocal position
        value = both()
        while position < len(tokens) and tokens[position] == "||":
            position += 1
            right = both()
            value = value if value else right
        return value

    value = either()
    if position != len(tokens):
        raise NotImplementedError(f"unparsed {tokens[position:]} in {text!r}")
    return value


def _helper_evaluate(value: object, context: dict[str, Any]) -> object:
    if not isinstance(value, str):
        return value
    # One expression that is the whole value keeps its type; `fullmatch` alone would also take
    # `${{ a }}-${{ b }}` as one expression, `a }}-${{ b`.
    whole = _EXPRESSION.fullmatch(value.strip())
    if whole and "${{" not in whole.group(1):
        return _helper_evaluate_expression(whole.group(1).strip(), context)

    def text(match: re.Match[str]) -> str:
        result = _helper_evaluate_expression(match.group(1).strip(), context)
        return "" if result is None else str(result)

    return _EXPRESSION.sub(text, value)


def _helper_checkout(origin: pathlib.Path, path: pathlib.Path, ref: str) -> None:
    """What actions/checkout leaves: a clone with every branch, at `ref`, detached."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _helper_git(path.parent, "clone", "-q", "--no-checkout", str(origin), str(path))
    _helper_git(path, "fetch", "-q", "origin", "+refs/pull/*:refs/remotes/pull/*")
    if ref.startswith("refs/pull/"):
        target = "refs/remotes/pull/" + ref.removeprefix("refs/pull/")
    elif re.fullmatch(r"[0-9a-f]{40}", ref):
        target = ref
    else:
        target = "origin/" + ref.removeprefix("refs/heads/")
    _helper_git(path, "checkout", "-q", "--force", "--detach", target)


def _helper_outputs(path: pathlib.Path) -> dict[str, str]:
    outputs = dict[str, str]()
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            outputs[key] = value
    return outputs


def _helper_bench_steps() -> list[dict[str, Any]]:
    workflow: dict[str, Any] = yaml.safe_load(_WORKFLOW.read_text())
    return workflow["jobs"]["bench"]["steps"]


def _helper_run_bench_until_base_checkout(
    origin: pathlib.Path, workspace: pathlib.Path, context: dict[str, Any]
) -> tuple[str, str]:
    """Run the bench job's steps through its base checkout; return (base, head) commits."""
    workflow: dict[str, Any] = yaml.safe_load(_WORKFLOW.read_text())
    env: dict[str, object] = workflow["env"]
    context["env"] = {key: str(_helper_evaluate(value, context)) for key, value in env.items()}
    for index, step in enumerate(_helper_bench_steps()):
        if "if" in step and not _helper_evaluate(step["if"], context):
            continue
        if "uses" in step:
            if not str(step["uses"]).startswith("actions/checkout@"):
                continue
            with_ = {k: _helper_evaluate(v, context) for k, v in step.get("with", {}).items()}
            path = str(with_.get("path") or "")
            ref = str(with_.get("ref") or context["github"]["sha"])
            _helper_checkout(origin, workspace / path, ref)
            if path == "base":
                base = _helper_git(workspace / "base", "rev-parse", "HEAD")
                head = _helper_git(workspace / "head", "rev-parse", "HEAD")
                return base, head
            continue
        output = workspace.parent / f"output-{index}"
        output.touch()
        step_env = {
            k: str(_helper_evaluate(v, context) or "") for k, v in step.get("env", {}).items()
        }
        script = workspace.parent / f"step-{index}.sh"
        script.write_text(str(_helper_evaluate(step["run"], context)))
        subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)],
            cwd=workspace / str(_helper_evaluate(step.get("working-directory", ""), context)),
            env={
                **_GIT_ENV,
                **context["env"],
                **step_env,
                "GITHUB_OUTPUT": str(output),
                "GITHUB_WORKSPACE": str(workspace),
                "RUNNER_TEMP": str(workspace.parent / "runner-temp"),
            },
            check=True,
        )
        if "id" in step:
            context["steps"][step["id"]] = {"outputs": _helper_outputs(output)}
    raise AssertionError("the bench job never checks out the base")


def _helper_open_pull_request(origin: pathlib.Path, payload_base: str) -> dict[str, Any]:
    """Build refs/pull/1/merge (branch `pr` merged into `main`) and return the event context."""
    pr_head = _helper_git(origin, "rev-parse", "pr")
    _helper_git(origin, "checkout", "-q", "--detach", "main")
    _helper_git(origin, "merge", "-q", "--no-ff", "-m", "merge pr", "pr")
    merge_ref = _helper_git(origin, "rev-parse", "HEAD")
    _helper_git(origin, "update-ref", "refs/pull/1/merge", merge_ref)
    _helper_git(origin, "checkout", "-q", "main")
    return {
        "github": {
            "event_name": "pull_request",
            "sha": merge_ref,
            "ref": "refs/pull/1/merge",
            "base_ref": "main",
            "head_ref": "pr",
            "event": {
                "number": 1,
                "pull_request": {
                    "number": 1,
                    "head": {"sha": pr_head, "ref": "pr"},
                    "base": {"sha": payload_base, "ref": "main"},
                },
            },
        },
        "inputs": {},
        "steps": {},
        "matrix": {"project": "chain-10"},
    }


def _helper_init(origin: pathlib.Path) -> str:
    origin.mkdir()
    _helper_git(origin, "init", "-q", "-b", "main")
    return _helper_commit(origin, "c0")


def _helper_pull_request_event(
    action: str,
    *labels: str,
    added: str | None = None,
    draft: bool = False,
    run_drafts: str | None = None,
) -> dict[str, Any]:
    """A `pull_request` run of pull request 1: its labels after the event and, for `labeled`, the
    label the event added. `run_drafts` is the repository variable CI_RUN_DRAFT_PRS."""
    event: dict[str, Any] = {
        "action": action,
        "pull_request": {"number": 1, "draft": draft, "labels": [{"name": n} for n in labels]},
    }
    if added is not None:
        event["label"] = {"name": added}
    return {
        "github": {
            "event_name": "pull_request",
            "event": event,
            "workflow": "Benchmark",
            "ref": "refs/pull/1/merge",
            "run_id": "999",
        },
        "vars": {} if run_drafts is None else {"CI_RUN_DRAFT_PRS": run_drafts},
    }


def _helper_other_event(event_name: str) -> dict[str, Any]:
    return {
        "github": {
            "event_name": event_name,
            "event": {},
            "workflow": "Benchmark",
            "ref": "refs/heads/main",
            "run_id": "999",
        },
        "vars": {},
    }


def _helper_job_runs(job: dict[str, Any], context: dict[str, Any]) -> bool:
    """A job's `if`, which GitHub evaluates as an expression with or without `${{ }}`. A condition
    that calls no status function gets GitHub's default `success()`: the job runs only when every
    job it needs succeeded."""
    condition = str(job.get("if", "true")).strip()
    whole = _EXPRESSION.fullmatch(condition)
    expression = whole.group(1).strip() if whole else condition
    if not _STATUS_FUNCTION.search(expression):
        needs: dict[str, dict[str, str]] = context.get("needs", {})
        if any(needs[name]["result"] != "success" for name in _helper_needs(job)):
            return False
    return bool(_helper_evaluate_expression(expression, context))


def _helper_needs(job: dict[str, Any]) -> list[str]:
    needs: str | list[str] = job.get("needs", [])
    return [needs] if isinstance(needs, str) else needs


@pytest.mark.parametrize(
    "main_moved",
    [
        pytest.param(False, id="base-is-the-branch-point"),
        # The base branch gained a commit the head does not have, and the pull request's
        # base.sha names that commit rather than the head's merge base.
        pytest.param(True, id="base-is-ahead-of-the-head"),
    ],
)
def test_pull_request_bench_measures_only_the_pull_requests_commits(
    tmp_path: pathlib.Path, main_moved: bool
) -> None:
    origin = tmp_path / "origin"
    payload_base = _helper_init(origin)
    _helper_git(origin, "checkout", "-q", "-b", "pr")
    _helper_commit(origin, "p1")
    if main_moved:
        _helper_git(origin, "checkout", "-q", "main")
        payload_base = _helper_commit(origin, "m1")
    context = _helper_open_pull_request(origin, payload_base)

    base, head = _helper_run_bench_until_base_checkout(origin, tmp_path / "workspace", context)

    is_ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", base, head], cwd=origin, env=_GIT_ENV
    )
    assert is_ancestor.returncode == 0, (
        f"base {base[:8]} is not an ancestor of head {head[:8]}: the base side's commits "
        + f"{_helper_git(origin, 'log', '--format=%s', f'{head}..{base}').split()} would be "
        + "measured as the pull request's change, with the opposite sign"
    )
    measured = set(_helper_git(origin, "rev-list", f"{base}..{head}").split())
    own = set(_helper_git(origin, "rev-list", "main..pr").split()) | {context["github"]["sha"]}
    foreign = [_helper_git(origin, "log", "-1", "--format=%s", sha) for sha in measured - own]
    assert not foreign, f"measured as the pull request's change, but not its commits: {foreign}"


def test_pull_request_bench_runs_a_harness_its_checkout_contains(tmp_path: pathlib.Path) -> None:
    # The pull request branched before the harness reached main. GitHub runs the workflow of
    # the merge commit, which has the bench job, but the head checkout has no harness.
    origin = tmp_path / "origin"
    branch_point = _helper_init(origin)
    _helper_git(origin, "checkout", "-q", "-b", "pr")
    _helper_commit(origin, "p1")
    _helper_git(origin, "checkout", "-q", "main")
    harness = ("benchmarks/run.py", "benchmarks/compare.py", "benchmarks/threshold.json")
    _helper_commit(origin, "add the benchmark harness", harness)
    context = _helper_open_pull_request(origin, branch_point)
    workspace = tmp_path / "workspace"

    _helper_run_bench_until_base_checkout(origin, workspace, context)

    missing = list[str]()
    for step in _helper_bench_steps():
        if "run" not in step:
            continue
        cwd = workspace / str(_helper_evaluate(step.get("working-directory", ""), context))
        text = str(_helper_evaluate(step["run"], context))
        missing += [path for path in _CHECKOUT_PATH.findall(text) if not (cwd / path).is_file()]
    assert not missing, f"the bench job runs files its checkouts do not contain: {missing}"


@pytest.mark.parametrize(
    ("context", "runs"),
    [
        pytest.param(_helper_pull_request_event("opened"), False, id="opened-no-label"),
        pytest.param(_helper_pull_request_event("opened", "benchmark"), True, id="opened-labelled"),
        pytest.param(_helper_pull_request_event("synchronize"), False, id="synchronize-no-label"),
        pytest.param(
            _helper_pull_request_event("synchronize", "benchmark", "bug"),
            True,
            id="synchronize-labelled",
        ),
        # GitHub's contains() ignores case.
        pytest.param(
            _helper_pull_request_event("synchronize", "Benchmark"),
            True,
            id="synchronize-label-in-capitals",
        ),
        pytest.param(_helper_pull_request_event("reopened"), False, id="reopened-no-label"),
        pytest.param(
            _helper_pull_request_event("reopened", "benchmark"), True, id="reopened-labelled"
        ),
        pytest.param(
            _helper_pull_request_event("ready_for_review"), False, id="ready-for-review-no-label"
        ),
        pytest.param(
            _helper_pull_request_event("ready_for_review", "benchmark"),
            True,
            id="ready-for-review-labelled",
        ),
        pytest.param(
            _helper_pull_request_event("labeled", "benchmark", added="benchmark"),
            True,
            id="labeled-benchmark",
        ),
        # Adding an unrelated label while the benchmark runs must not cancel it.
        pytest.param(
            _helper_pull_request_event("labeled", "benchmark", "bug", added="bug"),
            False,
            id="labeled-other-label-with-benchmark",
        ),
        pytest.param(
            _helper_pull_request_event("labeled", "bug", added="bug"),
            False,
            id="labeled-other-label-without-benchmark",
        ),
        pytest.param(
            _helper_pull_request_event("synchronize", "benchmark", draft=True),
            False,
            id="draft-labelled-drafts-variable-unset",
        ),
        pytest.param(
            _helper_pull_request_event("labeled", "benchmark", added="benchmark", draft=True),
            False,
            id="draft-labeled-benchmark-drafts-variable-unset",
        ),
        pytest.param(
            _helper_pull_request_event("synchronize", "benchmark", draft=True, run_drafts="false"),
            False,
            id="draft-labelled-drafts-variable-false",
        ),
        pytest.param(
            _helper_pull_request_event("synchronize", "benchmark", draft=True, run_drafts="true"),
            True,
            id="draft-labelled-drafts-variable-true",
        ),
        pytest.param(
            _helper_pull_request_event("synchronize", draft=True, run_drafts="true"),
            False,
            id="draft-no-label-drafts-variable-true",
        ),
        pytest.param(
            _helper_pull_request_event(
                "labeled", "benchmark", "bug", added="bug", draft=True, run_drafts="true"
            ),
            False,
            id="draft-labeled-other-label-drafts-variable-true",
        ),
        pytest.param(_helper_other_event("schedule"), True, id="schedule"),
        pytest.param(_helper_other_event("workflow_dispatch"), True, id="workflow-dispatch"),
    ],
)
def test_benchmark_jobs_run_exactly_when_the_run_joins_the_pull_requests_group(
    context: dict[str, Any], runs: bool
) -> None:
    # The two jobs' `if`s and the concurrency group state one condition three times, so an edit to
    # one of them alone breaks a run. A run whose jobs skip but which joins the pull request's group
    # cancels the benchmark running there (adding an unrelated label would), and a run whose jobs
    # run in a group of its own is not cancelled by the push that replaces its head.
    workflow: dict[str, Any] = yaml.safe_load(_WORKFLOW.read_text())
    jobs = {name: _helper_job_runs(workflow["jobs"][name], context) for name in ("unit", "bench")}
    group = _helper_evaluate(workflow["concurrency"]["group"], context)

    joins = context["github"]["event_name"] == "pull_request" and runs
    expected_group = "Benchmark-refs/pull/1/merge" if joins else "Benchmark-999"
    assert (jobs, group) == ({"unit": runs, "bench": runs}, expected_group), (
        "unit and bench must run or skip together, and a run must take the pull request's group "
        + "exactly when it is a pull-request run whose jobs run; any other run takes its run id"
    )


_PR_PROJECTS = ["multi", "chain-10", "chain-100", "fan-10", "fan-100", "diamond-10", "diamond-100"]
_ALL_PROJECTS = [
    "multi",
    *(f"{shape}-{n}" for shape in ("chain", "fan", "diamond") for n in (10, 100, 1000)),
]
# A stand-in for gh that appends each call's arguments and --body-file text to $FAKE_GH_LOG.
_FAKE_GH = """#!{python}
import json, os, pathlib, sys
args = sys.argv[1:]
body = pathlib.Path(args[args.index("--body-file") + 1]).read_text()
with open(os.environ["FAKE_GH_LOG"], "a") as log:
    log.write(json.dumps({{"args": args, "body": body, "repo": os.environ["GH_REPO"]}}) + "\\n")
"""


def _helper_dispatch_event(**inputs: object) -> dict[str, Any]:
    return {**_helper_other_event("workflow_dispatch"), "inputs": inputs}


def _helper_step(job: str, name: str) -> dict[str, Any]:
    workflow: dict[str, Any] = yaml.safe_load(_WORKFLOW.read_text())
    return next(step for step in workflow["jobs"][job]["steps"] if step.get("name") == name)


def _helper_run_step(
    step: dict[str, Any], cwd: pathlib.Path, context: dict[str, Any], path: str = ""
) -> subprocess.CompletedProcess[str]:
    """Run a `run` step as GitHub's default shell does (`bash -e`), with its `env` evaluated and
    `path` before the rest of PATH."""
    script = cwd.parent / f"{cwd.name}-step.sh"
    script.write_text(str(_helper_evaluate(step["run"], context)))
    step_env = {k: str(_helper_evaluate(v, context) or "") for k, v in step.get("env", {}).items()}
    env = {
        **_GIT_ENV,
        **step_env,
        "PATH": f"{path}:{_GIT_ENV['PATH']}" if path else _GIT_ENV["PATH"],
    }
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", str(script)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("context", "projects"),
    [
        pytest.param(_helper_pull_request_event("synchronize", "benchmark"), _PR_PROJECTS, id="pr"),
        pytest.param(_helper_other_event("schedule"), _ALL_PROJECTS, id="schedule"),
        pytest.param(_helper_dispatch_event(projects=""), _ALL_PROJECTS, id="dispatch-all"),
        pytest.param(
            _helper_dispatch_event(projects='["chain-100"]'), ["chain-100"], id="dispatch-one"
        ),
    ],
)
def test_bench_matrix_runs_the_projects_each_event_measures(
    context: dict[str, Any], projects: list[str]
) -> None:
    workflow: dict[str, Any] = yaml.safe_load(_WORKFLOW.read_text())

    matrix = _helper_evaluate(workflow["jobs"]["bench"]["strategy"]["matrix"]["project"], context)

    assert matrix == projects


# A pivot whose every command but `init` does nothing, for listing the scenarios run.py times.
_SILENT_PIVOT = """#!/bin/sh
case "$1" in
  init) mkdir -p .pivot ;;
esac
"""


@pytest.mark.parametrize("project", _ALL_PROJECTS)
def test_every_scenario_a_bench_job_times_has_both_limits(
    tmp_path: pathlib.Path, project: str
) -> None:
    # compare.py refuses a scenario without a limit (exit 2), which a bench job finds only after
    # it has timed every command; this finds it in the harness's own tests.
    pivot = tmp_path / "stand-in-pivot"
    pivot.write_text(_SILENT_PIVOT)
    pivot.chmod(0o755)
    argv = ["--project", project, "--variant", f"a={pivot}", "--reps", "1"]
    argv += ["--work", str(tmp_path / "work"), "--out-dir", str(tmp_path / "out")]
    assert run.main(argv) == 0
    rows = [json.loads(line) for line in (tmp_path / "out" / "a.jsonl").read_text().splitlines()]
    limits: dict[str, dict[str, object]] = json.loads(_THRESHOLDS.read_text())

    missing = [
        f"{row['scenario']} {key}"
        for row in rows
        for key in ("wall_pct", "cpu_pct")
        if key not in limits.get(row["scenario"], {})
    ]

    assert rows, "the stand-in run timed no scenario"
    assert not missing, f"benchmarks/threshold.json has no limit for {missing}"


@pytest.mark.parametrize(
    ("context", "results", "opens"),
    [
        pytest.param(
            _helper_other_event("schedule"), ("success", "failure"), True, id="weekly-red"
        ),
        pytest.param(
            _helper_other_event("schedule"), ("success", "success"), False, id="weekly-green"
        ),
        # GitHub ends a job it stops at timeout-minutes as cancelled, not failed: the issue has
        # to open for that too, or a regression large enough to time the job out is the one
        # nobody hears about.
        pytest.param(
            _helper_other_event("schedule"), ("success", "cancelled"), True, id="weekly-timeout"
        ),
        pytest.param(
            _helper_dispatch_event(report=True),
            ("success", "failure"),
            True,
            id="manual-report-red",
        ),
        pytest.param(
            _helper_dispatch_event(report=False), ("success", "failure"), False, id="manual-red"
        ),
        pytest.param(
            _helper_dispatch_event(report=True),
            ("success", "success"),
            False,
            id="manual-report-green",
        ),
        pytest.param(
            _helper_pull_request_event("synchronize", "benchmark"),
            ("success", "failure"),
            False,
            id="pr-red",
        ),
    ],
)
def test_a_red_weekly_run_opens_an_issue_and_a_pull_request_run_does_not(
    context: dict[str, Any], results: tuple[str, str], opens: bool
) -> None:
    workflow: dict[str, Any] = yaml.safe_load(_WORKFLOW.read_text())
    report = workflow["jobs"]["report"]
    needs = {job: {"result": result} for job, result in zip(report["needs"], results, strict=True)}

    assert set(report["needs"]) == {"unit", "bench"}
    assert _helper_job_runs(report, {**context, "needs": needs}) is opens


_RED = "REGRESSION chain-100/pipeline/status cpu_s: base 0.874 head 1.383 (+58.2%, limit +4%)"


@pytest.mark.parametrize(
    ("files", "sections"),
    [
        pytest.param(
            {
                "benchmark-chain-100/project": "chain-100\n",
                "benchmark-chain-100/comparison.txt": f"base a head b\n{_RED}\n",
                # A job that stopped before it compared uploads no comparison.
                "benchmark-fan-10/project": "fan-10\n",
                "benchmark-fan-10/base.jsonl": "",
            },
            {"chain-100": _RED, "fan-10": "No comparison."},
            id="several-artifacts",
        ),
        # download-artifact puts the files of the only artifact a pattern matches in `path`
        # itself, with no directory that carries the artifact's name.
        pytest.param(
            {"project": "chain-100\n", "comparison.txt": f"base a head b\n{_RED}\n"},
            {"chain-100": _RED},
            id="one-artifact",
        ),
    ],
)
def test_the_report_opens_one_issue_with_each_projects_comparison(
    tmp_path: pathlib.Path, files: dict[str, str], sections: dict[str, str]
) -> None:
    artifacts = tmp_path / "work" / "artifacts"
    for name, text in files.items():
        (artifacts / name).parent.mkdir(parents=True, exist_ok=True)
        (artifacts / name).write_text(text)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(_FAKE_GH.format(python=sys.executable))
    (bin_dir / "gh").chmod(0o755)
    log = tmp_path / "gh.jsonl"
    context = {
        "github": {
            "event_name": "schedule",
            "repository": "sjawhar/pivot",
            "server_url": "https://github.com",
            "run_id": "42",
            "token": "token",
        },
        "needs": {"unit": {"result": "success"}, "bench": {"result": "failure"}},
    }
    step = _helper_step("report", "Open an issue")
    step.setdefault("env", {})["FAKE_GH_LOG"] = str(log)

    result = _helper_run_step(step, tmp_path / "work", context, path=str(bin_dir))

    assert result.returncode == 0, result.stderr
    assert result.stderr == "", "the step read a path that is not there"
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 1, "one issue per red run"
    assert calls[0]["args"][:2] == ["issue", "create"]
    assert calls[0]["repo"] == "sjawhar/pivot"
    body: str = calls[0]["body"]
    assert "https://github.com/sjawhar/pivot/actions/runs/42" in body
    assert "Harness tests: success. Benchmark jobs: failure." in body
    assert re.findall(r"^## (.*)$", body, re.MULTILINE) == sorted(sections), (
        f"the issue names projects the run has no artifact for:\n{body}"
    )
    for project, text in sections.items():
        assert f"\n## {project}\n" in body, f"{project} is not named"
        section = body.split(f"\n## {project}\n", 1)[1].split("\n## ", 1)[0]
        assert text in section, f"{project}'s section lacks {text!r}"


@pytest.mark.parametrize("exit_code", [0, 1, 2])
def test_the_compare_step_keeps_the_comparisons_exit_code_and_saves_its_output(
    tmp_path: pathlib.Path, exit_code: int
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    base = _helper_init(workspace / "base")
    head = _helper_init(workspace / "head")
    compare = workspace / "head" / "benchmarks" / "compare.py"
    compare.parent.mkdir()
    compare.write_text(
        "import sys\n"
        + "print('REGRESSION x', sys.argv[1:])\n"
        + "print('stderr', file=sys.stderr)\n"
        + f"sys.exit({exit_code})\n"
    )
    (workspace / "results").mkdir()

    result = _helper_run_step(_helper_step("bench", "Compare head with base"), workspace, {})

    assert result.returncode == exit_code
    saved = (workspace / "results" / "comparison.txt").read_text()
    assert saved.splitlines()[0] == f"base {base} head {head}"
    assert "REGRESSION x" in saved and "stderr" in saved
    assert "REGRESSION x" in result.stdout, "the job log shows the comparison too"
