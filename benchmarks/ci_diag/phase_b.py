"""Run attribution controls after the ordinary replay, preserving its files and exit status."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import traceback

BASE = "99e268f2cda3afaacf6a416098080e04ae72d6a7"
MERGE = "9970244881f35a4c7afe6839aed995db1b093db1"
HERE = pathlib.Path(__file__).resolve().parent

PROBE = """
import hashlib, importlib.metadata, json, pathlib, platform, sys, sysconfig
import loky
exe = pathlib.Path(sys.executable).resolve()
print(json.dumps({
    'version': sys.version, 'base_prefix': sys.base_prefix,
    'executable': str(exe), 'sha256': hashlib.sha256(exe.read_bytes()).hexdigest(),
    'build': platform.python_build(), 'compiler': platform.python_compiler(),
    'config_args': sysconfig.get_config_var('CONFIG_ARGS'),
    'purelib': sysconfig.get_paths()['purelib'], 'cpu_count': loky.cpu_count(),
    'distributions': sorted((d.metadata['Name'], d.version) for d in importlib.metadata.distributions()),
}, indent=1))
"""


def now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def read_optional(path: str) -> str | None:
    try:
        return pathlib.Path(path).read_text()
    except OSError:
        return None


def capture(argv: list[str], cwd: pathlib.Path | None = None) -> str:
    return subprocess.run(
        argv, cwd=cwd, check=True, capture_output=True, text=True, timeout=30
    ).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--variant", action="append", required=True)
    parser.add_argument("--reps", type=int, required=True)
    parser.add_argument("--work", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)
    out = args.out_dir.resolve() / "diag"
    work = args.work.resolve() / "diag"
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    budget = int(os.environ.get("CI_DIAG_BUDGET_S", "9000"))
    if budget <= 0:
        parser.error("CI_DIAG_BUDGET_S must be positive")
    started = time.monotonic()
    reserve = min(720, max(1, budget // 5))
    finish = started + budget
    run_end = finish - reserve
    state: dict = {
        "started_at": now(),
        "budget_s": budget,
        "analysis_reserve_s": reserve,
        "steps": [],
    }
    variants = dict(value.split("=", 1) for value in args.variant)
    state["variants"] = variants
    comparison_status = 2

    def save() -> None:
        (out / "status.json").write_text(json.dumps(state, indent=1))

    def step(name: str, argv: list[str], cap: int, *, final: bool = False) -> int:
        deadline = finish if final else run_end
        seconds = min(cap, int(deadline - time.monotonic()))
        entry = {"name": name, "argv": argv, "started_at": now(), "cap_s": max(0, seconds)}
        state["steps"].append(entry)
        save()
        code = 124
        with (out / f"{name}.log").open("w") as log:
            if seconds <= 0:
                log.write("budget exhausted: step not started\n")
                entry["reason"] = "budget exhausted: step not started"
            else:
                try:
                    code = subprocess.run(
                        ["timeout", "--signal=TERM", "--kill-after=15s", f"{seconds}s", *argv],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    ).returncode
                except OSError as exc:
                    code = 127
                    log.write(f"{type(exc).__name__}: {exc}\n")
        entry.update(exit_code=code, ended_at=now())
        save()
        print(f"diagnostic {name}: exit {code}", flush=True)
        return code

    try:
        if set(variants) != {"base", "head"}:
            raise ValueError("attribution requires the base and head variants")
        pivots = {name: pathlib.Path(path).absolute() for name, path in variants.items()}
        roots = {name: pivot.parents[2] for name, pivot in pivots.items()}
        pythons = {name: pivot.with_name("python") for name, pivot in pivots.items()}
        comparison_status = step(
            "phase-a-comparison",
            [
                sys.executable,
                str(HERE.parent / "compare.py"),
                str(args.out_dir.resolve() / "base.jsonl"),
                str(args.out_dir.resolve() / "head.jsonl"),
                "--threshold-file",
                str(HERE.parent / "threshold.json"),
            ],
            60,
        )
        shutil.copyfile(out / "phase-a-comparison.log", out / "phase-a-comparison.txt")
        environment = {
            "recorded_at": now(),
            "kernel": dict(
                zip(
                    ("sysname", "nodename", "release", "version", "machine"),
                    os.uname(),
                    strict=True,
                )
            ),
            "cpuinfo": read_optional("/proc/cpuinfo"),
            "meminfo": read_optional("/proc/meminfo"),
            "os_cpu_count": os.cpu_count(),
            "affinity": sorted(os.sched_getaffinity(0)),
            "cpu_max": read_optional("/sys/fs/cgroup/cpu.max"),
            "cpu_quota_us": read_optional("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
            "cpu_period_us": read_optional("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
            "mounts": len((read_optional("/proc/self/mountinfo") or "").splitlines()),
            "load": os.getloadavg(),
            "nproc": capture(["nproc"]),
            "runner_python": {
                "version": sys.version,
                "base_prefix": sys.base_prefix,
                "executable": str(pathlib.Path(sys.executable).resolve()),
                "sha256": hashlib.sha256(pathlib.Path(sys.executable).read_bytes()).hexdigest(),
            },
            "variants": {},
        }
        (out / "environment.json").write_text(json.dumps(environment, indent=1))
        for name, python in pythons.items():
            if step(f"probe-{name}", [str(python), "-c", PROBE], 60):
                raise RuntimeError(f"{name} interpreter probe failed")
            info = json.loads((out / f"probe-{name}.log").read_text())
            info["commit"] = capture(["git", "rev-parse", "HEAD"], roots[name])
            freeze = capture(["uv", "pip", "freeze", "--python", str(python)], roots[name])
            (out / f"freeze-{name}.txt").write_text(freeze + "\n")
            environment["variants"][name] = info
            (out / "environment.json").write_text(json.dumps(environment, indent=1))
        protected = capture(
            [
                "git",
                "diff",
                "--name-only",
                MERGE,
                "HEAD",
                "--",
                ".",
                ":(exclude)benchmarks/run.py",
                ":(exclude)benchmarks/ci_diag/**",
            ],
            roots["head"],
        )
        environment["protected_diff"] = protected
        environment["head_parent"] = capture(["git", "rev-parse", "HEAD^"], roots["head"])
        (out / "environment.json").write_text(json.dumps(environment, indent=1))
        checks = {
            "protected tree unchanged": not protected,
            "auxiliary parent is measured merge": environment["head_parent"] == MERGE,
            "base commit matches": environment["variants"]["base"]["commit"] == BASE,
            "same runner interpreter": all(
                info["base_prefix"] == sys.base_prefix
                and info["sha256"] == environment["runner_python"]["sha256"]
                for info in environment["variants"].values()
            ),
            "same visible pool CPU count": environment["variants"]["base"]["cpu_count"]
            == environment["variants"]["head"]["cpu_count"],
        }
        (out / "setup-checks.json").write_text(json.dumps(checks, indent=1))
        if not all(checks.values()):
            raise RuntimeError(
                f"setup checks failed: {[name for name, passed in checks.items() if not passed]}"
            )
        for name, info in environment["variants"].items():
            site = pathlib.Path(info["purelib"])
            hook = site / "diag6_hook.py"
            pth = site / "diag6_hook.pth"
            if hook.exists() or pth.exists():
                raise FileExistsError(f"collector already installed in {name}")
            shutil.copyfile(HERE / "diag6_hook.py", hook)
            pth.write_text("import diag6_hook\n")
            if step(
                f"compile-{name}", [str(pythons[name]), "-m", "compileall", "-q", str(hook)], 60
            ):
                raise RuntimeError(f"collector compilation failed in {name}")
        for name, python in pythons.items():
            if step(
                f"validate-{name}",
                [str(python), str(HERE / "diag6_validate.py"), str(out / f"validate-{name}.json")],
                180,
            ):
                raise RuntimeError(f"synthetic control failed in {name}")
        variant_args = [f"{name}={path}" for name, path in pivots.items()]
        for mode in ("control", "control-fan"):
            if step(
                f"{mode}-driver",
                [
                    sys.executable,
                    str(HERE / "ci_driver.py"),
                    mode,
                    str(HERE.parent),
                    str(out / mode),
                    str(work / mode),
                    *variant_args,
                ],
                180,
            ):
                raise RuntimeError(f"{mode} driver failed")
            if step(
                f"{mode}-checks",
                [
                    sys.executable,
                    str(HERE / "ci_analyze.py"),
                    mode,
                    str(out / mode),
                    str(out / f"{mode}-checks.json"),
                ],
                120,
            ):
                raise RuntimeError(f"{mode} checks failed")
        mode = args.project.split("-", 1)[0]
        if mode not in ("diamond", "fan"):
            raise ValueError(f"no attribution scenario for {args.project}")
        step(
            "scenario",
            [
                sys.executable,
                str(HERE / "ci_driver.py"),
                mode,
                str(HERE.parent),
                str(out / "main"),
                str(work / "scenario"),
                *variant_args,
                "--project",
                args.project,
                "--reps",
                str(args.reps),
            ],
            8000,
        )
    except Exception:
        state["failure"] = traceback.format_exc()
        (out / "failure.txt").write_text(state["failure"])
    finally:
        inputs = sorted(path for path in out.rglob("*.json") if path.name != "status.json")
        inputs += sorted(out.rglob("steps.jsonl"))
        comparison = out / "phase-a-comparison.txt"
        if comparison.exists():
            inputs.append(comparison)
        command = [sys.executable, str(HERE / "run_recorded.py")]
        for source in sorted(HERE.glob("*.py")):
            command += ["--script", str(source)]
        for source in inputs:
            command += ["--input", str(source)]
        command += [
            "--out",
            str(out / "run-record.json"),
            "--timeout",
            str(max(1, reserve - 20)),
            "--",
            sys.executable,
            str(HERE / "ci_analyze.py"),
            "main",
            str(out / "main"),
            str(out / "analysis.json"),
            str(out / "validate-base.json"),
            str(out / "validate-head.json"),
            "--project",
            args.project,
            "--reps",
            str(args.reps),
            "--comparison",
            str(comparison),
            "--comparison-status",
            str(comparison_status),
        ]
        step("analysis", command, reserve, final=True)
        state["ended_at"] = now()
        state["elapsed_s"] = time.monotonic() - started
        save()
    return (
        0
        if "failure" not in state
        and all(
            entry.get("exit_code") == 0
            for entry in state["steps"]
            if entry["name"] != "phase-a-comparison"
        )
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
