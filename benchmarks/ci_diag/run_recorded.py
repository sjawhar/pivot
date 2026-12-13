#!/usr/bin/env python3
"""Run an analysis as a child process and record its code, data and terminal state.

    python3 run_recorded.py --script analyse.py [--script pkg] --input data.csv \
        [--out run.json] [--mlflow-experiment NAME] [--timeout SECONDS] -- python3 analyse.py

--script is required and repeatable: a file, or a Python package directory whose .py files
are hashed recursively. Nothing is inferred from the command. Paths in the record are absolute.
script_git records each source's HEAD and state: clean, modified, not_in_head, ignored or non_git.
provenance holds the ordered path/digest mapping used by indexed MLflow parameters.

An existing --out is refused. The new record is written before tracker setup and child launch.
exit_status is in_progress, ok, error, signal, timeout or unknown (command could not start).
return_code is the child exit code, or negative terminating signal for a wrapper stop/timeout;
child_return_code preserves the actual child exit code when a handler exits differently.
The wrapper returns that code (128 + signal for a signal), or 2 for a wrapper/tracker error.

Linux is required: the wrapper reads the child's exit with os.waitid. The command runs as the
wrapper's child, in the wrapper's process group and session, and the wrapper signals that child
alone, by its pid, as `timeout --foreground` does. A timeout sends it SIGKILL. SIGINT/SIGTERM/SIGHUP
are forwarded to it, followed by SIGKILL after a short grace period; a stop signal the wrapper
inherited as ignored (`nohup`) stays ignored. A signal sent to the shared process group reaches the
wrapper too: SIGINT/SIGTERM/SIGHUP end the record as signal; SIGKILL ends the wrapper, whose record
then stays in_progress; SIGSTOP/SIGTSTP stop both while the deadline runs. A process that the
command leaves running is outside this contract: the wrapper neither waits for it nor stops it, and
it can write after the record is final. This is not a sandbox.

--mlflow-experiment requires MLFLOW_TRACKING_URI. The child receives MLFLOW_RUN_ID and
MLFLOW_EXPERIMENT_ID to resume the parent and place nested runs in the same experiment.
After the child ends the wrapper records terminal tags and run.json, then ends the run as
FINISHED, FAILED or KILLED. Standard library only, except for optional MLflow.
"""

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RUN_STATUS = {"ok": "FINISHED", "error": "FAILED", "unknown": "FAILED", "signal": "KILLED", "timeout": "KILLED"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_state(path: Path) -> dict:
    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(path.parent), *args],
            capture_output=True, text=True, check=False,
        )

    try:
        root = git("rev-parse", "--show-toplevel")
    except OSError:  # git cannot start on this machine
        return {"commit": None, "state": "non_git"}
    if root.returncode != 0:
        return {"commit": None, "state": "non_git"}
    head = git("rev-parse", "--verify", "HEAD")
    commit = head.stdout.strip() if head.returncode == 0 else None
    relative = path.relative_to(Path(root.stdout.strip())).as_posix()
    if git("check-ignore", "-q", "--", str(path)).returncode == 0:
        state = "ignored"
    elif commit is None or git("cat-file", "-e", f"HEAD:{relative}").returncode != 0:
        state = "not_in_head"
    else:
        changed = git("--literal-pathspecs", "status", "--porcelain", "--", str(path))
        changed.check_returncode()
        state = "modified" if changed.stdout else "clean"
    return {"commit": commit, "state": state}


def source_files(declared: list[str]) -> list[Path]:
    paths = {}
    for name in declared:
        path = Path(name).resolve(strict=True)
        files = sorted(path.rglob("*.py")) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"no Python source files in {path}")
        for source in files:
            if not source.is_file():
                raise ValueError(f"not a source file: {source}")
            paths[source.resolve()] = None
    return list(paths)


def now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def write(out: Path, record: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=out.parent, prefix=out.name + ".", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(json.dumps(record, indent=1) + "\n")
            f.close()
            tmp.replace(out)
        finally:
            tmp.unlink(missing_ok=True)


def stop_child(proc: subprocess.Popen, forwarded: int | None) -> int:
    if forwarded is not None:
        proc.send_signal(forwarded)
        time.sleep(0.25)
    proc.kill()
    return proc.wait()


def run_child(cmd: list[str], env: dict, timeout: float | None, received: list[int], record: dict) -> int:
    try:
        proc = subprocess.Popen(cmd, env=env)
    except OSError as error:
        record.update(exit_status="unknown", termination=f"could not start: {error}")
        return 127
    deadline = time.monotonic() + timeout if timeout is not None else None
    timed_out = False
    try:
        while not received:
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                break
            if os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                break
            time.sleep(0.02)
    finally:
        child_code = stop_child(proc, received[0] if received else None)
        record["child_return_code"] = child_code
    code = -received[0] if received else -signal.SIGKILL if timed_out else child_code
    if received:
        status, why = "signal", f"signal {signal.Signals(received[0]).name}"
    elif timed_out:
        status, why = "timeout", f"timeout after {timeout:g} s"
    elif code < 0:
        status, why = "signal", f"signal {signal.Signals(-code).name}"
    else:
        status, why = ("ok" if code == 0 else "error"), f"exit {code}"
    record.update(exit_status=status, return_code=code, termination=why)
    return code


def mlflow_start(experiment: str, record: dict) -> tuple[str, str]:
    import mlflow

    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(experiment)
    exp_id = exp.experiment_id if exp else client.create_experiment(experiment)
    run = client.create_run(exp_id, tags={
        "exit_status": "in_progress", "termination": "running", "recording_status": "pending",
    })
    # Publish the identity before any fallible logging, so main can always end this run.
    record["mlflow_run_id"] = run.info.run_id
    record["mlflow_experiment_id"] = exp_id
    for field, prefix in (("scripts", "script_sha256"), ("inputs", "input_sha256")):
        for index, item in enumerate(record["provenance"][field]):
            client.log_param(run.info.run_id, f"{prefix}.{index:03d}", item["sha256"])
    client.log_dict(run.info.run_id, record["provenance"], "provenance.json")
    return run.info.run_id, exp_id


def tracking_error(record: dict, error: Exception) -> None:
    record["tracking_error"] = str(error)
    record["tracking_status"] = "unconfirmed"
    if record["exit_status"] not in ("signal", "timeout"):
        record.update(exit_status="error", termination=f"tracker finalization failed: {error}")


def publish_terminal(client, run_id: str, record: dict) -> list[str]:
    """Only the final completion marker certifies the artifact, tags and status together."""
    errors = []
    try:
        client.set_tag(run_id, "recording_status", "pending")
    except Exception as error:
        errors.append(f"completion marker: {error}")
    try:
        client.log_dict(run_id, record, "run.json")
    except Exception as error:
        errors.append(f"run artifact: {error}")
    for key in ("exit_status", "return_code", "termination", "git_commit", "git_dirty"):
        try:
            client.set_tag(run_id, key, str(record[key]))
        except Exception as error:
            errors.append(f"tag {key}: {error}")
    # Attempt termination even when another store operation failed.
    try:
        client.set_terminated(run_id, status=RUN_STATUS[record["exit_status"]])
    except Exception as error:
        errors.append(f"terminal status: {error}")
    if not errors:
        try:
            client.set_tag(run_id, "recording_status", "complete")
        except Exception as error:
            errors.append(f"completion marker: {error}")
    return errors


def mlflow_end(run_id: str, record: dict) -> None:
    import mlflow

    client = mlflow.MlflowClient()
    for attempt in range(2):
        record["tracking_status"] = "complete"
        errors = publish_terminal(client, run_id, record)
        if not errors:
            return
        if attempt == 0:
            # Repair the entire record, not just the operation that failed: the first
            # attempt may already have published an artifact or some success tags.
            tracking_error(record, RuntimeError("; ".join(errors)))
        else:
            record["tracking_status"] = "unconfirmed"
            record["tracking_recovery_error"] = "; ".join(errors)


def main(argv: list[str] | None = None) -> int:
    # As timeout(1) does: an inherited SIG_IGN would discard each child's status and free its pid.
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--script", action="append", required=True, help="source file or Python package directory (repeatable)")
    ap.add_argument("--input", action="append", default=[], help="an input file to hash (repeatable)")
    ap.add_argument("--out", default="run.json", help="new record path; existing paths are refused")
    ap.add_argument("--timeout", type=float, default=None, help="seconds before the analysis is killed")
    ap.add_argument("--mlflow-experiment", default=None)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        ap.error("give the command after --")
    if a.timeout is not None and (not math.isfinite(a.timeout) or a.timeout <= 0):
        ap.error("--timeout must be finite and greater than zero")
    if a.mlflow_experiment and not os.environ.get("MLFLOW_TRACKING_URI", "").strip():
        ap.error("--mlflow-experiment requires MLFLOW_TRACKING_URI")
    out = Path(a.out).absolute()
    try:
        scripts = source_files(a.script)
        hashes = {str(p): sha256(p) for p in scripts}
        states = {str(p): git_state(p) for p in scripts}
        inputs = {str(Path(p).resolve()): sha256(Path(p)) for p in a.input}
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        ap.error(str(error))
    commits = {state["commit"] for state in states.values()}
    dirty = None if all(s["state"] == "non_git" for s in states.values()) else any(
        s["state"] != "clean" for s in states.values()
    )
    record = {
        "command": cmd, "declared_scripts": [str(Path(p).resolve()) for p in a.script],
        "script_sha256": hashes, "script_git": states, "inputs": inputs,
        "provenance": {
            "scripts": [{"path": p, "sha256": h, **states[p]} for p, h in hashes.items()],
            "inputs": [{"path": p, "sha256": h} for p, h in inputs.items()],
        },
        "git_commit": next(iter(commits)) if len(commits) == 1 else None, "git_dirty": dirty,
        "exit_status": "in_progress", "return_code": None, "child_return_code": None, "termination": "running",
        "started_at": now(), "ended_at": None, "duration_s": None, "mlflow_run_id": None, "mlflow_experiment_id": None,
        "tracking_status": "pending" if a.mlflow_experiment else "not_requested",
    }
    try:
        with out.open("x") as f:
            f.write(json.dumps(record, indent=1) + "\n")
    except FileExistsError:
        ap.error(f"refusing to overwrite existing record: {out}")
    except OSError as error:
        ap.error(str(error))

    received = []
    def on_signal(signum, _frame):
        if not received:
            received.append(signum)

    # A stop signal the wrapper inherited as ignored (`nohup`, a background job's SIGINT) stays ignored.
    handlers = {
        sig: signal.signal(sig, on_signal) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        if signal.getsignal(sig) is not signal.SIG_IGN
    }
    t0 = time.monotonic()
    rc = 2
    try:
        if sys.platform != "linux":
            raise OSError("run_recorded requires Linux: it reads the child's exit with os.waitid")
        env = dict(os.environ)
        if a.mlflow_experiment:
            run_id, exp_id = mlflow_start(a.mlflow_experiment, record)
            env["MLFLOW_RUN_ID"], env["MLFLOW_EXPERIMENT_ID"] = run_id, exp_id
            write(out, record)
        if not received:
            rc = run_child(cmd, env, a.timeout, received, record)
    except Exception as error:
        record.update(exit_status="error", termination=f"wrapper error: {error}")
        print(record["termination"], file=sys.stderr)
    finally:
        # Cleanup is complete. Further stop requests must not interrupt the final record.
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)
        try:
            if received:
                rc = -received[0]
                record.update(exit_status="signal", return_code=rc,
                              termination=f"signal {signal.Signals(received[0]).name}")
            record.update(ended_at=now(), duration_s=round(time.monotonic() - t0, 3))
            try:
                write(out, record)
            finally:
                if record["mlflow_run_id"]:
                    try:
                        mlflow_end(record["mlflow_run_id"], record)
                    except Exception as error:
                        tracking_error(record, error)
                    write(out, record)
            if "tracking_error" in record:
                print(f"tracker finalization failed: {record['tracking_error']}", file=sys.stderr)
                if record["exit_status"] not in ("signal", "timeout"):
                    rc = 2
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
    return rc if rc >= 0 else 128 - rc


if __name__ == "__main__":
    sys.exit(main())
