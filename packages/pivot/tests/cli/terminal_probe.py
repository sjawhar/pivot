from __future__ import annotations

import argparse
import base64
import errno
import fcntl
import json
import os
import pathlib
import pty
import selectors
import shlex
import struct
import subprocess
import sys
import termios
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, cast, final

# The standalone probe imports test data, never the checkout's src/pivot package.
if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import boto3
import moto.server
import xxhash

from tests.cli import terminal_cases as cases

if TYPE_CHECKING:
    from collections.abc import Mapping


class Capture(NamedTuple):
    status: int
    stdout: bytes
    stderr: bytes

    def normalized(self) -> Capture:
        return Capture(
            self.status,
            self.stdout.replace(b"\r\n", b"\n"),
            self.stderr.replace(b"\r\n", b"\n"),
        )


def environment(
    home: pathlib.Path,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    env = {
        key: value
        for key, value in (os.environ if base is None else base).items()
        if not key.startswith(("PIVOT", "_PIVOT", "GIT_CONFIG_"))
        and key not in {"VIRTUAL_ENV", "AWS_PROFILE", "AWS_DEFAULT_PROFILE", "NO_COLOR"}
    }
    env.update(
        HOME=str(home),
        XDG_CONFIG_HOME=str(home / "config"),
        XDG_CACHE_HOME=str(home / "cache"),
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL="/dev/null",
        GIT_CONFIG_COUNT="2",
        GIT_CONFIG_KEY_0="maintenance.auto",
        GIT_CONFIG_VALUE_0="false",
        GIT_CONFIG_KEY_1="gc.auto",
        GIT_CONFIG_VALUE_1="0",
        AWS_ACCESS_KEY_ID="testing",
        AWS_SECRET_ACCESS_KEY="testing",
        AWS_DEFAULT_REGION="us-east-1",
        AWS_EC2_METADATA_DISABLED="true",
        TERM="xterm-256color",
        PYTHONIOENCODING="utf-8",
    )
    return env


def capture(
    argv: list[str],
    cwd: pathlib.Path,
    env: Mapping[str, str],
    *,
    terminal: bool = False,
    stdout_pipe: bool = False,
    answer: bytes | None = None,
) -> Capture:
    """Read an ordinary child's descriptors to EOF, then wait for its normal exit."""
    if not terminal:
        child = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout, stderr = child.communicate(answer)
        return Capture(child.returncode, stdout, stderr)
    out_master, out_slave = os.pipe() if stdout_pipe else pty.openpty()
    err_master, err_slave = pty.openpty()
    winsize = struct.pack("HHHH", 24, 120, 0, 0)
    if not stdout_pipe:
        fcntl.ioctl(out_slave, termios.TIOCSWINSZ, winsize)
    fcntl.ioctl(err_slave, termios.TIOCSWINSZ, winsize)
    attributes = termios.tcgetattr(err_slave)
    attributes[3] &= ~termios.ECHO
    termios.tcsetattr(err_slave, termios.TCSANOW, attributes)
    try:
        child = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=err_slave if answer is not None else subprocess.DEVNULL,
            stdout=out_slave,
            stderr=err_slave,
        )
    finally:
        os.close(out_slave)
        os.close(err_slave)
    chunks = {out_master: bytearray(), err_master: bytearray()}
    with selectors.DefaultSelector() as reader:
        reader.register(out_master, selectors.EVENT_READ)
        reader.register(err_master, selectors.EVENT_READ)
        if answer is not None:
            os.write(err_master, answer)
        while reader.get_map():
            for key, _events in reader.select():
                fd = key.fd
                try:
                    block = os.read(fd, 65536)
                except OSError as exc:
                    if exc.errno != errno.EIO:
                        raise
                    block = b""
                if block:
                    chunks[fd].extend(block)
                else:
                    reader.unregister(fd)
                    os.close(fd)
    return Capture(child.wait(), bytes(chunks[out_master]), bytes(chunks[err_master]))


# The source of a script-local group that finds a command the script adds with ``add_command``,
# which ``PivotGroup``, loading only its own commands, does not. The script imports ``cli``.
PROBE_GROUP = (
    "class ProbeGroup(cli.PivotGroup):\n"
    "    def get_command(self, ctx, cmd_name):\n"
    "        return self.commands.get(cmd_name) or super().get_command(ctx, cmd_name)\n"
)


@final
class Probe:
    def __init__(
        self,
        pivot: str,
        work: pathlib.Path,
        evidence: pathlib.Path,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.pivot = str(pathlib.Path(pivot).absolute())
        self.python = str(pathlib.Path(self.pivot).parent / "python")
        self.work = work.absolute()
        self.work.mkdir(parents=True, exist_ok=False)
        self.evidence = evidence.absolute()
        self.evidence.parent.mkdir(parents=True, exist_ok=True)
        self.home = self.work / "home"
        self.home.mkdir()
        self.env = environment(self.home, env)
        self.commands = list[dict[str, object]]()
        self.results = list[dict[str, object]]()
        self._shared_path_project: pathlib.Path | None = None
        self._save()

    def path_project(self) -> pathlib.Path:
        if self._shared_path_project is None:
            self._shared_path_project = self.project("path-completion")
        return self._shared_path_project

    def _save(self) -> None:
        self.evidence.write_text(
            json.dumps(
                {
                    "pivot": self.pivot,
                    "commands": self.commands,
                    "results": self.results,
                    "passed": bool(self.results) and all(row["passed"] for row in self.results),
                },
                indent=2,
                ensure_ascii=True,
            )
            + "\n"
        )

    def run(
        self,
        root: pathlib.Path,
        *argv: str,
        terminal: bool = False,
        stdout_pipe: bool = False,
        answer: bytes | None = None,
        extra_env: Mapping[str, str] | None = None,
        executable: str | None = None,
    ) -> Capture:
        env = self.env | (dict(extra_env) if extra_env is not None else {})
        command = [self.pivot if executable is None else executable, *argv]
        result = capture(
            command, root, env, terminal=terminal, stdout_pipe=stdout_pipe, answer=answer
        )
        index = len(self.commands)
        for stream, data in (("stdout", result.stdout), ("stderr", result.stderr)):
            (self.work / f"{index:04d}-{stream}.bin").write_bytes(data)
        self.commands.append(
            {
                "argv": command,
                "cwd": str(root),
                "terminal": terminal,
                "stdout_pipe": stdout_pipe,
                "status": result.status,
                "stdout_base64": base64.b64encode(result.stdout).decode("ascii"),
                "stderr_base64": base64.b64encode(result.stderr).decode("ascii"),
            }
        )
        self._save()
        if terminal and stdout_pipe:
            return Capture(result.status, result.stdout, result.stderr.replace(b"\r\n", b"\n"))
        return result.normalized() if terminal else result

    def python_code(self, root: pathlib.Path, code: str, *, terminal: bool = False) -> Capture:
        return self.run(root, "-c", code, executable=self.python, terminal=terminal)

    def git(self, root: pathlib.Path, *args: str) -> None:
        result = self.run(root, *args, executable="git")
        assert result.status == 0, result

    def project(self, name: str) -> pathlib.Path:
        root = self.work / name
        root.mkdir(parents=True)
        self.git(root, "init", "-b", "main")
        self.git(root, "config", "user.name", "Terminal probe")
        self.git(root, "config", "user.email", "terminal@example.invalid")
        result = self.run(root, "init")
        assert result.status == 0, result
        return root

    def check(self, case: str, function: Any, *args: object) -> None:
        try:
            function(*args)
        except Exception as exc:
            self.results.append({"case": case, "passed": False, "error": repr(exc)})
            self._save()
            raise
        self.results.append({"case": case, "passed": True})
        self._save()


def _assert_safe(data: bytes, visible: str) -> None:
    assert b"\x1b" not in data, repr(data)
    assert b"\xe2\x80\xae" not in data, repr(data)
    assert visible.encode() in data, repr(data)


def _pvt(probe: Probe, root: pathlib.Path, name: str) -> dict[str, Any]:
    result = probe.python_code(
        root,
        (
            "import json, pathlib, yaml\n"
            f"p = pathlib.Path({name + '.pvt'!r})\n"
            "print(json.dumps(yaml.safe_load(p.read_text())))\n"
        ),
    )
    assert result.status == 0, result
    return json.loads(result.stdout)


def tracked_case(
    probe: Probe,
    root: pathlib.Path,
    name: str,
    visible: str,
    *,
    terminal: bool,
    surface: str = "both",
) -> tuple[Capture, Capture]:
    data = root / name
    data.write_bytes(cases.FILE_BYTES)
    tracked = probe.run(root, "track", "--force", name, terminal=terminal)
    assert tracked.status == 0, tracked
    raw = _pvt(probe, root, name)
    assert raw["path"] == name, raw
    digest = raw["hash"]
    data.unlink()
    objects = tuple((root / ".pivot" / "cache" / "files").rglob(digest[2:]))
    assert len(objects) == 1, objects
    objects[0].unlink()
    missing = probe.run(root, "checkout", terminal=terminal)
    assert missing.status == 1, missing
    assert not data.exists(), "missing-object checkout must not create a substitute file"
    expected = (
        b"Missing 1 file(s) from:\n  "
        + visible.encode()
        + b"\n\nRun 'pivot pull' to fetch from remote storage.\n"
    )
    if surface in {"both", "track"}:
        assert tracked.stdout == b"Tracked: " + visible.encode() + b"\n", tracked
        _assert_safe(tracked.stdout + tracked.stderr, visible)
    if surface in {"both", "checkout"}:
        assert missing.stdout == expected, missing
        _assert_safe(missing.stdout + missing.stderr, visible)
    return tracked, missing


def restore_case(probe: Probe, root: pathlib.Path, name: str) -> None:
    path = root / name
    path.write_bytes(cases.FILE_BYTES)
    tracked = probe.run(root, "track", "--force", name)
    assert tracked.status == 0, tracked
    assert _pvt(probe, root, name)["path"] == name
    path.unlink()
    result = probe.run(root, "checkout")
    assert result.status == 0, result
    assert path.is_file(), tuple(root.iterdir())
    assert path.read_bytes() == cases.FILE_BYTES
    assert (root / cases.VISIBLE_NAME).exists() is False


def c_cli(probe: Probe) -> None:
    for terminal, suffix in ((True, "pty"), (False, "pipe")):
        root = probe.project("c-cli-" + suffix)
        tracked_case(probe, root, cases.HOSTILE_NAME, cases.VISIBLE_NAME, terminal=terminal)
        restore_case(probe, root, cases.HOSTILE_NAME)
        result = probe.run(root, "track", "missing\nforged.txt")
        assert result == Capture(1, b"", b"Error: Path not found: missing\\x0aforged.txt\n"), result
        (root / "plain.txt").write_bytes(b"plain\n")
        plain = probe.run(root, "track", "plain.txt")
        assert plain == Capture(0, b"Tracked: plain.txt\n", b""), plain


def pipeline_code(name: str) -> str:
    return (
        "import pivot\n"
        "class Settings(pivot.StageParams):\n"
        f"    value: str = {name!r}\n"
        "@pivot.stage\n"
        "def read(value: str, params: Settings) -> str:\n"
        "    return value\n"
        "with pivot.Pipeline('demo') as pipeline:\n"
        f"    read(pipeline.input({name!r}, path={name!r}), params=Settings())\n"
    )


class _MotoS3Client(Protocol):
    """The boto3 S3 client calls this probe makes; boto3 ships no stubs."""

    def create_bucket(self, **kwargs: object) -> object: ...

    def put_object(self, **kwargs: object) -> object: ...


def import_case(
    probe: Probe,
    root: pathlib.Path,
    name: str,
    visible: str,
    *,
    metadata: bool,
    terminal: bool,
) -> Capture:
    # Moto is an HTTP service; the child uses Pivot's real S3 backend, not mock_aws.
    source = probe.project("source-" + str(len(probe.commands)))
    code = (
        "import pathlib, yaml, xxhash\n"
        f"content = {cases.FILE_BYTES!r}\n"
        "digest = xxhash.xxh64(content).hexdigest()\n"
        "path = pathlib.Path('.pivot/stages/source/prepare.lock')\n"
        "path.parent.mkdir(parents=True, exist_ok=True)\n"
        "path.write_text(yaml.safe_dump({'schema_version': 3, 'code_manifest': {'stage': 'hash'}, "
        "'params': {}, 'deps': [], 'outs': [{"
        f"'key': {name!r}, 'tag': 'data', 'hash': digest, 'size': len(content)"
        "}]}))\n"
        "pathlib.Path('.pivot/config.yaml').write_text(yaml.safe_dump({"
        "'remotes': {'origin': 's3://terminal-probe/cache/'}, 'default_remote': 'origin'}))\n"
    )
    result = probe.python_code(source, code)
    assert result.status == 0, result
    probe.git(source, "config", "uploadArchive.allowUnreachable", "true")
    probe.git(source, "add", "-f", ".pivot/config.yaml", ".pivot/stages/source/prepare.lock")
    probe.git(source, "commit", "-m", "Record import fixture")
    # Run the service owner in the probe's interpreter, where the named optional fixtures
    # are installed. Its HTTP listener shuts down normally in finally, with no child signals.

    server = moto.server.ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    try:
        host, port = server.get_host_and_port()
        endpoint = f"http://{host}:{port}"
        client = cast(
            "_MotoS3Client",
            boto3.client(
                "s3",
                endpoint_url=endpoint,
                aws_access_key_id="testing",
                aws_secret_access_key="testing",
                region_name="us-east-1",
            ),
        )
        client.create_bucket(Bucket="terminal-probe")
        digest = xxhash.xxh64(cases.FILE_BYTES).hexdigest()
        client.put_object(
            Bucket="terminal-probe",
            Key=f"cache/files/{digest[:2]}/{digest[2:]}",
            Body=cases.FILE_BYTES,
        )
        destination = root / "imported" / name
        args = ["import", str(source), "source/prepare:" + name, "--out", str(destination)]
        if metadata:
            args.append("--no-download")
        result = probe.run(root, *args, terminal=terminal, extra_env={"AWS_ENDPOINT_URL": endpoint})
        assert result.status == 0, result
        expected_path = str(root / "imported" / visible)
        expected = (
            f"Created {expected_path}.pvt (metadata only)\n"
            if metadata
            else f"Imported {expected_path}\n"
        )
        assert result.stdout == expected.encode(), result
        assert _pvt(probe, root, "imported/" + name)["path"] == name
        assert destination.exists() is not metadata
        if not metadata:
            assert destination.read_bytes() == cases.FILE_BYTES
        _assert_safe(result.stdout + result.stderr, visible)
        return result
    finally:
        server.stop()


def completion_capture(
    probe: Probe,
    root: pathlib.Path,
    shell: str,
    words: tuple[str, ...],
    incomplete: str,
    extra_env: Mapping[str, str] | None = None,
    *,
    terminal: bool = False,
    executable: str | None = None,
    variable: str = "_PIVOT_COMPLETE",
) -> Capture:
    args = ("pivot" if executable is None else executable, *words, incomplete)
    # Fish passes the current token as typed (`commandline -t`), quoted as COMP_WORDS is.
    fish_cword = shlex.quote(incomplete) if incomplete else ""
    env = {
        variable: f"{shell}_complete",
        "COMP_WORDS": shlex.join(args),
        "COMP_CWORD": fish_cword if shell == "fish" else str(len(args) - 1),
    }
    if extra_env is not None:
        env.update(extra_env)
    return probe.run(root, extra_env=env, terminal=terminal, executable=executable)


def protocol_bytes(
    shell: str, values: tuple[str, ...], kind: str = "plain", help_: str = "_"
) -> bytes:
    if shell == "zsh":
        return ("\n".join(f"{kind}\n{value}\n{help_}" for value in values) + "\n").encode()
    suffix = "" if help_ == "_" or shell == "bash" else "\t" + help_
    return ("\n".join(f"{kind},{value}{suffix}" for value in values) + "\n").encode()


def completion_case(
    probe: Probe, shell: str, mode: str, *, extra_env: Mapping[str, str] | None = None
) -> None:
    root = probe.project(f"completion-{shell}-{mode}-{len(probe.commands)}")
    outputs = dict.fromkeys(cases.COMPLETION_VALUES, "str")
    annotations = ", ".join(f"{value!r}: str" for value in outputs)
    (root / "pipeline.py").write_text(
        "from typing import TypedDict\nimport pivot\n"
        + f"Outputs = TypedDict('Outputs', {{{annotations}}})\n"
        + "@pivot.stage\ndef produce() -> Outputs:\n    return {}\n"
        + "with pivot.Pipeline('p') as pipeline:\n    produce()\n"
    )
    prefix = "p/produce:" if mode != "bare" else "produce:"
    if mode == "warm":
        first = completion_capture(probe, root, shell, ("checkout",), prefix, extra_env)
        assert first.status == 0, first
        assert (root / ".pivot/cache/stages.cache").is_file()
    result = completion_capture(probe, root, shell, ("checkout",), prefix, extra_env)
    expected = tuple(prefix + value for value in cases.COMPLETION_ACCEPTED[shell])
    assert result == Capture(0, protocol_bytes(shell, expected), b""), result


def path_completion_case(
    probe: Probe,
    shell: str,
    producer: tuple[str, tuple[str, ...], str],
    value: str,
    extra_env: Mapping[str, str] | None = None,
) -> None:
    _label, words, kind = producer
    root = probe.path_project()
    result = completion_capture(probe, root, shell, words, value, extra_env)
    accepted = value in cases.COMPLETION_ACCEPTED[shell]
    expected = protocol_bytes(shell, (value,), kind) if accepted else b"\n"
    assert result == Capture(0, expected, b""), result


def completion_all(probe: Probe) -> None:
    version = probe.python_code(
        probe.work, "import importlib.metadata; print(importlib.metadata.version('click'))"
    )
    assert version.status == 0, version
    assert version.stdout.strip().decode() in cases.CLICK_VERSIONS, version
    for shell in cases.SHELLS:
        for mode in ("cold", "warm", "bare"):
            completion_case(probe, shell, mode)
        for producer in cases.PATH_PRODUCERS:
            for value in cases.COMPLETION_VALUES:
                path_completion_case(probe, shell, producer, value)


def diagnostic_case(probe: Probe, row: tuple[str, tuple[str, ...], tuple[bytes, ...]]) -> None:
    label, argv, expected_options = row
    root = probe.project(label)
    result = probe.run(root, *argv)
    assert result.status == (1 if label.startswith("E2") else 2), result
    assert result.stdout == b"", result
    assert any(expected in result.stderr for expected in expected_options), (
        expected_options,
        result,
    )
    assert b"\nforged" not in result.stderr, result
    assert b"\x1b" not in result.stderr, result


def diagnostics(probe: Probe) -> None:
    failures = list[str]()
    for diagnostic_row in cases.DIAGNOSTIC_CASES:
        try:
            probe.check(diagnostic_row[0], diagnostic_case, probe, diagnostic_row)
        except Exception as exc:
            failures.append(repr(exc))
    for layout_row in cases.LAYOUT_CASES:
        try:
            probe.check("M1-" + layout_row.id, layout_case, probe, layout_row)
        except Exception as exc:
            failures.append(repr(exc))
    for label, function in (("L1-installed", log_case), ("W1-import", warning_case)):
        try:
            probe.check(label, function, probe)
        except Exception as exc:
            failures.append(repr(exc))
    assert not failures, "\n".join(failures)


def row5_repro(probe: Probe) -> None:
    root = probe.project("row5-repro")
    (root / "pipeline.py").write_text(
        "import pivot\n@pivot.stage\ndef produce() -> str:\n    return 'plain'\n"
        + "with pivot.Pipeline('demo') as pipeline:\n    produce()\n"
    )
    result = probe.run(root, "repro", "--explain", terminal=True)
    assert result.status == 0, result
    assert b"Stage: \x1b[1mdemo/produce\x1b[0m\n" in result.stderr, result
    ran = probe.run(root, "repro", terminal=True)
    assert ran.status == 0, ran
    assert (root / "data/demo/produce.txt").read_bytes() == b"plain"
    assert b"\x1b[" in ran.stdout + ran.stderr, ran


def row11_lock(probe: Probe) -> None:
    root = probe.project("row11-lock")
    (root / "pipeline.py").write_text(
        "from typing import Annotated\nimport pivot\n"
        + "@pivot.stage\ndef produce() -> Annotated[dict[str, str], pivot.directory]:\n"
        + f"    return {{{cases.HOSTILE_NAME!r}: 'member bytes'}}\n"
        + "with pivot.Pipeline('demo') as pipeline:\n    produce()\n"
    )
    result = probe.run(root, "repro")
    assert result.status == 0, result
    check = probe.python_code(
        root,
        (
            "import pathlib\nfrom pivot.storage import listing, lock, workspace\n"
            "stage_lock = lock.StageLock('demo/produce', pathlib.Path('.pivot/stages'))\n"
            "record = stage_lock.read(cache_dir=pathlib.Path('.pivot/cache/files'), view=workspace.DISK, foresee=None)\n"
            "assert record is not None\n"
            "from pivot import types\n"
            "identity = types.ArtifactIdentity('demo/produce', None)\n"
            "assert identity in record['output_hashes'], record\n"
            "members = listing.read(stage_lock.output_listing_path(identity), record['output_hashes'][identity], pathlib.Path('.pivot/cache/files'), view=workspace.DISK)\n"
            f"assert [member['relpath'] for member in members['files']] == [{cases.HOSTILE_NAME!r}], members\n"
            f"assert pathlib.Path('data/demo/produce', {cases.HOSTILE_NAME!r}).read_bytes() == b'member bytes'\n"
        ),
    )
    assert check.status == 0, check
    member = root / "data/demo/produce" / cases.HOSTILE_NAME
    member.unlink()
    member.parent.rmdir()
    restored = probe.run(root, "checkout")
    assert restored.status == 0, restored
    assert member.read_bytes() == b"member bytes"


def output_case(
    probe: Probe,
    row: cases.OutputCase,
    name: str = cases.HOSTILE_NAME,
    visible: str = cases.VISIBLE_NAME,
) -> None:
    if row.scenario == "repro":
        row5_repro(probe)
        return
    root = probe.project(row.id + "-" + str(len(probe.commands)))
    match row.scenario:
        case "track" | "checkout":
            tracked_case(probe, root, name, visible, terminal=True, surface=row.scenario)
        case "import-download" | "import-metadata":
            import_case(
                probe,
                root,
                name,
                visible,
                metadata=row.scenario == "import-metadata",
                terminal=True,
            )
        case "status":
            (root / name).write_bytes(cases.FILE_BYTES)
            assert probe.run(root, "track", "--force", name).status == 0
            (root / name).unlink()
            (root / name).write_bytes(b"changed\n")
            result = probe.run(root, "status")
            assert result.status == 0, result
            expected = f"  ⚠ {visible:<30} modified\n".encode()
            assert expected in result.stdout, result
            _assert_safe(result.stdout + result.stderr, visible)
        case "gc-prompt" | "gc-missing" | "gc-summary" | "gc-outward":
            gc_case(probe, root, row.scenario, name, visible)
        case "table":
            table_case(probe, root, row.argv, name, visible)
        case "list":
            (root / name).write_text("input")
            (root / "pipeline.py").write_text(
                pipeline_code(name).replace(
                    "@pivot.stage", f"@pivot.stage(resources={{{name!r}: 1}})"
                )
            )
            result = probe.run(root, "list", "--deps")
            assert result.status == 0, result
            _assert_safe(result.stdout, visible)
            # Registration casefolds a resource name (compose.py), so the escaped key is lower case
            assert f"    resources: {visible.casefold()}=1\n".encode() in result.stdout, result
            assert f"      {visible}\n".encode() in result.stdout, result
        case "init":
            write_config(probe, root, {"core": {"state_dir": name}})
            state = root / name
            state.mkdir()
            (state / ".gitignore").write_text("foreign\n")
            result = probe.run(root, "init", "--force")
            assert result.status == 0, result
            _assert_safe(result.stdout, visible)
            assert (state / ".gitignore").read_text() == "foreign\n"
            assert f"  {visible}/stages/\n".encode() in result.stdout, result
        case "plots-path":
            (root / "plain.txt").write_text("input")
            (root / "pipeline.py").write_text(pipeline_code("plain.txt"))
            (root / "plot.txt").write_bytes(b"plot bytes")
            result = probe.run(root, "plots", "show", "plot.txt", "-o", name + ".html")
            assert result.status == 0, result
            assert result.stdout == f"Rendered 1 plot(s) to {visible}.html\n".encode(), result
            assert (root / (name + ".html")).is_file()
        case "state-set" | "state-unset":
            write_config(probe, root, {"core": {"state_dir": name}})
            old = root / name
            (old / "stages").mkdir(parents=True)
            (old / "stages" / "old.lock").write_text("retained\n")
            args = (
                ("config", "set", "core.state_dir", "newstate")
                if row.scenario == "state-set"
                else ("config", "unset", "core.state_dir")
            )
            result = probe.run(root, *args)
            assert result.status == 0, result
            _assert_safe(result.stdout, visible)
            assert (old / "stages/old.lock").read_bytes() == b"retained\n"
        case "ownership":
            directory = root / "data/demo/produce"
            directory.mkdir(parents=True)
            (directory / name).write_bytes(cases.FILE_BYTES)
            assert probe.run(root, "track", str(directory / name)).status == 0
            (root / "pipeline.py").write_text(
                "from typing import Annotated\nimport pivot\n@pivot.stage\n"
                + "def produce() -> Annotated[dict[str, str], pivot.directory]:\n    return {}\n"
                + "with pivot.Pipeline('demo') as pipeline:\n    produce()\n"
            )
            result = probe.run(root, "status")
            assert result.status == 0, result
            _assert_safe(result.stderr, visible)
            assert (directory / name).read_bytes() == cases.FILE_BYTES
        case "safe":
            write_config(probe, root, {"cache": {"dir": name}})
            (root / ".pivotignore").write_text("*\n")
            args = tuple(arg.replace(cases.HOSTILE_NAME, name) for arg in row.argv)
            result = probe.run(root, *args)
            assert result.status == 0, result
            _assert_safe(result.stdout + result.stderr, visible)
        case "remote":
            write_config(
                probe,
                root,
                {
                    "remotes": {"origin": "s3://bucket/plain"},
                    "default_remote": "origin",
                },
            )
            result = probe.run(root, *row.argv)
            assert result == Capture(0, b"  origin: s3://bucket/plain (default)\n", b""), result
        case "update":
            (root / (name + ".pvt")).write_text("invalid\n")
            result = probe.run(root, "update", name + ".pvt")
            assert result.status == 1, result
            assert result.stdout == b"", result
            assert str(root / (visible + ".pvt")).encode() in result.stderr, result
            _assert_safe(result.stdout + result.stderr, visible)
        case "history":
            history_case(probe, root, row.argv, name, visible)
        case "forget-cache":
            write_config(probe, root, {"cache": {"dir": name}})
            (root / "seed.txt").write_bytes(b"retained\n")
            seeded = probe.run(root, "track", "seed.txt")
            assert seeded.status == 0, seeded
            moved = root / "unreachable-cache"
            (root / name).rename(moved)
            before = {
                str(path.relative_to(moved)): path.read_bytes()
                for path in moved.rglob("*")
                if path.is_file()
            }
            result = probe.run(root, "forget-cache", str(root / name))
            assert result.status == 0, result
            _assert_safe(result.stdout, visible)
            assert f"Removed the cache {root / visible} (id ".encode() in result.stdout, result
            assert {
                str(path.relative_to(moved)): path.read_bytes()
                for path in moved.rglob("*")
                if path.is_file()
            } == before
        case "status-render":
            code = "import copy\nfrom pivot.cli import status\nfrom pivot import types\n"
            if row.argv == ("remote",):
                code += (
                    f"record = types.RemoteSyncInfo(name={name!r}, url={'s3://bucket/' + name!r}, push_count=1, pull_count=2)\n"
                    "before = copy.deepcopy(record)\nstatus._print_remote_section(record)\n"
                    "assert record == before\n"
                )
                expected = f"Remote Status ({visible} → s3://bucket/{visible})\n  ↑ 1 to push\n  ↓ 2 to pull\n"
            else:
                code += (
                    f"record = types.ImportStatusInfo(path={name!r}, status=types.ImportCheckStatus.ERROR, current_rev=None, latest_rev=None, error={name!r})\n"
                    "before = copy.deepcopy(record)\nstatus._print_import_section([record])\n"
                    "assert record == before\n"
                )
                expected = f"\nImports\n  ✗ {visible}: check failed ({visible})\n"
            result = probe.python_code(root, code)
            assert result == Capture(0, expected.encode(), b""), result
        case "not-expanded":
            result = probe.python_code(
                root,
                (
                    "from pivot.cli import helpers\n"
                    f"print(helpers.not_expanded_note({{'demo/cut': {name!r}}}))\n"
                ),
            )
            expected = f"Mapped stages, not yet expanded (1):\n  demo/cut\n    {visible}\n"
            assert result == Capture(0, expected.encode(), b""), result
        case "transfer-errors":
            result = probe.python_code(
                root,
                (
                    "from pivot.cli import helpers\n"
                    f"values = [{name!r}]\nbefore = values.copy()\n"
                    "helpers.print_transfer_errors(values)\nassert values == before\n"
                ),
            )
            assert result == Capture(0, b"", f"  Error: {visible}\n".encode()), result
        case "progress":
            progress_case(probe, root, name, visible)
        case "row-table":
            row_table_case(probe, root, name, visible)
        case "tui-exit":
            tui_exit_case(probe, root, name, visible)
        case _:
            raise AssertionError(f"No production scenario for {row.id}: {row.scenario}")


def write_config(probe: Probe, root: pathlib.Path, value: dict[str, object]) -> None:
    result = probe.python_code(
        root,
        (
            "import pathlib, yaml\n"
            f"pathlib.Path('.pivot/config.yaml').write_text(yaml.safe_dump({value!r}))\n"
        ),
    )
    assert result.status == 0, result


def gc_case(probe: Probe, root: pathlib.Path, scenario: str, name: str, visible: str) -> None:
    write_config(probe, root, {"cache": {"dir": name, "checkout_mode": ["copy"]}})
    cache = root / name
    if scenario != "gc-missing":
        (root / "seed.txt").write_bytes(b"garbage object\n")
        seed = probe.run(root, "track", "seed.txt")
        assert seed.status == 0, seed
        (root / "seed.txt.pvt").unlink()
        (root / "seed.txt").unlink()
    if scenario == "gc-outward":
        outside = probe.work / ("outside-" + str(len(probe.commands)))
        outside.mkdir()
        (root / name / "ignored").mkdir(exist_ok=True)
        (root / (name + "-link")).symlink_to(outside, target_is_directory=True)
    objects = {
        str(path): path.read_bytes() for path in (cache / "files").rglob("*") if path.is_file()
    }
    args = ["gc", "--grace-hours", "0"]
    if scenario in {"gc-summary", "gc-outward"}:
        args.append("--dry-run")
    result = probe.run(
        root,
        *args,
        terminal=scenario == "gc-prompt",
        answer=b"n\n" if scenario == "gc-prompt" else None,
    )
    assert result.status == (1 if scenario == "gc-prompt" else 0), result
    _assert_safe(result.stdout + result.stderr, visible)
    if scenario == "gc-prompt":
        assert b"? [y/N]: " in result.stderr, result
    if scenario == "gc-outward":
        assert (
            "missing: " + str(root / (visible + "-link")) + ". The records under them"
        ).encode() in result.stderr, result
    assert {
        str(path): path.read_bytes() for path in (cache / "files").rglob("*") if path.is_file()
    } == objects


def table_case(
    probe: Probe, root: pathlib.Path, argv: tuple[str, ...], name: str, visible: str
) -> None:
    metric_name = name + ".json"
    (root / metric_name).write_text(json.dumps({name: 1}))
    (root / name).write_text("old")
    (root / "pipeline.py").write_text(pipeline_code(name))
    probe.git(root, "add", ".")
    probe.git(root, "commit", "-m", "Record table baseline")
    (root / metric_name).write_text(json.dumps({name: 2}))
    (root / name).write_text("new")
    if argv[:2] == ("params", "diff"):
        (root / "params.yaml").write_text(
            "demo/read:\n  value: " + json.dumps(name + " changed") + "\n"
        )
    if argv[0] == "params":
        args = argv
    elif argv[0] == "diff":
        (root / "pipeline.py").write_text(
            "from typing import Annotated\nimport pandas as pd\nimport pivot\n"
            + "@pivot.stage\n"
            + "def produce() -> Annotated[pd.DataFrame, pivot.loaders.DataFrameJSONL()]:\n"
            + "    return pd.DataFrame()\n"
            + "with pivot.Pipeline('demo') as pipeline:\n    produce()\n"
        )
        data_file = root / "data/demo/produce.jsonl"
        data_file.parent.mkdir(parents=True, exist_ok=True)
        data_file.write_text(json.dumps({name: "new"}) + "\n")
        args = (*argv, "data/demo/produce.jsonl")
    else:
        args = (*argv, metric_name if argv[0] == "metrics" else name)
    result = probe.run(root, *args)
    assert result.status == 0, result
    _assert_safe(result.stdout, visible)


def history_case(
    probe: Probe, root: pathlib.Path, argv: tuple[str, ...], name: str, visible: str
) -> None:
    result = probe.python_code(
        root,
        (
            "import pathlib\nfrom pivot import run_history\nfrom pivot.storage import state\n"
            "from pivot.types import StageStatus\n"
            f"record = run_history.RunManifest(run_id={name!r}, started_at='2026-01-01T00:00:00', ended_at='2026-01-01T00:00:01', targeted_stages=[], execution_order=['demo/s'], stages={{'demo/s': run_history.StageRunRecord(input_hash=None, status=StageStatus.FAILED, reason={name!r}, duration_ms=1000)}})\n"
            "with state.StateDB(pathlib.Path('.pivot')) as db:\n    db.write_run(record)\n"
        ),
    )
    assert result.status == 0, result
    shown = probe.run(root, *argv)
    assert shown.status == 0, shown
    _assert_safe(shown.stdout, visible)


def progress_case(probe: Probe, root: pathlib.Path, name: str, visible: str) -> None:
    result = probe.python_code(
        root,
        (
            "from pivot.cli import helpers\n"
            "with helpers.TransferProgress('Uploaded') as progress:\n"
            f"    progress.callback(1, 2, {name!r})\n"
            "    assert progress._bar is not None\n"
            "    progress._bar.refresh()\n"
        ),
        terminal=True,
    )
    assert result.status == 0, result
    assert ("Uploaded " + visible).encode() in result.stderr, result
    if name != visible:
        assert name.encode() not in result.stderr, result
    assert result.stdout == b"", result


def row_table_case(probe: Probe, root: pathlib.Path, name: str, visible: str) -> None:
    result = probe.python_code(
        root,
        (
            "from pivot.show import data\n"
            f"print(data.format_row_changes_table([{{'change_type': 'added', 'key': {name!r}, 'old_values': None, 'new_values': {{{name!r}: {name!r}}}}}], [{name!r}], None))\n"
        ),
    )
    assert result.status == 0, result
    _assert_safe(result.stdout, visible)


def tui_exit_case(probe: Probe, root: pathlib.Path, name: str, visible: str) -> None:
    (root / "pipeline.py").write_text(
        "import pivot\n@pivot.stage\ndef produce() -> str:\n    return 'plain'\n"
        + "with pivot.Pipeline('demo') as pipeline:\n    produce()\n"
    )
    markers = root / "markers"
    markers.mkdir()
    report = root / "stub-report.json"
    configuration = root / "stub.json"
    configuration.write_text(
        json.dumps(
            {
                "markers": str(markers),
                "report": str(report),
                "stub": {"wait_for_shutdown": True, "exit_message": name},
            }
        )
    )
    runner = pathlib.Path(__file__).with_name("tui_stub_runner.py")
    result = probe.run(
        root,
        str(runner),
        str(configuration),
        "repro",
        "--tui",
        executable=probe.python,
    )
    assert result.status == 0, result
    assert report.is_file(), result
    assert json.loads(report.read_text())["shutdown_error"] is None
    assert visible.encode() + b"\n" in result.stderr, result
    _assert_safe(result.stderr, visible)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pivot", required=True)
    parser.add_argument("--work", type=pathlib.Path, required=True)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--evidence", type=pathlib.Path, required=True)
    args = parser.parse_args()
    probe = Probe(args.pivot, args.work, args.evidence)
    selectors_ = {
        "c-cli": c_cli,
        "diagnostics": diagnostics,
        "completion": completion_all,
        "row5-repro": row5_repro,
        "row11-lock": row11_lock,
    }
    failed = False
    for selector in args.rows.split(","):
        if selector == "output-inventory":
            for row in cases.OUTPUT_CASES:
                if row.external:
                    continue
                try:
                    probe.check(row.id, output_case, probe, row)
                except Exception as exc:
                    failed = True
                    print(f"{row.id}: {exc!r}", file=sys.stderr)
            continue
        if selector not in selectors_:
            probe.results.append(
                {
                    "case": selector,
                    "passed": False,
                    "error": "Unknown row selector",
                }
            )
            probe._save()
            failed = True
            continue
        try:
            probe.check(selector, selectors_[selector], probe)
        except Exception as exc:
            failed = True
            print(f"{selector}: {exc!r}", file=sys.stderr)
    return 1 if failed else 0


def layout_case(probe: Probe, row: cases.LayoutCase) -> None:
    root = probe.project("layout-" + str(len(probe.commands)))
    raw_file = root / "raw.json"
    script = root / "diagnostic.py"
    script.write_text(
        "import json, pathlib\nimport click\nfrom pivot import cli, exceptions\n"
        + "from pivot.cli import errors\n"
        + f"field = {cases.FRAGMENT!r}\n"
        + row.setup
        + "\n"
        + "def catch(call):\n"
        + "    try:\n        call()\n"
        + "    except BaseException as error:\n"
        + "        return error.message if isinstance(error, click.ClickException) else error.args[0]\n"
        + "    raise AssertionError('builder did not refuse')\n"
        + f"message = {row.expression}\n"
        + f"pathlib.Path({str(raw_file)!r}).write_text(json.dumps(message))\n"
        + "def diagnostic():\n    raise click.ClickException(message)\n"
        + PROBE_GROUP
        + "group = ProbeGroup(name='pivot')\n"
        + "group.add_command(click.Command('diagnostic', callback=diagnostic))\n"
        + "group.main(args=['diagnostic'], prog_name='pivot')\n"
    )
    result = probe.run(root, str(script), executable=probe.python)
    assert result.status == 1, result
    assert raw_file.is_file(), result
    assert json.loads(raw_file.read_text()) == row.raw.replace("{ROOT}", str(root))
    assert result.stdout == b"", result
    expected = row.terminal.replace("{ROOT}", str(root))
    assert result.stderr == ("Error: " + expected + "\n").encode(), result


def warning_case(probe: Probe) -> pathlib.Path:
    root = probe.project("warning-" + str(len(probe.commands)))
    (root / "pipeline.py").write_text(
        "import warnings\nimport pivot\n"
        + f"warnings.warn_explicit({cases.FRAGMENT!r}, UserWarning, 'source\\nforged\\x1b.py', 7)\n"
        + "pipeline = pivot.Pipeline('demo')\n"
    )
    expected = (
        f"Discovered {root}/pipeline.py\n"
        + "source\\x0aforged\\x1b.py:7: UserWarning: "
        + cases.VISIBLE_FRAGMENT
        + "\n"
    ).encode()
    observed = list[Capture]()
    for _invocation in range(2):
        result = probe.run(root, "list")
        assert result.status == 0, result
        assert result.stderr == expected, result
        observed.append(result)
    assert observed[0] == observed[1]
    return root


def log_case(probe: Probe) -> None:
    root = probe.project("log-" + str(len(probe.commands)))
    script = root / "log.py"
    script.write_text(
        "import logging\nimport click\nfrom pivot import cli\n"
        + "def diagnostic():\n"
        + f"    logging.getLogger('library').warning('value=%s', {cases.FRAGMENT!r})\n"
        + PROBE_GROUP
        + "group = ProbeGroup(name='pivot', callback=cli.cli.callback, params=cli.cli.params)\n"
        + "group.add_command(click.Command('diagnostic', callback=diagnostic))\n"
        + "group.main(args=['diagnostic'], prog_name='pivot')\n"
    )
    result = probe.run(root, str(script), executable=probe.python)
    assert result == Capture(0, b"", ("value=" + cases.VISIBLE_FRAGMENT + "\n").encode()), result


if __name__ == "__main__":
    raise SystemExit(main())
