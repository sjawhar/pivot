from __future__ import annotations

import json
import re

import pytest

from tests.cli import terminal_cases as cases
from tests.cli import terminal_probe


@pytest.mark.parametrize("row", cases.OUTPUT_CASES, ids=lambda row: row.id)
def test_terminal_output_inventory(
    terminal_probe_driver: terminal_probe.Probe,
    row: cases.OutputCase,
) -> None:
    terminal_probe_driver.check(row.id, terminal_probe.output_case, terminal_probe_driver, row)


def _console_code(case: str, name: str) -> str:
    setup = (
        "from pivot.cli import console\nfrom pivot.types import StageExplanation\n"
        f"name = {name!r}\nc = console.Console(color=True)\n"
        "explanation = StageExplanation(stage_name=name, will_run=True, is_forced=False, "
        "reason=name, code_changes=[], param_changes=[], dep_changes=[], upstream_stale=[])\n"
    )
    bodies = {
        "C1-failed": "c.failed_stages([name])\n",
        "C2-stage": "c.explain_stage(explanation)\n",
        "C3-row": "c.explain_row(console.ExplainRow(console.ExplainRowKind('pending', 'yellow', 'pending'), name, name))\n",
        "C4-changes": (
            "explanation['stage_name'] = 'demo/read'\nexplanation['reason'] = 'changed'\n"
            "explanation['code_changes'] = [{'key': name, 'old_hash': name, 'new_hash': name, 'change_type': 'modified'}]\n"
            "explanation['param_changes'] = [{'key': name, 'old_value': None, 'new_value': name, 'change_type': 'added'}]\n"
            "explanation['dep_changes'] = [{'identity': name, 'old_hash': name, 'new_hash': None, 'change_type': 'removed'}]\n"
            "c.explain_stage(explanation)\n"
        ),
    }
    return setup + bodies[case]


_CONSOLE_EXPECTED = {
    "C1-failed": b"\x1b[31m\x1b[1mFailed stages:\x1b[0m\n  \x1b[31ma\\x1b[31mRED\\u202egpj.txt\x1b[0m\n",
    "C2-stage": b"\nStage: \x1b[1ma\\x1b[31mRED\\u202egpj.txt\x1b[0m\n  Status: \x1b[32m\x1b[1mWILL RUN\x1b[0m\n  Reason: a\\x1b[31mRED\\u202egpj.txt\n",
    "C3-row": b"\nStage: \x1b[1ma\\x1b[31mRED\\u202egpj.txt\x1b[0m\n  Status: \x1b[33mpending\x1b[0m\n  Reason: a\\x1b[31mRED\\u202egpj.txt\n",
    "C4-changes": (
        b"\nStage: \x1b[1mdemo/read\x1b[0m\n  Status: \x1b[32m\x1b[1mWILL RUN\x1b[0m\n  Reason: changed\n"
        b"\n  \x1b[36mCode Changes:\x1b[0m\n    a\\x1b[31mRED\\u202egpj.txt\n"
        b"      Old: \x1b[31ma\\x1b[31mRED\\u202egpj.txt\x1b[0m\n"
        b"      New: \x1b[32ma\\x1b[31mRED\\u202egpj.txt\x1b[0m\n"
        b"\n  \x1b[36mParam Changes:\x1b[0m\n    a\\x1b[31mRED\\u202egpj.txt\n"
        b"      \x1b[32m(added)\x1b[0m a\\x1b[31mRED\\u202egpj.txt\n"
        b"\n  \x1b[36mDependency Changes:\x1b[0m\n    a\\x1b[31mRED\\u202egpj.txt\n"
        b"      \x1b[31m(removed)\x1b[0m a\\x1b[31mRED\\u202egpj.txt\n"
    ),
}


@pytest.mark.parametrize("case", cases.CONSOLE_CASES)
def test_console_terminal_fragments(terminal_probe_driver: terminal_probe.Probe, case: str) -> None:
    result = terminal_probe_driver.python_code(
        terminal_probe_driver.work,
        _console_code(case, cases.HOSTILE_NAME),
        terminal=True,
    )
    assert result == terminal_probe.Capture(0, b"", _CONSOLE_EXPECTED[case]), result


def _graph(
    probe: terminal_probe.Probe, nodes: list[str], edges: list[tuple[str, str]], format_: str
) -> str:
    view = {"stages": [], "stage_edges": [], "artifacts": nodes, "artifact_edges": edges}
    result = probe.python_code(
        probe.work,
        (
            "import copy, json\nfrom pivot import dag\n"
            f"view = {view!r}\nbefore = copy.deepcopy(view)\n"
            f"output = dag.render_{format_}(view)\n"
            "assert view == before, 'rendering changed graph identity'\n"
            "print(json.dumps(output))\n"
        ),
    )
    assert result.status == 0, result
    assert result.stderr == b"", result
    return json.loads(result.stdout)


@pytest.mark.parametrize("case", cases.GRAPH_CASES)
def test_dag_terminal_labels(terminal_probe_driver: terminal_probe.Probe, case: str) -> None:
    probe = terminal_probe_driver
    raw = "a\nb\x1b\u202e"
    visible = r"a\x0ab\x1b\u202e"
    match case:
        case "G1-empty":
            assert _graph(probe, [], [], "ascii") == "(empty graph)"
            assert _graph(probe, [], [], "dot") == "digraph {\n}"
            assert _graph(probe, [], [], "mermaid") == "flowchart TD"
        case "G1-single":
            assert _graph(probe, [raw], [], "ascii") == (
                "+------------------+\n| a\\x0ab\\x1b\\u202e |\n+------------------+"
            )
        case "G2-connected" | "G2-disconnected":
            edges = [(raw, "sink")] if case == "G2-connected" else []
            shown = _graph(probe, [raw, "sink"], edges, "ascii")
            plain = "X" * len(visible)
            comparison_edges = [(plain, "sink")] if edges else []
            baseline = _graph(probe, [plain, "sink"], comparison_edges, "ascii")
            assert shown.replace(visible, plain) == baseline
            assert shown.count(visible) == 1
            assert "\x1b" not in shown and "\u202e" not in shown
        case "G3-collision":
            collision_nodes = ["a\nb", r"a\x0ab", "sink"]
            collision_edges = [("a\nb", "sink"), (r"a\x0ab", "sink")]
            shown_ascii = _graph(probe, collision_nodes, collision_edges, "ascii")
            assert shown_ascii.count(r"a\x0ab") == 2, shown_ascii
            assert shown_ascii.count("sink") == 1, shown_ascii
            shown_mermaid = _graph(probe, collision_nodes, collision_edges, "mermaid")
            assert shown_mermaid.count("a&#92;x0ab") == 2, shown_mermaid
            mermaid_nodes = re.findall(r'^\s*(\w+)\["a&#92;x0ab"\]', shown_mermaid, re.MULTILINE)
            assert len(set(mermaid_nodes)) == 2, shown_mermaid
            shown = _graph(probe, collision_nodes, collision_edges, "dot")
            definitions = re.findall(
                r'^\s*"?([^" ]+)"?\s*\[label="([^\n]+)"\]', shown, re.MULTILINE
            )
            collisions = [identifier for identifier, label in definitions if label == r"a\\x0ab"]
            assert len(collisions) == 2, shown
            assert len(set(collisions)) == 2, shown
            edges = re.findall(r'^\s*"?([^" ]+)"? -> "?([^" \n]+)"?', shown, re.MULTILINE)
            assert len(edges) == 2, shown
            assert {source for source, _target in edges} == set(collisions), shown
            assert len({target for _source, target in edges}) == 1, shown
            assert "a\\\\x0ab" in shown, shown
        case "G4-dot":
            assert _graph(probe, [raw, "sink"], [(raw, "sink")], "dot") == (
                'digraph {\n    "a\\\\x0ab\\\\x1b\\\\u202e" -> "sink"\n}'
            )
            assert _graph(probe, ["plain", "sink"], [("plain", "sink")], "dot") == (
                'digraph {\n    "plain" -> "sink"\n}'
            )
        case "G5-mermaid-md":
            assert _graph(probe, [raw, "sink"], [(raw, "sink")], "mermaid") == (
                'flowchart TD\n    node1["a&#92;x0ab&#92;x1b&#92;u202e"]\n'
                '    node2["sink"]\n    node1-->node2'
            )
            root = probe.project("dag-markdown")
            (root / cases.HOSTILE_NAME).write_text("input")
            (root / "pipeline.py").write_text(terminal_probe.pipeline_code(cases.HOSTILE_NAME))
            result = probe.run(root, "dag", "--md")
            assert result.status == 0, result
            assert result.stdout.startswith(b"```mermaid\nflowchart TD\n"), result
            assert result.stdout.endswith(b"\n```\n"), result
            assert b"a&#92;x1b&#91;31mRED&#92;u202egpj.txt" in result.stdout, result
        case _:
            raise AssertionError(f"Unexpected graph case: {case}")


@pytest.mark.parametrize("surface", ("track", "checkout", "import-download", "import-metadata"))
def test_track_checkout_import_pipe_matches_terminal(
    terminal_probe_driver: terminal_probe.Probe,
    surface: str,
) -> None:
    probe = terminal_probe_driver
    root = probe.project("pipe-parity")
    if surface.startswith("import"):
        first = terminal_probe.import_case(
            probe,
            root,
            cases.HOSTILE_NAME,
            cases.VISIBLE_NAME,
            metadata=surface == "import-metadata",
            terminal=True,
        )
        destination = root / "imported" / cases.HOSTILE_NAME
        destination.unlink(missing_ok=True)
        destination.with_name(destination.name + ".pvt").unlink()
        second = terminal_probe.import_case(
            probe,
            root,
            cases.HOSTILE_NAME,
            cases.VISIBLE_NAME,
            metadata=surface == "import-metadata",
            terminal=False,
        )
    else:
        first_pair = terminal_probe.tracked_case(
            probe, root, cases.HOSTILE_NAME, cases.VISIBLE_NAME, terminal=True
        )
        second_pair = terminal_probe.tracked_case(
            probe, root, cases.HOSTILE_NAME, cases.VISIBLE_NAME, terminal=False
        )
        index = 0 if surface == "track" else 1
        first, second = first_pair[index], second_pair[index]
    assert first.stdout == second.stdout
    assert first.status == second.status


@pytest.mark.parametrize("case", ("P1-pvt", "P2-lock", "P3-restore"))
def test_terminal_output_keeps_stored_paths(
    terminal_probe_driver: terminal_probe.Probe, case: str
) -> None:
    probe = terminal_probe_driver
    if case == "P2-lock":
        terminal_probe.row11_lock(probe)
        return
    root = probe.project(case)
    terminal_probe.restore_case(probe, root, cases.HOSTILE_NAME)


_COMPLETION_CASES = [("Q1-Q5-Q6-" + mode, mode, (), "") for mode in ("cold", "warm", "bare")] + [
    ("Q7-" + producer[0] + "-" + str(index), "path", producer, value)
    for producer in cases.PATH_PRODUCERS
    for index, value in enumerate(cases.COMPLETION_VALUES)
]


@pytest.mark.parametrize("shell", cases.SHELLS)
@pytest.mark.parametrize("row", _COMPLETION_CASES, ids=lambda row: row[0])
def test_completion_protocol_bytes(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    shell: str,
    row: tuple[str, str, tuple[str, tuple[str, ...], str], str],
) -> None:
    _version, path = completion_click_path
    probe = terminal_probe_driver
    extra = {"PYTHONPATH": path} if path else None
    _label, mode, producer, value = row
    if mode == "path":
        terminal_probe.path_completion_case(probe, shell, producer, value, extra)
    else:
        terminal_probe.completion_case(probe, shell, mode, extra_env=extra)


@pytest.mark.parametrize("shell", cases.SHELLS)
def test_completion_custom_callback_preserves_item_metadata(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    shell: str,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe.project("custom-completion-metadata")
    script = root / "complete.py"
    script.write_text(
        "import click\nimport click.shell_completion\nfrom pivot import cli\n"
        + f"values = {cases.COMPLETION_VALUES!r}\n"
        + "def candidates(ctx, param, incomplete):\n"
        + "    return [click.shell_completion.CompletionItem(v, type='file', help='literal help') for v in values]\n"
        + "@click.command()\n@click.argument('value', shell_complete=candidates)\n"
        + "def probe(value):\n    raise AssertionError('completion invoked command')\n"
        + terminal_probe.PROBE_GROUP
        + "group = ProbeGroup(name='pivot', callback=cli.cli.callback, params=cli.cli.params)\n"
        + "group.add_command(probe)\ngroup.main(prog_name='pivot')\n"
    )
    env = {
        "_PIVOT_COMPLETE": shell + "_complete",
        "COMP_WORDS": "pivot probe " if shell == "fish" else "pivot probe ''",
        "COMP_CWORD": "" if shell == "fish" else "2",
    }
    if path:
        env["PYTHONPATH"] = path
    result = probe.run(root, str(script), executable=probe.python, extra_env=env)
    expected = terminal_probe.protocol_bytes(
        shell, cases.COMPLETION_ACCEPTED[shell], "file", "literal help"
    )
    assert result == terminal_probe.Capture(0, expected, b""), result


@pytest.mark.parametrize("shell", cases.SHELLS)
@pytest.mark.parametrize(
    "mode", ("empty-prefix", "single", "no-match", "discovery-failure", "config-failure")
)
def test_completion_empty_and_failed_inputs(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    shell: str,
    mode: str,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe.project("completion-inputs")
    (root / "pipeline.py").write_text(
        "import pivot\n@pivot.stage\ndef produce() -> str:\n    return 'value'\n"
        + "with pivot.Pipeline('p') as pipeline:\n    produce()\n"
    )
    words = ("checkout",)
    incomplete = ""
    values = ("p/produce", "produce")
    if mode == "single":
        incomplete, values = "p/", ("p/produce",)
    elif mode == "no-match":
        incomplete, values = "absent", ()
    elif mode == "discovery-failure":
        (root / "pipeline.py").write_text("raise ValueError('bad\\nfield')\n")
        values = ()
    elif mode == "config-failure":
        (root / ".pivot/config.yaml").write_text("remotes: [invalid\n")
        words, incomplete, values = ("config", "get"), "remotes.", ()
    result = terminal_probe.completion_capture(
        probe,
        root,
        shell,
        words,
        incomplete,
        {"PYTHONPATH": path} if path else None,
    )
    assert result == terminal_probe.Capture(
        0,
        terminal_probe.protocol_bytes(shell, values),
        b"",
    ), result


def test_completion_cache_preserves_carriage_return(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe.project("cache-carriage-return")
    (root / "pipeline.py").write_text("pipeline = None\n")
    result = probe.run(
        root,
        "-c",
        (
            "import json, pathlib\nimport click\nfrom pivot import cli\n"
            "from pivot.cli import completion\n"
            "root = pathlib.Path.cwd()\n"
            "completion._write_stages_cache(root, 'pipeline.py', root.joinpath('pipeline.py').stat().st_mtime, ['p/a\\rb', 'p/plain'])\n"
            "context = click.Context(cli.cli)\nparameter = click.Argument(['stage'])\n"
            "print(json.dumps([completion._get_stages_from_cache(root), completion.complete_stages(context, parameter, ''), completion.complete_targets(context, parameter, '')]))\n"
        ),
        executable=probe.python,
        extra_env={"PYTHONPATH": path} if path else None,
    )
    assert result.status == 0, result
    assert json.loads(result.stdout) == [
        ["p/a\rb", "p/plain"],
        ["p/a\rb", "p/plain", "a\rb", "plain"],
        ["p/a\rb", "p/plain", "a\rb", "plain"],
    ]


@pytest.mark.parametrize("shell", cases.SHELLS)
@pytest.mark.parametrize(
    "emission",
    (
        pytest.param(
            "import warnings\n"
            + "warnings.warn_explicit({field}, UserWarning, 'source\\nforged\\x1b.py', 7)\n",
            id="warning",
        ),
        pytest.param(
            "import logging\nlogging.getLogger('external').warning({field})\n",
            id="logging",
        ),
    ),
)
def test_completion_diagnostics_escape_outside_controls(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    shell: str,
    emission: str,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe.project("completion-diagnostics")
    (root / "pipeline.py").write_text(
        "import pivot\n"
        + emission.format(field=repr(cases.FRAGMENT))
        + "@pivot.stage\ndef produce() -> str:\n    return 'value'\n"
        + "with pivot.Pipeline('p') as pipeline:\n    produce()\n"
    )

    result = terminal_probe.completion_capture(
        probe,
        root,
        shell,
        ("checkout",),
        "p/",
        {"PYTHONPATH": path} if path else None,
    )

    assert result.status == 0, result
    assert result.stdout == terminal_probe.protocol_bytes(shell, ("p/produce",)), result
    assert cases.VISIBLE_FRAGMENT.encode() in result.stderr, result
    assert b"\nforged" not in result.stderr, result
    assert not any(control in result.stderr for control in (b"\x1b", b"\r", b"\t")), result
    assert "\u202e".encode() not in result.stderr, result


@pytest.mark.parametrize("shell", cases.SHELLS)
def test_completion_diagnostics_from_a_pipeline_thread_escape_outside_controls(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    shell: str,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe.project("completion-thread-diagnostics")
    (root / "pipeline.py").write_text(
        "import logging\nimport threading\nimport pivot\n"
        + "thread = threading.Thread(\n"
        + f"    target=lambda: logging.getLogger('external').warning({cases.FRAGMENT!r})\n"
        + ")\nthread.start()\nthread.join()\n"
        + "@pivot.stage\ndef produce() -> str:\n    return 'value'\n"
        + "with pivot.Pipeline('p') as pipeline:\n    produce()\n"
    )

    result = terminal_probe.completion_capture(
        probe,
        root,
        shell,
        ("checkout",),
        "p/",
        {"PYTHONPATH": path} if path else None,
    )

    assert result.status == 0, result
    assert result.stdout == terminal_probe.protocol_bytes(shell, ("p/produce",)), result
    assert result.stderr == (cases.VISIBLE_FRAGMENT + "\n").encode(), result
