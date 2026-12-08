from __future__ import annotations

import ast
import pathlib
from typing import final, override

from pivot_tui import client

# File, enclosing symbol, operation -> the approved plan's R3 row or exclusion.
_ROWS: dict[tuple[str, str, str], str] = {
    ("client.py", "PivotClient.end_calls", "definition"): "client end table: synchronous protocol",
    ("event_poller.py", "EventPoller.run", "create_task_group"): "1-7: stop watcher",
    ("event_poller.py", "EventPoller._watch_stop", "cancel"): "1,1a: sleep only",
    ("event_poller.py", "EventPoller._watch_stop", "end_calls"): "2-5,7: readiness",
    ("event_poller.py", "EventPoller._poll_loop", "rpc:events_since"): "1-7,9",
    ("rpc_client_impl.py", "RpcPivotClient._call", "fail_after"): "30 s timeout: non-goal",
    ("rpc_client_impl.py", "RpcPivotClient.disconnect", "move_on_after"): "lock wait only: 0.2 s",
    ("rpc_client_impl.py", "RpcPivotClient.end_calls", "definition"): "client end table",
    ("run.py", "PivotApp._end_rpc", "definition"): "7,8,p2,p5,budget",
    ("run.py", "PivotApp._end_rpc", "end_calls"): "8: readiness before Textual cancel_all",
    ("run.py", "PivotApp._end_rpc", "disconnect"): "8: close after workers end",
    ("run.py", "PivotApp._exit_on_shutdown", "exit"): "7,8,8b: _end_rpc first",
    ("run.py", "PivotApp._quit_run_mode", "exit"): "7,8,8a,8b",
    ("run.py", "PivotApp._quit_with_commit_prompt", "exit"): "7,8: watch quit",
    ("run.py", "PivotApp._cancel_run", "rpc:cancel"): "8a: bounded reply",
    ("run.py", "PivotApp._cancel_run", "end_calls"): "8a: no reply in 1 s",
    ("run.py", "PivotApp._load_templates", "rpc:stages"): "8: all exit paths",
    ("run.py", "PivotApp._send_on_error", "rpc:set_on_error"): "8: watch exit paths",
    ("run.py", "PivotApp._send_commit", "rpc:commit"): "8: watch exit paths",
    ("run.py", "PivotApp._send_run", "rpc:run"): "8: watch exit paths",
    **{
        ("run.py", f"PivotApp.{name}", "work"): row
        for name, row in (
            ("_load_templates", "8: rpc"),
            ("_send_on_error", "8: rpc"),
            ("_send_commit", "8: rpc"),
            ("_send_run", "8: rpc"),
            ("action_show_history_list", "screen wait: no RPC"),
            ("_quit_run_mode", "8,8a,8b"),
            ("_quit_with_commit_prompt", "8: watch quit"),
        )
    },
    ("testing/fake_server.py", "FakeRpcServer.stop", "cancel"): "test server: sockets woken first",
    (
        "testing/fake_server.py",
        "FakeRpcServer._serve",
        "create_task_group",
    ): "test server: shielded sockets",
    (
        "unix_socket.py",
        "wait_for_connection",
        "create_task_group",
    ): "listener wake: no socket future",
    ("unix_socket.py", "wait_for_connection", "cancel"): "listener wake: event wait only",
}


@final
class _Inventory(ast.NodeVisitor):
    def __init__(self, path: str, rpc_methods: set[str]) -> None:
        self.path = path
        self.rpc_methods = rpc_methods
        self.stack = list[str]()
        self.sites = set[tuple[str, str, str]]()
        self.await_depth = 0

    def note(self, operation: str) -> None:
        self.sites.add((self.path, ".".join(self.stack), operation))

    @override
    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    @override
    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.stack.append(node.name)
        if node.name in ("end_calls", "_end_rpc"):
            self.note("definition")
        for decorator in node.decorator_list:
            decorated = decorator.func if isinstance(decorator, ast.Call) else decorator
            if ast.unparse(decorated) == "textual.work":
                self.note("work")
        self.generic_visit(node)
        self.stack.pop()

    @override
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    @override
    def visit_Await(self, node: ast.Await) -> None:
        self.await_depth += 1
        self.generic_visit(node)
        self.await_depth -= 1

    @override
    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Attribute):
            method = node.func.attr
            receiver = ast.unparse(node.func.value)
            is_client = receiver == "client" or receiver.endswith("_client")
            if method in self.rpc_methods and (is_client or self.await_depth):
                self.note(f"rpc:{method}")
            elif method == "cancel":
                self.note("cancel")
            elif (method in ("end_calls", "disconnect") and is_client) or method in (
                "move_on_after",
                "fail_after",
                "create_task_group",
                "run_worker",
            ):
                self.note(method)
            elif method == "exit" and receiver == "self":
                self.note("exit")
        self.generic_visit(node)


def test_every_rpc_call_and_cancel_of_pivot_tui_has_its_row() -> None:
    root = pathlib.Path(client.__file__).parent
    methods = {
        name
        for name, value in vars(client.PivotRpc).items()
        if callable(value) and not name.startswith("_")
    }
    observed = set[tuple[str, str, str]]()
    for path in sorted(root.rglob("*.py")):
        visitor = _Inventory(path.relative_to(root).as_posix(), methods)
        visitor.visit(ast.parse(path.read_text(), filename=str(path)))
        observed.update(visitor.sites)
    assert observed == set(_ROWS), (
        f"Unclassified RPC/cancel sites: {sorted(observed - _ROWS.keys())}; "
        f"planned sites missing: {sorted(_ROWS.keys() - observed)}"
    )
    assert all(_ROWS.values()), "each site needs its R3 row or explicit non-goal"
