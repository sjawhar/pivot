from __future__ import annotations

import contextlib
import contextvars
import logging
import pathlib
import tempfile
from typing import TYPE_CHECKING, Any, Literal, cast

import click
from click import shell_completion

from pivot import state_dir as state_dir_mod
from pivot.config import models as config_models

if TYPE_CHECKING:
    from collections.abc import Generator, MutableMapping

    from pivot.registry import PipelineLike

logger = logging.getLogger(__name__)

CACHE_VERSION = "v1"

# The shell whose completion request is being answered (``_completing_for``); None outside one,
# as when a test calls a completion callback itself.
_shell = contextvars.ContextVar[str | None]("completion_shell", default=None)


@contextlib.contextmanager
def _completing_for(shell: str) -> Generator[None]:
    """Answer a completion request from ``shell`` for the block."""
    token = _shell.set(shell)
    try:
        yield
    finally:
        _shell.reset(token)


def _allow_completion_value(value: str, shell: str | None) -> bool:
    """Whether ``value`` can go to ``shell``'s completion script as one candidate.

    Every shell's script reads one record per line, so a value holding LF would end its record
    early and forge the next one. Click's fish script also cuts a record at each comma, and fish
    reads a TAB as the start of a description. ``shell`` None (no request being answered) takes
    the rule every shell shares. Every other character, CR and terminal controls included, is
    argument data the shell inserts, so it is kept as it is and never escaped.
    """
    if "\n" in value:
        return False
    return shell != "fish" or ("\t" not in value and "," not in value)


def _completable(values: list[str]) -> list[str]:
    """``values`` that the shell being answered can take as candidates, in order."""
    shell = _shell.get()
    return [value for value in values if _allow_completion_value(value, shell)]


def complete_config_keys(
    _ctx: click.Context,
    _param: click.Parameter,
    incomplete: str,
) -> list[shell_completion.CompletionItem]:
    """Provide config key completions with descriptions."""
    try:
        keys = _get_config_keys()
        shell = _shell.get()
        return [
            shell_completion.CompletionItem(k, help=desc)
            for k, desc in keys.items()
            if k.startswith(incomplete) and _allow_completion_value(k, shell)
        ]
    except Exception:
        logger.debug("Config key completion failed", exc_info=True)
        return []


def _get_config_keys() -> dict[str, str]:
    """Get all valid config keys with descriptions, including dynamic remotes."""
    from pivot import config_files

    keys = dict(config_models.CONFIG_KEY_DESCRIPTIONS)

    # Add remotes from config files, each read as YAML 1.2 as `config set` writes it; a file
    # that cannot be read or used drops only its own remotes.
    for path in _get_config_paths():
        try:
            data: dict[str, Any] = config_files.load_yaml(path, as_dict=True)
            remotes: object = data.get("remotes")
            if isinstance(remotes, dict):
                for remote_name in cast("dict[str, Any]", remotes):
                    if (
                        isinstance(remote_name, str)  # pyright: ignore[reportUnnecessaryIsInstance] - YAML can parse non-string keys
                        and config_models.remote_name_error(remote_name) is None
                    ):
                        keys[f"remotes.{remote_name}"] = f"Remote '{remote_name}'"
        except Exception:
            logger.debug("Config completion: failed to load %s", path, exc_info=True)
            continue

    return keys


def _get_config_paths() -> list[pathlib.Path]:
    """The global config path, then the project's config path when a project root is found."""
    from pivot import config_files

    paths = [config_files.get_global_config_path()]

    # Use existing fast project root finder
    if root := _find_project_root_fast():
        paths.append(root / ".pivot" / "config.yaml")

    return paths


def _add_bare_completions(stages: list[str], completions: list[str], incomplete: str) -> None:
    """Add bare (unprefixed) stage names when there's a single pipeline prefix."""
    prefixes = {s.split("/", 1)[0] for s in stages if "/" in s}
    if len(prefixes) != 1:
        return
    prefix = next(iter(prefixes))
    existing = set(completions)
    for s in stages:
        if s.startswith(f"{prefix}/"):
            bare = s[len(prefix) + 1 :]
            if bare.startswith(incomplete) and bare not in existing:
                completions.append(bare)


def complete_stages(
    _ctx: click.Context,
    _param: click.Parameter,
    incomplete: str,
) -> list[str]:
    """Provide stage name completions for CLI arguments."""
    try:
        stages = _get_stages_fast()
        if stages is None:
            stages = _get_stages_full()
        completions = [s for s in stages if s.startswith(incomplete)]
        _add_bare_completions(stages, completions, incomplete)
        return _completable(completions)
    except Exception:
        logger.debug("Completion failed", exc_info=True)
        return []


def complete_targets(
    _ctx: click.Context,
    _param: click.Parameter,
    incomplete: str,
) -> list[str]:
    try:
        stages = _get_stages_fast()
        discovered = stages is None
        pipeline = _discover_pipeline() if discovered else None
        if stages is None:
            stages = [] if pipeline is None else _stage_names(pipeline)

        completions = [stage for stage in stages if stage.startswith(incomplete)]
        _add_bare_completions(stages, completions, incomplete)

        # Only load full pipeline (expensive) when user is completing a stage:key target
        if ":" not in incomplete:
            return _completable(completions)

        if not discovered:
            pipeline = _discover_pipeline()
        if pipeline is None:
            return _completable(completions)

        prefixes = {s.split("/", 1)[0] for s in stages if "/" in s}
        single_prefix = next(iter(prefixes)) if len(prefixes) == 1 else None

        for stage in stages:
            info = pipeline.get_stage(stage)
            keys = [ref.identity.key for ref in info["outs"] if ref.identity.key is not None]
            if not keys:
                continue
            for key in keys:
                target = f"{stage}:{key}"
                if target.startswith(incomplete):
                    completions.append(target)
                # Also offer bare stage:key in single-pipeline mode
                if single_prefix and stage.startswith(f"{single_prefix}/"):
                    bare_target = f"{stage[len(single_prefix) + 1 :]}:{key}"
                    if bare_target.startswith(incomplete) and bare_target not in completions:
                        completions.append(bare_target)
        return _completable(completions)
    except Exception:
        logger.debug("Completion failed", exc_info=True)
        return []


def _detect_config_file(root: pathlib.Path) -> tuple[str, float] | None:
    """Detect config file and capture its mtime.

    Returns (relative_path, mtime) or None if no config found.
    """
    from pivot import discovery

    for name in (discovery.PIPELINE_PY_NAME,):
        path = root / name
        if path.exists():
            return (name, path.stat().st_mtime)
    return None


def _get_stages_from_cache(root: pathlib.Path) -> list[str] | None:
    """Read stage names from cache if fresh.

    Returns the stage names the shell being answered can take (``_allow_completion_value``) if
    the cache exists and is valid, None otherwise.
    Cache is valid when version matches and config file mtime unchanged.
    """
    cache_path = state_dir_mod.state_dir_or_default(root) / "cache" / "stages.cache"
    try:
        # Split on LF alone: universal newlines would read a CR inside a name as a line end.
        lines = cache_path.read_text(encoding="utf-8", newline="").split("\n")
    except OSError:
        return None

    if len(lines) < 2 or lines[0] != CACHE_VERSION:
        return None

    header = lines[1]
    sep_idx = header.rfind(":")
    if sep_idx == -1:
        return None

    config_file, mtime_str = header[:sep_idx], header[sep_idx + 1 :]

    try:
        current_mtime = (root / config_file).stat().st_mtime
    except OSError:
        return None

    if str(current_mtime) != mtime_str:
        return None

    return _completable([line for line in lines[2:] if line])


def _write_stages_cache(
    root: pathlib.Path, config_file: str, mtime: float, stages: list[str]
) -> None:
    """Write stage names to cache (atomic).

    Uses temp file + rename for atomic write on POSIX.
    Cleans up temp file on failure before re-raising OSError.
    Caller is responsible for handling write failures. While the project config cannot be read
    or its state directory cannot be used, the cache stays in 0.5.2's ``.pivot/cache``. A
    configured state directory that does not exist yet is left for a command that uses it to
    create, so nothing is cached.
    """
    state_dir = state_dir_mod.state_dir_or_default(root)
    if state_dir != root / ".pivot" and not state_dir.is_dir():
        return
    cache_dir = state_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_path = cache_dir / "stages.cache"
    content = f"{CACHE_VERSION}\n{config_file}:{mtime}\n" + "\n".join(stages) + "\n"

    # Write to temp file in same directory, then rename atomically
    fd, tmp_path_str = tempfile.mkstemp(dir=cache_dir, suffix=".tmp")
    tmp_path = pathlib.Path(tmp_path_str)
    try:
        with open(fd, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        tmp_path.rename(cache_path)
    except OSError:
        # Clean up temp file on failure
        tmp_path.unlink(missing_ok=True)
        raise


def _get_stages_fast() -> list[str] | None:
    """Fast path: get stage names without full Pivot imports (~10ms).

    Returns None to trigger fallback when:
    - No project root found
    - Cache is missing or invalid
    """
    root = _find_project_root_fast()
    if root is None:
        return None
    return _get_stages_from_cache(root)


def _get_stages_full() -> list[str]:
    """Fallback: get stage names via full discovery (~500ms), refreshing the cache."""
    pipeline = _discover_pipeline()
    return [] if pipeline is None else _stage_names(pipeline)


def _stage_names(pipeline: PipelineLike) -> list[str]:
    """The names a stage target completes to: each stage, and each stage mapped over a
    directory output (``Pipeline.map``), whose instances a run adds."""
    return [*pipeline.list_stages(), *pipeline.list_templates()]


def _discover_pipeline() -> PipelineLike | None:
    """Discover the pipeline and write its stage names to the cache for fast lookups.

    Cache is only written if config file mtime is unchanged during discovery
    (prevents race condition where config changes during slow discovery).
    """
    from pivot import discovery

    # Capture config file and mtime BEFORE discovery (race condition prevention)
    root = _find_project_root_fast()
    pre_discovery = _detect_config_file(root) if root else None

    pipeline = discovery.discover_pipeline()
    if pipeline is None:
        return None

    # Write cache only if config file unchanged during discovery
    if root and pre_discovery:
        config_file, pre_mtime = pre_discovery
        try:
            post_mtime = (root / config_file).stat().st_mtime
            if pre_mtime == post_mtime:
                _write_stages_cache(root, config_file, pre_mtime, _stage_names(pipeline))
        except OSError:
            pass  # Cache write failure is non-fatal

    return pipeline


def _find_project_root_fast() -> pathlib.Path | None:
    """Find project root without importing pivot.project.

    Walks up from cwd looking for .pivot or .git markers.
    """
    current = pathlib.Path.cwd().resolve()
    for parent in [current, *current.parents]:
        if (parent / ".pivot").exists() or (parent / ".git").exists():
            return parent
    return None


def answer_instruction(
    cli: click.Command,
    ctx_args: MutableMapping[str, Any],
    prog_name: str,
    complete_var: str,
    shell: str,
    instruction: str,
) -> int:
    """Answer ``shell``'s completion ``instruction`` as Click does; return the exit status.

    A candidate is argument data the shell inserts, not a line of display: one the shell's
    script cannot read as one candidate is left out (``_allow_completion_value``), custom and
    built-in completions alike, and every other is written as its exact UTF-8 bytes, since
    Click 8.3's text writer strips ANSI sequences from text sent to a pipe. The script the
    ``source`` instruction writes goes out as bytes too, keeping the program name's exact bytes.
    """
    comp_cls = shell_completion.get_completion_class(shell)
    if comp_cls is None:
        return 1
    comp = comp_cls(cli, ctx_args, prog_name, complete_var)
    if instruction == "source":
        click.echo(comp.source().encode(), nl=False)
        return 0
    if instruction != "complete":
        return 1
    with _completing_for(shell):
        args, incomplete = comp.get_completion_args()
        out = [
            comp.format_completion(item)
            for item in comp.get_completions(args, incomplete)
            if _allow_completion_value(str(item.value), shell)
        ]
    click.echo("\n".join(out).encode())
    return 0


@click.command("completion")
@click.argument("shell", type=click.Choice(["bash", "zsh", "fish"]))
@click.pass_context
def completion_cmd(ctx: click.Context, shell: Literal["bash", "zsh", "fish"]) -> None:
    """Generate shell completion script.

    To enable completions, add to your shell config:

    \b
    Bash (~/.bashrc):
        eval "$(pivot completion bash)"

    \b
    Zsh (~/.zshrc):
        eval "$(pivot completion zsh)"

    \b
    Fish (~/.config/fish/config.fish):
        pivot completion fish | source
    """
    from pivot import cli

    root = ctx.find_root()
    # Click's main names the root context after the program it runs as (its prog_name, detected
    # from argv[0] when not given), the name it hands _main_shell_completion for a request.
    prog_name = cast("str", root.info_name)
    # Status 0 for every Choice shell; not returned, so main(standalone_mode=False) returns None.
    answer_instruction(
        root.command, {}, prog_name, cli.completion_variable(prog_name), shell, "source"
    )
