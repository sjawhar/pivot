from __future__ import annotations

from typing import NamedTuple

HOSTILE_NAME = "a\x1b[31mRED\u202egpj.txt"
VISIBLE_NAME = r"a\x1b[31mRED\u202egpj.txt"
FILE_BYTES = b"original bytes\x00\xff\n"
FRAGMENT = "a\nb\rc\td\x1b[31mRED\u202e"
VISIBLE_FRAGMENT = r"a\x0ab\x0dc\x09d\x1b[31mRED\u202e"


class OutputCase(NamedTuple):
    id: str
    scenario: str
    argv: tuple[str, ...] = ()
    external: bool = False


OUTPUT_CASES = (
    OutputCase("O1-track", "track"),
    OutputCase("O2-checkout-missing", "checkout"),
    OutputCase("O3-import-download", "import-download"),
    OutputCase("O4-import-metadata", "import-metadata"),
    OutputCase("O5-status-tracked", "status"),
    OutputCase("O6-valid-stage-repro-color", "repro", external=True),
    OutputCase("O7-gc-prompt", "gc-prompt"),
    OutputCase("O8-gc-missing", "gc-missing"),
    OutputCase("O9-gc-summary", "gc-summary"),
    OutputCase("O10-gc-outward", "gc-outward"),
    OutputCase("O11-init", "init"),
    OutputCase("O12-plots-path", "plots-path"),
    OutputCase("O13-list-fields", "list"),
    OutputCase("O14-state-transition-set", "state-set"),
    OutputCase("O14-state-transition-unset", "state-unset"),
    OutputCase("O15-ownership-warning", "ownership"),
    OutputCase("O16-tui-exit", "tui-exit", external=True),
    OutputCase("O17-progress", "progress"),
    OutputCase("O18-check-ignore", "safe", ("check-ignore", HOSTILE_NAME)),
    OutputCase("O18-config-list", "safe", ("config", "list")),
    OutputCase("O18-config-get", "safe", ("config", "get", "cache.dir")),
    OutputCase("O18-config-set", "safe", ("config", "set", "cache.dir", HOSTILE_NAME)),
    OutputCase("O18-doctor", "safe", ("doctor",)),
    OutputCase("O18-history", "history", ("history",)),
    OutputCase("O18-show", "history", ("show",)),
    OutputCase("O18-remote-list", "remote", ("remote", "list")),
    OutputCase("O18-update", "update"),
    OutputCase("O18-forget-cache", "forget-cache"),
    OutputCase("O18-status-remote", "status-render", ("remote",)),
    OutputCase("O18-status-imports", "status-render", ("imports",)),
    OutputCase("O18-not-expanded", "not-expanded"),
    OutputCase("O18-transfer-errors", "transfer-errors"),
    OutputCase("T1-metrics-show", "table", ("metrics", "show")),
    OutputCase("T1-metrics-show-md", "table", ("metrics", "show", "--md")),
    OutputCase("T2-metrics-diff", "table", ("metrics", "diff")),
    OutputCase("T2-metrics-diff-md", "table", ("metrics", "diff", "--md")),
    OutputCase("T3-params-show", "table", ("params", "show")),
    OutputCase("T3-params-show-md", "table", ("params", "show", "--md")),
    OutputCase("T4-params-diff", "table", ("params", "diff")),
    OutputCase("T4-params-diff-md", "table", ("params", "diff", "--md")),
    OutputCase("T5-plots-diff", "table", ("plots", "diff")),
    OutputCase("T5-plots-diff-md", "table", ("plots", "diff", "--md")),
    OutputCase("T6-data-diff", "table", ("diff", "--no-tui")),
    OutputCase("T6-data-diff-md", "table", ("diff", "--md")),
    OutputCase("T7-row-table", "row-table"),
)

CONSOLE_CASES = ("C1-failed", "C2-stage", "C3-row", "C4-changes")
GRAPH_CASES = (
    "G1-empty",
    "G1-single",
    "G2-connected",
    "G2-disconnected",
    "G3-collision",
    "G4-dot",
    "G5-mermaid-md",
)
SHELLS = ("bash", "zsh", "fish")
CLICK_VERSIONS = ("8.3.1", "8.5.1")
COMPLETION_VALUES = (
    "plain",
    HOSTILE_NAME,
    "a\rb",
    "k\nplain,forged",
    "\nleading",
    "trailing\n",
    "repeated\n\nvalue",
    "a\tb",
    "a,b",
)
# These are protocol expectations, not calls to the completion eligibility policy.
COMPLETION_ACCEPTED = {
    "bash": ("plain", HOSTILE_NAME, "a\rb", "a\tb", "a,b"),
    "zsh": ("plain", HOSTILE_NAME, "a\rb", "a\tb", "a,b"),
    "fish": ("plain", HOSTILE_NAME, "a\rb"),
}
PATH_PRODUCERS = (
    ("get-output", ("get", "-o"), "file"),
    ("gc-projects", ("gc", "--projects"), "dir"),
    ("plots-output", ("plots", "show", "-o"), "file"),
    ("repro-tui-log", ("repro", "--tui-log"), "file"),
    ("run-tui-log", ("run", "--tui-log"), "file"),
)


class MessageCase(NamedTuple):
    id: str
    raw: str
    terminal: str


MESSAGE_CASES = (
    MessageCase("plain", "plain.txt", "plain.txt"),
    MessageCase("empty", "", ""),
    MessageCase("LF", "a\nb", r"a\x0ab"),
    MessageCase("CR", "a\rb", r"a\x0db"),
    MessageCase("TAB", "a\tb", r"a\x09b"),
    MessageCase(
        "controls",
        "\x00\x07\x1b\x7f\x85\u2028\u2029\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069",
        r"\x00\x07\x1b\x7f\x85\u2028\u2029\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069",
    ),
    MessageCase("combined", FRAGMENT, VISIBLE_FRAGMENT),
    MessageCase("literal-backslash", r"a\x0ab", r"a\x0ab"),
    MessageCase(
        "ordinary-unicode",
        "עברית\u200f 👩\u200d💻 soft\u00adhyphen",
        "עברית\u200f 👩\u200d💻 soft\u00adhyphen",
    ),
)


# Each recipe calls an existing production composition owner. The harness records the raw
# value before sending the very same object through PivotGroup's real exception boundary.
class LayoutCase(NamedTuple):
    id: str
    setup: str
    expression: str
    raw: str
    terminal: str


_BASE_LAYOUT_CASES: tuple[LayoutCase, ...] = (
    LayoutCase(
        "exceptions.DependencyNotFoundError.format_user_message",
        "",
        "exceptions.DependencyNotFoundError('p/s', field, ['a\\nb\\rc\\td\\x1b[31mRED\\u202ex']).format_user_message()",
        "Stage 'p/s' depends on 'a\nb\rc\td\x1b[31mRED\u202e' which is not produced by any stage and does not exist on disk\n  Did you mean: 'a\nb\rc\td\x1b[31mRED\u202ex'?",
        "Stage 'p/s' depends on 'a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202e' which is not produced by any stage and does not exist on disk\n  Did you mean: 'a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202ex'?",
    ),
    LayoutCase(
        "exceptions.MultipleDependencyError.format_user_message",
        "",
        "exceptions.MultipleDependencyError([exceptions.DependencyNotFoundError('p/s', field), exceptions.DependencyNotFoundError('p/t', 'other')]).format_user_message()",
        "2 missing dependency error(s):\n  - Stage 'p/s' depends on 'a\nb\rc\td\x1b[31mRED\u202e' which is not produced by any stage and does not exist on disk\n  - Stage 'p/t' depends on 'other' which is not produced by any stage and does not exist on disk",
        "2 missing dependency error(s):\n  - Stage 'p/s' depends on 'a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202e' which is not produced by any stage and does not exist on disk\n  - Stage 'p/t' depends on 'other' which is not produced by any stage and does not exist on disk",
    ),
    LayoutCase(
        "exceptions.StageNotFoundError.format_user_message",
        "",
        "exceptions.StageNotFoundError([field], [field + 'x']).format_user_message()",
        "Unknown stage(s): a\nb\rc\td\x1b[31mRED\u202e\n  Did you mean: 'a\nb\rc\td\x1b[31mRED\u202e' -> 'a\nb\rc\td\x1b[31mRED\u202ex'?",
        "Unknown stage(s): a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202e\n  Did you mean: 'a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202e' -> 'a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202ex'?",
    ),
    LayoutCase(
        "exceptions.TargetsLeftOutError.__init__",
        "",
        "exceptions.TargetsLeftOutError({field: exceptions.DependencyNotFoundError('p/s', 'missing')}).args[0]",
        "The run left out 1 target for a missing input:\n  - a\nb\rc\td\x1b[31mRED\u202e: Stage 'p/s' depends on 'missing' which is not produced by any stage and does not exist on disk",
        "The run left out 1 target for a missing input:\n  - a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202e: Stage 'p/s' depends on 'missing' which is not produced by any stage and does not exist on disk",
    ),
    LayoutCase(
        "exceptions.TrackedFileMissingError._format_message",
        "",
        "exceptions.TrackedFileMissingError([field]).args[0]",
        "The following tracked files are missing:\n  - a\nb\rc\td\x1b[31mRED\u202e\n\nThese files are tracked by Pivot but don't exist on disk.",
        "The following tracked files are missing:\n  - a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202e\n\nThese files are tracked by Pivot but don't exist on disk.",
    ),
    LayoutCase(
        "cli.errors.format_pivot_error",
        "",
        "errors.format_pivot_error(exceptions.TrackedFileMissingError([field]))",
        "The following tracked files are missing:\n  - a\nb\rc\td\x1b[31mRED\u202e\n\nThese files are tracked by Pivot but don't exist on disk.\n\nTip: Run 'pivot checkout a\nb\rc\td\x1b[31mRED\u202e' to restore, or 'pivot checkout --only-missing' to restore all missing files",
        "The following tracked files are missing:\n  - a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202e\n\nThese files are tracked by Pivot but don't exist on disk.\n\nTip: Run 'pivot checkout a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202e' to restore, or 'pivot checkout --only-missing' to restore all missing files",
    ),
    LayoutCase(
        "cli.errors.format_unhandled_error",
        "",
        "errors.format_unhandled_error(ExceptionGroup('group', [ValueError(field), ValueError('other')]))",
        "Unexpected ValueError: a\nb\rc\td\x1b[31mRED\u202e\nUnexpected ValueError: other",
        "Unexpected ValueError: a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202e\nUnexpected ValueError: other",
    ),
    LayoutCase(
        "storage.restore._reason",
        "from pivot.storage import restore",
        "restore._reason(exceptions.RemoteConnectionError(field))",
        "a\nb\rc\td\x1b[31mRED\u202e\n  Tip: Check network connection and remote credentials",
        "a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202e\n  Tip: Check network connection and remote credentials",
    ),
    LayoutCase(
        "storage.gc.refusal_external",
        "from pivot.storage import gc",
        "gc.refusal_external(pathlib.Path(field), pathlib.Path('project'))",
        "Refusing to collect a\nb\rc\td\x1b[31mRED\u202e: it is outside this project\n(project), so other projects can hold outputs\nin it, and the cache records no project that uses it. Name every project that shares this cache; pivot\nrecords them under <cache>/projects/ and later runs need no flag:\n  pivot gc --projects /path/to/other-project --projects /path/to/another\nIf this project is the only user, run: pivot gc --projects .\nNothing was removed.",
        "Refusing to collect a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202e: it is outside this project\n(project), so other projects can hold outputs\nin it, and the cache records no project that uses it. Name every project that shares this cache; pivot\nrecords them under <cache>/projects/ and later runs need no flag:\n  pivot gc --projects /path/to/other-project --projects /path/to/another\nIf this project is the only user, run: pivot gc --projects .\nNothing was removed.",
    ),
    LayoutCase(
        "storage.gc.refusal_not_a_project",
        "from pivot.storage import gc",
        "gc.refusal_not_a_project(pathlib.Path('cache'), pathlib.Path(field))",
        "Refusing to collect cache: --projects a\nb\rc\td\x1b[31mRED\u202e is not a pivot project; it has no readable .pivot\nstate directory, so it names no records and cannot protect anything in this cache. Name every\nproject that shares this cache by its root (the directory that holds .pivot). Nothing was removed.",
        "Refusing to collect cache: --projects a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202e is not a pivot project; it has no readable .pivot\nstate directory, so it names no records and cannot protect anything in this cache. Name every\nproject that shares this cache by its root (the directory that holds .pivot). Nothing was removed.",
    ),
    LayoutCase(
        "storage.gc.refusal_unreadable",
        "from pivot.storage import gc",
        "gc.refusal_unreadable(pathlib.Path('cache'), 1, [(field, 'unreadable')], 'Repair it.')",
        "Refusing to collect cache: it records 1 projects and 1 cannot be read:\n  a\nb\rc\td\x1b[31mRED\u202e: unreadable\nRepair it. Nothing was removed.",
        "Refusing to collect cache: it records 1 projects and 1 cannot be read:\n  a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202e: unreadable\nRepair it. Nothing was removed.",
    ),
    LayoutCase(
        "fingerprint._with_reach",
        "from pivot import display, fingerprint",
        "fingerprint._with_reach(display.compose('Refused.\\nFix: move it.'), [('at:' + field,)])",
        "Refused.\nReached through: attribute 'a\nb\rc\td\x1b[31mRED\u202e'.\nFix: move it.",
        "Refused.\nReached through: attribute 'a\\x0ab\\x0dc\\x09d\\x1b[31mRED\\u202e'.\nFix: move it.",
    ),
)


def _layout(id_: str, setup: str, expression: str, expected: str) -> LayoutCase:
    return LayoutCase(
        id_,
        setup,
        expression,
        expected.format(field=FRAGMENT),
        expected.format(field=VISIBLE_FRAGMENT),
    )


_SUPPRESSION = "To suppress: set core.unsafe_fingerprinting=true or PIVOT_UNSAFE_FINGERPRINTING=1"
_OPAQUE_FIELD = (
    "Stage '<unknown>': the default of field '{field}' keeps state pivot cannot "
    + "read (type: builtins.object).\n"
    + "Pivot hashes a class-level default by its value, its attributes and its slots; "
    + "this one keeps its state elsewhere (in C), so a change to it would go unseen, which "
    + "can cause silent wrong outputs.\n"
    + "Fix: for a field, build the value with dataclasses.field(default_factory=...); for "
    + "a ClassVar, which takes no factory, create the value where a method uses it; or "
    + "move the value into the stage's StageParams.\n"
    + _SUPPRESSION
)
_OPAQUE_BOUND = (
    "Stage '<unknown>': bound value '{field}' keeps state Pivot cannot read "
    + "(type: builtins.object).\n"
    + "Pivot fingerprints a value through its attributes, its slots and the value types "
    + "it knows; this value keeps its state outside them (in C), so a change to it could "
    + "leave an old output cached.\n"
    + "Fix: move the value into the stage's StageParams or read it from a pipeline input.\n"
    + _SUPPRESSION
)
_OPAQUE_SOURCELESS = (
    "Stage '<unknown>': class '{field}', which has no source of its own, holds a value "
    + "whose state pivot cannot read in 'entry' (type: builtins.object).\n"
    + "Pivot hashes such a class by what defines it; this value keeps its state elsewhere "
    + "(in C), so a change to it would go unseen, which can cause silent wrong outputs.\n"
    + "Fix: define the class with a class statement and build the value with a "
    + "default_factory, or move the value into the stage's StageParams.\n"
    + _SUPPRESSION
)
_NONSCALAR = (
    "Stage 'p/s': captures non-scalar variable '{field}' (type: object).\n"
    + "Pivot tracks module-level bool, int, float, str, bytes, and None values, tuples and "
    + "frozensets of them, and compiled regexes. Other values may change without a reliable "
    + "fingerprint, which can cause silent wrong outputs.\n"
    + "Fix: move this value into the stage's StageParams, or read it from a pipeline input.\n"
    + _SUPPRESSION
)
_UNSHARED = (
    "its files/ links to {field}, which is a mount of its own\n"
    + "(a mount point or a bind mount). Pivot keeps a cache's register beside its object store, in\n"
    + "the directory that holds it, so that every cache root using one store shares one register.\n"
    + "Here that directory is on another filesystem, which other hosts and mount namespaces that\n"
    + "mount the store do not reach, so the register stays at the cache root and cannot show every\n"
    + "project that names objects in the store. Supported layouts: mount the filesystem at the cache\n"
    + "root (or set cache.dir to a directory inside it), so files/ is a plain directory of it; or keep\n"
    + "the objects in a directory inside the mounted filesystem and link files/ to that directory."
)
_LAYOUT_SETUP = (
    "from pivot.storage import gc, naming\n"
    + "layout = naming.StoreLayout(pathlib.Path('cache'), pathlib.Path(field), True)\n"
)

_FINGERPRINT_LAYOUT_CASES: tuple[LayoutCase, ...] = (
    _layout(
        "fingerprint._field_opaque_message",
        "from pivot import fingerprint",
        "fingerprint._field_opaque_message(field)((), object())",
        _OPAQUE_FIELD,
    ),
    _layout(
        "fingerprint._bound_opaque_message",
        "from pivot import fingerprint",
        "fingerprint._bound_opaque_message(field)((), object())",
        _OPAQUE_BOUND,
    ),
    _layout(
        "fingerprint._sourceless_opaque_message",
        "from pivot import fingerprint",
        "fingerprint._sourceless_opaque_message(field, 'entry')((), object())",
        _OPAQUE_SOURCELESS,
    ),
    _layout(
        "fingerprint._proxy_message",
        "from pivot import fingerprint",
        "fingerprint._proxy_message(field, object())",
        "Stage '<unknown>': value '{field}' is a proxy (type: builtins.object) whose class "
        + "computes its attributes (`__getattr__` or `__getattribute__`).\n"
        + "Pivot reads a value through its state and runs none of its code, so what the proxy "
        + "forwards to (a value built when it is first used, or read from a file) would go "
        + "unseen, which can cause silent wrong outputs.\n"
        + "Fix: read the value from a pipeline input, or move it into a StageParams field.\n"
        + _SUPPRESSION,
    ),
    _layout(
        "fingerprint._check_non_scalar_capture",
        "from pivot import fingerprint",
        "catch(lambda: fingerprint._check_non_scalar_capture(field, object(), 'p/s'))",
        _NONSCALAR,
    ),
    _layout(
        "fingerprint._collected_capture_errors",
        "from pivot import fingerprint\n"
        + "def collected():\n"
        + "    with fingerprint._collected_capture_errors():\n"
        + "        fingerprint._check_non_scalar_capture(field, object(), 'p/s')\n"
        + "        fingerprint._check_non_scalar_capture(field, object(), 'p/s')\n",
        "catch(collected)",
        _NONSCALAR,
    ),
    _layout(
        "fingerprint._merged_refusals",
        "from pivot import display, fingerprint",
        "fingerprint._merged_refusals([fingerprint._Refusal(('at:' + field,), display.compose('Refused.\\nFix: move it.'), True)])[0]",
        "Refused.\nReached through: attribute '{field}'.\nFix: move it.",
    ),
    _layout(
        "fingerprint.without_stage_prefix",
        "from pivot import display, fingerprint",
        "fingerprint.without_stage_prefix(fingerprint._with_reach(display.compose('Stage \\'p/s\\': Refused.\\nFix: move it.'), [('at:' + field,)]), 'p/s')",
        "Refused.\nReached through: attribute '{field}'.\nFix: move it.",
    ),
    _layout(
        "fingerprint.wrapper_chain",
        "from pivot import fingerprint\n"
        + "def wrapped():\n    return None\n"
        + "wrapped.__module__ = 'example'\nwrapped.__qualname__ = field\n"
        + "wrapped.__wrapped__ = wrapped\n",
        "catch(lambda: list(fingerprint.wrapper_chain(wrapped)))",
        "__wrapped__ loop involving example.{field}.\n"
        + "Fix: break the wrapper loop or move this value into the stage's StageParams.",
    ),
    _layout(
        "fingerprint._hooked_class_message",
        "from pivot import fingerprint\n"
        + "class Meta(type):\n"
        + "    def __getattr__(cls, name):\n        raise AttributeError(name)\n"
        + "class Held(metaclass=Meta):\n    pass\n"
        + "Held.__qualname__ = field\n",
        "fingerprint._hooked_class_message(Held)",
        "Stage '<unknown>': class '__main__.{field}' has the metaclass '__main__.Meta', whose "
        + "`__getattribute__` or `__getattr__` is user code, so reading the class runs it.\n"
        + "Pivot reads a class through `type`'s own descriptors and runs none of its code; this "
        + "class answers attribute reads with code, so what it holds could change unseen, which "
        + "can cause silent wrong outputs.\n"
        + "Fix: remove `__getattribute__` and `__getattr__` from the metaclass, or move the "
        + "values the stage needs into its StageParams.\n"
        + _SUPPRESSION,
    ),
    _layout(
        "storage.naming.unshared_store_problem",
        _LAYOUT_SETUP,
        "naming.unshared_store_problem(pathlib.Path('cache'), layout)",
        _UNSHARED,
    ),
    _layout(
        "storage.gc.refusal_unshared_store",
        _LAYOUT_SETUP,
        "gc.refusal_unshared_store(pathlib.Path('cache'), layout)",
        "Refusing to collect cache: " + _UNSHARED + "\nNothing was removed.",
    ),
    _layout(
        "storage.gc.refusal_store_moved",
        "from pivot.storage import gc, naming\n"
        + "snapshot = gc.StoreSnapshot(pathlib.Path('cache'), naming.StoreLayout(pathlib.Path('cache'), None, False), pathlib.Path('cache/files'), (), ())\n",
        "gc.refusal_store_moved(snapshot, field)",
        "Refusing to go on collecting cache: {field}. This collection read the register,\n"
        + "the records and the plan for the store cache/files, and removes nothing once the\n"
        + "cache's layout has changed under it: a files/ link re-pointed or a store directory replaced\n"
        + "while it ran. Run pivot gc again. Nothing further was removed.",
    ),
    _layout(
        "storage.naming.require_shared_store",
        "from pivot.storage import naming\n"
        + "cache_root = pathlib.Path(field)\ncache_root.mkdir()\n"
        + "cache_root.joinpath('files').symlink_to('/proc')\n",
        "catch(lambda: naming.require_shared_store(cache_root))",
        "Refusing to name objects in {field}: its files/ links to /proc, which is a mount of its own\n"
        + "(a mount point or a bind mount). Pivot keeps a cache's register beside its object store, in\n"
        + "the directory that holds it, so that every cache root using one store shares one register.\n"
        + "Here that directory is on another filesystem, which other hosts and mount namespaces that\n"
        + "mount the store do not reach, so the register stays at the cache root and cannot show every\n"
        + "project that names objects in the store. Supported layouts: mount the filesystem at the cache\n"
        + "root (or set cache.dir to a directory inside it), so files/ is a plain directory of it; or keep\n"
        + "the objects in a directory inside the mounted filesystem and link files/ to that directory.\n"
        + "Nothing was recorded.",
    ),
)

_VALIDATOR_SETUP = (
    "import pydantic\nfrom pivot import parameters\n"
    + "class Model(pydantic.BaseModel):\n"
    + "    x: str\n    y: str\n"
    + "    @pydantic.field_validator('x', 'y')\n"
    + "    @classmethod\n"
    + "    def refuse(cls, value):\n        raise ValueError(field)\n"
    + "try:\n    Model(x='value', y='value')\n"
    + "except pydantic.ValidationError as problem:\n    validation_error = problem\n"
)
_VALIDATION_LINES = (
    "field 'x' value 'value' is invalid for Model: {field}\n"
    + "field 'y' value 'value' is invalid for Model: {field}"
)
_CODE_REMEDY = (
    " is outside the project root '{{ROOT}}'. A stage's fingerprint records each of its code "
    + "files by the path it has in the project, so one outside the project would tie the stage's "
    + "run cache to this machine. Move the file into the project. For an installed library, remove "
    + '@no_fingerprint; what Pivot then records for it is in "What Triggers a Re-Run" in '
    + "docs/concepts/fingerprinting.md."
)

_STORAGE_LAYOUT_CASES: tuple[LayoutCase, ...] = (
    _layout(
        "cli.helpers.NoPipelineError.format_user_message",
        "from pivot.cli import helpers",
        "helpers.NoPipelineError().format_user_message()",
        "No pipeline definition found.\n\nThis command requires a pipeline to be defined in one of:\n"
        + "  - pipeline.py",
    ),
    _layout(
        "parameters.describe_validation_error",
        _VALIDATOR_SETUP,
        "parameters.describe_validation_error(Model, validation_error)",
        _VALIDATION_LINES,
    ),
    _layout(
        "parameters.load_params_yaml",
        "import pivot, yaml\nfrom pivot import parameters\n"
        + "pipeline = pivot.Pipeline('p')\n"
        + "pathlib.Path('params.yaml').write_text(yaml.safe_dump({field: {}, 'other': {}}))\n",
        "catch(lambda: parameters.load_params_yaml(pipeline, foresee=None))",
        "params.yaml key '{field}' names no stage; keys are '<pipeline>/<stage>'\n"
        + "params.yaml key 'other' names no stage; keys are '<pipeline>/<stage>'",
    ),
    _layout(
        "config.io.refuse_workspace_paths_in_cache",
        "import yaml\nfrom pivot.config import io as config_io\n"
        + "root = pathlib.Path.cwd()\n"
        + "pathlib.Path('.pivot/config.yaml').write_text(yaml.safe_dump({'cache': {'dir': 'cache'}}))\n",
        "catch(lambda: config_io.refuse_workspace_paths_in_cache([('input', pathlib.Path('cache') / field)], root))",
        "The cache directory {{ROOT}}/cache holds paths Pivot reads or writes in the workspace:\n"
        + "  - input cache/{field}\n"
        + "A cache directory in the project is kept out of git as a whole, so these would be hidden "
        + "too. Give the cache a directory of its own (cache.dir, or PIVOT_CACHE_DIR).",
    ),
    _layout(
        "storage.ownership.ownership_error",
        "from pivot.storage import ownership\n"
        + "root = pathlib.Path.cwd()\n"
        + "replacement = ownership.stage_output(root / field, 'p/s')\n"
        + "overlap = ownership.SidecarOverlap(tracked_path=root / field / 'tracked', pvt_path=root / field / 'tracked.pvt', replacement=replacement)\n",
        "ownership.ownership_error(root, [overlap]).args[0]",
        "Refusing to replace a stage output that holds user-owned files:\n"
        + "  - tracked path '{field}/tracked' (sidecar '{field}/tracked.pvt') is inside output "
        + "'{field}' of stage 'p/s'\n"
        + "Move each tracked path and its sidecar outside every stage output (for example under "
        + "data/raw/), then rerun.",
    ),
    _layout(
        "storage.ownership.control_path_refusal",
        "from pivot.storage import ownership, workspace\n"
        + "root = pathlib.Path.cwd()\n"
        + "pathlib.Path(field, '.git').mkdir(parents=True)\n"
        + "replacement = ownership.destination(root / field)\n",
        "ownership.control_path_refusal(root, [replacement], workspace.DISK).args[0]",
        "Refusing to restore Git or Pivot control paths, even with --force:\n"
        + "  - '{field}' overlaps control path '{field}/.git'\n"
        + "Choose a data path outside metadata; correct its .pvt sidecar or stage output declaration.",
    ),
    _layout(
        "code_files.code_files",
        "from pivot import code_files\n"
        + "from pivot.storage import workspace\n"
        + "def local():\n    return None\n",
        "catch(lambda: code_files.code_files(local, ['../' + field, '../other'], "
        + "pathlib.Path.cwd(), 'p/s', workspace.DISK))",
        "Stage 'p/s': the code_deps entry '../{field}'"
        + _CODE_REMEDY
        + "\nStage 'p/s': the code_deps entry '../other'"
        + _CODE_REMEDY,
    ),
    _layout(
        "incremental_checks.incremental_refusal",
        "import pivot\nfrom typing import Annotated, TypedDict\n"
        + "from pivot import incremental_checks\nfrom pivot.storage import store\n"
        + "Outputs = TypedDict('Outputs', {field: Annotated[str, pivot.incremental]})\n"
        + "@pivot.stage\n"
        + "def grow() -> Outputs:\n    return {}\n"
        + "with pivot.Pipeline('p') as pipeline:\n    grow()\n"
        + "info = pipeline.get_stage('p/grow')\n"
        + "workspace = store.WorkspaceStore(pathlib.Path.cwd(), 'p', {})\n"
        + "output = workspace.resolve_display_path(info['outs'][0])\n"
        + "output.parent.mkdir(parents=True, exist_ok=True)\noutput.write_text('keep')\n",
        "incremental_checks.incremental_refusal(['p/grow'], {'p/grow': info}, allow_uncached_incremental=False, force=False, foresee=None).args[0]",
        "The following incremental output files exist but are not in cache:\n"
        + "  - p/grow: {{ROOT}}/data/p/grow/{field}.txt\n\n"
        + "Running the pipeline will DELETE these files and they cannot be restored.\n"
        + "To proceed anyway, use --allow-uncached-incremental or back up these files first.",
    ),
)
_PULL_ROW_SETUP = (
    "from pivot import types\nfrom pivot.cli import remote\n"
    + "explanation = types.StageExplanation(stage_name=field, will_run=True, is_forced=False, "
    + "reason=field, code_changes=[], param_changes=[], dep_changes=[], upstream_stale=[])\n"
)


_EXTRA_LAYOUT_CASES: tuple[LayoutCase, ...] = (
    _layout(
        "skip.decide",
        _VALIDATOR_SETUP
        + "from pivot import decision_inputs, explain, skip, types\n"
        + "from pivot.storage import cache, store\n"
        + "from pivot.storage import workspace as workspace_mod\n"
        + "instance = Model.model_construct(x='old', y='old')\n"
        + "workspace = store.WorkspaceStore(pathlib.Path.cwd(), 'p', {})\n"
        + "record = types.LockData(code_manifest={}, params={}, dep_hashes={}, output_hashes={})\n",
        "skip.decide(skip.DecisionStage(name='p/s', fingerprint={}, deps={}, outs=[], params_instance=instance, overrides=parameters.ParamsOverrides({'p/s': {'x': 'value', 'y': 'value'}}), incremental=False, unsafe_fingerprint=False, instance_of=None), record, decision_inputs.Observer(workspace, None, state_dir=pathlib.Path('.pivot'), project_root=pathlib.Path.cwd(), tracked=explain.UNTRACKED, published=cache.Published(workspace.cache_dir), view=workspace_mod.DISK), force=False).explanation['reason']",
        "Invalid params.yaml:\n" + _VALIDATION_LINES,
    ),
    _layout(
        "fingerprint._class_above_mark_message",
        "from pivot import fingerprint\n"
        + "def helper():\n    return None\n"
        + "fingerprint.mark_by_name(helper)\n"
        + "class Wrapper:\n"
        + "    def __init__(self, wrapped):\n        self.__wrapped__ = wrapped\n"
        + "    def __call__(self):\n        return self.__wrapped__()\n"
        + "Wrapper.__qualname__ = field\nwrapped = Wrapper(helper)\n",
        "fingerprint._class_above_mark_message(wrapped)",
        "the class-based decorator '__main__.{field}' is above '__main__.helper', which is marked "
        + "@fingerprint_by_name.\n"
        + "The mark records '__main__.helper' by name only, and Pivot cannot fingerprint the code and "
        + "state of a class-based decorator, so an edit to '__main__.{field}' would leave the stage "
        + "cached with an old output.\n"
        + "Fix one of:\n"
        + "  - put @fingerprint_by_name above the class-based decorator, so Pivot records the "
        + "whole helper by name;\n"
        + "  - replace the class with a function decorator built with functools.wraps, which "
        + "Pivot fingerprints by its own code.",
    ),
    _layout(
        "compose.Pipeline._validate",
        "import pivot\n"
        + "@pivot.stage\n"
        + "@pivot.no_fingerprint(code_deps=['../' + field])\n"
        + "def local() -> str:\n    return 'value'\n"
        + "def build():\n"
        + "    with pivot.Pipeline('p') as pipeline:\n        local()\n",
        "catch(build)",
        'Pipeline "p" has 1 validation error(s):\n\n'
        + "  Stage 'p/local': the code_deps entry '../{field}'"
        + _CODE_REMEDY
        + "\n",
    ),
    _layout(
        "cli.remote._not_fetched.outside",
        _PULL_ROW_SETUP,
        "remote._not_fetched(field, explanation)",
        "  {field}: {field}",
    ),
    _layout(
        "cli.remote._not_fetched.nested",
        _PULL_ROW_SETUP
        + "explanation['reason'] = exceptions.TrackedFileMissingError([field]).args[0]\n",
        "remote._not_fetched(field, explanation)",
        "  {field}: The following tracked files are missing:\n"
        + "  - {field}\n\nThese files are tracked by Pivot but don't exist on disk.",
    ),
    _layout(
        "cli.remote._not_fetched.upstream",
        _PULL_ROW_SETUP + "explanation['upstream_stale'] = [field, 'other']\n",
        "remote._not_fetched(field, explanation)",
        "  {field}: Upstream stale ({field}, other)",
    ),
)

# These owners need command context, multiple real files, or real discovery. Their
# cases live beside the builder cases, and run through the same installed Probe.
COMMAND_LAYOUT_CASES = (
    "cli.checkout._raise_failures",
    "cli.repro.repro",
    "cli.track._track_single_path",
)

DIAGNOSTIC_CASES: tuple[tuple[str, tuple[str, ...], tuple[bytes, ...]], ...] = (
    (
        "E1-root-option",
        ("--bad\nforged",),
        (b"No such option: --bad\\x0aforged", b"No such option '--bad\\nforged'."),
    ),
    (
        "E1-subcommand-option",
        ("track", "--bad\nforged"),
        (b"No such option: --bad\\x0aforged", b"No such option '--bad\\nforged'."),
    ),
    (
        "E1-number",
        ("history", "--limit", "bad\nforged"),
        (b"'bad\\nforged' is not a valid integer",),
    ),
    ("E1-path", ("gc", "--projects", "missing\nforged"), (b"missing\\nforged",)),
    (
        "E2-missing-LF",
        ("track", "missing\nforged.txt"),
        (b"Error: Path not found: missing\\x0aforged.txt\n",),
    ),
    ("E2-missing-CR", ("track", "a\rb.txt"), (b"Error: Path not found: a\\x0db.txt\n",)),
    ("E2-missing-TAB", ("track", "a\tb.txt"), (b"Error: Path not found: a\\x09b.txt\n",)),
)

_MAPPED_SETUP = (
    "import pivot\nfrom typing import Annotated, TypedDict\n"
    + "from pivot.cli import helpers, decorators\n"
    + "Outputs = TypedDict('Outputs', {field: str})\n"
    + "@pivot.stage\n"
    + "def produce() -> Annotated[dict[str, str], pivot.directory]:\n    return {}\n"
    + "@pivot.stage\n"
    + "def cut(value: str) -> Outputs:\n    return {}\n"
    + "with pivot.Pipeline('p') as pipeline:\n    cut(pipeline.map(produce()))\n"
    + "def refuse():\n"
    + "    with click.Context(cli.cli, obj={}):\n"
    + "        decorators.store_pipeline_in_context(pipeline)\n"
    + "        helpers.refuse_template_output_targets(['data/p/cut/' + field + '.txt'])\n"
)

LAYOUT_CASES: tuple[LayoutCase, ...] = (
    _BASE_LAYOUT_CASES
    + _FINGERPRINT_LAYOUT_CASES
    + _STORAGE_LAYOUT_CASES
    + _EXTRA_LAYOUT_CASES
    + (
        _layout(
            "cli.helpers.refuse_template_output_targets",
            _MAPPED_SETUP,
            "catch(refuse)",
            "'data/p/cut/{field}.txt' is the output path of mapped stage 'p/cut', which no stage writes: "
            + "each instance writes its own (data/p/cut@<key>/{field}.txt)",
        ),
        _layout(
            "discovery.declared_outputs",
            "from pivot import discovery\n"
            + "pathlib.Path('pipeline.py').write_text('from pivot import exceptions\\nraise exceptions.TrackedFileMissingError([' + repr(field) + '])\\n')\n",
            "catch(lambda: discovery.declared_outputs(pathlib.Path.cwd()))",
            "Failed to load pipeline from {{ROOT}}/pipeline.py: The following tracked files are missing:\n"
            + "  - {field}\n\nThese files are tracked by Pivot but don't exist on disk.",
        ),
    )
)
