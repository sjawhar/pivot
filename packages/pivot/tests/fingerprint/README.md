# Fingerprint Tests

This directory contains all tests for Pivot's automatic code change detection (fingerprinting) system.

## Suite-wide test isolation

The autouse `reads_closed` fixture in `tests/conftest.py` checks every row of the Pivot suite
for settle reads left open. A leaked read fails the row at teardown. The fixture clears its
read state and removes its root handler so no later row inherits it.

## Test Files

Source-backed temporary-module fixtures run through Pivot's recording loader before execution,
including fresh-process property checks. Pre-recorder, unknown-source and synthetic-code
controls stay unrecorded; the test-package bootstrap does not authorize temporary projects.

- **`test_fingerprint.py`** - Unit tests for fingerprinting functions
- **`test_integration.py`** - End-to-end tests with real Python files on disk
- **`test_change_detection.py`** - Comprehensive change detection behavior tests
- **`test_shared_key_refusal.py`** - Conflicting value observations under one manifest key:
  defaults, constants, partial arguments, schemas, library callables and explicit absences;
  conflicts inside one node and across nodes; equal-observation controls; collected and
  downgraded refusals; object definitions, reach paths and advice; manifest-cache schema
  invalidation and cold/warm AST-hash consistency. Includes module and bound-method holders.
- **`test_nested_code_globals.py`** - The globals of code nested in a stage (a generator expression, a lambda, a nested function or class body, an annotation scope) are only the names its instructions read as globals: an attribute named like a module-level stage or value adds no edge or refusal and no manifest change, walked, through the manifest cache and through `pivot status`; a name only assigned or deleted is not recorded; a genuine read is recorded by value, refused, or reaches the stage wrapper it names
- **`test_deep_class_walk_cost.py`** - Shared ancestor/source reads, in-pass symlink changes,
  and class-origin classification for executable descriptors, builtin-container subclasses and
  member types whose bases change. The classifier has no negative per-type cache.
- **`test_class_namespace_snapshot.py`** - A write to a class's namespace forced by a trace hook
  inside each of the six loops that iterate one: a pickle in another thread that writes
  `__slotnames__` (a member walk, the instance layout, the user-class check of a class whose
  `__module__` names a library), a read of `__annotations__` in the same or another thread (a
  member walk, that user-class check, the fields of a built-in exception), and an entry a copy
  adds or a `delattr` removes (a loader's members, a class's identity). No write fails the walk:
  a pickle or a read of `__annotations__` leaves the manifest as it was. Each
  loop reads one snapshot, not one shared snapshot for the whole fingerprint.
  The empty `__annotations__` dict CPython writes on the
  first read of `cls.__annotations__` leaves the manifest of a `<locals>` class held in a value
  and of a class with no source unchanged; an assigned annotation and an edit to it, a new
  attribute or method, and a `dict` subclass under `__annotations__`, empty or not, still change
  it, and a class with no source that holds a lock is still refused after a copy and that read.
  The `__slotnames__` list a copy writes leaves such a manifest unchanged too where it is the
  canonical list `copyreg._slotnames` computes from the `__slots__` on the class's MRO (no
  `__slots__`, a private slot on a slotted base, a class named all underscores, `__slots__` given
  as a `str`, a `dict` or a `frozenset`, `__slots__` naming `__weakref__` and `__dict__`, a class
  with no source with and without `__slots__`). A list copyreg does not compute (a repeated or
  reordered slot, a slot name of a `str` subclass whose `__eq__` says it equals any name), and any
  list of a class whose canonical list Pivot cannot compute without running its code (a
  metaclass holding a `__name__` property, a `__setattr__` or a `__slotnames__` property; a `str`
  subclass as the class's `__name__`; a `tuple` subclass as `__slots__`; a `str` subclass key in
  the namespace), still change it, with none of those hooks, the name's `lstrip`, the key's or
  the slot name's `__eq__` run, and a class with no source that holds a lock under
  `__slotnames__` is refused.
- **`test_pydantic_defaults.py`** - Tests for Pydantic default data tracking
- **`test_functools.py`** - Tests for `functools.partial` and `functools.wraps` handling
- **`test_callback_vulnerabilities.py`** - Tests documenting callback detection edge cases
- **`test_determinism.py`** - Cross-process fingerprint stability tests (builtins, default_factory)
- **`test_safe_fingerprinting.py`** - Tests for safe fingerprinting error guards (dynamic name access, unsafe fingerprinting and the run cache)
- **`test_deep_input_refusals.py`** - Named non-downgradable refusals for deeply nested type hints, Pydantic model schemas (including nested model chains and `json_schema_extra` past pydantic's 255 serialization limit), model field annotations, and function/class/default-factory AST sources (direct API and `pivot status --json`, multi-refusal collection, pass-memo and AST-cache non-caching, manifest-cache replay misses), plus cache-miss/skip fallbacks for deeply nested stored `sm:` manifest JSON rows and Row 9 accepted-depth controls
- **`test_depth_bound.py`** - A recursion bound reached, at the caller's depth, inside a handler of the fingerprint path that catches every error (a worker's module spec, the held modules a worker would import from elsewhere, a module spec found without import, the `core.unsafe_fingerprinting` setting and the composition, building, merge and validation of the config files it is read from, the by-name mark, the state directory and database the caches use, and the manifest and AST hash cache reads) is met again at a fixed depth, not answered with the handler's fallback
- **`test_literal_defaults.py`** - Literal default arguments: a default whose live value no longer equals its literal with the same types (assigned after load, or mutated by its own function) is recorded by value; one that still equals it records nothing
- **`test_registry_default_values.py`** - A retained pipeline's fingerprint memo checks only the
  defaults the computation read, including reached helpers, loader methods and successful
  persistent manifest-cache hits, and the names of all the defaults of each function it listed,
  the empty set included. A first default that a required positional or keyword-only parameter
  gains, alone or beside an unchanged default, computes again from a walked memo, from a
  persistent hit inside one `fingerprint_pass()` (whose stored entry is refused too) and from
  the memo `Pipeline.include` copied; so does each step of removing a default and restoring it.
  A stored row of the unreleased schema 46, which lists no default names, misses after the bump
  to 47. Exact scalars compare by type and value; a default equal to its source literal when
  memoized compares with an independent literal snapshot; every other valid default compares by
  identity, keeping the memo until reassignment. A second in-place change to an already
  form-recorded object is an accepted retained-`Pipeline` limit. The check enumerates and indexes
  each function's defaults once, requires exact `str` parameter names and exact defaults
  containers, and runs no code of their names, values or containers. A `@no_fingerprint` stage
  reads no default, so it keeps its memo when it or its helper gains a default, also through a
  defaults container whose methods run code. Identity expectations retain the actual objects,
  which can themselves hold code, for the memo's lifetime; function ownership remains weak.
  Other captured module or closure state is not checked.
- **`test_literal_comparison_work.py`** - The work of a retained pipeline's memo check when it
  compares a default with the snapshot of its source literal (`fingerprint.equals_literal`),
  counted as the frames the comparison enters, before the computation after a miss starts; no
  timing. A replacement whose members are wider or deeper than the literal's (tuples sharing
  their children) is rejected with the same work at every size, within an allowance computed
  from the literal alone: a set, alone or inside a literal list or tuple, is the regression; a
  set replaced by a frozenset, a dict's tuple keys, a tuple and a list are controls. A set of
  another size is rejected before any member is read. A set, an empty set or a dict with tuple
  keys equal to its literal keeps the memo after a comparison that reads every literal node; a
  set `==` to its literal with a `bool`, a `float` or a user object in place of an `int` member
  is rejected running no code of the helper's module; a named frozenset default is checked by
  identity and never compared, also when the walk after the miss refuses its tuples; and
  `equals_literal` reads no frozenset's members.
- **`test_fingerprint_gaps.py`** - CLI regressions for callable class members, dynamic-import spellings, and body imports
- **`test_no_fingerprint.py`** - Worker skip/re-run behavior for `@no_fingerprint()` stages
  (file-level hashing); a missing code file takes one failed disk computation, and a retained
  session refreshes a code file's changed resolution once and reuses the new fingerprint.
- **`../cli/test_code_file_resolution.py`** - Declared-file module lookups follow a prediction's
  view: removing a link can expose an unreadable module under `..`, or leave no module and no
  file; both controls keep the link outside the removed output.
- **`../cli/test_unsafe_fallback_fingerprint.py`** - A fingerprint computed through the
  prediction's view supplies its own unsafe flag to the run-cache decision; a safe loader is
  the control.
- **`test_fingerprint_view_reads.py`** - Each workspace read of a stage's fingerprint goes
  through its scope's view: a module file or package a restore leaves is located (walk and
  worker alike), one the run removes is not, a view that touches no entry of the module answers
  as the disk; a function's file reached through a removed link is named by the link; whether a
  code object's file name names a file, for user source and for a sourceless function's form;
  a view's answer stays in its stage computation inside one pass; a memo asks its reads again on
  the disk and through a view, a failed fingerprint keeps its reads, and a view's manifest queues
  no row, nor its function hash reads or queues an AST-hash row. A lookup through a view (a
  package and a search path entry the view restores, a name found nowhere) leaves
  `sys.path_importer_cache` as it found it; a run write (`run_writes.disk_written`) drops what a
  lookup kept of a missing directory, and a memo entry made before a run removal is asked again,
  so `until_current` returns after one attempt; a read an unnoted write keeps changing ends
  `until_current` with an error naming it. A tracked restore, a stage's directory output
  restored where none stood and a single-file output renamed into place each make the run's next
  lookup in the same pass see what they wrote. A loaded namespace package has through a view the
  portions the run computes after its write, and a held one is compared by them in the
  worker-import check where a removal touches a portion, with a control where none does; a
  dotted name under namespace packages this process never imported is found in its portions,
  and one inside a zip archive by zipimport's portion, on the disk and through a view; a held
  namespace package whose portions the writes all remove keeps those it holds, as the run's
  `_NamespacePath` keeps them, with no read of the disk. setuptools' editable finder is read from
  its table through the view (a restored module or package, a removed module), one whose table
  is not recognised is asked as it is, two recognised ones are asked in `sys.meta_path` order by
  the parent's lookup, the first one's None falling through to the second, and its namespace
  finder's relative placeholder entry is kept as `sys.path` holds it, so the worker lookup finds
  a module under a nested namespace. A manifest-cache row whose recorded user-module lookup
  answers otherwise when reused misses. Only Python's filesystem finder reads a directory
  through a view, with its own suffixes (a `.nbpy` hook; a suffix added after import), while a
  third-party hook's finder and a subclass with its own `find_spec` are asked as they are; a zip
  archive a restore leaves is read from its cache object, one a removal deletes has no finder,
  and a search path entry a restore turns into the other kind (zip archive and directory) is read
  as that kind by the parent (`ZK1`, `ZK2`, control `ZK0`) and by a child's installed overlay
  (`ZK1C`, `ZK2C`), each with a control. Code-file reads used by function classification,
  sourceless-function hashing and fingerprint reuse stay inside their view: a view computation
  and a disk computation give their own hash and user-code verdict in either order, and the
  registry recomputes after the run restores the file. A user-module lookup is memoized once per
  fingerprint pass and asked again after a run write; evidence reused inside that pass takes the
  pass's answer until then. A path-entry spec without a loader follows Python's rule: no search
  locations raises `ImportError`, while an empty location list lets the search continue. A
  relative search path entry is looked up through a view by a finder made in the current working
  directory, as a new worker makes it, not by the one `sys.path_importer_cache` holds from
  another directory.
  Nested held namespace packages recompute their portions over the parent's path (`VN2`); a
  regular parent that extends its `__path__` uses that path rather than its spec's directories
  (`VN3`). Restored or removed parent initializers, and directories `pkgutil.extend_path` scans,
  affect the worker check and its confirming interpreter: the interpreter runs the supplied
  restored initializer bytes, skips a removed initializer, and reports unreadable bytes as an
  unknown origin. Those parent-initializer reads also invalidate fingerprint reuse when they
  change. A worker's startup path hook that makes an entry's finder load only `.custom` files
  leaves a restored `__init__.py` there untried, so the confirming interpreter, which looks the
  package up with that finder's own suffixes, refuses the stage; with the default finder it runs
  the restored `__init__.py` and refuses nothing. A submodule uses a held parent's `__path__` only
  when the lookup finds that parent's own file. Held-namespace lookups leave zipimport's directory
  cache unchanged. An archive a download publishes, including one inside a restored directory, is
  read in memory from the downloaded bytes with zipimport's member and bytecode precedence;
  missing downloads, failed reads and invalid archives find no module and write no cache object.
  A worker's module lookup a memo keeps holds after a note of the run's writes by the facts its
  lookup read: a write between two stages that changes its answer (a file that shadows a module,
  a file added to a listed directory, a file removed, a file replaced by a directory, a namespace
  portion added, a search path link retargeted, an archive rewritten with other members or turned
  into a directory) or an import system change (a search path entry, a `sys.meta_path` finder, an
  entry's held finder) gives the later stage the answer a lookup made anew gives; a lookup that
  asked a finder or hook as it is (one first on `sys.meta_path`, one asked where Python's own
  finds nothing, as six's is, a third-party path hook, zipimport reading an archive's members) is
  made again in full, and so is one through setuptools' editable table naming a path relative to
  the working directory, which no fact names (the path as setuptools writes it, the control,
  holds by its facts); a deep copy of a lookup's facts, as a copied registry makes, keeps the
  finders they name by identity, so it answers as those facts read again do; after a note that
  changed nothing a project like the benchmark's, with
  `_distutils_hack`'s or `_virtualenv`'s finder first on `sys.meta_path`, makes no worker lookup
  again (check mode off: `fact_check.on = False`); a name added to `_virtualenv`'s table between
  two settles makes its lookup again; and a subclass of `_virtualenv`'s finder, an instance with
  a `find_spec` of its own or a table that is no tuple is asked as it is, with the finder as it
  ships as the control. The file runs in check mode (the `fact_check` fixture of
  `../conftest.py`, which wraps `fingerprint._facts_hold` for each test that requests it), as the
  other import test files do (`test_worker_imports.py`, `test_fingerprint_gaps.py`,
  `test_confirmed_parent_lookups.py`, `../cli/test_body_import_restored.py`,
  `../cli/test_hidden_dependency_predictions.py`,
  `../integration/test_project_module_hides_dependency.py`, `../execution/test_admission.py`):
  each lookup a memo takes by its facts is also made in full and compared. Each file has a test
  that asserts at least one such comparison: a settle made again after a note that changed
  nothing (the `settled_around_a_note` fixture; in this file, a worker lookup made again so, and
  in `test_confirmed_parent_lookups.py`, a held module's check made again so), since most of
  their tests run Pivot in a process of their own, where check mode is off, or take no lookup by
  its facts.
- **`test_confirmed_parent_lookups.py`** - Real confirming interpreters and the real confirmation
  cache compare a prediction with the disk after the run's writes and with a fresh disk check:
  a restored namespace portion, a parent initializer edited at the same path, simultaneous
  initializer and portion restores, a `.pkg` file restored alone, removal of the first of two
  extending initializers, an extending initializer restored into a namespace parent, and relative
  or absolute search entries containing `.` components. Plain-initializer and ordinary-path
  controls keep each refusal tied to the parent's import result. A confirming child whose
  sitecustomize installs a `.custom`-only `FileFinder` or a non-`FileFinder` hook keeps that
  finder's answer (default-finder control), and the stage is allowed where that finder finds the
  held module and refused with the default finder (`CPH1`, `CPH0`). A kept confirmation whose
  child imported from an untouched zip archive, through zipimport's own loader, is reused only
  while the archive's bytes replay the same; new bytes of a member and an added member each
  change them. A restored extension module and a restored source file (`FX1`, `FX0`) each
  take one confirming interpreter, its reads and the parent's giving one answer. So does a file
  the interpreter reads to import a package, checked out as a symlink to its object, which the
  cache holds, compared with a confirmation on the disk the run leaves: the package's
  `__init__` (`LS`, with a copy checkout as the control), a `.pkg` file (`LP`), an archive on the
  search path (`LZ`), and the package's directory as one link to the cache's whole tree (`LT`).
  The session's first check scans every held module through its own view, so the check of a
  stage covering a module only that view moves takes the first check's confirmation, starting
  no interpreter of its own.
- **`../test_view_finder.py`** - The parent's side of a child that imports through the run's earlier
  writes: an object only a download publishes, linked under an extension module's name and under
  another name from a shallower restore, is an extension under either (one-name control); an
  extension linked to an object that stands gets no private copy; a child whose asks cannot be
  served (its second pipe or the serve's thread refused) gives no report, with why, and leaves no
  descriptor open; a search path archive, one a restore leaves or one the run's writes leave
  untouched, which Pivot's own loader reads through a prediction's view, keeps its bytes fact's
  digest across stage scopes, not its bytes, and later lookups through that view keep its directory
  and read only the members they select (a 16 MiB archive retains, and peaks at, under 1 MiB); and
  the fact of an entry's finder answers alike before and after the process holds the finder its path
  hooks make (a held finder no hook makes, loading bytecode alone, is the control). A held
  zipimporter's lookup reads no directory through Pivot's table; a later one, with no finder held,
  reads that table once and gives Pivot's own loader, as every parent lookup through the path hooks
  does where the program replaced no zipimport code on the data path. A lookup of one member of a 16
  MiB untouched archive with 2,000 other members, through the disk or a view, with no observer,
  reads under 1 MiB; with an observer, as the predictions' module lookups make it, it reads the
  archive with Pivot's loader and records the archive's bytes as its bytes fact through the disk,
  or their digest through a view. An observed lookup through the disk of an archive rewritten with
  another length just before or just after it reads the archive's bytes takes the archive's size,
  directory, member and bytes fact from that one read: it finds the module, its source and the bytes
  it records in the archive as that read gave it. Through a view, an observed lookup after an
  unobserved one and a rewrite of the archive records the new file's digest and finds what a new
  worker finds, and a first observed lookup opens the archive through the view as often as an
  unobserved one, and at least once.
- **`../test_view_finder_left_process.py`** - A child whose report comes back once it ended,
  while a process it started keeps copies of the ask pipes open. A release pipe controls that
  process, and EOF on its exit pipe confirms that it ended.
- **`../test_import_origin.py`** - Confirming `vr_nb.y` and `vr_nc.z` in either order reports
  `vr_nc` through `vr_nb`'s unmodelled loader. Importing it from a plain library is the control. A
  name is answered by its own package's import, whichever names its interpreter is asked with: a
  module that a helper both packages import, or `pkgutil.get_data`, loads through such a loader for
  one package notes only that package; a package whose `__init__` extends another package's
  `__path__` leaves that package's module where its own import finds it. A package `LazyLoader`
  defers is judged by the load a worker runs (Python's source loader the control). An `__init__`
  that raises leaves its names unknown whether `LazyLoader` defers it or not, also in the reporter
  run in this process. A refusal whose confirmation could not measure the loader points to that
  loader, and a module read that reaches the recursion bound is read again at a fixed depth. The
  interpreter keeps the first read with no answer its packages' processes name, and a forked copy,
  which forgets every fact first, starts with none; its report names its own read with no answer
  ahead of a package's. Site's startup in this interpreter is covered in
  `test_import_origin_site.py`.
- **`../test_import_origin_site.py`** - Site's startup in the confirming interpreter. A module
  startup imports, a `.pth` file the writes add and an editable finder startup installs are found as
  the run's earlier writes leave the disk; it writes no bytecode where startup turned writes off and
  reads a worker's `sys.flags` from startup on, in a forked copy and in a package group's new
  interpreter; it starts without `PYTHONPATH` and loads its helpers with the working directory off
  its search path (a restored `types.py`, or an `encodings` that raises, in either replaces
  nothing); a startup through an overlay of no writes leaves what a normal one does, a module a
  `.pth` line loads before `sitecustomize` runs included, and holds no module of the working
  directory's that a normal start lacks. A note made on a thread is judged by the code that thread
  runs (a startup thread through `threading`, `_thread` alone or from such a thread: startup's; a
  thread or an executor task of the package's: the package's), and by the frames its stack shows.
  A thread running only C code, or one whose target is `importlib.import_module`, which the
  confirming program imported before startup and startup did not, counts as the package's, as in
  a probe child; one running the `sitecustomize`'s function counts as startup's. A startup thread
  whose target is `importlib.import_module`, where startup imports `importlib.abc`, counts as the
  package's in the confirming interpreter, where a probe child drops it: the gap the docs state.
  It marks only modules `site.main()` added as startup's, as does the reporter that imports each
  package itself (`HERE`).
- **`../test_run_site.py`** - Site's startup run through the overlay in a plain `-S` child
  (`restored_load.run_site`). Startup's path checks, `.pth` stat results (flags included, and the
  flags a restore leaves, the same in Pivot and a child) and site directories answer as `os` does;
  `.pth` import lines run as in a normal start (setuptools' `-nspkg.pth` line, `open(p, 'rb')`,
  `open(p, 'r')`, `exec(code, ns)`, a nested exec), in the venv's own site-packages and under an
  interpreter with no venv; an editable finder startup installs is patched before each lookup
  startup makes, through `importlib` too (`import_module` in a later `.pth` line or in the
  `sitecustomize` that installed it with no path entry to list first, `EntryPoint.load`,
  `util.find_spec`, `resources.files`, and `util.find_spec` where the child held `importlib.util`
  from before startup, as the confirming interpreter does), and before the start's own imports after
  startup, where the `sitecustomize` installed it as its last act; the entries `PYTHONPATH` adds are
  given as CPython's own start makes them (a leading `..` kept, a leading `./` dropped, an empty
  entry, an absolute entry normalized); `addpackage` takes keywords; `pyvenv.cfg` is read through
  the overlay and recorded; and `sys.flags` is a worker's, of the real type. The child runs the
  product's own start (`view_finder.RUN_FILE`, `restored_load.start_path_off`,
  `restored_load.start_imports`).
- **`../test_import_origin_processes.py`** - The processes the confirming interpreter starts. A
  package whose `__init__` starts a thread gives the same answers: with one thread after startup
  each package is imported in a forked copy, and with a thread startup left running, or threads it
  cannot count, in a new interpreter started in a worker's environment (its hash seed too). A
  package whose import calls `sys.exit(3)` or `sys.exit(0)` leaves its own names unknown, and one
  that leaves a thread running gets its files, alone, first or last, on either path; so does a later
  check that asks the thread's package alone. A process a package's import starts ends once the
  package's process has given its report or ended, or at its deadline, which Pivot sets; a package
  that forks is answered once its own process ends. A package ended at its deadline, or left no
  time, gives no answer: the check places its names by this process's lookup and refuses where that
  differs, naming why it could not confirm. A package whose process cannot start (a fork, a spawn or
  a pipe refused, the second of two made together included) gives no answer either and leaves no
  descriptor open, the relay's pipes included; an interrupt as a copy or a new interpreter starts,
  before its pid is bound, kills and reaps it, and the block that holds the interrupt back sets only
  its own handler and leaves it after the block, where the handler before it was not set from
  Python. The forking, no-time, slow-startup, lazy and deadline rows compare a prediction's answers
  with the run's. A module startup left deferred is answered without running its body. A package
  whose import gave no report is asked again at the next check, and gets its file origin once fixed.
  The relay of those processes' asks is in `test_import_origin_relay.py`.
- **`../test_import_origin_relay.py`** - The relay of the asks for an object's bytes that the
  confirming interpreter's processes make, and Pivot's reads of those objects. After a package that
  gave no report, a restored file a later package reads is read as the run reads it, alone, first or
  last. A package that asks for a restored file and ends before the answer comes leaves a later
  package's ask answered with that package's own file, and a startup thread of the confirming
  interpreter that asks once Pivot has started reading the ended ask's object gets its own answer
  and the report is kept; an answer slow to come holds no later package's ask past its deadline and
  leaves no process running; a restored file larger than a pipe holds is read whole; a relayed ask
  is answered within its package's time while a thread of the confirming interpreter waits for an
  object slower than that time, and so is a package's import where that thread runs in the
  confirming interpreter alone. A confirming interpreter whose own read outlasts the time its report
  is due gives no answer by that time, naming that read once, whatever site or the thread did with
  the error. Cases cover a restored `sitecustomize`, a `.pth` line's module, a module the
  `sitecustomize` imports after moving standard error to `/dev/null`, closing it or writing part of
  a line there, and a module a startup thread imports after startup, one that catches the error or a
  daemon thread; each such interpreter is held only until its report is due. A read that ends within
  that time gives the run's answer. A package's own process, a forked copy or a new interpreter,
  whose ask for a restored file a program's signal handler cuts short, names that read in its
  report, so the confirmation gives no answer where it would give the answer of an import without
  that file. A package's process whose `__init__` has a thread import a restored file Pivot is slow
  to give, waits 1 s for it and goes on without it, waits for that thread's ask, as the confirming
  interpreter does for its own, until Pivot ends the package's import at its deadline: the module
  gets no answer and Pivot's lookup places it, where the report would give the answer of an import
  without that file. A process a package's import forks without exec takes no answer meant for that
  import, and a new interpreter holds none of Pivot's ask pipes.
- **`../remote/test_s3_object_reads.py`** - Pivot's S3 requests, each run on the process's one loop
  of them: two calls of one remote from two event loops (two object reads, or a size read and a row
  read) that meet a refresh of credentials at once both end, the remote's credentials resolved once;
  the profile's `credential_process` runs once for a command's S3 calls, whether object reads asked
  on many threads, a row read before them, calls made under a running loop, a push repairing a row
  or a dry run reading a listing; a read or download waiting for its object, a download waiting for
  another process's lock on its cache prefix, or an upload waiting for its file's read, holds up no
  read of another object; a listing longer than one hand-over gives every hash in order; in a forked
  child after a row read, calls run on a loop of the child's own and resolve credentials once; four
  concurrent first calls must all open their clients and resolve credentials once, including MFA
  over a source `credential_process` (without the opening lock that case fails with
  `InfiniteLoopConfigError`, so it is not a control); a listing's consumer cancelled during a
  hand-over ends cancelled, the listing closed; a cancelled download ends, its staged file removed,
  before its caller's cancellation goes on; each method that opens a client raises off the loop of
  S3 requests without its decorator and runs with it; a download cancelled while it waits for its
  cache prefix's lock leaves no staged file and no hold of the lock; a download cancelled mid-write
  finishes its write before its file is closed; a listing's client opened off the loop of S3
  requests raises, so a listing run on the caller's loop fails; a listing whose loop of S3 requests
  ends under it fails its caller within 5 s with the `RemoteError` of S3 requests that ended, its
  listing closed, not with a `CancelledError`; a run's row read stopped while its work runs, whose
  work fails as it is cancelled, ends `RunStopped` within 5 s with that error taken, so asyncio logs
  no unretrieved exception; each client-opening `S3Remote` method opens its client on the loop of
  S3 requests' own thread (`pivot-s3`) and raises nothing; and a remote's botocore session, given
  Pivot's prompter (`s3_loop.prompt_through_pivot`), asks its profile's MFA code through
  `getpass.getpass` as it stands when asked, never botocore's own, and a profile that asks none
  resolves its keys asking nothing.
- **`../remote/moto_remote.py`** - What the S3 files of `tests/remote/` share: an S3 remote on moto,
  the AWS profiles it reads (one asks an MFA code), a one-stage project that names it, and calls
  whose `RemoteError` is dropped.
- **`../remote/test_mfa_commands.py`** - Commands at an S3 remote whose profile asks an MFA code: a
  code `getpass` cannot read (no terminal, stdin at its end) is a row miss naming `EOFError` in
  `pivot status`, the dry run, `stage_decisions` and `pivot repro`; `repro`'s stderr holds before
  the prompt only the pipeline found and getpass's echo warning, and after it the one miss line (and
  the human form's summary); `status` and the dry run log the S3 client's endpoint before the
  prompt, as `main` does (compared with the lines botocore logs in the test's own process, not a
  copy of their text), and show the failed refresh's warning without the loop check's traceback; one
  Ctrl-C at the first of two settles' prompts ends `pivot repro` with no other prompt and nothing on
  stderr after it.
- **`../remote/test_library_logs.py`** - A settle read's block in a program's own process. Two
  settle reads at once each keep their own WARNING's line, though one read's block ends while a
  handler ahead of the read's own handles the other's record. A program that set up no logging keeps
  its last resort, Python's or one it put in place, printing every record but a read's library
  records, Pivot's own inside the read included, and Pivot's and a library's records logged with no
  read open, before a read and once it ended. A library record that its logger's filter drops, or
  whose logger does not propagate, gives the stage no line; the last resort prints the second, as
  outside a read. A record made with `logging.makeLogRecord` inside a read raises nothing; a record
  a program makes and hands to a logger while a read is open, outside its block (the nearest logger
  above a name no logger has, the root, or a logger its name does not give), reaches the last resort
  exactly where Python's own handling does. A record named by no logger that a program hands
  straight to the reads' handler is walked from the nearest logger above its name, else the root, so
  a handler there keeps the last resort from printing it. A read's line carries Python's traceback
  of a library record, and a handler of the program's own, ahead of the read's handler or after it,
  writes the traceback its own formatter gives. With `logging.lastResort` None, a record no handler
  takes while a read is open gives Python's one warning that no handler could be found, naming the
  logger the record was handed to. A program that hands records to another thread through a
  `QueueHandler` filtered with `library_logs.shown` keeps a read's library records from the handler
  behind its `QueueListener`. A program in its own process that, between two reads, replaces the
  record factory, puts back the factory it saved, or takes every handler off the root leaves the
  second read's capture on. The last read to end takes the reads' handler off the root. With two
  reads overlapping, a WARNING logged after the first ended still gives the second its line, and the
  root then holds the program's handlers alone; a read that opens while another is open puts back
  the handler a program took off. A handler the program adds during a read, or a list of handlers it
  puts in place, stays after the read. `logging.basicConfig` after a read ended sets up the
  program's handler, also after a read whose block raised as it opened or as it ended. A record
  another thread logs as a read ends still reaches each root handler. A read's start and end wait
  while another thread holds logging's module lock. `logging.config.dictConfig` run while the reads'
  handler handles another thread's record ends (a program in its own process).
- **`../remote/test_library_logs_cli.py`** - A settle read's block while the program runs Pivot's
  CLI in its own process. The CLI keeps the lines of an embedder's open read, and leaves no reads'
  handler once that read ended. A library record another thread is handling as the CLI sets up its
  logging, whether the root's list shrinks or grows, gives the read one line; so does a record
  logged by a read opened inside the CLI, which walks the list that read gave the root as the CLI
  sets up; a record whose walk of the root's list began before the CLI ran reaches each handler
  after the one it paused in; and a read ending just as the CLI starts or sets up its logging leaves
  a walk under way its list; once the program removes its own and the CLI's handlers, plain
  `logging.basicConfig` sets up a handler, with no reads' handler left to prevent it. The CLI
  changes no handler list in place, gives the root back its own list where nothing changed and a new
  one otherwise, and keeps the reads' handler in its place, so a program's redacting handler after
  it does not redact the read's line. A handler the program adds to a logger during the CLI goes on
  the list the CLI gave that logger as it started, so a walk of that logger's list begun before the
  CLI does not reach it, and the logger holds its own list again afterwards. The CLI's put-back of
  the root's handlers waits while another thread holds logging's module lock; a logger first made
  during the CLI is emptied with a new list, so a record another thread is handling through it still
  reaches each of its handlers; and a start interrupted before it reached a logger leaves that
  logger its own list. A record the CLI's own dispatcher hands the reads' handler is walked from the
  logger it was handed to.
- **`../remote/test_run_library_logs.py`** - A run's settle read shows no library record on the
  CLI's stderr at any level, `--verbose` too, and keeps a library WARNING for the stage's output; a
  restoring `pivot repro` prints no library line its rerun does not; through a credential process
  whose advisory refresh fails once, the installed CLI shows the WARNING as `main` does (streamed
  with `--show-output`, under a stage that ran, never under a restored stage or in a JSON event),
  and INFO records on no stream; with `--verbose`, a restoring `pivot repro`, plain or with
  `--show-output`, prints the lines `main` prints: the libraries' DEBUG lines of opening the remote
  as the command starts and none of the row read, whose credential providers, the IMDS endpoint
  among them, are built as its client opens. A library record whose message cannot take its
  arguments gives the stage no line and raises into no read, so `pivot repro` runs the stage with
  the outcome and reason `pivot status` gives it, and `pivot repro --show-output` streams under the
  stage the line of the WARNING that formats, and none of the other.
- **`../remote/test_s3_loop.py`** - The process's one loop of S3 requests and where their MFA
  prompts show: a child forked while a parent request holds its remote's client lock opens its own
  client before the parent lets that lock go; the end of the process waits for no stuck request, and
  a request that held the loop past that wait is cancelled once it lets go, the loop closed, so none
  is left pending, and each such request fails its caller with the `RemoteError` of S3 requests that
  ended; a request with no loop to run on (its thread refused, or after the process ended) is a
  `RemoteError` that names which, and leaves no descriptor open and no coroutine unawaited, and
  after a refused thread a later request runs, after the end it fails alike. An assume-role
  profile's MFA prompt never shows on the loop of S3 requests; where it shows depends on what waits
  for the request. Work `reads.run_async` hands to its pool thread from a coroutine under
  `asyncio.run` on the main thread shows its prompt on the main thread: a code runs the read, and
  two Ctrl-Cs end it with echo restored, leaving no pool thread and letting a later request prompt.
  A stage helper's read under `asyncio.run`, with the worker's SIGINT handler, ends its prompt at
  the first Ctrl-C with echo restored. A run's settle thread under `prompts.on_the_main_loop` reads
  its prompt at the terminal (fixture `terminal`) on a prompt thread of its own, the thread that
  opens `/dev/tty`: a code runs the read; one or two Ctrl-Cs at the main thread end the prompt, the
  terminal's ECHO flag off at the press and on after, cancel the run as a Ctrl-C at no prompt does,
  leave the program's handler restored and let a later request prompt; two settle threads that need
  one remote's code share one prompt, typed once both reads were asked, and both reads finish. Two
  settles on remotes of their own ask their codes in turn, and one Ctrl-C at the first prompt,
  pressed once both reads were asked, shows no second one; a prompt queued as the run's stop is set
  never opens the terminal; a row read stopped while its prompt shows, on a run's prompt thread with
  no terminal (where `getpass` reads it) or a waiting thread, drops the code that prompt gives and
  logs nothing; a prompt that fails on its own (EOF, a refused code), read with no terminal, is
  still logged as a failed refresh. A failed session renewal leaves the request the failure of its
  own prompt, and a request the API form's work makes after its waiter's second Ctrl-C fails,
  logging nothing. A Ctrl-C at the prompt of a loop the program runs itself (`run_until_complete`,
  which no runner cancels) fails the request's answer there, so a later request runs; a Ctrl-C that
  lands after a main-thread prompt returned its code, for a request a waiting thread made, ends the
  call and the thread that read within 10 s; a run's settle prompt reads on a prompt thread that no
  interrupt reaches, so it has no such case. Each MFA interrupt row bounds the S3 side's wait for an
  answer to 10 s (`pseudo_terminal.answers_bounded`), so an answer an interrupt left unsettled fails
  the row with that cause instead of hanging the test process. A failed initial credential
  resolution renews the session before the remote's opening lock releases, so a later or
  already-queued request shows its own prompt and runs: a prompt that ends at EOF (no controlling
  terminal, stdin at EOF) or raises `OSError`, a code STS refuses, a second Ctrl-C under
  `asyncio.run` on the main thread (the first cancels the main task while the prompt keeps reading;
  the second ends it, the S3 side failing with no failed refresh logged), a prompt given up before
  it shows (its request waits for the client lock until the asking loop closed), a request cancelled
  while its prompt is queued, and one cancelled while its prompt shows, its code given to an STS
  that answers only after the cancel. A failed initial resolution is a client-opening
  `RemoteConnectionError`; a cancelled caller still ends cancelled, with no task left or unclaimed
  outcome exception. A prompt whose code STS takes keeps the session, and a later request uses it
  unasked. The queued-client rows hold the first refresh until the second client asks for the
  opening lock, then let the first fail, before the second signs: both a prompt given up before it
  showed and a refused code leave the second request able to prompt and run. An interrupt that lands
  as the prompt returns its code, before the code reaches the request, leaves neither the asking
  thread nor the loop of S3 requests waiting, and the remote asks again. A botocore assume-role
  provider whose prompter attribute was renamed opens the remote but fails each of its requests with
  the `RemoteConnectionError` naming the missing `_prompter`, where its profile asks an MFA code
  (its role's, or that of the role it assumes its own from), instead of prompting on the S3 thread;
  a request of a remote whose profile asks none runs. Each MFA row that says a Ctrl-C restores echo
  reads the terminal's own ECHO flag at a pseudo-terminal (fixture `terminal`, which
  `tests/remote/conftest.py` takes from `pseudo_terminal`), whose user presses Ctrl-C as a SIGINT to
  the main thread, at each press and after the last: off while the prompt reads, on once the Ctrl-C
  ended it. Where a botocore keeps no `_prompter`, an error from the opened remote's request is the
  row's outcome, named by type and text, so the row fails at its assertion naming it. No row of
  `tests/remote/` reads the terminal of the process that runs it: `/dev/tty` does not open and stdin
  is at the end of its input (`conftest._no_terminal`, `pseudo_terminal.without_terminal`), under
  `pytest -s` too, so where Pivot's prompter is not the one asked, botocore's own `getpass` reads no
  developer's terminal, and a row's `getpass` stand-in is asked rather than stdin's terminal read;
  the `terminal` fixture's pseudo-terminal is `/dev/tty` for a row that asks for it.
- **`../remote/test_prompts.py`** - A run's settle prompts (`prompts.on_the_main_loop`), at a
  pseudo-terminal that stands for `/dev/tty`: a code typed is the answer, and the terminal shows
  what `getpass` shows for the same prompt and code (the prompt, then the end of the line), echo on
  after; Ctrl-D fails the answer with `getpass`'s own `EOFError`, not as a stop, leaving the prompt
  alone on the terminal with echo on; while a prompt reads, the run's loop runs its tasks; two
  settles that ask at once show their prompts one at a time in the order asked, each code answering
  its own prompt; a terminal that takes no output as a prompt shows, its queue full until the
  user reads it, gets the prompt once the user reads, and the code typed after it is the answer,
  as `getpass` waits there; a terminal whose queue fills once the prompt showed holds the end of the
  prompt's line until the user reads, and the code is still the answer; a settle's prompt read at
  `/dev/tty`, or at stdin's terminal opened by its name, closes the descriptor its reader opened
  once a code, the end of input or a Ctrl-C ends the read, echo on; an interrupt that lands as
  the suppressing block around the `/dev/tty` open ends, or during the lookup of the encoding
  used for the prompt, leaves no descriptor open either; one Ctrl-C at the main thread
  while a prompt reads ends it within 5 s with echo on, sets the run's stop, reaches the program's
  own SIGINT handler once (the handler again after the run), and fails that answer and one asked
  behind it as stopped, the second never shown; with no terminal and stdin at EOF the prompt is
  `getpass`'s fallback, with its `GetPassWarning` from where `getpass` warns, its 'Warning: Password
  input may be echoed.' line and the prompt on stderr, and its `EOFError`, each as `getpass` gives
  them. One Ctrl-C landing on the main thread while it holds the lock of the run's stop, as inside
  `stop.set()` or `stop.wait()`, returns from the handler before a SIGALRM 5 s later would end its
  wait, and the program's handler takes it once; once the lock is let go, the prompt ends within 5 s
  with echo on, the run's stop set and the answer failed as stopped. With a stop that takes 0.2 s to
  set, the request finds the stop set once its answer fails after one Ctrl-C. With every descriptor
  of the read numbered 1024 or above, the terminal's and its pipes', a code typed is the answer,
  echo on after, as `getpass` reads it there. A descriptor the read cannot make (EMFILE from
  `os.pipe` on the reader's thread or, for the pipe of Ctrl-Cs, on the loop's, or from `os.dup` on
  the loop's), or a pipe of Ctrl-Cs the loop cannot watch (ENOSPC from `add_reader`), fails the
  answer with that error within 5 s, the run's stop clear, no descriptor left open. Settles that ask
  no code open no descriptor for prompts. With no `/dev/tty` but a terminal on stdin, whether it
  opens by its name or not (no name found, the open refused with EACCES, EMFILE), where Pivot reads
  stdin's own descriptor, and whether `poll` shows the terminal's input or answers `POLLNVAL` for it
  at once, as macOS's does (`_PollOfNoTerminal`): a code is the answer with the prompt and its
  newline on stderr, as `getpass` reads it; a stop of a second prompt, past the reader's first wait,
  ends its read within 5 s with echo on and its reader's thread done, its answer stopped; on stdin's
  own descriptor Ctrl-D fails the answer with `EOFError` as `getpass` does, and one Ctrl-C at the
  main thread ends the read within 5 s with echo on, the run's stop set, the program's handler
  taking it once and the answer stopped; stdin's description is blocking while each prompt reads and
  after, and the terminal's attributes after equal those before. A line typed there is edited as
  Linux's canonical read edits it: erase (with `IUTF8`, a whole UTF-8 character), kill, word erase
  (whose letters past ASCII are Latin-1's from 0xC0 only), literal next, Ctrl-D on text (which hands
  it on) and on an empty line after text, an erase after text handed on, a carriage return, `VEOL`
  and `VEOL2` as the end of line, and with `IEXTEN` off word erase and literal next as text, and a
  NUL where `VEOL` is unset as text the next erase takes. On either stdin route, with stdin's
  description left non-blocking by another program, where `getpass` reading stdin ends with
  `EOFError` before any key, a prediction's prompt (its request read with `reads.run_async`, as
  `pivot status` reads a row, its code asked on the loop of S3 requests as botocore asks it) and a
  run's settle prompt give the same answer for a code typed and for a lone Ctrl-D, each read only
  once the keys were pressed, each showing the same on stderr, with echo on, the description still
  non-blocking and the terminal's attributes as before; a prediction's prompt whose pipe cannot be
  made (EMFILE from `os.pipe`) fails its request with that error and leaves no descriptor on the
  terminal open; where the reader cannot set stdin's terminal's attributes (`termios.error` as it
  turns echo off, or at every change of its attributes), a prediction's prompt falls back to
  `getpass` as a run's settle prompt does, both answered with a `getpass` stand-in's code and the
  terminal's attributes as before; where `/dev/tty` opens and stdin is a terminal of its own, a
  prediction's prompt leaves the read to `getpass` (the stand-in is asked) and the `/dev/tty` opened
  to tell is closed again, and stdin's terminal is not read, a line typed there still waiting and
  its attributes as before; an interrupt that lands as the reader sets the terminal's attributes
  leaves them as they were, echo on; one Ctrl-C at the main thread under Python's own handler ends a
  prediction's prompt there with `KeyboardInterrupt` out of the wait, its answer stopped and echo
  on, as it ended `getpass`'s read. An interrupt as `prompt_for` turns its answer running fails that
  answer as stopped. A second interrupt that lands as `prompt_for` fails the answer of a request
  whose prompt a waiting thread shows (`run_while_waiting`) leaves that answer running; the end of
  the wait fails it as stopped, so the request ends within 5 s and the interrupt goes on. Every wait
  in this file for an answer is bounded to 10 s (`answers_bounded`, which calls
  `pseudo_terminal.answers_bounded`, the bound on `Future.result`), so a route that leaves an answer
  unsettled fails its row with `TimeoutError` in seconds; a prediction's prompt, which reads on the
  main thread with nothing to wake it, is bounded by a SIGALRM at 10 s, so a reader that reads on
  fails its row rather than hanging it. The `terminal` fixture, and the terminal a row puts on
  stdin, end each read still waiting there with the end of input at 30 s and at the row's end
  (`pseudo_terminal.for_a_row`), so a prompt that nothing answers, botocore's own `getpass` on the
  S3 loop's thread included, fails the row instead of hanging it and every later S3 request: on
  gVisor a read of a closed pseudo-terminal never returns.
- **`../remote/test_keys.py`** (the transfer rows) - A download's staging, its writes, its placing
  and its cleanup run on one daemon thread the download starts, outside the event loop's exit-joined
  worker pool; a download whose bytes fail their check while the system refuses every new thread
  fails with the hash mismatch, not the refused thread, and leaves nothing behind; a multipart
  upload's reads run on one daemon thread; a blocking step (`to_its_end`) sees the `ContextVar`
  values its awaiting task set before asking for it, on a thread of its own or on a transfer's one
  thread; and `stream_to_fd` keeps every byte where each write takes only part of what it was given;
  a blocking step given after its transfer ended still runs, on a thread of its own.
- **`../test_held_module_origin.py`** - A module Pivot holds is read where it comes from, as the
  plain module of its file is, through `view_finder.held_origin` and `fingerprint._held_module`: a
  forwarding module, whose `__getattr__` serves its target's `__file__`, by that file; a module
  `LazyLoader` deferred, without running its body in Pivot's process (through `_held_module`, the
  control). Also a module-level `__getattr__` (PEP 562), and a module whose attribute reads raise,
  read by what it holds without stopping the check; each keeps `fix-lib`'s `dist:` key.
- **`../test_restored_records.py`** - The pipes a child asks the parent for an object's bytes on: an
  ask that is no text is answered as failed and the next ask served; a reader takes what the pipe
  holds in one read and keeps the rest for its next read; a pipe that ends mid-answer fails the
  read, and a line cut short is no line. The relay of the asks of the processes a child starts: an
  answer whose asker left is ended, read and dropped, and the next ask gets its own bytes; an ended
  ask holds up no ask for another object; a relayed answer still to come, while the parent still
  reads its object or once it wrote it unread, holds up none of the child's own asks, which go on
  pipes of their own; an answer is given as the parent frames it, an empty one and one over many
  reads included; the relay passes an ask on while the child's own ask is out, and a child's own ask
  is answered while a relayed one is out; a relaying child gives the processes it starts none of the
  parent's pipes, its own or the relay's; and a process the child forked asks the parent for
  nothing. An own ask a program's signal cuts off, before its size line or mid-answer, or whose
  answers end mid-answer, leaves no answer to a later ask, which fails without asking, and is named
  once, by what cut it, in the child's report and on a line of its own on standard error; so is an
  own ask a signal cuts off while another thread's ask holds the pipes. A relay whose parent's pipes
  end (the answers before a size line or mid-answer, or the asks) fails each ask waiting. The ask
  field gives a child each pair of descriptors by its name, and gives a new interpreter a child
  starts the time its asks' answers are due. An own ask whose answer does not come by its bound
  fails then, named once in the report and on standard error, and the next at once; the report waits
  for every own ask still out, one queued behind another (each held by a thread's ask, not by the
  test) included, and not for the line on a standard error nothing reads, and comes by the bound
  while an ask still waits past it to write its line, naming that read. A program's signal handler
  that raises at each point of an own ask where CPython runs a pending handler (a function's start,
  the return of a call into C, a loop's jump back), one point a run, leaves the report due at once,
  and names a read wherever a later ask fails. An own ask cut off by an exception whose message
  holds a line break, or whose `__str__` raises, an `Exception` or a `SystemExit`, is named on one
  line by its type and message, or its type alone, alike in the report and on standard error, and
  the program gets its own exception; a message holding a lone surrogate is named as it reads in the
  report and with the surrogate's escape on standard error. Where the program closed standard error
  the read still fails with its own error and is named in the report; where it left a line there
  unfinished, the line naming the read still starts a line the parent finds. A forked copy that asks
  on pipes of its own (`ask_through`) names only a cut on those pipes, never one made before the
  handoff, and keeps the bound: it waits for a thread's ask still out there and names it. A source
  the run's writes replace with bytes of the same size, at the mtime the cached bytecode beside it
  names: the parent's lookup places the module at the source and reads none of that bytecode. The
  confirming child compiles the restored source. The run's restore removes that bytecode in each
  checkout mode, so a new interpreter compiles the restored source too when it imports the module as
  a worker does. Each control, a source no write changes, loads the bytecode. Where that bytecode
  lies in a `__pycache__` this user cannot search, the run's restore writes the source and fails on
  the bytecode with `EACCES`, and its prediction (`cache.restore_problem`) gives the same error and
  reads the restored source. A source whose name leaves a bytecode name longer than the kernel takes
  restores beside an existing `__pycache__` in the run and a prediction, each checked by its outcome
  even where the restore raises (a 236-byte control), a directory standing at a bytecode path is
  left as it stands, still holding what it held, a prediction reads the bytecode a restore removes
  as the run leaves it in each checkout mode, and a directory restore removes its members' bytecode
  under `sys.pycache_prefix`. An own ask cut off by a program's own `TimeoutError`, which its signal
  handler raises before the ask's bound, is named by that error's type and message, in the report
  and on standard error, not as an answer that did not come in time. A second own ask a signal cuts
  off while another thread's ask holds the pipes leaves the first read cut as the one named, in the
  report and on the one line on standard error. A thread's own ask cut at its bound stops at each
  line of the module's code it runs after the cut, one line a run, while the report is asked for on
  another thread: each time the report names that read, so the ask never stops counting as out
  before its read is kept. A program's signal handler that reads a restored file while the main
  thread's own ask holds the pipes gets that read failed at once, not a wait for pipes its own
  thread holds; the read is named by that cause in the report and on standard error, and the
  interrupted ask then gets its own answer. The report also comes at once, not at the bound, for an
  own ask whose answer ends partway well before its bound while standard error is a full pipe
  nothing reads, naming that read by its error.
- **`../test_object_answers.py`** - Pivot's answers to a child's asks: a read whose thread cannot
  start is answered as failed and logged while other asks are answered; asks again keep one waiting,
  only the ask still due given the bytes once the read ends; the end of a serve waits for no write
  of the serve, needs no thread, and waits for no room a left process took after poll found it: a
  write refused with `EAGAIN` is tried again at the next poll, and its end line reaches the serve
  once the serve reads the asks off; an own ask is answered while nothing reads a relayed answer of
  that object; a child's ask whose remote read raises fails, the error named, and the next ask is
  served; an ask's remote read warns in the context that made the child, held back where it holds
  warnings back; a copy of the child's ask end left open does not hold the parent's block; and an
  interrupt while the block ends the serve still closes its ends and the serve. While a run keeps
  its libraries' records for the stage (`library_logs.kept_for_stage`), a handler that filters as
  the CLI's stderr handler does (`library_logs.shown`) holds back a remote read's library record and
  still shows Pivot's warning that the read failed. A raised read's warning is logged once, under
  `pivot.object_answers`, so a level or handler set for that module applies to it.
- **`test_source_changed_near_start.py`** - A module whose file changed less than 2 s before
  the process started (0.3 s and 1 s), imported with no recorder, is refused with that cause
  named and no import-location fix, both where it was imported before Pivot's recorder and
  where a stage is fingerprinted with no record. One written with no wait before the start (half
  a clock tick after the start Pivot reads), and one saved 0.1 s before the start once the wall
  clock has stepped back (Linux), are said to change just before it or while it runs, with the
  fix of running again; one changed well after the start is said to change after it. A test
  module pytest imported just before the start warns with that cause, a worker is sent it, and
  its refusal outlives the end of an import session.
- **`test_memory_zip_lookup.py`** - A zip archive only a download of the run publishes is looked
  up in memory and answers as CPython's `zipimport` answers for the same bytes in a file: stored,
  deflated and bytecode controls; a member whose CRC is wrong (found); a bzip2 or lzma member,
  also a source a checked hash reads (zipimport's `zlib.error`); data cut short (`OSError`); a
  missing local header (found with no file); a bytecode header cut short, bytecode of no code
  object and source that does not compile (raised); an end record that counts other entries (no
  archive); a name marked UTF-8 that is not (raised). Nothing is written.
- **`../test_restored_archive.py`** - Actual imports through the shared overlay/archive loader,
  paired with disk `zipimport` controls: stored, deflated and wrong-CRC source; sourceless,
  preferred, stale and checked-hash bytecode; regular and namespace package children; bzip2, lzma,
  invalid source, short bytecode and bad-magic failures. Source inspection reads zipimport's sibling
  source when bytecode runs, while `get_code` and execution keep the selected bytecode. A restored
  archive's loader is a `zipimporter`, alike on disk, untouched and restored: a package that tests
  for one lists its templates in the loader's file table and reads one through `get_data`; it finds
  another module of its archive through `find_spec`, with itself as the loader, and loads a third
  through `load_module`. Its `invalidate_caches` drops a child's zipimport directory of that path,
  as the run's loader does. Its file table and member reads match zipimport's at the archive root
  and in a subdirectory, and a loader's resource readers parse the archive once. Loading the child
  helper imports only `sys`. Under a filter on module `zipimport`, `load_module`'s warning raises in
  the run and a prediction alike. A child's lookup in an untouched archive reads no directory of it.
  In a child, a held lookup and then a hooked one read an untouched archive once and read no
  directory through Pivot's table, and a hooked lookup follows the program's own drop of a member
  from zipimport's cache, as the run's import does. A program's replacement of zipimport's code is
  in `test_restored_archive_replacements.py` and `test_restored_archive_member_reads.py`. A relative
  search entry names the archive, a module's file and its loader's prefix relative, as zipimport's
  path hook does, and `get_data` and the resource reader read the restored bytes, not the archive
  that stands before the run. A held finder whose archive cannot be reached finds nothing, and each
  fact a held finder's lookup records gives the same answer when asked again.
- **`../test_restored_archive_replacements.py`** - Program replacements of zipimport's functions
  and loader methods, each import compared with the run's zipimport. Off the data path,
  replacements of the module path, module info, search order, `find_spec`, `invalidate_caches`
  and number reader give the prediction the run's answer. On the data path, replacements of
  `load_module`, the module lookup and `get_data` give the pre-run answer, including
  pass-throughs and replacements that rename, refuse or drop what zipimport finds. A refusing
  path hook makes no finder; a finder held from before the refusal still finds the module.
  Module-path and search-order changes under `load_module` give the run's answer. Lookup counts
  match the run, including a lookup whose own fallback runs after zipimport refuses bytecode.
  Off-path pass-through replacements of `_unpack_uint32`, `_unpack_uint64`, `_get_decompress_func`,
  `_get_mtime_and_size_of_source`, `_normalize_line_endings` and `_compile_source` keep the run's
  answer over changed archive bytes, in a child and Pivot's own process. Warnings match the run
  through two loaders, after the program replaces zipimport's registry or its `_warnings` value,
  and when two loaded modules warn with `stacklevel=2`. A quiet prediction in Pivot's own process
  gives zipimport no warning registry. A replaced `_warnings.warn` hook can refuse the load; a hook
  taking only zipimport's two arguments sees zipimport's `load_module` as its caller. A replaced C
  `_io.open_code` which lets the directory open and refuses the member open runs in both process
  forms as in the run.
- **`../test_restored_archive_member_reads.py`** - zipimport's member reader, directory cache, and
  program code that reads archives. A child's overlay serves zipimport's readers for archives the
  run restores, removes or replaces with directories; an unrelated table entry read from disk reads
  disk bytes. The served member reader has zipimport's name and function attributes, follows each
  read's working directory for relative paths, and is restored when the overlay closes. Data-path
  replacements read the disk's table and bytes in a child and Pivot's own process: pass-throughs of
  `_get_data`, `_io`, `_read_directory`, `zipimporter.__init__`, `_get_files`, `get_filename` and
  `get_resource_reader`; separate member readers made from zipimport's code or run in its namespace;
  and `_get_module_code` and `get_data` replacements that open the file themselves with the loader's
  table. Cases cover changed member lengths, added members and no archive. Late member-reader and
  `_io` replacements cover `load_module` and resource-text reads. A reader held while a prediction
  runs reads restored bytes in a child and disk bytes in Pivot's own process. A prediction's loader
  held from lookup follows later replacements of the member/table readers, `load_module` and module
  lookup, including no code. Rebinding before or after its first read follows the new archive's
  table and resource bytes, including members held only on either side, another restored archive,
  and another spelling of the same restored archive, in both process forms. A finder that returns
  the loader without reading its filename covers rebinding before the namespace is first made. A
  direct member-reader call on another archive keeps its supplied offsets. A late in-place code swap
  reads its signature archive rather than stale copied code. A child's clear, deletion,
  invalidation, copied/invented table and changed-size cache entries give the run's data and direct
  importer-listing answers. A parent's lookup through a restored archive answers from a table of its
  own while program code inside it edits zipimport's directory cache (a deleted or shortened member,
  a deleted directory, a lookup nested inside the edit, another archive, a raised error, a `pkgutil`
  listing): the program's own reads see the disk's tables, and the lookup answers as with no edit.
  The finder handed to program code inside a parent lookup follows its drop and `invalidate_caches`,
  a member reader it puts back (in a child too), a table it has the finder read again while an `_io`
  of its own stands, which reads the restored bytes once zipimport's `_io` is back (in a child too),
  its rebind of the cache name, a padding member it shortens in the finder's table and then reads
  through the finder, which reads that many restored bytes, its rebinding of the finder to an
  untouched archive and a read through it, which reads that archive on the disk, and an in-place
  edit, as the run's does, each read the program makes through the finder compared with the run's
  read, the accepted file-read case apart, the loader's `_toc` unchanged, whether that code replaced
  zipimport's `find_spec` or the import system's `spec_from_loader`; a member reader of the
  program's own that opens the archive reads the disk's member with the disk's table, also once the
  program invalidated the finder or rebound it to another restored archive, so zipimport's code
  reads the table again; afterwards only the keys added during the lookup are removed. An interrupt
  anywhere before a parent lookup runs program code leaves nothing installed, and a parent lookup's
  directory cache that an interrupt leaves on the thread gives way to the next lookup, which reads
  and fills a cache of its own, leaves the one left behind as it was, and leaves no cache behind. Of
  two parent lookups that overlap on two threads, through a restored archive or one the run's writes
  leave untouched, its directory in zipimport's cache in Pivot's process or not, a member the
  program drops through the first one's finder once the second runs is gone for the first and found
  by the second, both asked while both run; and a dropped member, or a rebinding of the finder's
  `prefix` and then its `archive`, during a stage's lookup, by either route, through an overlay
  built over records or by the parent's view (`view_finder.overlay`), with or without an observer of
  its facts, or over writes that leave the archive untouched, its directory in zipimport's cache or
  not, is not seen by the next stage's. Inside a parent lookup through an untouched archive whose
  directory zipimport's cache in Pivot's process holds, a member the program drops, through the
  finder a replaced `ModuleSpec.__init__` is handed or in that cache from a program path hook ahead
  of zipimport's, while another thread's lookup of that member runs, is still found by that lookup,
  as a new worker finds it; and a member's path the program rewrites there in one stage's lookup is
  not the next stage's origin. A finder a stage's lookup hands the program, which the program keeps
  and edits after the lookup or inside a later parent lookup through a plain directory, of a
  restored or an untouched archive, through records or a view, edits no table a later stage's lookup
  reads: the later stage finds `rr_extra` where a new worker finds it in lib.zip as the run's writes
  leave it. A loader held from lookup that the program rebinds to a removed archive fails as the
  run's does. A loader given by a held subclass of zipimport's finder, which no path hook makes,
  reads the restored other.zip once the program rebinds it there, as the run does. In a child,
  `pkgutil.get_importer` of a directory the writes make gives its `FileFinder`, and of one they
  remove gives none; an untouched archive's importer is noted and its bytes recorded; `pkgutil`
  caches the importer it gives for an archive the run creates as the run does;
  `pkgutil.iter_modules` of an archive restored where none stood, or over one zipimport's finder
  holds, or over a directory whose filesystem finder the child holds, lists the restored modules,
  and a value held for the entry stays there, as `pkgutil` leaves it; once `pkgutil.get_importer`
  gave its importer, zipimport's directory cache holds the restored archive's table, as the run's
  zipimporter leaves it; a third-party importer held for the entry is asked as it is. In a child, a
  `None` the program caches for a search path entry, a standing directory or one only the run's
  writes make, makes an import, a lookup through that path, `pkgutil.get_importer` and
  `pkgutil.extend_path` skip the entry, as the run does, also where the child's own import system
  had cached a `None` there before the program called `importlib.invalidate_caches()`; a `None` the
  child's own import system caches at a lookup is not the program's; and a `None` the program caches
  for the working directory makes an import and a lookup through the entry `''` skip it, while
  `pkgutil`, which keys `''` as spelled, finds it, as in the run. While a parent lookup is held,
  another thread's import from the archive, `pkgutil.get_importer` and listing give the answers they
  give with no lookup running, a lookup that runs no program code changes nothing, and two parent
  lookups overlapping on two threads each list their own restored modules and leave zipimport's
  cache object and contents and `pkgutil` as they were, while both lookups run and after. A child's
  overlay sets both zipimport readers back as it closes, and a later lookup reads the disk's archive
  into a plain directory. A loader rebound before its first read to an archive the run also restores
  reads that archive's restored bytes, in both process forms. In a child, `pkgutil`'s importer of a
  restored archive, rebound to another restored archive, reads that archive's restored bytes through
  its resource reader. zipimport's own member reader, given a held loader's restored entry, reads
  the disk's own entry for the member, whether or not the program dropped the archive's cached
  directory. In Pivot's own process, a held zipimport finder that no path hook makes is asked of the
  archive the writes leave: it finds a module the restore adds, and nothing where the archive is
  removed. A held loader whose `get_data` defaults the program sets in place after a read takes the
  new defaults on its next read. What the program puts in place of zipimport's directory cache,
  `pkgutil.get_importer` or `pkgutil.extend_path` during a parent lookup still stands after the
  lookup. In a child, the filesystem finder `pkgutil.get_importer` gives for a directory only the
  run's writes make, called directly by program code, reads the disk as it stood before the run and
  finds nothing (the accepted file-read case), while the import system's lookup through the overlay
  finds the module the writes make. An entry a stage's finder gives, of lib.zip restored or left as
  it stands, through records or a view, refuses the program's set or deletion of its `archive` or
  `member` with the error the run's entry, a plain tuple, raises, the entry itself named as the
  error's object, so the later stage's read through zipimport's own member reader gives the disk's
  pad.txt as the first did. A held finder's loader rebound to a restored other.zip reads it through
  `get_data` and through its resource reader alike, in a child and in Pivot's own process.
- **`../test_restored_load.py`** - The shared import lookup of predictions (`restored_load.Overlay`)
  over a child's records (`restored_records`) and the parent's view (`view_finder`): restored source
  runs and inspects itself as the same file's import does, an invalid one fails alike; a package
  link, a changed directory and a removal through the records; a restored file's record carries its
  bytes only where an import reads them (a module, a `.pkg` file or an archive at or above a search
  path entry that only a download publishes), else its cache file or its digest alone; a restored
  module file, an extension included, is recorded alike by the parent and the child; a directory the
  writes make is searched with the loader table of the first path hook a new worker asks (a
  `.custom`-only hook, default-hooks control); each fact a lookup records, through the view or a
  child's records, is asked again with the answer it recorded (`Overlay.fact`); a path on a
  restore's way past an unsearchable directory reads alike in the child and the parent; a package's
  own resource read is no import fact; a program's own `pkgutil`, with or without `extend_path`, is
  imported as the run imports it; the expected answer of each checkout mode (copy, hard link,
  symlink, a whole-tree link), child and parent alike; records `record` did not write are refused; a
  platform limit is named once on stderr, reported each time, carried in the confirming
  interpreter's report and parsed by one parser of a child's failure (`view_finder.named_failure`),
  a broken extension being no limit, and the limit is reported also where the program's standard
  error refuses the line. That parser names a platform limit first, also one that a child with no
  report wrote after a slow-read line, then the slow read the report names, or, where no report was
  read, the first stderr line naming one, so a program's own line that starts as that one does drops
  no report. Untouched archives a child's or a held finder reads keep zipimport's loader, with one
  recorded read of their bytes; in the parent, one the path hooks take, with no finder held, is read
  through the view with Pivot's own loader over a table of the lookup's own, giving what a held
  zipimporter gives, recording its facts and asking nothing as it is, also where the program
  replaced zipimport's `find_spec`, the import system's `spec_from_loader` or a zipimport function
  off the data path; a touched one on that route keeps Pivot's loader of its restored members; and
  where zipimport's cache in Pivot's process holds a directory read before the untouched archive
  changed on disk (a module removed, one rewritten longer, one added), or one that still matches it,
  each module's lookup gives what a new worker's import system gives now, with Pivot's loader. A
  package that reads templates with `jinja2.PackageLoader` and `pkg_resources` imports in both run
  children, with a directory control. Loader rows check class reads, reads of the module's own file
  during `get_code` in any path form, the bytecode Python's source loader cached of that file (a
  timestamp and an unchecked-hash `.pyc` under a subclass whose `get_code` calls `super()`),
  Python's `LazyLoader` wrapper (a deferred load run and judged before the probe's imports end; a
  `LazySource` module imported by a plain `import` over old bytes or no file, refused as its run
  refuses), and a probe refusal caught by a bare `except:`. A probe drops the note of a loader that
  site's startup loads through, allowing the pool where no child imports the hidden name; a note
  through that loader after startup refuses, naming its module, whether or not user code catches it.
  A deferred run that raises, or that exits, is returned with its error; a deferred load the program
  dropped unread is noted only once it runs. A held zipimporter no path hook makes, of an archive
  the writes restore (same or other bytes, at its root or under its prefix), remove or replace with
  a directory, answers in a prediction, through the view and a child's records, as it does in the
  run; a hook-made one for the archive itself answers as a new worker's hooks do (control). A probe
  judges a note made on a thread by the code that thread runs: startup's threads (through
  `threading`, `_thread` alone, or from such a thread), while startup or a worker's module waits,
  drop it; a thread or an executor task of the worker's module refuses. A note's thread is judged by
  the frames its stack shows: a thread that runs only C code refuses, and so does one whose target
  is `importlib.import_module`, which startup did not import. One whose target is the
  `sitecustomize`'s own function drops it, and so does a startup thread whose target is
  `importlib.import_module` where startup imports `importlib.abc`: the confirming interpreter counts
  that note, the gap the docs state.
- **`../test_editable_probe_order.py`** - The children's overlay asks setuptools' editable
  finders in `sys.meta_path` order, each keeping its own answer: an unrecognised finder first, a
  first one's removed file falling through to the second, a second one's restored file.
- **`../cli/test_confirmed_origin_after_restore.py`** - The run keeps no worker-origin
  confirmation past a run write that changes a file its confirming interpreter read at import:
  a restore and a publication that change the file a held package's `__init__` reads (`CFR1`,
  `CFR1S`, `CFR1N`, `CFR1P`; controls that leave its bytes, `CFR0*`), and a removal of an
  orphaned instance's file (`CFRR1`; control `CFRR0`).
- **`../cli/test_startup_import_predictions.py`** - A module interpreter startup imports, which an
  earlier stage's output changes: with the pool started after the restore, every prediction and
  the run refuse the stage naming startup; with the pool started before it, each prediction says
  `waits` and, after the stages it waits on run, gives the run's own outcome; with no `.pth`, and
  with startup's module untouched by any write, nothing is refused, whether or not a directory
  the program puts first on its search path holds another copy (each command then starting a
  confirming interpreter).
- **`../cli/test_startup_hidden_dependency_predictions.py`** - The worker pool's hidden-dependency
  check in a prediction probes children that start as the run's do: a `.pth` line imports a module
  a restored stage output replaces, whose imports keep a library name a project file would hide,
  and every prediction refuses or clears the stage as the run does; a restore that touches no
  startup import changes nothing.
- **`../cli/test_startup_loader_note_predictions.py`** - A `sitecustomize` loads a module at every interpreter's startup through a loader whose `get_data` Pivot cannot measure, and a project file hides a library name no child imports: the run starts the pool and runs the stage, and no prediction (the dry run, its text, `--explain`, the leave-out dry run) refuses it.
- **`../cli/test_startup_no_site_predictions.py`** - A main (a driver of Pivot's command line) and a
  `sitecustomize` that branch on `sys.flags.no_site` are decided on every surface as controls that
  take the worker's branch.
- **`../storage/test_run_writes.py`** - Notes of the run's writes from many threads at once each
  start a generation and never drop the import caches at the same time; a note whose cache drop
  raises still starts a generation; a block noted with `run_writes.noting()` is noted once
  whatever it raises, keeping its own error, and the note's failure is raised only after a
  block that completed.
- **`../cli/test_body_import_restored.py`** - Every prediction of `pivot repro --checkout-missing`
  refuses a stage whose body imports a tracked module the start restores (a file, a package, a
  file under a lock whose manifest-cache row named it by name, whose re-check through the view
  misses, and a link the restore makes whole: `GM`, `GP`, `GL`, `GD`); every prediction of
  `pivot repro` names a function by its file as the start leaves the link it was loaded through
  (`FI`); each with a control. A stage restore of the run (p/u, after p/t's turn) is read at p/s's
  turn by the run and every prediction: a module behind a root link, a dotted module (also under
  namespace packages never imported), and a function's file whose link the restore removes, each
  also where p/t read it before the restore, with the seeded rows naming the module by name with
  no origin (`MW`). A module every interpreter's startup imports beside a namesake the start
  restores is confirmed, so neither the run nor any prediction refuses it (`WS`); one no startup
  imports is placed through the view (`WN`). A module under setuptools' namespaces, reached
  through setuptools' editable finder (`../editable_finders.py`), is refused after any earlier
  command, a commit included (`ENS1`, `ENSX`, `ENSD`, `ENSC`; controls `ENS0`, `ENSC0`). A held
  namespace package whose portion the run's restore removes is compared by the portions the run
  computes (`VN1`), also under a namespace parent (`VN2`) or a regular parent that extends its
  `__path__` (`VN3`); the controls leave its portions untouched. A restore that replaces that
  parent's initializer (`PI1`), removes it (`PR1`) or creates a directory its
  `pkgutil.extend_path` scans (`PS1`) is reflected in each prediction's worker check and
  confirming interpreter, with unchanged-package controls `PI0`, `PR0` and `PS0`. A held
  namespace package inside a zip archive keeps its portion (`ZN`). A module of a tracked zip
  archive the start restores is refused (`ZT`), one in an archive a stage restore deletes is
  not found (`ZD`), and one in an archive a remote run-cache row restores is found in the
  downloaded bytes (`ZR1`; `ZR0` restores the archive before the commands). A module a
  filesystem finder takes by its own `.nbpy` suffix is refused as the start restores it (`NB`),
  each with a control. Functions compiled under the name of a tracked file are classified after
  its restore, both as defaults sharing a manifest key (`SK1R`, `SK1M`, `SK0F`; file-present
  control `SK1R0`) and as called functions (`CV1`; `CV0F`). Seeded full products also retain a
  mapped-file restore at the start behind an existing lock/cache row (`EDL`, `EDL0`) and beside
  a held library namesake (`EW1`, `EW0`), in all three checkout families, including
  `--keep-going --checkout-missing`. The runs these rows predict are `pivot repro`
  plain, with `--keep-going` and in leave-out mode, each also with `--checkout-missing`; each case
  reads a part of their predictions in the normal test job (`_PARTS`), between them every
  prediction of every family, and a case of the range `PIVOT_DIFFERENTIAL_SEEDS` names reads every
  prediction of its test's runs (`test_body_import_parts_cover_every_prediction`). In one process:
  a session that explains a stage and then runs decides it as a new process's run does; an
  explain inside a run whose view holds the start's restore of a package or a `sys.path` entry,
  then that run, decide and lock the stage as a new process does (`IC`, `IP`); an explain whose
  view removes a link, then a run of one stage or a commit that keeps it, decide and lock it as
  the same step in a new process (`FL`, `FLC`). A CV explain inside a run, or after that run with
  the compiled function's file deleted again, gives the fresh-process result and the same lock
  (`CV1`, `CV1C`, both orders); neither the view's classification nor the disk's contaminates the
  other computation.
- **`../cli/test_skip_decision_agreement.py`** (its finder tests, `_FINDER_TESTS`) - Every
  surface decides a stage as its run does where an editable install's finder alone maps the module
  the stage reads: setuptools' editable finder, whose file the start restores
  (`--checkout-missing`), an earlier stage restores, an earlier stage restores behind a lock that
  names the module absent, or the start removes with an old instance; a held module the finder
  maps elsewhere, placed by the worker lookup; a project-root file hiding a module the finder maps,
  refused by the pool's hidden-dependency check; editables' finder, asked as it is; and a
  setuptools table Pivot does not read, asked as the disk stands, with the difference
  `docs/concepts/caching.md` names. Each has a control. These are c-tests rows
  (`_C_TESTS_ROWS`), alongside the spec's Design rows: every applicable prediction surface is
  read in the default test job, not only under `PIVOT_DIFFERENTIAL_SEEDS`. The hidden-dependency
  row and its control compare exit code and error because the worker-pool check refuses the
  whole run: dry run JSON and text and `repro --explain` against `repro --json`, and the
  leave-out dry run against the leave-out run.
- **`test_fingerprint_properties.py`** - Hypothesis properties over generated stage bodies: fresh-process determinism, formatting insensitivity, one-token sensitivity, and `params.yaml` overrides vs. the run-cache key
- **`test_reload_execution.py`** - Per-run function provenance under sequential and overlapping reloads: a fresh module object reads its own source; kept functions and code objects read the run that compiled them, and identical stage bodies over kept and fresh code get different manifests; code no recorder saw compile, or kept code without compilation provenance, takes the native unreadable path; reentrant, concurrent and after-body `exec_module` overlaps stay unreadable after a later clean reload; a transparent recording wrapper delegates one readable execution; one project loader shared by two module objects keeps each body's source; carried records keep an unreadable loader's identity.
- **`test_reload_class_markers.py`** - Per-run class provenance: kept and new classes read the runs that built them; each run's own class marker, also after a checked-hash bytecode read and in a copied namespace after a third run; shared-slot preservation of a class constant's identity on one run; classes without marker or admitted line evidence are unreadable, on their first run and after a reload; common class builders keep their body marker and source. Line-evidence controls cover in-bounds methodless and borrowed-method forgeries, late verified and shared-slot factories, and a replaced marker's transition from admitted to unreadable while its method keeps independent provenance, with stage-level reuse and invalidation for admitted class identities. Also covers verified initial authority retiring before a shared-slot reload, and reclamation of dead class-bearing and fresh-module shared-slot runs without losing live markers or retired-origin exclusions.
- **`test_reload_reuse_tiers.py`** - Reuse after reloads: persistent manifest replay against a fresh process (fully redefined reloads, classes without a first line, shared-slot classes, kept code and a kept class behind a partial); native unreadable marks across lock/run-cache tiers; carried source that turns unreadable after fingerprinting; `@no_fingerprint` loader source trust before every reuse tier; current untrusted source that vetoes pull recovery and keeps explain diffs.
- **`test_reload_cli_repro.py`** - Reuse across `pivot repro` runs: a new-only stage after a complete reload is cached by the next repro; identical native unreadable fingerprints run on every repro; a pipeline that reloads a declared module reruns its `@no_fingerprint` stage on every repro; a declared file imported once is cached by the second CLI run.
- **`test_source_free_origins.py`** - Source-free origin metadata: absent and unknown origins; one code object keeps each function's, method's and wrapper's actual globals context; live origin metadata invalidates registry and manifest replay without a source revision; registry recomputation when an unrelated holder keeps old code or same-byte reexecution changes a tracked global; a deleted recorded origin does not become source-free; raw globals dictionary reads, non-module `sys.modules` entries and closure reads under non-dict `__builtins__`. Notebook controls replace linecache text twice without replacing the function or changing its complete fingerprint.
- **`test_owner_contributions.py`** - `owner:` lossless code contributions through facade collisions and manifest replay, natural staticmethod-lambda collisions beside ordinary owner-suffix keys, lossless owner module names, and nested loader owners with kind-named fields.
- **`test_source_classification.py`** - User code a library label or filename cannot hide (callables, class members, descriptor bodies, recorded classes, poisoned class markers); a library class method replaced with user code is reclassified; library wraps-decorators and frozen library classes; verified initial source and repeated sessions, including contextmanager, wrapper-held and dict-held functions, callable defaults and complete verified-initial declarations on either side of unrelated data; proxies that declaration capture and file-hash stages never read.
- **`test_declared_file_one_run.py`** - The `@no_fingerprint` one-run rule for a declared file through the project and zip routes: a second run of a declared file's module object, whether the stage calls a function the first run defined and the second kept or the second run redefines every function the stage reaches beside an unrelated holder of first-run code, and a first run that Pivot neither recorded nor verified each give the declared file the native unreadable path, as does a first run whose body deleted `__builtins__`, also after the module object retires, or erased every name it bound; Pivot's loader counts an earlier run of a module object no Pivot loader created for the import, one run of an object a Pivot loader created, and an earlier run on a reload of a module whose first import, before Pivot's recorder, erased its names; in an object a Pivot loader created, a namespace key that is no exact string (a `str` subclass included) shows an earlier run, and the rule runs none of its code; a body run in such an object before Pivot's first execution that deleted `__builtins__` still shows its run through the names it bound, and Pivot's loader counts it; creation keys added while the rule reads a namespace do not hide the earlier run it shows; the namespace the import system and each loader Pivot trusts give a fresh module or package before its body runs shows no earlier run, and a fresh import counts one execution; one run keeps its recorded digest, the one a fresh interpreter computes; a fresh module object after prune does not clear a repeated file's refusal in the same interpreter; a captured native view rebound in a loop (`value = value.T`) fingerprints in bounded time; an unreadable helper the stage does not declare adds no mark.
- **`test_source_evidence_attempts.py`** - Source evidence across fingerprint attempts: pickled included stages and templates drop process-local evidence without mutating live caches; a reentrant source publication during a package scan invalidates the old mapping; real source publication during final evidence checks; concurrent growth of a derived linecache pin; ABA retries for a stale child loader, in-scope function code and raw origin metadata.
- **`test_file_hash_source_owners.py`** - Live declared-file owner regressions for `@no_fingerprint` stages: same-named replacement at another file, same-file replacement, popped-and-pruned twice-run modules, live methodless-class markers and data-only module owners, live `_RecordingLoader`-wrapped untrusted loaders after prune or clean same-file replacement (coordinator and warm worker), and directional retargeted symlinks.
  Also covers three marker-lifetime thresholds on project and zip routes:
  - `test_file_hash_keeps_unreadable_while_a_failed_runs_class_holds_its_only_marker`:
    a live class from a failed run keeps refusal through its only marker after its module,
    code and record are gone, with no repeated-file fact.
  - `test_file_hash_ignores_an_orphan_marker_of_a_failed_run_that_prune_has_not_reclaimed`:
    a dead class's orphan marker supplies no refusal before prune when no repeated-file fact
    exists, even though the marker entry remains recorded.
  - `test_file_hash_keeps_unreadable_for_a_twice_run_file_after_its_markers_and_code_die`:
    a repeated-file fact keeps refusal after classes, markers, code and the module object die
    and prune removes the file record and marker entries.
- **`test_file_hash_retirement.py`** - Persistent run-history and retirement regressions for `@no_fingerprint` stages across project and zip routes: scalar-only and all-stage retirement, fresh-interpreter and fork controls, and retargeted alias reloads. Frozen coordinator payloads check worker-local pre-reuse and post-execution refusal through direct, symlink and symlink-followed-by-`..` declarations, including retargeting before fingerprinting; unrelated direct files and genuine AST stages stay clean.
- **`test_source_publication_callbacks.py`** - Reentrant cyclic-GC finalizers, weakref callbacks and concurrent `getsource` extraction during real publication without hangs or stale disk reads.
- **`test_source_publication_cost.py`** - Work-count regressions beside 0, 128 and 1024 unrelated
  modules, markers and pins. Counts copied entries, loop entries visited and marker-reference
  probes per update attempt; these are work counts, not timing assertions. `source_work.py`
  provides the shared observer implementation for the publication scenarios and observer controls.
  - `test_one_source_update_does_bounded_work_beside_unrelated_records`: fixed allowances
    for real loader execution, reload with a dead run, same-file object transfer, new ignored
    residents, replacement by an ignored resident, and pin publication and repair.
  - `test_a_source_operation_that_publishes_nothing_does_the_same_work_at_every_size`:
    no-publication controls for rescanning a recorded resident and rereading pinned source.
  - `test_a_real_loader_execution_publishes_observed_work_at_every_size`: a positive
    control that the observer counts real publications and nonzero work.
  - `test_full_record_serialization_is_counted_per_record`: full-record serialization
    remains output-sized, and the observer counts its work per record.
  - `test_the_observer_counts_each_copy_form_a_source_module_runs`: controls for constructors,
    collection methods, operators and unpacking, including copies inside class methods.
  - `test_the_observer_counts_each_loop_step_a_source_module_takes`: a control for loop events.
  - `test_the_observer_reports_a_copy_form_whose_operand_it_cannot_read`: unknown operand sizes
    are reported rather than silently counted as zero, and so is a copy form that consumes an
    unsized C iterator when no observed Python loop accounts for its entries.
  - `test_the_observer_counts_the_positional_arguments_a_call_unpacks`: argument unpacking
    counts the tuple copy without counting an existing tuple twice.
- **`source_races.py`** - Event-controlled observers of real recorder and scanner boundaries, and the loader test helpers the modules above share: project and zip helper routes, stage loading and fingerprinting, reuse and native-unreadable checks, source-free modules and declared-file pipelines. Used by the loaded-source, covered-thread, file-hash, reload and source-origin tests.
- **`../editable_finders.py`** - Editable installs' import finders as the installed packages make
  them: setuptools' editable finder, rendered by the installed setuptools' own `editable_wheel`
  template, and the `editables` package's `RedirectingFinder`, installed by the bootstrap module
  `editables.EditableProject` writes. Each is installed in the test's process or in a site
  directory a `sitecustomize` adds, with paths optionally relative to each interpreter's working
  directory, so a copy of a project maps its own files. Direct users are
  `test_fingerprint_view_reads.py`, `../cli/test_body_import_restored.py`,
  `../cli/test_skip_decision_agreement.py`, `../cli/test_hidden_dependency_predictions.py`,
  `../execution/test_admission.py` and `../test_editable_probe_order.py`; the
  hidden-dependency file also installs a setuptools finder in each command's interpreters
  through the agreement file's `_helper_setuptools_finder`.
- **`conftest.py`** - The `same_stat_project` and `isolated_record` fixtures. Neither is autouse: a module whose tests need an empty loaded-source record sets `pytestmark = pytest.mark.usefixtures("isolated_record")`.
- **`test_worker_imports.py`** - A module the program that runs Pivot holds must be the module a stage's worker imports by name (`loaded_source.check_worker_imports`): prediction, confirmation in a new interpreter, the CLI cases that must not fail; and, in-process, the submodules a stage reads through a library package that the walk follows and records, for the coordinator to send with the stage (a plain module bound on the package and held in `sys.modules`, not a lazy module subclass, built in the test as six's `six.moves` is, or a module with no file; one name however many parts of the walk read it; re-read on a manifest cache hit; not walked once an import session removed it), the trial pickle of such a module, once in an engine run and again in the next, the scan of a `@no_fingerprint` stage's own code for them (a lambda, a closure cell, also beside a cell its factory left empty, which it skips), and discovery's registration of the project's modules for pickling by value (every module under the root, the project's part of a library's package included, `pipeline.py` also loaded from a directory of the root; not the library's package)
- **`test_loaded_source.py`** - The source each user module was loaded from (`loaded_source`), in-process: what each kind of loader records, stale or replaced bytecode, modules imported before the recorder, and a worker's judgement after a stage. Loaded text, digests and module-object ownership: immutable publication of recorder records across scanner races and prune; atomic unseen ownership for fallback records; deferral of unexecuted exact Pivot source modules; consistent worker and stage snapshots without a source lock. Covers provisional wrappers, reloads, replacement objects, stale prune decisions, reentrant imports, owner finalizers and forked readers. Bytecode changed just before the start is not said to change after it. A refusal of a held module names one a worker's site startup imports (a `.pth` file, `sitecustomize` or `usercustomize`) as such, with its fix; one the worker's start imports outside site's startup (`argparse`) as any module a worker imports; one whose package gave no answer; and one an unmeasurable loader loads, which alone gets the loader fix. Judging a preloaded module whose text CPython warns about repeats none of its SyntaxWarnings (`test_judging_a_preloaded_module_repeats_none_of_its_syntax_warnings`).
- **`../execution/test_admission.py`** - The check before a run starts its child processes
  (`executor.admission.refuse_hidden_dependencies`), with real probe interpreters: a project or
  working-directory module is refused only when it wins a child's lookup instead of a library
  module; each phase reports the selected spec's origin and classification for modules actually
  loaded, before any clean substitution; spec-only queries record no loaded winner, a held module
  keeps its earlier winner, and a later load can replace it; a worker's loader module that directly
  loads and registers a module by file location is classified from that module's own spec, refusing
  a root-file selection while allowing the matching outside-library selection, with real interpreter
  controls for the loaded file, spec origin, value and absence of finder calls; an earlier canonical
  alias or ordinary library winner prevents refusal of a later project candidate, and an earlier
  library winner runs unchanged so its actual imports are measured; tracker startup with a cwd alias
  or stdlib entry before a conflicting root module, plus the no-alias control
  `test_a_tracker_startup_root_winner_is_refused_without_a_cwd_alias`, whose ordinary-interpreter
  control proves the root module wins and whose admission refusal must come from a successful probe;
  names no child imports are not refused; the manager's run of the program's main module, selected
  and run as `multiprocessing.spawn` runs it (by path or by module name, with the program's
  arguments, interpreter flags, environment and bytecode); every child probed again at each check,
  so a main that reads a data file, a source changed only in its time, a worker's loader module of
  user code and an editable library edited between checks are each measured at the next check;
  structurally identical project aliases imported normally only on the child's applicable path,
  including a worker's later root-only alias and a start-only child's library import from a
  subfolder; selected alias bytecode and alias-local flags that add a named hidden dependency;
  API-compatible different bytecode allowed when its imports hide no dependency; normal cache
  creation, cache-existence-dependent imports, unchanged runtime flags, cache prefixes, unused
  submodules, debug-range settings, extension modules and loader-created dotted modules; failed
  probes and a failed read of the environment; the TUI's tracker-only check. Each probe child starts
  with a worker's hash seed, where the user set none and where the user set one. A probe child
  starts as the confirming interpreter does, running site's startup through the run's earlier
  writes, so a module a `.pth` line imports from a restored stage output is the one the run's child
  holds (and a restore that touches no startup import changes nothing). Each probe child reads a
  worker's flags from startup on, main sees no `-S` in `sys.orig_argv`, a main and a `sitecustomize`
  that branch on `no_site` take the worker's branch, and a root `site.py` with frozen modules off
  replaces no startup. A `site.py` (with frozen modules off) or an `encodings` package that raises,
  a restore leaves in a `PYTHONPATH` directory, replaces no probe's start; under a Pivot started
  with `-S` the manager's probe runs main with `no_site` 1. A probe whose own read outlasts the time
  its report is due refuses every suspect by that time, naming that read once, where the child
  would answer without that file. Cases cover a restored `sitecustomize`, a `.pth` line's module,
  a module whose error code the child runs after startup catches, a module the `sitecustomize`
  imports after moving standard error to `/dev/null`, closing it or writing part of a line there,
  and a module a daemon thread of startup imports; each such probe is held only until its report
  is due. A read that ends within that time refuses as the run does. A probe Pivot ends at its
  timeout refuses every suspect, named by that timeout, not by the program it ran. A probe whose
  read outlasts its bound and that then meets another failure after startup (a caught note of a
  loader Pivot cannot measure, or a load no spec attributes), with standard error on `/dev/null`,
  refuses every suspect naming the slow read, which only its report carries.

  The direct-load root refusal also covers a plain module that sets its loaded spec's search locations to `[]`, as six does. Its physical module file remains a candidate. Its mutated package metadata does not exempt it. A probe's check with a `site.py` in the working directory and frozen modules off allows the root, whether the check raises or refuses.
- **`../integration/test_project_module_hides_dependency.py`** - The pre-start import check through real CLI commands, including an earlier library `argparse.py` whose own imports expose a winning project `calendar.py` without refusing the later project `argparse.py`; a startup argparse query that leaves calendar unimported, followed by a worker-path pandas import that must refuse root `calendar.py` in a YAML-output pipeline; a guarded main supplied by a setuptools editable mapping whose finder follows `PathFinder`; and a plain-module alias whose importer creates a dotted module such as `six.moves`
- **`test_installed_distribution_fingerprint.py`** - Eight cases of the `dist:` key of an installed library, through the `pivot` CLI, the eighth a local install that one stage writes into a site directory under the project root and a later stage of the same `pivot repro` imports (the file holds exactly these eight tests)
- **`test_installed_distributions.py`** - One test per decision of the `dist:` key (hashed files, install forms, reach, dependencies, refusals and their downgrade, a shadowing project file), through the CLI on real installs
- **`test_installed_distributions_project_code.py`** - Project code never meets a rule made for an installed distribution, through the CLI on real installs: a flat setuptools project installed editable (`uv pip install -e`), whose build leaves its `.egg-info` with no RECORD in the root, runs a stage that calls its `@pivot.fingerprint_by_name` helper, or reaches the project's part of a namespace package it shares with a library, with the lock it writes with that `.egg-info` moved out; project code in each kind of path entry outside every `site-packages` and `dist-packages` directory and the interpreter's prefix (the project root, a `src/` directory, a `PYTHONPATH` entry), beside a build's `.egg-info` or a `--target` install that has lost its RECORD, is walked as user code, with no refusal; and a library's checkout in `<venv>/src`, under the prefix, is no project's: a stage that calls a module of it, beside the `.egg-info` its build leaves there with no RECORD, is refused, naming the module's file beside that `.egg-info`, and so is a stage that reaches a namespace package by its top name with a part in the checkout, beside such an `.egg-info` or a `--target` install that has lost its RECORD, naming the part's file
- **`test_installed_distributions_namespace.py`** - The tests that a namespace package shared with an installed library works and stays keyed, through the CLI on real installs: a git install, with its RECORD, of a portion of a namespace package that shares the namespace with an install in `site-packages`, made with `uv pip install --target` into a directory under the venv's prefix that a `.pth` file puts on `sys.path`, or into `site-packages`, and reached by the namespace package's top name: its `dist:` key is in the lock, and one byte changed at a new commit makes the stage stale on that key alone; and the project's part of a package it shares with an installed library (a namespace package, or a regular one whose `__init__` extends its `__path__`), which discovery pickles by value, read through the package's name by the stage, a helper module, an output writer's `save` or a deeper namespace package, read as the module `from company import local` bound or only as a function `from company.local import value` bound of a module holding a lock no stage reads, or held in a `PYTHONPATH` entry and read there by the stage or only inside a lambda: the stage runs in the worker and writes what a plain run writes, and one byte changed in that part makes it stale on that module's `func:` entry alone; the stage and the project's part it holds carry one copy of a class of a top-level module, and the value `pipeline.py` sets in that part; a module sent by name whose import in the worker fails is warned of in the output of each stage it is sent with, and the worker binds nothing for it: a stage that reads it fails with `AttributeError`, one that does not read it in that run runs, and a stage beside them in another worker finishes
- **`test_installed_distributions_namespace_worker.py`** - How a stage's worker gets the project's part of a package it shares with an installed library, through the CLI on real installs, each against what a plain run writes, or pinning what a stated limit gives (limit): a part that cannot be pickled, read only by code of a module in a `PYTHONPATH` entry that imports it itself (a function, a static method, a class method, a function under a `functools.wraps` decorator or under `functools.cache`, the wrapper of a decorator without it, a lambda, a property's getter), runs, and one byte changed in it makes the stage stale on that module's `func:` entry alone, and fails where that module imports the package alone (limit); a lambda of such a module that the stage holds gets the part sent with the stage; a stage that holds a class of that part (`Mode`), defined in a module of a `PYTHONPATH` entry or in `pipeline.py`, while other code reads the part through the package, reads it as it is imported, imports it or its package, binds the class itself, or holds a class of another part (`Kind`), writes what a plain run writes; a part that registers a class as it is imported registers nothing in the worker (limit); a part of which the stage holds a function and that cannot be pickled whole runs; a part whose second import would fail runs; a stage whose own code reads a part that cannot be pickled fails as its pickling fails (limit); a later stage in the same worker reads its own sent copy, not the earlier stage's binding; code pickled by value and code imported by name hold two copies (limit); an edit of the part after discovery runs the loaded code and reruns the stage on the next run; a `@no_fingerprint` stage that reads it in its own code, or through a helper in a `PYTHONPATH` entry that imports it, runs, and one whose helper under the root, or in a `PYTHONPATH` entry importing the package alone, reads it fails in the worker (limit)
- **`test_installed_distributions_rules.py`** - The pure functions of `pivot.installed_distributions` in-process on plain data (install forms, requirements, RECORD paths, hashed files, digests, the dependency closure, owners, the decision and its refusals), the walk that resolves a RECORD path, and the walk of a reached package's directory; no test starts a process
- **`test_installed_distributions_view.py`** - A prediction's in-process distribution reads
  through real `Foreseen` and `Published` stores agree with the run's, without installs: restored
  and removed project-root metadata through every root spelling; a restored root egg-info that
  keeps its dependency closure and is not refused; a held prediction that reads changed content,
  RECORD, requirements and `direct_url.json`; restored metadata refused while it has no published
  bytes, then read once a download publishes them; a RECORD path through a restored link; a
  reached package walk that lists restored files; a restored directory in place of a metadata
  file, refused; a second `.dist-info` of one name that the run's writes add, reached through a
  requirement or directly, one key over both installs in the run and the prediction, which a
  change to either changes; the editable check following the held prediction; a warm
  `is_library_file` following editable metadata and disk writes; with the venv inside the root, a
  restore and a removal inside it that change the run's key; a `..` after a link judged where the
  kernel opens the file; and a distribution restored in each checkout mode, one key in the run and
  a prediction.
- **`test_installed_distributions_write_sites.py`** - A run write made at its real write site at
  or below the project root, seen in the run, in a prediction asked after the disk's answers were
  kept, and in a fresh read after `reset`: a tracked restore below a missing path entry and below
  a missing link target, a declared output restored from the cache below a missing path entry, a
  directory output removed by renaming it aside, a tracked restore at the target, under the root,
  of a link outside it, and a restore at the target, under the root, of an outside
  `direct_url.json` that is a link, for the keys; and, with a symlink checkout below a missing
  entry, the rename-aside removal and the link's target, for `is_library_file`.
- **`test_installed_distributions_memo.py`** - How long in-process distribution reads keep their
  answers, without installs: root disk reads read again after a run write, through
  `distribution_keys` and `api.distribution_key_values`; outside-root reads reused by the process
  until reset; the lstat count of classifying linked library modules; with the venv inside the root,
  nothing read again after a write outside it (counted reads), an answer older than the batches or
  the paths the write log keeps, and every answer after a batch of writes noted with no paths, read
  again; a run write in a `.dist-info` directory that is a link elsewhere under the root, and one at
  the target of a `direct_url.json` that is a link to a file elsewhere under the root, each read
  where the link leads; reads of the files, in the venv inside the root and outside it, kept across
  a change of the worker path, while each path finds its own installs; a file outside the root whose
  editable RECORD lies on one worker path, judged again on another, its chain read again from the
  directories kept across the paths; a computation under way when the scope changes takes no answer
  of the other scope, also inside `distribution_keys`; a computation under way when the root changes
  takes no answer kept for the new root, so a prediction's read of a link into its own root gives
  the bytes it restores, not the disk's, and ends, never repeating `/` in a walk up (a walk up that
  repeats `/` a thousand times raises, so it fails the row rather than hanging it); in a scan of the
  venv inside the root, no `lstat` of a listed `.dist-info` directory and one of each file read; no
  project looked for twice from one working directory; one scan for the editable check and the
  origins in one prediction state; a kept read error that holds no prediction's stores;
  `api.distribution_key_values` reading no project; the bytes the answers keep for a deep path,
  linear in its depth; a kept classification that records only its answer in each attempt; and an
  answer that caught an inner read's error, read again once a write reaches what that read read.
- **`test_installed_distributions_scope.py`** - The scope the in-process distribution reads depend
  on beside the files, without installs: an entry put on `sys.path` while the worker scope is
  worked out (here while pivot's directories are read) is not in that scope but is in the next
  one, the scope being kept for the copy of `sys.path` it came from; that scope is kept for the
  worker-path and pivot's-directories functions it was worked out with, and another of either,
  with `sys.path` unchanged, gives the scope that one works out; `reset` forgets it, and until
  then it keeps pivot's directories as they were; adding an entry to `sys.path` in place and then
  removing it turns a file that an editable RECORD on that entry lists from library code to user
  code and back; and a relative worker path entry `site-packages` keys `alpha` from the working
  directory whose `site-packages` holds it, and gives no key from one whose `site-packages` holds
  only `beta`.
- **`test_installed_distributions_unlisted.py`** - The refusal of a reached module's file that no RECORD lists beside an install with no RECORD (`installed_distributions.distribution_keys`), in-process on site directories laid out by hand: a module file linked from one path entry into another beside such an install, a module file linked to another file of the path entry that holds one (refused naming the file where Pivot judged it, the first of `fingerprint._places`, there where the import found it), a project file linked into such an install's package (all refused), and a module file beside such an install linked to a file of another path entry that an index RECORD lists, a copy or a link into a cache (not refused); no test starts a process
- **`test_is_library_file.py`** - `fingerprint.is_library_file` in-process on site directories laid out by hand as uv and flit lay them out (a library package linked into a project root, a path entry that is a link to `site-packages`, flit's editable links, and flit's linked module file with the editable install's RECORD kept, user code, or lost, library code: a stated limit) and on chains of links made by hand from a project file (to a file of `site-packages`, copied or linked into a cache: library code in both; to a link an editable install's RECORD lists: user code; to a file outside every library path, and a loop of links: user code; chains of 40 and 41 links); no test starts a process
- **`test_installed_distributions_snapshot.py`** - `installed_distributions.distribution_keys` in-process over real installs, each reached module's origin and located file given as plain data; `fingerprint.add_distribution_keys`; one refusal and two through the registry, whose error names the stage once, first, and keeps all of the text of a refusal that does not start with it; `installed_distributions.editable_record_lists` (only the RECORD of an editable install in a file's own path entry lists it: the finder module uv links for a setuptools editable install, flit's linked module file) and `fingerprint.is_library_file` over files uv links into its cache, a link made by hand in `site-packages` and flit's editable links; the keys of a namespace package, and of a package that holds another install's file, in a venv uv links into its cache; and, on site directories laid out by hand with their files copied or linked into a cache, module and package files linked by hand into `site-packages` (`fingerprint.reached_module_of`), the two layouts compared: a git install there that has lost its RECORD refuses the stage once, naming the file in `site-packages`, alone or beside a project `.egg-info` with no RECORD; a project file linked to a file there that an index RECORD lists or no RECORD lists is not refused beside that `.egg-info` and a local install with no RECORD in the project root, which would refuse it judged where the import found it; a project `.egg-info` in the project root refuses no library file uv links into a cache under the root, which the same `.egg-info` in `site-packages` refuses; a local install with no RECORD in the project root refuses a file uv links into a cache under the root, in the linked layout alone (a stated limit); a project package whose files are linked to a git install's package gets the key of each git install with a file in that package; a file linked from one `site-packages` to a git install's file in another gets its key, or, once its RECORD is lost, one refusal naming the file where its link reaches, as does one linked to a local install's file in a path entry that is no library path; a package file linked to a file another entry's RECORD lists is not refused by the walk of its package
- **`test_installed_distributions_link_mode.py`** - A venv uv builds with `--link-mode symlink` fingerprints as one it copied into (the same lock, `dist:` keys included, no refusal of a library metaclass's `__getattribute__` or of a body import, nothing marked once relinked; the same lock for a module its RECORD does not list); a broken install it holds (a reached library whose RECORD is lost or whose `direct_url.json` is no JSON object, a dependency without RECORD or with such a `direct_url.json`) refuses the stage with the copied venv's `Error:` line, and under unsafe fingerprinting a reached library whose RECORD is lost lets the stage run with the copied venv's warning, kept out of the run cache; and an edit to a checkout installed editable, by flit's `install --symlink` or by uv with the `.pth` file and setuptools' finder module linked into its cache, reruns the stage, as in pivot 0.10.4; CLI only
- **`test_installed_distribution_reach.py`** - The `dist:` key of a git-installed library that a stage reaches through each of six forms (base class, type hint, instance in a value, pivot loader, library stage function, function whose `__module__` is None), one parametrised case per form; CLI only
- **`test_portable_run_key.py`** - One project built at two absolute paths, the second reached through a symlinked parent, records one `code_manifest` per stage, with no absolute path in any key or value (an input declared with an absolute path inside the project, a `functools.partial` holding a function of a module beside the project, a `code_deps` entry through a link inside the project to a file outside it, against plain stages as controls); a row one copy pushes to a moto remote restores the stage, with no run, in a copy at another absolute path (a stage with an absolute input binding and an absolute `code_deps` entry inside the project); and the refusal of a code file outside the project root, in-process and through `pivot list`

Loader fingerprint collision tests live in `tests/test_compose.py`.

---

# Change Detection Matrix

This document exhaustively catalogs what code changes are and are not detected by Pivot's fingerprinting system, with test references.

**Legend:**

- ✅ **Detected** - Change triggers cache miss (correct behavior)
- ❌ **Not Detected** - Change does NOT trigger cache miss (limitation)
- 🚫 **Intentionally Ignored** - By design, change should NOT trigger cache miss
- ⚠️ **Partial** - Some cases detected, others not

---

## 1. Stage Function Itself

| Change Type                     | Detected? | Test Reference                                                        |
| ------------------------------- | --------- | --------------------------------------------------------------------- |
| Function body logic change      | ✅        | `test_change_detection.py::test_function_body_change_causes_miss`     |
| Function argument added/removed | ✅        | `test_change_detection.py::test_function_argument_change_causes_miss` |
| Default argument value change   | ✅        | `test_change_detection.py::test_default_value_change_causes_miss`     |
| On a fresh fingerprint, a literal default whose live value no longer equals its literal with the same types (a `__defaults__` assigned after load, `(1.0, 2)` for the literal `(1, 2)`, a literal list the stage appends to): recorded by value, again after each change | ✅ | `test_literal_defaults.py::test_a_literal_default_reassigned_after_load_is_recorded`, `::test_a_literal_default_its_function_mutates_is_recorded_after_each_call` |
| A literal default whose live value equals its literal with the same types (a tuple of scalars, a list, a dict holding a list and a float, a set, a set of tuples, signed zeros, a nested dict, a complex, a keyword-only tuple) | 🚫 (records nothing: the AST hash covers it) | `test_literal_defaults.py::test_an_unchanged_literal_default_records_nothing`, `test_safe_fingerprinting.py::test_literal_defaults_are_allowed` |
| A default a retained pipeline's memo read is reassigned (positional or keyword-only, an equal value of another type), or a previously unchanged literal is first changed in place, in a helper or loader method or replayed by a persistent manifest-cache hit | ✅ (computed again) | `test_registry_default_values.py::test_registered_manifest_changes_when_reached_helper_defaults_are_reassigned`, `::test_registered_manifest_changes_when_reached_helper_literal_default_mutates_in_place`, `::test_registered_manifest_rechecks_a_reached_loader_methods_literal_default`, `::test_registered_manifest_rechecks_defaults_a_persistent_hit_replayed_in_one_pass` |
| An unchanged literal default, or the same formed-default object, in a retained pipeline: source-bounded literal comparison or identity keeps the memo; assigning another formed-default object computes once more, without retry | 🚫 (memo kept until reassignment) | `test_registry_default_values.py::test_registered_manifest_reuses_formed_helper_default_until_reassigned`, `::test_registered_manifest_reuses_unchanged_reached_helper_defaults` |
| A default changes to a subclass value or container that the memo cannot match safely, or uses a non-exact-`str` keyword name: recomputed once, with no code of a default, name or defaults container run by the check | ✅ (computed again) | `test_registry_default_values.py::test_registered_manifest_checks_defaults_without_running_their_code`, `::test_registered_manifest_does_not_match_a_retained_keyword_name_by_its_hook` |
| A literal default a retained pipeline's memo compares with its literal's snapshot, replaced by a value of the literal's size whose members are wider or deeper than the literal's (tuples sharing their children): a set alone or inside a literal list or tuple, a set replaced by a frozenset, a dict's tuple keys, a tuple, a list; or a set replaced by one of another size | ✅ (computed again, once; the comparison's frames are the same at every size and within an allowance computed from the literal, and a set of another size has no member read) | `test_literal_comparison_work.py::test_a_rejected_literal_default_costs_the_same_bounded_work_at_every_size`, `::test_a_set_of_another_size_is_rejected_before_any_member_is_read` |
| A default equal to its literal (a set of tuples, also another set object with its members written in another order, an empty set, a dict with tuple keys in their order), or the same named frozenset object, in a retained pipeline | 🚫 (memo kept: one comparison with the literal's snapshot; the frozenset by identity, with none) | `test_literal_comparison_work.py::test_an_equal_literal_default_keeps_the_memo_after_comparing_its_literal`, `::test_a_named_frozenset_default_is_checked_by_identity_without_a_comparison` |
| A set default `==` to its literal with a `bool`, a `float` or a user object equal to anything in place of an `int` member; another object assigned for a named frozenset default, also one of tuples that the walk after the miss refuses | ✅ (computed again, once, with no code of the helper module run; the frozenset rejected by identity, never compared, as `equals_literal` reads no frozenset) | `test_literal_comparison_work.py::test_a_set_equal_to_its_literal_with_another_member_type_is_rejected_running_no_user_code`, `::test_a_named_frozenset_default_is_checked_by_identity_without_a_comparison`, `::test_a_named_frozenset_of_tuples_is_rejected_by_identity_before_the_walk_refuses_it`, `::test_equals_literal_reads_no_frozenset` |
| An already form-recorded default changes in place again while a library caller retains one `Pipeline`: identity keeps the memo although an uncached walk sees the change, alongside the existing limit for other changed module or closure state | ❌ (accepted retained-pipeline limit) | `test_registry_default_values.py::test_registered_manifest_changes_when_reached_helper_literal_default_mutates_in_place` |
| A required parameter of a reached helper gains its first default (positional or keyword-only, alone or beside an unchanged default), or a default is removed and then restored, while a retained pipeline holds its memo: a walked memo, a memo from a persistent manifest-cache hit inside one `fingerprint_pass()` that keeps the helper's identity token, or the memo `Pipeline.include` copied | ✅ (computed again, once; after a persistent hit its stored entry is refused too) | `test_registry_default_values.py::test_registered_manifest_detects_changed_default_sets`, `::test_registered_manifest_rechecks_removed_and_restored_defaults`, `::test_included_pipeline_rechecks_the_default_set_of_its_copied_memo` |
| A reached helper whose keyword-only default is named by a `str` subclass gains a positional default or another keyword-only default named by a `str` subclass (the exact-`str` names stay unchanged, so only the count changes), looked up from a persistent manifest-cache hit inside one `fingerprint_pass()` that keeps the helper's identity token | ✅ (the stored entry misses: its `ds` read lists the exact-`str` names and counts every default) | `test_registry_default_values.py::test_persistent_hit_sees_a_default_added_beside_a_str_subclass_keyword_name` (`positional`, `str-subclass-keyword`) |
| A manifest-cache entry of the unreleased schema 46, which lists no default names, looked up inside one `fingerprint_pass()` after a reached helper gains a default | ✅ (a miss: schema 47 keys every entry anew; computed once) | `test_registry_default_values.py::test_manifest_cache_without_default_set_evidence_is_a_miss` |
| Local variable rename           | ✅        | `test_change_detection.py::test_variable_rename_causes_miss`          |
| Parameter name change           | ✅        | `test_fingerprint.py::test_different_variable_names_different_hash`   |
| Type annotation change          | ✅        | `test_change_detection.py::test_type_annotation_change_causes_miss`   |
| Type alias definition change    | ⚠️        | Without `from __future__ import annotations`: alias is in globals, hashed by closure catch-all. With `from __future__`: alias only in string annotation, not captured. |
| Function name change            | 🚫        | `test_change_detection.py::test_function_rename_no_miss`              |
| Docstring change                | 🚫        | `test_change_detection.py::test_docstring_change_no_miss`             |
| Comment change                  | 🚫        | `test_change_detection.py::test_comment_change_no_miss`               |
| Whitespace change               | 🚫        | `test_change_detection.py::test_whitespace_change_no_miss`            |
| Decorator on stage function     | ❌        | **NO TEST** - decorators on the stage itself not tracked              |
| Async vs sync change            | ✅        | `test_change_detection.py::test_async_sync_change_causes_miss`        |

---

## 2. Same-Module Dependencies

| Change Type                                          | Detected? | Test Reference                                                                                                                      |
| ---------------------------------------------------- | --------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| Helper function body change                          | ✅        | `test_fingerprint.py::test_helper_function_captured`                                                                                |
| Helper function via alias (`f = helper; f()`)        | ✅        | `test_fingerprint.py::test_aliased_function_captured`                                                                               |
| Transitive helper (helper's helper)                  | ✅        | `test_fingerprint.py::test_transitive_dependencies_captured`                                                                        |
| Distinct reached objects share a manifest key and disagree on a value entry or an explicit absence, including two writes inside one node | Error | `test_shared_key_refusal.py::test_objects_under_one_key_that_differ_in_an_entry_refuse_the_stage` |
| Objects under one key have equal observations; either definition's body changes | Accepted; body edit changes the manifest | `test_shared_key_refusal.py::test_objects_under_one_key_with_equal_observations_are_fingerprinted`, `::test_a_body_edit_under_a_shared_key_with_equal_values_changes_the_manifest` |
| Literal absences compare by value and type without entering the manifest | Error on disagreement; no absence entry | `test_shared_key_refusal.py::test_an_explicit_absence_never_enters_the_manifest`, `::test_objects_under_one_key_that_differ_in_an_entry_refuse_the_stage` |
| A user function, class or module, a library module or callable, or a partial held as a default, a class attribute, beside a value or another kind of absence (those, a logger, a pipeline input, a literal) under one key; two of one kind held there | Error beside a value or another kind, a user module beside a library module included, and for two library modules of different names; two of one kind that carry the same are accepted with no absence entry | `test_shared_key_refusal.py::test_objects_under_one_key_that_differ_in_an_entry_refuse_the_stage`, `::test_two_defaults_of_different_kinds_of_absence_refuse_the_stage`, `::test_two_defaults_of_one_kind_of_absence_are_fingerprinted`, `::test_objects_under_one_key_with_equal_observations_are_fingerprinted` |
| Shared-key refusal under unsafe fingerprinting | Warning; preserves first-reached entries across nodes and last-written entries inside one node | `test_shared_key_refusal.py::test_unsafe_fingerprinting_warns_and_keeps_mains_manifest` |
| A stage with conflicting observations has a manifest cached under an earlier schema | Cache miss and refusal | `test_shared_key_refusal.py::test_a_manifest_an_earlier_pivot_cached_is_walked_again_and_refused` |
| Two definitions of one qualified name have equal values and different code; the AST-hash cache is warm | Warm and cold manifests agree | `test_shared_key_refusal.py::test_a_warm_ast_hash_cache_gives_the_cold_manifest` |
| Two modules loaded under one name hold different values, read by one function, separate functions or a body import | Error naming both module files and reaches | `test_shared_key_refusal.py::test_two_modules_loaded_under_one_name_that_differ_refuse_the_stage` |
| A shared-key refusal's text: the key, the entry, each object's definition and reach, and the fix that fits (rename, a name of its own for each module, a definition of its own, a class statement each, `functools.wraps`, the owners that decide, or StageParams alone where Pivot cannot tell which object to change), including bound-method holders and file-less modules | Error text pinned exactly | `test_shared_key_refusal.py::test_the_refusal_names_each_object_its_reach_and_the_fix_that_fits` |
| A function closes over a module, with conflicting values under one entry | Error; the module is not treated as a wrapped callable | `test_shared_key_refusal.py::test_a_function_that_holds_a_module_in_a_cell_is_no_wrapper` |
| A module-level list of factory closures the stage reads | Error: the non-scalar capture refusal, with no shared-key refusal beside it | `test_shared_key_refusal.py::test_a_container_of_factory_closures_is_refused_as_a_non_scalar_capture` |
| A stage with a shared-key conflict and another refusal | One error holds both refusals | `test_shared_key_refusal.py::test_a_shared_key_refusal_is_collected_with_the_stages_other_refusals` |
| A function reads its module global, and a second module loaded from that file under one name holds it too (both listed at one line) | Error naming the module's key alone, with the advice to give each module a name of its own | `test_shared_key_refusal.py::test_a_function_and_a_module_from_one_file_under_one_name_are_renamed` |
| Each refused case in `_CASES`, one per kind of object, meeting place and relation, two of them again with their globals renamed (a preloaded file's other text is pinned by `test_loaded_source.py`) | Header names only the keys the writes are built from; each object's definition, the note line and the fix are the case's; the text is the same with the objects and the reached nodes in reverse order | `test_shared_key_refusal.py::test_each_case_of_the_refusal_names_its_keys_definitions_and_fix` |
| Each refused case in `_CASES` under unsafe fingerprinting | The error is built without raising, so the refusal is a warning and the stage is fingerprinted | `test_shared_key_refusal.py::test_each_case_of_the_refusal_is_a_warning_under_unsafe_fingerprinting` |
| Each refused fixture in `_CASES` and `_REFUSED` with the fix its error gives applied to the objects the error names, and nothing else changed (StageParams alone: the stage takes one object's value from a `StageParams` field); a case of two causes is refused again, by a different error, with the other cause's fix, which is applied in turn | The stage is fingerprinted, and its manifest holds each object's value under a key of its own | `test_shared_key_refusal.py::test_each_case_with_the_fix_its_error_gives_is_fingerprinted` |
| Global primitive constant                            | ✅        | `test_fingerprint.py::test_constant_captured`, `test_fingerprint.py::test_multiple_constants_captured`                              |
| Global primitive constant change                     | ✅        | `test_change_detection.py::test_global_constant_change_causes_miss`                                                                 |
| Global tuple, frozenset of scalars, or compiled regex | ✅ | `test_safe_fingerprinting.py::test_immutable_capture_is_tracked_by_value`, `test_safe_fingerprinting.py::test_editing_immutable_capture_changes_fingerprint`, `test_manifest_cache_cli.py::test_editing_immutable_module_value_reruns_stage` |
| Global list, dict, set, nested tuple, enum, or class instance | ✅ (error) | `test_safe_fingerprinting.py::test_non_scalar_closure_capture_raises` |
| Unsafe fingerprinting (refusal downgraded to a warning): result kept out of the run cache, by `pivot repro` and `pivot commit` | ✅ | `test_safe_fingerprinting.py::test_unsafe_result_is_kept_out_of_the_run_cache`, control `test_safe_fingerprinting.py::test_safe_result_is_filed_in_the_run_cache` |
| `pivot config set core.unsafe_fingerprinting true` | ✅ | `test_safe_fingerprinting.py::test_config_set_accepts_unsafe_fingerprinting` |
| Non-scalar module attribute                          | ✅ (error) | `test_integration.py::test_non_scalar_module_attribute_raises`                                                                      |
| Method bound to an instance (`Scaler(3).apply`, `default_rng(0).normal`) as a global, cell or `module.NAME` | ✅ (error) | `test_safe_fingerprinting.py::test_non_scalar_closure_capture_raises`, `test_integration.py::test_non_scalar_module_attribute_raises`, `test_manifest_cache_cli.py::test_method_bound_to_an_instance_is_an_error` |
| Method bound to an instance, or a callable instance, inside a partial argument or a loader config field: formed with its receiver's state, its class walked (a receiver whose state no form reads, `default_rng(0).normal`, is refused) | ✅ | `test_safe_fingerprinting.py::test_a_method_bound_to_an_instance_in_a_partials_arguments_is_formed_with_its_receiver`, `test_manifest_cache_cli.py::test_user_callable_instance_bound_in_config_is_walked_as_its_class` |
| Enum member in a value (a partial, a dataclass default) whose value comes from another module: the member is formed with its value; a library Enum's member too | ✅ | `test_fingerprint_gaps.py::test_an_edit_to_the_value_of_an_enum_member_a_value_holds_reruns_its_stage`, `test_fingerprint.py::test_a_library_enum_members_value_is_in_the_partials_form` |
| Type expression in a value (`list[int]`, `Optional[str]`, `str \| None`, the field types of a `make_dataclass`, call-made `NamedTuple` or `TypedDict`, a loader config field): formed by origin and arguments, not refused | ✅ | `test_fingerprint_gaps.py::test_a_type_expression_inside_a_value_runs_and_caches` |
| A `type()` class on 1,100 bases (held or named), values nested 1,000 deep | ✅ (runs and caches) | `test_fingerprint_gaps.py::test_classes_and_values_deeper_than_the_recursion_limit_run_and_cache` |
| A helper chain deeper than the recursion limit | ✅ (fingerprints every helper without recursive node expansion; does not execute the chain) | `test_fingerprint.py::test_a_helper_chain_deeper_than_the_recursion_limit_is_fingerprinted` |
| User code a value's members, subclass or wrapper define (a member's `__hash__`, a mapping's `items`, a numpy scalar's `dtype`, an `lru_cache`'s `cache_parameters`, a descriptor's `__get__`, a class attribute's `__getattr__`, a metaclass `__getattribute__`): never run; a value it would take refuses the stage by name | ✅ | `test_fingerprint_gaps.py::test_a_value_is_formed_without_running_the_code_of_its_members_or_subclass`, `::test_a_value_whose_reading_would_run_user_code_is_refused_by_name`, `test_fingerprint.py::test_a_captured_instance_whose_metaclass_reads_attributes_in_code_is_refused_running_no_hook` |
| A `StageParams` method reads `self.model_config`: recorded by its form (the schema hash leaves `title` out) | ✅ | `test_fingerprint_gaps.py::test_an_edit_to_the_model_config_a_stage_params_method_reads_reruns_its_stage` |
| A cache hit follows a set member's rank and a dict value's key into a value; a looping C cache wrapper is refused; dict entries in any insertion order; a model rebuilt with another default in the same process | Yes | `test_fingerprint.py::test_a_cache_hit_reaches_the_classes_inside_a_set_and_a_dict_again`, `::test_a_cache_wrapper_whose_wrapped_chain_loops_is_refused`, `test_determinism.py::test_a_dict_partial_argument_has_one_fingerprint_in_any_insertion_order`, `test_fingerprint.py::test_a_model_rebuilt_with_a_readable_default_is_accepted_in_the_next_pass` |
| A two-function Python `__wrapped__` cycle is refused by both names | Error | `test_fingerprint_gaps.py::test_a_two_function_wrapped_cycle_is_refused_by_name` |
| A numpy scalar subclass tracks its runtime slot state, warm and after a fingerprint reset | Yes | `test_fingerprint_gaps.py::test_an_edit_in_a_numpy_scalar_slot_reruns_its_stage` |
| A user `types.GenericAlias` subclass in a partial is refused rather than accepted without its methods or slots | Error | `test_fingerprint_gaps.py::test_a_user_generic_alias_subclass_is_refused_instead_of_losing_its_code_or_state` |
| An exact stdlib Callable alias in a partial and a Python wrapper targeting a library function | Runs and caches | `test_fingerprint_gaps.py::test_a_stdlib_alias_or_library_wrapped_target_runs_and_caches` |
| A mixed Python/C wrapper cycle through cache, lru_cache, a partial's own metadata or its target, or a partial nested inside state, is refused by name; a native cache's self-loop in a partial argument is refused in strict and unsafe modes | Error | `test_fingerprint_gaps.py::test_a_mixed_python_and_c_wrapper_cycle_is_refused_by_name`, `::test_a_partial_metadata_loop_inside_a_value_is_refused`, `::test_a_native_cache_metadata_loop_in_a_partial_argument_is_refused` |
| A terminating user wrapper chain keeps each function's own code, module reads and native cache settings over user code; 32- and 500-link chains rerun on edit, while an over-limit chain refuses by name | Reruns after code, module-value, `typed` or `maxsize` edits, then caches warm and after reset | `test_fingerprint_gaps.py::test_a_nonlooping_c_wrapper_keeps_each_functions_code`, `::test_a_nonlooping_wrapped_cache_tracks_its_native_settings`, `::test_a_terminating_wrapped_chain_reruns_on_a_module_value_edit`, `::test_a_native_cache_in_a_partial_argument_reruns_on_a_module_value_edit`, `::test_a_wrapped_chain_past_the_depth_limit_is_refused_by_name` |
| Library roots (plain, cache, lru_cache) keep their project-value reads; library helpers and wrappers keep main's by-name boundary, including a private Lock closure | Main's run/cache/rerun and refusal outcomes, warm and after reset | `test_library_callable_cli.py::test_library_callable_matches_mains_run_cache_and_rerun`, `::test_library_root_keeps_mains_private_lock_refusal`, `test_fingerprint_gaps.py::test_a_library_defined_stage_keeps_its_project_value_dependencies` |
| A Python wrapper above a by-name mark does not validate metadata below the mark | Runs and caches even with a marked self-loop; only the wrapper's code edit reruns | `test_fingerprint_gaps.py::test_a_wrapped_by_name_boundary_hides_only_the_marked_metadata_loop` |
| A wrapped, cached or partialmethod member reads `self.SUFFIX` on a captured instance's class | Reruns on the settings edit, then caches warm and after reset | `test_fingerprint_gaps.py::test_a_wrapped_method_keeps_its_receiver_class_attribute_reads`, `::test_a_partialmethod_keeps_its_receiver_class_attribute_reads` |
| Outer `typed` or `maxsize` edit on stacked native caches when `update_wrapper` copied the inner `cache_parameters` | Not detected (accepted limitation) | `docs/concepts/fingerprinting.md` |
| A native cache over library code (`cache(pow)`) has no settings entries, as on main; a user wrapper still owns its code when wraps copies library metadata | Library settings edits stay cached; user-wrapper settings reads rerun | `test_fingerprint.py::test_a_cache_over_library_code_keeps_mains_by_name_settings_limit`, `test_library_callable_cli.py::test_user_wraps_library_keeps_its_own_project_reads` |
| A ring of 200 factory classes, made by `type()` or a class statement | Runs and caches | `test_fingerprint_gaps.py::test_a_long_ring_of_captured_classes_runs_and_caches` |
| An OrderedDict with user-defined keys, also as a subclass or through a proxy, is refused before reading order can hash its keys | Error, no hook calls | `test_fingerprint_gaps.py::test_reading_ordered_dict_order_runs_no_user_key_hash` |
| A top-level loader whose metaclass defines an attribute hook | Error, no hook calls | `test_fingerprint_gaps.py::test_a_top_level_loader_with_a_metaclass_attribute_hook_is_refused_before_class_reads` |
| Schema fingerprinting releases transient model classes after its pass | Yes | `test_fingerprint_gaps.py::test_schema_fingerprinting_releases_transient_models_after_its_pass` |
| Method bound to a Logger, a scalar, a class or a library module's own state (`np.random.normal`) | 🚫 | `test_safe_fingerprinting.py::test_methods_bound_to_a_logger_scalar_or_library_are_allowed`, `test_manifest_cache_cli.py::test_method_bound_to_a_scalar_class_or_library_is_allowed` |
| Unknown library instance in a partial argument or loader config | ✅ (error) | `test_fingerprint.py::test_unknown_library_value_inside_a_partial_is_refused`, `::test_a_known_library_value_or_a_loader_adds_no_class_walk_and_an_opaque_one_is_refused` |
| Pydantic schema hash (model_json_schema)             | ✅        | `test_pydantic_defaults.py::test_pydantic_default_data_captured`                                                                    |
| Pydantic class in type hint                          | ✅        | `test_pydantic_defaults.py::test_pydantic_class_captured_from_type_hint`                                                           |
| Pydantic class read as a global (`Out().scale`), import-time field default | ✅ | `test_manifest_cache_cli.py::test_value_read_through_a_class_at_import_reruns_stage` |
| Class attribute read as `Config.SCALE`, `self.SCALE`, `cls.SCALE`, `type(self).SCALE`, or literal `getattr` | ✅ | `test_fingerprint.py::test_class_attributes_a_stage_reads_are_tracked_one_by_one`, `::test_class_attribute_read_through_an_instance_is_tracked`, `test_manifest_cache_cli.py::test_value_read_through_a_class_at_import_reruns_stage` |
| Non-scalar class attribute read as `Config.COLUMNS` | ✅ (error) | `test_manifest_cache_cli.py::test_non_scalar_class_attribute_is_an_error` |
| Class attribute the language or a library defines (`NamedTuple._fields`, `Enum._member_names_`, an inherited stdlib dict, a property object) | 🚫 (class AST only) | `test_manifest_cache_cli.py::test_class_attribute_the_language_or_a_library_defines_is_not_refused` |
| `settings.Config.SCALE` (class reached through a user module) | ✅ | `test_manifest_cache_cli.py::test_class_attribute_read_through_a_module_at_import_reruns_stage`, `test_manifest_cache_cli.py::test_class_attribute_through_a_module_follows_the_class_rule`, `test_manifest_cache_cli.py::test_non_scalar_class_attribute_through_a_module_is_an_error` |
| `settings.log`, `settings.ROUND` (a partial), `settings.AGG` (`np.mean`) | ✅ (same rule as the global form) | `test_manifest_cache_cli.py::test_logger_partial_and_library_function_read_through_a_module_are_accepted`, `test_manifest_cache_cli.py::test_library_function_rebound_in_a_module_reruns_stage` |
| `pkg.sub.helper`, `pkg.sub.SCALE` (submodule through its package) | ✅ | `test_manifest_cache_cli.py::test_submodule_read_through_its_package_is_tracked` |
| `Outer.Inner.X`, a `StageParams` `ClassVar`, or a module read through a local alias | ❌ | Not tracked; documented in `docs/architecture/fingerprinting.md` (use `StageParams`) |
| Class definition change                              | ✅        | `test_change_detection.py::test_class_definition_change_causes_miss`                                                               |
| Class method change                                  | ✅        | `test_change_detection.py::test_class_definition_change_causes_miss` (class AST includes methods)                                  |
| Global read only inside a method of a user class (`Scaler().apply` reads `SCALE`) | ✅ | `test_change_detection.py::test_method_global_change_causes_miss` |
| Compiled regex read only inside a method, class imported from another module (`ScopeWalk().step`) | ✅ | `test_change_detection.py::test_method_regex_change_causes_miss` |
| Helper called only from a classmethod (`Runner.go` calls `bump`) | ✅ | `test_change_detection.py::test_method_helper_change_causes_miss` |
| Callable class member (`partial`, `partialmethod`, nested class) | ✅ | `test_fingerprint_gaps.py::test_class_member_edit_reruns_stage` |
| Callable instance class member | ✅ (error) | `test_fingerprint_gaps.py::test_dataclass_callable_member_is_refused` |
| Decorator wrapper body on a class method | ✅ | `test_fingerprint_gaps.py::test_decorated_method_wrapper_edit_reruns_stage` |
| Data class method reading a global (method walked, not refused) | ✅ | `test_change_detection.py::test_dataclass_method_reading_global_is_walked` |
| Data class default from a module value | ✅ | `test_fingerprint_gaps.py::test_class_member_edit_reruns_stage[dataclass-field-default]` |
| In-body `from X import` of a mutable loaded module value | ✅ (error) | `test_change_detection.py::test_in_body_from_import_of_non_scalar_is_refused` |
| Relative in-body import (`from .sibling import value`) | ✅ | `test_change_detection.py::test_relative_in_body_import_change_causes_miss` |
| Unloaded body import refused without running it | ✅ (error) | `test_fingerprint_gaps.py::test_guarded_unloaded_body_import_is_refused_without_running_it`, `test_change_detection.py::test_unloaded_body_import_is_refused_without_running_it` |
| Static body import of a loaded submodule (`import pkg.sub`, `from pkg import sub`) | ✅ | `test_fingerprint_gaps.py::test_static_body_import_of_loaded_submodule_is_reused` |
| Class base/field annotation dependencies, a `TypedDict`'s statement base included | ✅ | `test_fingerprint.py::test_a_class_walk_tracks_its_bases_and_annotations`, `::test_a_typed_dict_walks_the_base_its_class_statement_names` |
| StageParams `@property` method change                | ✅        | `test_change_detection.py::test_stageparams_property_change_causes_miss`                                                           |
| StageParams regular method change                    | ✅        | `test_change_detection.py::test_stageparams_method_change_causes_miss`                                                             |
| StageParams `ClassVar` change                        | ✅        | `test_change_detection.py::test_stageparams_class_variable_change_causes_miss`                                                     |
| Nested function body change                          | ✅        | `test_fingerprint.py::test_nested_function_not_in_globals` (detected via parent AST hash)                                          |
| Globals referenced only by nested functions          | ✅        | `test_change_detection.py::test_nested_function_global_reference_detected`, `test_change_detection.py::test_nested_function_global_change_causes_miss` |
| Attribute read in nested code named like a module-level stage or value (`w.split()` beside the stage `split`, `params.LIMIT` beside `LIMIT = 3`), also in the stage's own body: no edge, no refusal, an edit to the unrelated value keeps the manifest and the manifest-cache hit | 🚫 | `test_nested_code_globals.py::test_an_attribute_read_in_nested_code_adds_no_edge_to_the_global_of_its_name` (`N1-generator`, `N2-lambda`, `N3-nested-def`), `::test_status_of_a_stage_whose_nested_code_reads_an_attribute_named_like_a_stage`, `::test_an_attribute_read_in_the_stages_own_body_adds_no_edge_to_the_global_of_its_name`, `::test_an_attribute_named_like_a_scalar_global_records_no_constant_and_no_change`, `::test_an_attribute_named_like_a_scalar_global_keeps_the_manifest_cache_hit`, `test_change_detection.py::test_nested_function_attribute_named_like_a_global_function_is_not_captured` |
| Scalar global or helper read by nested code (generator expression, lambda, nested `def`): the scalar recorded by value, no builtin entry; a value edit misses the manifest cache | ✅ | `test_nested_code_globals.py::test_a_scalar_global_nested_code_reads_is_recorded_by_its_value` (`N5-generator`, `N5-lambda`, `N5-nested-def`), `::test_nested_code_reading_no_attribute_records_its_helper_and_constant` |
| Mutable global (a dict) read by nested code | ✅ (error) | `test_nested_code_globals.py::test_a_mutable_global_nested_code_reads_is_refused` (`N6-generator`, `N6-lambda`, `N6-nested-def`) |
| Global read by a nested class body or generic class body (`LOAD_NAME`), or by an annotation scope inside a class body (a `type` alias, a generic method's annotations: `LOAD_FROM_DICT_OR_GLOBALS`) | ✅ | `test_nested_code_globals.py::test_a_global_a_nested_class_body_or_annotation_scope_reads_is_recorded` (`N7-class-body`, `N7-generic-class-body`, `N7-type-alias-in-class-body`, `N7-generic-method-annotation`) |
| Nested code calls a stage by name (`split(w)`): refused through the stage wrapper | ✅ (error) | `test_nested_code_globals.py::test_nested_code_that_calls_a_stage_by_name_is_refused_through_it` (`N9-generator`, `N9-lambda`, `N9-nested-def`) |
| Global that nested code only assigns or deletes (`global MARK`, `MARK = ...`, `del MARK`) | 🚫 | `test_nested_code_globals.py::test_a_global_nested_code_only_assigns_or_deletes_is_not_recorded` (`N11-store`, `N11-store-and-delete`) |
| Global that nested code reads before assigning (`MARK = MARK + len(w)`): recorded by value | ✅ | `test_nested_code_globals.py::test_a_global_nested_code_reads_before_assigning_is_recorded` |
| Project module a nested function imports (`import ncg_scale`, `from ncg_scale import scale`) | ✅ | `test_nested_code_globals.py::test_a_project_module_a_nested_function_imports_stays_tracked` (`N12-from-import`, `N12-import`) |
| Helper starting with `_` prefix                      | ✅        | `test_change_detection.py::test_underscore_helper_change_detected`                                                                 |
| Stdlib callable via its module (e.g., `typing.cast`) | 🚫        | `test_fingerprint.py::test_stdlib_callable_in_closure_does_not_raise`                                                              |
| Name rebound to another library function (`agg = np.mean` → `np.median`, from-import, partial) | ✅ | `test_manifest_cache_cli.py::test_rebinding_a_library_function_reruns_stage` |
| Library function chosen at import (`getattr(np, os.environ[...])`) | ✅ | `test_manifest_cache_cli.py::test_library_function_chosen_at_import_reruns_stage` |
| Library function in loader config stays cached | 🚫 | `test_manifest_cache_cli.py::test_library_function_in_loader_config_stays_cached` |
| `logging.Logger` in closure                          | 🚫        | Loggers are functionally irrelevant for cache invalidation                                                                          |
| Helper starting with `__` dunder                     | ❌        | `test_fingerprint.py::test_fingerprint_with_underscore_globals`                                                                     |

---

## 3. Cross-Module Dependencies (Module-Level Imports)

### 3.1 Direct Import (`from X import func`)

| Change Type                           | Detected? | Test Reference                                                               |
| ------------------------------------- | --------- | ---------------------------------------------------------------------------- |
| Imported function body change         | ✅        | `test_integration.py::test_direct_import_change_detected`                    |
| Imported function change (end-to-end) | ✅        | `test_change_detection.py::test_helper_via_direct_import_change_causes_miss` |
| Transitive dependency change          | ✅        | `test_integration.py::test_transitive_change_detected`                       |
| Imported constant                     | ✅        | `test_fingerprint.py::test_constant_captured` (same mechanism)               |
| Imported class                        | ✅        | `test_change_detection.py::test_class_definition_tracked_with_class_prefix`  |

### 3.2 Module Attribute (`import X; X.func()`)

| Change Type                         | Detected? | Test Reference                                                                          |
| ----------------------------------- | --------- | --------------------------------------------------------------------------------------- |
| Module function body change         | ✅        | `test_integration.py::test_module_attr_change_detected`                                 |
| Module function change (end-to-end) | ✅        | `test_change_detection.py::test_helper_via_module_attr_change_causes_miss`              |
| Module immutable tuple, frozenset, or compiled regex | ✅ | `test_manifest_cache_cli.py::test_editing_immutable_module_value_reruns_stage` |
| Module constant                     | ✅        | `test_integration.py::test_constant_via_module_attr_captured`                           |
| Module constant captured            | ✅        | `test_change_detection.py::test_module_constant_captured_via_module_attr`               |
| Nested attribute (`X.sub.func`)     | ⚠️        | `test_fingerprint.py::test_extract_nested_attr_access` (extracted but not fully tested) |
| Multiple attrs from same module     | ✅ | `test_fingerprint.py::test_extract_multiple_attrs_same_module` |
| Both import styles in same stage    | ✅        | `test_integration.py::test_both_import_styles_in_same_stage`                            |
| The project's module in a package it shares with an installed library (a namespace package with a directory in `site-packages`, a regular library package whose `__init__` extends its `__path__`), which discovery pickles by value, read through the package's name (`import company.local`, `company.local.f()`) by the stage, by a helper module, by an output writer's `save` the worker runs, or through a deeper shared namespace package (`company.sub.local`); read as the module `from company import local` bound, or only as a function `from company.local import value` bound, of a module holding a lock no stage reads and that cloudpickle cannot pickle; or held in a `PYTHONPATH` entry, which cloudpickle pickles by reference, and read by the stage or only inside a lambda, whose names cloudpickle does not follow: one byte changed in it | ✅ (the stage runs in the worker and writes what a plain run of its module writes: the coordinator sends the module with the stage, or its name where cloudpickle pickles it by reference, which the worker imports, and the worker binds it on the package; stale on that module's `func:` entry alone) | `test_installed_distributions_namespace.py::test_the_projects_part_of_a_shared_package_read_through_its_name_runs_and_reruns_on_an_edit` (`top-name`, `helper-module`, `writer-class`, `pkgutil-package`, `deeper-chain`, `from-import`, `function-import`, `pythonpath-by-reference`, `lambda-by-reference`) |
| Such a module in a `PYTHONPATH` entry, sent by name, whose second import, in the worker, raises (also a `RuntimeError` whose message has two lines, or one that carries a note), exits (`SystemExit(3)`), is interrupted (`KeyboardInterrupt`) or raises a `SyntaxError`, with two workers (`core.max_workers 2`): a stage that reads it only behind a variable that is not set in this run, and another stage that reads nothing of it | ✅ (as in 0.10.4, both stages run and write their outputs; the first stage's output holds one warning that names the module and the error's type and message, on one line, with both lines of a two-line message and without the note, and says the module is not bound; the other stage's holds none) | `test_installed_distributions_namespace.py::test_a_module_sent_by_name_whose_import_fails_warns_and_fails_only_a_stage_that_reads_it` (`raises`, `raises-on-two-lines`, `raises-with-a-note`, `exits`, `is-interrupted`, `syntax-error`) |
| Such a module, whose import in the worker fails so, read by a stage only inside a lambda | ❌ (stated limit, as in 0.10.4: nothing in the worker binds the module, and the stage fails with `AttributeError`, its output holding the warning) | `test_installed_distributions_namespace.py::test_a_module_sent_by_name_whose_import_fails_warns_and_fails_only_a_stage_that_reads_it` (`raises`, `raises-on-two-lines`, `raises-with-a-note`, `exits`, `is-interrupted`, `syntax-error`) |
| Such a module that binds a class of the project's top-level module (`from common import Kind`), compared by identity with the stage's own, or holds a value `pipeline.py` sets (`company.config.MODE = "prod"`) | ✅ (the stage writes what a plain run writes: one copy of the class, and the value the coordinator holds) | `test_installed_distributions_namespace.py::test_the_projects_part_of_a_shared_package_reaches_the_worker_as_the_coordinator_holds_it` (`a-class-of-a-top-level-module`, `a-value-pipeline-py-sets`) |
| The project's module in such a package, holding a value cloudpickle cannot pickle, read through the package's name only by code of a module in a `PYTHONPATH` entry that imports it itself, which the worker imports by name: a function, a static method, a class method, a function under a `functools.wraps` decorator, the wrapper of a decorator without it, a lambda, a function under `functools.cache`, a property's getter; one byte changed in it | ✅ (the stage runs: the module is not sent, and that module's import loads it from its file; stale on that module's `func:` entry alone) | `test_installed_distributions_namespace_worker.py::test_a_submodule_that_cannot_be_pickled_is_found_where_its_reader_imports_it_by_name` (`function-importing-it`, `staticmethod`, `classmethod`, `wraps-decorator`, `decorator-without-wraps`, `lambda`, `functools-cache`, `property`) |
| Such a module read so by a function of a module in a `PYTHONPATH` entry that imports `company` alone | ❌ (stated limit, as in 0.10.4: nothing in the worker binds the module, and the stage fails there with `AttributeError`) | `test_installed_distributions_namespace_worker.py::test_a_submodule_that_cannot_be_pickled_is_missing_where_its_reader_imports_the_package_alone` |
| Such a module holding a value cloudpickle cannot pickle, which the stage's own code reads through the package's name | ❌ (stated limit, as in 0.10.4: the stage fails as the pickling of its worker's call fails) | `test_installed_distributions_namespace_worker.py::test_a_stage_whose_own_code_reads_a_part_that_cannot_be_pickled_fails_as_its_pickling_fails` |
| Such a module read through the package's name only by a lambda that a module in a `PYTHONPATH` entry binds and the stage calls itself (`from helper import read`), which cloudpickle pickles by value whatever its module: one byte changed in it | ✅ (the stage runs, the module sent with it, and is stale on that module's `func:` entry alone) | `test_installed_distributions_namespace_worker.py::test_a_lambda_of_a_module_sent_by_reference_that_reads_the_projects_part_gets_it` |
| A value no fingerprint records (a list) in such a module, read through the package's name | ✅ (error; its reach names the submodule step in words) | `test_worker_imports.py::test_a_refusal_reached_through_a_submodule_of_a_library_package_names_the_submodule` |
| Such a module read by several modules (two helper modules and an output writer's `save`) | ✅ (one name, whatever part of the walk read it) | `test_worker_imports.py::test_a_submodule_read_in_several_parts_of_a_walk_is_one_name` |
| Such a module bound on its package after the stage's manifest was cached, with no file the cache checks changed | ✅ (a cache hit re-reads which submodules the package holds, and the stage's walk takes it) | `test_worker_imports.py::test_a_manifest_cache_hit_walks_a_submodule_bound_on_its_package_since_the_walk` |
| Such a module, sent by value, that holds a lock, which cloudpickle cannot pickle, once a stage's dispatch in the run tried it and sent it; or that held one in an earlier run of the same pipeline in the same process, and holds none since | ✅ (the coordinator tries a module once in an engine run and again in the next: the later dispatch of the run sends it untried, and the next run sends it, where the stage writes its value) | `test_worker_imports.py::test_a_module_sent_by_value_is_tried_once_in_an_engine_run`, `::test_a_module_that_did_not_pickle_alone_is_tried_again_in_the_next_run` |
| Such a module a later import session took out of `sys.modules` while its package still holds it | ✅ (not walked) | `test_worker_imports.py::test_a_submodule_a_later_import_session_removed_is_not_walked` |
| A module under the project root in a library's package (a namespace package with a directory in `site-packages`, also a project package below it and that package's module; a library's regular package whose `__init__` extends its `__path__`), and one in a project package (a regular one, or a namespace package with its one directory in the root) | ✅ (discovery registers by value `pipeline.py` and every one of them, as 0.10.4 does, and not the library's package) | `test_worker_imports.py::test_discovery_registers_every_module_under_the_root_by_value` (`library-namespace-package`, `library-regular-package`, `project-regular-package`, `project-namespace-package`) |
| A `pipeline.py` discovery loads from a directory of the project root (`<directory>.pipeline`), also one named as a library's namespace package the program holds | ✅ (registered by value, with the package discovery makes of the directory) | `test_worker_imports.py::test_a_pipeline_module_discovery_loads_from_a_directory_goes_by_value` (`project-directory`, `library-package-name`) |
| A stage defined in a module of a `PYTHONPATH` entry that holds a class of such a module (`from company.local import Mode`) and reads the module through the package's name in its own code, also asserting the module holds that class, or only through a helper module in that entry | ✅ (the stage writes what a plain run writes: its `Mode` is the class of the module sent with it) | `test_installed_distributions_namespace_worker.py::test_a_stage_and_the_submodule_it_reads_through_its_package_hold_one_copy_of_its_values` (`own-code`, `one-module`, `through-a-helper`) |
| A stage that holds a class of such a module (`Mode`) while other code reads it: its package `company.sub`, which cloudpickle pickles by reference, so the coordinator sends its name and the worker imports it (the stage reading `company.sub.local` inside a lambda); `company/other.py`, read only by a helper in a `PYTHONPATH` entry, which reads `company.local` through the package as it is imported, imports it, or binds `Mode` itself; a helper in a `PYTHONPATH` entry that binds `Mode` itself, whose import loads `company.local` from its file; `company/local.py` holding `Kind` of `company/other.py` (`from company.other import Kind`), which a helper checks | ✅ (the stage writes what a plain run writes: one copy of each module sent by value, and the worker leaves bound what its own import bound) | `test_installed_distributions_namespace_worker.py::test_a_stage_holding_a_class_of_the_projects_part_writes_what_a_plain_run_writes` (`package-imported-by-name`, `read-by-another-sent-module`, `imported-by-another-sent-module`, `another-sent-module-holds-the-class`, `a-helper-imported-by-name-holds-the-class`, `a-class-another-part-holds`) |
| Such a module, `company/other.py`, registering its `Kind` in the library as it is imported | ❌ (stated limit, which 0.10.4 has too: its import-time code does not run in the worker, and the registry there is empty, `fast:missing`; 0.10.4 fails this stage earlier, with `AttributeError`, as it binds neither module on the package) | `test_installed_distributions_namespace_worker.py::test_the_import_time_code_of_a_module_sent_by_value_does_not_run_in_the_worker` |
| Such a module holding a value cloudpickle cannot pickle, of which the stage holds a function (`from company.local import name`), read through the package's name only by a helper in a `PYTHONPATH` entry that imports it | ✅ (the stage runs: its `name` is pickled by value alone, the module is not sent, and the helper's import loads it from its file) | `test_installed_distributions_namespace_worker.py::test_a_submodule_whose_function_the_stage_holds_and_that_cannot_be_pickled_is_imported_by_name` |
| Such a module whose second import raises, exits (`SystemExit(3)`) or is interrupted (`KeyboardInterrupt`), read through the package's name by the stage | ✅ (the stage runs and writes what a plain run writes: nothing imports the module in the worker) | `test_installed_distributions_namespace_worker.py::test_the_projects_part_runs_where_a_second_import_of_it_would_fail` (`raises`, `exits`, `is-interrupted`) |
| Two stages in one worker (`core.max_workers 1`), each reading such a module through the package's name: the second compares the module it reads so with its own (`from company import local`), or reads it through a helper whose import loads it from its file, also after the first imported it by name (`__import__`), which binds it over the sent copy | ✅ (both write what a plain run writes: the binding made for the first stage, and only that one, is removed after it) | `test_installed_distributions_namespace_worker.py::test_a_later_stage_in_the_same_worker_reads_the_one_module_a_plain_run_holds` (`each-stage-its-sent-module`, `a-later-import-by-name`, `an-import-in-the-first-stage-rebinds-it`) |
| A stage that holds `Mode` of such a module, pickled by value, while a helper in a `PYTHONPATH` entry that the worker imports by name imports the module itself, then a second stage in the same worker | ❌ (stated limit, as in 0.10.4: the first stage's `Mode` and the module the helper's import loaded are two copies, `t3:slow`; the second writes `fast`, as a plain run does) | `test_installed_distributions_namespace_worker.py::test_code_pickled_by_value_and_code_imported_by_name_hold_two_copies_of_the_projects_part` |
| Such a module edited by an upstream stage after discovery | ✅ (the stage runs the code discovery loaded, as a plain run of both stages in one process does, with no warning, and the next run finds it stale on that module's `func:` entry and reruns it) | `test_installed_distributions_namespace_worker.py::test_an_edit_of_the_projects_part_after_discovery_runs_the_loaded_code_and_reruns_the_stage` |
| A function of such a module, sent by value, that rebinds one of the module's globals (`global COUNT`, then `COUNT += 1`), and code that then reads that global through the package's name (`company.local.COUNT`): the stage writes `1:0`, where a plain run writes `1:1` | ❌ (stated limit) | Documented in `docs/architecture/fingerprinting.md` |
| A regular package of the project below the shared one (`company/proj/__init__.py`), sent by value, one of whose submodules a helper in a `PYTHONPATH` entry that the worker imports by name imports (`import company.proj.other`), and a submodule of it that the helper's import did not load, read by the stage through the package (`company.proj.mod`): the stage fails with `AttributeError`, where a plain run works | ❌ (stated limit) | Documented in `docs/architecture/fingerprinting.md` |
| The project's module in such a package, held in a `PYTHONPATH` entry, that the stage's own code reads through the package's name (`company.local.value()` in the stage function, not inside a lambda), whose import in the worker fails: cloudpickle imports it as the worker unpickles the stage's call, which breaks the worker pool, and each stage the pool runs fails with `A task has failed to un-serialize` | ❌ (stated limit) | Documented in `docs/architecture/fingerprinting.md` |
| A stage body that imports a library's regular package whose `__init__` extends its `__path__` over the project's directory (`pkgutil.extend_path`) itself (`import company` inside the stage, which no function the stage's pickle holds reads as a global), then reads the project's module through it: the stage gets the package without the module | ❌ (stated limit) | Documented in `docs/architecture/fingerprinting.md` |
| A module with no file read through a library package's name: a lazy module subclass as six's `six.moves` is, whose attribute imports a module that does not exist, or a plain module with no file and an empty `__path__` | ✅ (neither walked nor sent: the library package is recorded by name alone) | `test_worker_imports.py::test_a_lazy_module_subclass_on_a_library_module_is_neither_walked_nor_sent`, `::test_a_module_with_no_file_and_no_directory_on_a_library_package_is_not_walked` |

---

## 4. Cross-Module Dependencies (Lazy Imports Inside Function Body)

| Change Type                          | Detected? | Test Reference                                                       |
| ------------------------------------ | --------- | -------------------------------------------------------------------- |
| Loaded `from X import func` inside function | ✅ | `test_change_detection.py::test_loaded_body_import_is_tracked_as_a_helper` |
| Unloaded user module (`import m`, `from m import f`, `import pkg.sub`, `pkg.sub` read through `import pkg`) | ✅ (error) | `test_fingerprint_gaps.py::test_unloaded_user_body_import_is_refused_at_definition`, `test_fingerprint_gaps.py::test_body_import_of_unloaded_submodule_through_loaded_package_is_refused`, `test_fingerprint_gaps.py::test_preloaded_package_attribute_of_unloaded_package_is_refused` |
| Library module imported in the body | ✅ | `test_fingerprint_gaps.py::test_body_import_of_a_library_module_is_not_refused` |
| User module loaded only at run time (partial, `vars`, `exec`, manual loader) | ✅ (not reused) | `test_fingerprint_gaps.py::test_runtime_dynamic_import_makes_result_not_reusable` |
| Import from a thread an earlier stage left running | ✅ (not reused) | `test_fingerprint_gaps.py::test_import_from_a_thread_outliving_its_stage_does_not_fail_the_next_stage` |
| `@no_fingerprint(code_deps=...)` stage importing a user module | ✅ (not checked; `code_deps` tracked) | `test_runtime_import_contract.py::test_d1_no_fingerprint_stage_with_body_import_is_reused` |
| User loader `load`/`save` importing a loaded module (`dep:`/`out:` module keys); an output field named `module` (tag `out:<stage>:module:tag`) covers no module `tag`, nor does any dependency, field or stage named like an entry kind | ✅ | `test_runtime_import_contract.py::test_d2_user_loader_body_import_of_loaded_module_is_covered`, `::test_d6_an_output_named_module_does_not_cover_a_module_its_tag_names`, `test_fingerprint.py::test_covered_user_modules_reads_every_module_key_form`, `test_fingerprint_properties.py::test_no_dependency_output_or_stage_name_is_read_as_a_module_or_by_name_entry` |
| A pivot loader a loader's config holds at any depth of its form (`Outer(Inner())`, a second field, a container, a partial's arguments or keywords, a dataclass or pydantic model in a field), or a stage-level partial or a walked dataclass's field default holds: it is in its holder's form, and its class gets a top-level loader's class entries (inherited `load` included), so an edit to `Inner.load` reruns the stage (also a mapped instance), and so does swapping two loaders that look alike or editing one of two factory-made classes (keyed `<name>@<identity>` inside a value), held directly or wrapped; a chain is formed once per loader; a loader class is walked once per stage's loaders; a cycle stops, and a cycle of loaders in a set gives one manifest under any hash seed; a write-only loader counts; a callable one is refused | ✅ | `test_fingerprint_gaps.py::test_an_edit_to_a_held_loaders_code_reruns_its_stage` (5 shapes), `::test_an_edit_to_an_inherited_load_reruns_its_stage` (3 inheritances, top-level and held), `::test_an_edit_to_a_held_loaders_code_reruns_a_mapped_instance`, `::test_an_edit_to_one_of_two_factory_classes_reruns_its_stage` (edit, swap, wrapped edit), `::test_a_set_of_loaders_in_a_cycle_is_reused_under_any_hash_seed`, `test_fingerprint.py::test_a_loader_a_loader_config_holds_gets_a_top_level_loaders_fingerprint`, `::test_a_held_loaders_config_class_and_inherited_code_are_its_entries`, `::test_a_loader_that_holds_itself_is_fingerprinted_once`, `::test_a_chain_of_held_loaders_grows_by_one_loader_per_level`, `::test_a_chain_of_held_loaders_is_formed_once_per_loader`, `::test_two_classes_one_factory_made_are_each_fingerprinted`, `::test_a_swap_of_two_held_loaders_with_one_form_changes_the_manifest`, `::test_a_set_of_loaders_in_a_cycle_gives_one_manifest_in_either_order`, `::test_a_held_write_only_loader_is_fingerprinted`, `::test_a_loader_held_many_times_is_walked_once_in_a_stage`, `::test_a_loader_a_stage_walk_holds_gets_its_fingerprint_and_its_reads`, `::test_a_held_loader_that_is_callable_is_refused`, `test_worker_imports.py::test_the_module_of_a_loader_another_loader_holds_is_compared` |
| An instance of a user class that is not a pivot loader, held where a held loader is or in a StageParams default (a parameter's default, a pydantic model's field default), or a parameter default that is a user `str` subclass: it is formed by its state, and its class gets the walk a stage that names it gets (class hash, every member of its own namespace, each user base walked as its own class, refusals included), so an edit to a method the stage calls reruns it; a user base two captured classes share is walked once; a `str` subclass, an IntEnum member, an enum member, a dataclass and a pydantic model count; a class with many instances is walked once per stage, with one entry; two factory-made classes keep apart in one value (also as equal-looking members of a set) and in two values of a stage, with a class statement or `type()`; two factory classes in a cycle, in a set, give one manifest in either order; a class whose member reaches its own instance is walked once; a cache hit replays the class's reads under the path through the value, and a value that became opaque makes the hit miss with no error; forming the instance and walking its class run no metaclass `__hash__`, `__eq__`, `__mro__` or `__repr__`; a refusal says how the stage reaches the value; a class the stage names and its loader holds is cached warm and cold; a class with no source or a library class reruns nothing new under a new hash seed, a comment edit or a fresh state | ✅ | `test_fingerprint_gaps.py::test_an_edit_to_a_method_of_a_captured_instance_reruns_its_stage` (5 positions, 5 kinds), `::test_a_captured_instance_with_no_source_or_from_a_library_reruns_nothing` (9 kinds), `::test_an_edit_to_one_of_two_factory_classes_two_values_hold_reruns_its_stage` (3 shapes), `::test_a_class_the_stage_names_and_its_loader_holds_is_cached_warm_and_cold`, `test_fingerprint.py::test_a_captured_instance_gets_its_classs_walk_and_its_reads`, `::test_a_loader_config_holding_an_instance_gets_its_classs_walk`, `::test_an_instance_the_form_records_as_a_scalar_or_by_its_base_gets_its_classs_walk`, `::test_a_member_a_class_inherits_is_walked_for_a_captured_instance` (captured, named), `::test_a_user_base_two_captured_classes_share_is_walked_once`, `::test_a_str_subclass_default_gets_its_classs_walk_and_its_value_token`, `::test_a_known_library_value_or_a_loader_adds_no_class_walk_and_an_opaque_one_is_refused`, `::test_many_instances_of_one_class_walk_the_class_once_in_a_stage`, `::test_a_cache_hit_walks_a_captured_instances_class_again`, `::test_a_cache_hit_whose_value_became_opaque_misses_and_reports_nothing`, `::test_two_classes_one_factory_made_keep_apart_in_one_value` (tuple, set), `::test_two_classes_one_factory_made_keep_apart_in_two_values_of_a_stage` (4 shapes), `::test_two_classes_one_factory_made_in_a_cycle_give_one_manifest_in_either_order`, `::test_a_class_whose_member_reaches_its_own_instance_is_walked_once`, `::test_an_instance_a_held_loader_holds_is_that_loaders_entry`, `::test_instances_of_one_class_in_a_set_give_one_manifest_in_either_order`, `::test_a_captured_instance_whose_metaclass_reads_attributes_in_code_is_refused_running_no_hook` (dataclass default, loader config, partial), `::test_walking_a_held_class_runs_no_metaclass_repr`, `::test_a_captured_instance_whose_class_the_walk_refuses_refuses_the_stage` |
| A dataclass class-level default (a `ClassVar`'s too), named or captured: hashed by its form with no address and no repr of user code run (a string that looks like an address by its content, an `object()` sentinel or `__slots__ = ()` instance by its type, a `__slots__` object by its slots, a user class with a raising or address-writing repr by its attributes and slots), so it reuses its result under the same or a new hash seed, on a fresh state and after a comment edit, and an edit to another module the default is built from (a hex string, a slot value) reruns both stages; a default whose state no form reads (`random.Random`, `threading.Lock`) refuses the stage, naming the field; a dataclass default holding instances replays as it records (`s:RANK` steps) | ✅ | `test_fingerprint_gaps.py::test_a_captured_dataclass_with_class_defaults_no_form_shows_reruns_nothing_new` (3 shapes), `::test_an_edit_to_a_class_default_taken_from_another_module_reruns_its_stages` (hex string, slots object; named and captured), `test_fingerprint.py::test_a_class_default_is_hashed_by_its_state_without_an_address`, `::test_a_class_default_whose_state_no_form_reads_refuses_the_stage` (random, lock), `::test_a_dataclass_default_holding_instances_replays_as_it_records` |
| Instances held by two values of a stage swapped between them (two partials, two dataclass fields, two helpers' StageParams defaults), their classes made by a class statement or `type()`: each class keeps its identity key, so the swap reruns the stage with the swapped output | ✅ | `test_fingerprint_gaps.py::test_swapping_two_factory_classes_between_two_values_reruns_its_stage` (3 shapes × class statement, `type()`), `test_fingerprint.py::test_swapping_two_captured_classes_between_two_values_changes_the_manifest` |
| A class made by `type()` that overrides a base member reading a list global: its base is walked as a class statement's is, so the stage is refused, captured or named, as one naming the class-statement form is | ✅ (error) | `test_fingerprint.py::test_a_class_without_a_statement_walks_its_base_as_a_class_statement_does` (captured, named, class statement) |
| A refusal found while a manifest cache hit is checked again (a captured class's method reads a value `config.json` turns into a list; a held loader's `load` reads a list global): checking the hit reads tokens only and expands nothing, so nothing is refused or kept, and the stage walk refuses the stage on the warm path and on a fresh state, and the output stays the last good one | ✅ | `test_fingerprint_gaps.py::test_a_refusal_found_on_a_cache_hit_refuses_the_stage_warm_and_fresh`, `test_fingerprint.py::test_a_cache_hit_check_keeps_nothing_and_the_stage_walk_refuses` (held class, held loader) |
| A class-level default built in another module and read by a stage that names the class or captures an instance of it: callbacks, bytes, paths and exception fields retain their state; changing instance order or multiplicity reruns; a callback reading its enclosing class runs and caches; a callback whose wrapped chain loops is refused by name | Yes | `test_fingerprint_gaps.py::test_an_edit_to_a_class_default_taken_from_another_module_reruns_its_stages`, `::test_an_edit_to_the_default_a_dataclass_subclass_without_a_statement_takes_reruns`, `::test_a_loader_in_a_default_whose_config_holds_unreadable_state_is_refused`, `::test_swapping_later_instances_of_two_factory_classes_in_one_list_reruns_its_stage`, `::test_replacing_a_factory_class_at_an_equal_set_rank_reruns_its_stage`, `::test_a_callback_that_reads_its_enclosing_class_runs_and_caches`, `::test_a_callback_whose_wrapped_chain_loops_is_refused`, `test_fingerprint.py::test_a_callback_in_an_instances_state_is_walked_with_the_globals_it_reads`, `::test_a_callback_that_reads_the_class_holding_it_is_a_back_reference`, `::test_a_callback_whose_wrapped_chain_loops_is_refused`, `::test_a_class_bound_method_in_state_walks_its_function_globals`, `::test_bytes_and_a_path_with_identity_looking_text_are_hashed_by_value`, `::test_an_exception_default_is_hashed_by_its_args_and_attributes`, `::test_a_builtin_exception_filename_is_hashed_as_value_state`, `::test_a_dataclass_subclass_without_a_statement_walks_its_bases_defaults`, `::test_a_loader_in_a_default_whose_config_holds_unreadable_state_is_refused`, `::test_swapping_later_instances_of_two_classes_in_one_list_changes_the_manifest`, `::test_replacing_a_class_at_an_equal_unordered_rank_changes_the_manifest` |
| A loader's members reached from `load`/`save`/`empty` through `self` in a static form, transitively: `self.<name>`, `getattr(self, "<name>")`, `type(self).<name>`, `self.__class__.<name>`, `super().<name>`, a builtin that runs a dunder (`str(self)`), a `functools.wraps` helper's wrapped body, a class constant (`self.SUFFIX`, recorded as `const:`); top-level or held; a member nothing reaches is not walked (no entry, no refusal); `self` given to a function or an operator on `self` walks every member; a dataclass field read through `self` is config, so its class default is not walked; a loader its own walk reaches again (a dataclass default its `load` reads holds it) runs and caches | ✅ | `test_fingerprint_gaps.py::test_an_edit_to_a_loaders_helper_method_reruns_its_stage` (top-level and held), `::test_an_edit_to_a_member_load_reaches_reruns_its_stage` (8 forms), `::test_a_member_no_loader_method_reaches_is_not_walked` (top-level and held), `::test_a_loader_its_own_walk_reaches_again_runs_and_caches` (top-level and held), `test_fingerprint.py::test_a_loader_walks_only_the_members_its_methods_reach`, `::test_a_loader_walks_what_each_form_of_self_reaches` (8 forms), `::test_a_class_constant_load_reads_is_recorded_as_a_value`, `::test_a_config_field_load_reads_is_config_not_a_member`, `::test_a_loaders_helper_method_is_walked_top_level_and_held`, `::test_a_loader_its_own_walk_reaches_again_is_fingerprinted_once` |
| A loader's `load`, reached or fallback helper, or a named/captured class member whose `__wrapped__` chain loops is refused by name; every stage in a shared pass gets the refusal | Error | `test_fingerprint.py::test_a_wrapped_chain_that_loops_is_refused`, `::test_each_stage_of_a_pass_whose_loader_reaches_a_looped_helper_is_refused`, `::test_a_class_method_whose_wrapped_chain_loops_is_refused`, `test_fingerprint_gaps.py::test_a_loader_method_whose_wrapped_chain_loops_is_refused` |
| A class with no source (`namedtuple`, `make_dataclass`, functional `Enum`/`IntEnum`/`Flag`, `type(...)`, an ABC subclass, `pydantic.create_model`) is hashed by what defines it, not its address: one hash in every interpreter and on a fresh state database, rerun when any entry it shows changes, even beside an `object()` sentinel or a `__slots__` object (shown by its type and slots, so a comment edit in its module reuses the result); no string is rewritten, so an address-like string taken from another module reruns the stage when it changes; its hash is not cached by its module's file, so an edit to a factory's arguments in another module or to a default read from a config module reruns; two factory classes with one name are keyed apart (`class:<name>@<hash>` by name, `@<identity>` inside a value) | ✅ | `test_fingerprint_gaps.py::test_a_class_with_no_source_is_hashed_the_same_in_every_process` (7 kinds), `::test_an_edit_to_a_string_a_class_with_no_source_holds_reruns_its_stage`, `::test_an_edit_to_another_file_a_class_with_no_source_reads_reruns_its_stage` (3 shapes), `test_fingerprint.py::test_a_class_with_no_source_is_hashed_by_what_defines_it`, `::test_an_edit_beside_a_value_no_form_shows_changes_the_hash` (3 shapes), `::test_a_class_with_no_source_is_hashed_alike_in_every_interpreter` (22 kinds, two hash seeds), `::test_two_classes_with_no_source_and_one_name_have_two_keys` |
| A write to a class's namespace while a walk iterates it (a pickle in another thread writing `__slotnames__`, a read of `__annotations__` in the same or another thread, an entry added or removed), in a member walk, the user-class check, the instance layout, the fields of a built-in exception, a loader's members or a class's identity: no `dictionary changed size during iteration` failure in these cases; a pickle or a read of `__annotations__` leaves the manifest as before the write. Each loop reads one namespace snapshot, not one shared snapshot for the whole fingerprint; end to end, the `slots-callback` shape runs, reuses its result and reruns on an edit | 🚫 (no failure) | `test_class_namespace_snapshot.py::test_a_pickle_in_another_thread_during_a_class_namespace_loop_keeps_the_manifest` (member walk, layout, user-class check), `::test_a_lazy_annotations_entry_written_during_a_class_namespace_loop_keeps_the_manifest` (member walk in the same and another thread, user-class check, exception fields), `::test_a_namespace_change_during_a_scan_of_its_names_gives_the_manifest_before_or_after_it` (loader members, class identity; filtered entry added, unused constant removed), `test_fingerprint_gaps.py::test_an_edit_to_a_class_default_taken_from_another_module_reruns_its_stages` (`slots-callback`) |
| The first read of `cls.__annotations__` on a class that has none (a `<locals>` class held in a value, a class with no source), which stores an empty dict under `__annotations__` in its namespace | 🚫 (manifest unchanged) | `test_class_namespace_snapshot.py::test_reading_annotations_of_an_unannotated_class_in_a_value_keeps_the_manifest` (`<locals>` class, class with no source) |
| A copy of an instance of such a class, which stores under `__slotnames__` the list `copyreg._slotnames` computes from the `__slots__` on the class's MRO, where Pivot computes that list without running code of the class or its metaclass: no `__slots__`, a private slot on a slotted base (mangled with the base's name), a class named all underscores, `__slots__` given as a `str`, a `dict` or a `frozenset`, `__slots__` naming `__weakref__` and `__dict__` (left out of the list), a class with no source with and without `__slots__` | 🚫 (manifest unchanged) | `test_class_namespace_snapshot.py::test_a_copy_that_caches_the_canonical_slotnames_keeps_the_manifest` (no slots, private slot on a base, all-underscore name, `str`, `dict` and `frozenset` slots, `__weakref__` and `__dict__` slots, class with no source with and without slots) |
| On such a class, an assigned `__annotations__` and an edit to it, a new attribute or method, or a `dict` subclass under `__annotations__`, empty or not | ✅ | `test_class_namespace_snapshot.py::test_assigned_annotations_and_an_edit_to_them_change_the_manifest`, `::test_a_member_added_to_a_class_in_a_value_changes_the_manifest` (constant, method), `::test_annotations_held_in_a_dict_subclass_change_the_manifest` (empty, non-empty); each for a `<locals>` class and a class with no source |
| On such a class, a `__slotnames__` list copyreg does not compute (`["x", "x"]` or `["y", "x"]` for the slots `x` and `y`, `["x"]` for no slots, a list of a `str` subclass whose `__eq__` says it equals any name), which changes the slots a copy or a pickle keeps or the order a pickle writes them in; and any `__slotnames__` list of a class whose canonical list Pivot cannot compute without running code: a metaclass that holds a `__name__` property, a `__setattr__` or a `__slotnames__` property, a `str` subclass as the class's `__name__`, a `__slots__` other than an exact `str`, `tuple`, `list`, `set`, `frozenset` or `dict` of exact `str` (a `tuple` subclass), a namespace key that is not an exact `str`. Fingerprinting runs none of those hooks or the name's `lstrip`, and the check runs no key's or slot name's `__eq__` | ✅ | `test_class_namespace_snapshot.py::test_a_slotnames_entry_other_than_the_canonical_list_changes_the_manifest` (`<locals>` class, reordered, class with no source), `::test_a_slotnames_list_of_a_str_subclass_changes_the_manifest_and_runs_no_eq`, `::test_a_slotnames_entry_of_a_class_with_no_canonical_list_changes_the_manifest` (metaclass `__name__` property, `__setattr__`, `__slotnames__` setter; `str` subclass name; `tuple` subclass slots; `str` subclass key), `::test_fingerprinting_runs_no_hook_that_copyreg_runs_for_slotnames` (the three metaclasses, the `str` subclass name), `::test_the_slotnames_check_runs_no_eq_of_a_str_subclass_key` |
| A class with no source holding a value whose state no form reads (a lock), after a copy writes `__slotnames__` and a read of `cls.__annotations__` writes an empty dict into its namespace, or holding a lock under `__slotnames__`: still refused, naming the entry | ✅ (error) | `test_class_namespace_snapshot.py::test_a_sourceless_class_holding_a_lock_stays_refused_after_lazy_entries_are_written`, `::test_a_sourceless_class_holding_a_lock_under_slotnames_is_refused` |
| A class with no source that holds a value whose state no form reads (a `random.Random` seeded from another module, in a namedtuple's defaults or a `make_dataclass` field): its hash never refuses, and its walk refuses each stage that uses it, naming the class and the entry (a dataclass's field too) | ✅ (error) | `test_fingerprint_gaps.py::test_a_class_with_no_source_holding_state_no_form_reads_is_refused`, `::test_a_dataclass_whose_class_level_default_keeps_its_state_in_c_is_refused`, `test_fingerprint.py::test_a_class_with_no_source_holding_a_value_no_form_reads_is_refused_in_every_stage` |
| Many loaders of one class walk the class's own entries once per stage; a partial that holds a loader in its keywords records the reads a cache hit replays; a helper method a loader inherits from a user base class is walked | ✅ | `test_fingerprint.py::test_many_loaders_of_one_class_walk_the_class_once_in_a_stage`, `::test_a_loader_a_stage_walk_holds_gets_its_fingerprint_and_its_reads` (`partial-keyword`), `::test_a_loaders_helper_method_is_walked_top_level_and_held` (`_InheritsAHelper`) |
| A library proxy (an instance of a library class that defines `__getattr__` or `__getattribute__`: `celery.local.Proxy`, `lazy_object_proxy.Proxy`, a `MagicMock`), or a value whose class hides its real instance dict behind a `__dict__` property, inside a partial, a default or a loader config: refused, naming it, with the advice to read it from a pipeline input or a StageParams field; no `model_dump` is called; a user forwarder whose `__getattr__` computes names is walked as a class and refused for its computed `getattr` | ✅ (error) | `test_fingerprint_by_name.py::test_a_model_behind_a_celery_proxy_is_refused`, `::test_a_model_behind_a_lazy_proxy_is_refused`, `::test_a_celery_proxy_of_a_plain_object_is_refused`, `::test_a_celery_proxy_of_a_delegating_object_is_refused`, `::test_a_value_whose_dict_a_property_hides_is_refused`, `::test_a_raising_model_dump_behind_a_celery_proxy_fails_loudly`, `::test_a_mock_is_formed_as_a_proxy_and_never_called`, `::test_a_magicmock_gets_a_decision_not_an_error`, `::test_a_forwarder_whose_getattr_computes_its_names_is_refused` |
| `pivot commit` after a flagged `repro` or `repro --no-commit` keeps the stage stale, also of outputs placed by hand while the lock or the `--no-commit` record is of the code on disk now (each speaks for a run of its own code on its own inputs) | ✅ | `test_runtime_import_contract.py::test_d3_commit_after_a_flagged_committing_repro_is_described`, `::test_d3_hand_commit_over_a_flagged_lock_of_the_same_code_keeps_the_mark`, `::test_d3_hand_commit_after_a_flagged_no_commit_run_keeps_its_mark`, `::test_d3_hand_commit_over_a_lock_of_the_code_now_ignores_a_stale_record_of_other_code`, `::test_d3_hand_commit_over_a_flagged_lock_beside_a_record_of_the_code_now_commits`, `::test_d3_hand_commit_over_a_flagged_lock_beside_a_flagged_record_of_the_code_now_keeps_it`, `core/test_skip.py::test_carry_rerun_marks_keeps_marker_when_static_fingerprint_is_unchanged` |
| A "trust me" `pivot commit` (outputs placed by hand, or a run's own outputs) after an edit to the stage's code, over an `uncovered-import:` or `unreadable-source:` mark the lock or the `--no-commit` record holds for the old code, neither of them of the code and the inputs now (a lock or a record of the code now from a run on other inputs or with other params does not decide), unless the commit already carries an uncovered-import or unreadable-source mark: refused, named or bare, naming the stage; the lock is unchanged (none is written), and `pivot repro` then runs the stage; the refusal fails that stage alone, and the stages named after it still commit. An `edited-source:` mark alone refuses nothing. A lock of the code now on other inputs with no mark anywhere commits unmarked (a limit) | ✅ (error) | `test_runtime_import_contract.py::test_d3_hand_commit_after_a_code_edit_over_a_flagged_lock_is_refused`, `::test_d3_bare_commit_of_a_runs_own_outputs_after_a_code_edit_over_a_flagged_lock_is_refused`, `::test_d3_hand_commit_after_a_code_edit_over_a_flagged_no_commit_run_is_refused`, `::test_d3_hand_commit_beside_a_record_of_the_code_now_on_other_inputs_is_refused`, `::test_d3_hand_commit_over_a_lock_of_the_code_now_on_other_inputs_is_refused`, `::test_d3_hand_commit_over_a_lock_of_the_code_now_with_other_params_is_refused`, `::test_d3_hand_commit_beside_a_record_of_the_code_now_with_other_params_is_refused`, `::test_d3_hand_commit_over_a_flagged_lock_of_the_code_now_on_other_inputs_keeps_its_mark`, `::test_d3_hand_commit_refusing_one_stage_still_commits_the_stages_after_it`, `test_code_edited_during_run.py::test_commit_over_an_edited_source_mark_of_other_code_records_the_code_on_disk`, `core/test_skip.py::test_unseen_code_mark_reason_names_only_marks_of_code_no_fingerprint_describes`, `::test_carry_rerun_marks_does_not_carry_the_marks_of_other_static_code` |
| Following the warning's fix clears it | ✅ | `test_fingerprint_gaps.py::test_following_the_uncovered_import_warning_fix_clears_it`, `test_runtime_import_contract.py::test_d4_uncovered_import_warning_names_a_fix_that_applies` |

### 4.1 Code Edited After Discovery

| Change Type | Detected? | Test Reference |
| ----------- | --------- | -------------- |
| In-root helper edited by an upstream stage (worker runs the loaded helper; lock records it) | ✅ (reruns next run) | `test_code_edited_during_run.py::test_in_root_helper_edited_by_an_upstream_stage_is_not_cached_stale`, `test_discovery.py::test_stage_fingerprint_is_of_the_helper_source_discovery_loaded` |
| A stage's own source edited by an upstream stage, AST and `@no_fingerprint` | ✅ (reruns next run) | `test_code_edited_during_run.py::test_stage_edited_by_an_upstream_stage_is_not_cached_stale` |
| Out-of-root helper a warm worker imported before the edit | ✅ (reruns next run) | `test_code_edited_during_run.py::test_out_of_root_helper_a_warm_worker_holds_is_not_cached_stale` |
| A module zipimport loaded from an archive in a warm worker, before the archive was edited (unedited: the worker is kept) | ✅ (worker replaced before the next run) | `integration/test_warm_workers.py::test_an_edit_of_an_archive_a_worker_imported_from_replaces_it_before_the_next_run` |
| Out-of-root helper a worker imports after the edit | ✅ (warns, not reused) | `test_code_edited_during_run.py::test_out_of_root_helper_imported_after_its_edit_is_not_reused` |
| No edit: nothing warns, every stage cached | ✅ | `test_code_edited_during_run.py::test_unedited_project_is_cached_on_the_next_run` |
| Loaded source survives `linecache` clearing and matches `linecache`'s line split | ✅ | `test_loaded_source.py` |
| A stage that never used the edited module is not marked (one worker; CLI and a long-lived engine) | ✅ (cached next run) | `test_code_edited_during_run.py::test_stage_that_never_touches_the_edited_module_is_not_marked`, `integration/test_warm_workers.py::test_server_runs_do_not_rerun_a_stage_that_never_used_an_edited_helper`, `test_loaded_source.py::test_a_stage_uses_modules_its_manifest_hashes_or_it_imported` |
| An output field, dependency or stage named like a kind of code entry (`func`, `loader`, ...) marks no module as used: a stage whose field `func` has tag `out:<stage>:func:tag` is reused though module `tag` is unreadable; a loader's code module is a use through an output field named like a kind or through a held instance | ✅ (cached next run) | `test_fingerprint_gaps.py::test_an_output_field_named_like_a_code_kind_does_not_mark_a_module_its_tag_names`, `::test_a_loader_from_a_sourceless_module_is_a_use_of_it_held_or_on_an_output_field`, `test_fingerprint_properties.py::test_no_dependency_output_field_or_stage_name_marks_a_module_used`, `test_loaded_source.py::test_a_stage_uses_modules_its_manifest_hashes_or_it_imported` |
| A helper loaded by a meta-path finder, `spec_from_file_location` or a zip importer | ✅ (reruns next run) | `test_code_edited_during_run.py::test_helper_from_a_meta_path_finder_edited_mid_run_is_not_cached_stale`, `::test_in_root_helper_loaded_by_spec_from_file_location_is_not_cached_stale`, `::test_helper_in_a_zip_edited_mid_run_is_not_cached_stale` |
| A sourceless module | ✅ (warns, reruns every run, no run cache) | `test_code_edited_during_run.py::test_stage_using_a_sourceless_module_is_never_reused`, `test_loaded_source.py::test_a_sourceless_module_is_recorded_as_unreadable` |
| A helper an import hook serves after the recorder with a loader Pivot does not trust (a `SourceFileLoader` subclass, another `SourceLoader`, a proxy around CPython's loader, a loader that runs CPython's inside it, CPython's `SourceFileLoader` definition on its private bases, a `FileLoader` with its own bytecode cache), whose bytecode is stale: edited mid-run with its mtime put back, or left stale before the run, in or out of the root | ✅ (unreadable, with a reason naming the loader: warns, reruns every run, no run cache) | `test_code_edited_during_run.py::test_helper_a_loader_pivot_cannot_vouch_for_serves_is_never_cached_stale`, `test_loaded_source.py::test_a_module_a_loader_pivot_cannot_vouch_for_loads_through_the_recorder_is_unreadable`, `::test_a_reload_an_untrusted_loader_runs_does_not_keep_the_earlier_record` |
| A helper in a zip that also holds a legacy `.pyc` whose header matches the `.py` member, which zipimport's own finder picks over the source | ✅ (unreadable: reruns every run) | `test_code_edited_during_run.py::test_helper_a_zip_runs_from_its_bytecode_member_is_never_cached_stale`, `test_loaded_source.py::test_a_zip_module_run_from_its_bytecode_member_is_unreadable` |
| The same zip, served by a finder that builds the spec itself with the `.py` member as origin (zipimport's `exec_module` would still run the `.pyc`), or rewritten between Pivot's read and the import | ✅ (Pivot runs the `.py` bytes it read: readable, cached with the current output) | `test_code_edited_during_run.py::test_helper_a_finder_specs_from_its_zip_py_member_runs_the_source_pivot_recorded`, `test_loaded_source.py::test_a_zip_module_whose_spec_names_its_py_member_runs_the_source_pivot_recorded`, `::test_a_zip_rewritten_after_pivot_read_its_member_runs_the_bytes_pivot_recorded` |
| A wrapper around a loader Pivot does not trust, and a module whose body imports a submodule while its untrusted loader runs it | ✅ (unreadable; the reason names the real loader) | `test_loaded_source.py::test_a_wrapper_around_a_loader_pivot_does_not_trust_names_the_inner_loader`, `::test_an_unreadable_record_made_while_the_module_ran_does_not_stand` |
| A helper a finder modelled on dd-trace-py's ModuleWatchdog serves by wrapping the loader the rest of `sys.meta_path` (Pivot's recorder among it) returns | ✅ (readable: reruns next run, then cached) | `test_code_edited_during_run.py::test_helper_a_loader_wrapping_pivots_own_serves_stays_readable`, `test_loaded_source.py::test_a_loader_that_wraps_pivots_own_keeps_the_source_pivot_recorded` |
| A helper an import hook serves with a loader that has only `load_module` (PEP 302) still imports with the recorder installed, as on main | ✅ (unreadable) | `test_loaded_source.py::test_a_legacy_load_module_only_loader_still_imports_with_the_recorder_installed` |
| A new package shadowing the module mid-run (same name, other file) | ✅ (warns, not reused) | `test_code_edited_during_run.py::test_new_package_shadowing_the_helper_mid_run_is_compared_by_name` |
| A marked run files no run-cache entry | ✅ | `test_code_edited_during_run.py::test_marked_run_files_no_run_cache_entry` |
| `--no-commit`, then `pivot commit` of unchanged outputs with unchanged inputs, records the code the run ran (marks included); a stale record whose outputs the lock records with the inputs of now records the lock's manifest plus the run's marks when the static code is the same | ✅ (reruns next run) | `test_code_edited_during_run.py::test_no_commit_then_commit_does_not_cache_the_loaded_helper_output`, `::test_no_commit_then_commit_keeps_the_edited_source_mark`, `::test_edited_source_warning_under_no_commit_warns_that_commit_keeps_the_mark`, `::test_commit_over_an_unmarked_lock_of_the_same_code_keeps_the_runs_mark`, `test_fingerprint_gaps.py::test_runtime_dynamic_import_under_no_commit_warns_that_commit_keeps_the_mark`, `core/test_skip.py::test_carry_rerun_marks_onto_a_marked_manifest_of_the_same_static_code_keeps_both` |
| `--no-commit` (a run, or a run-cache restore), then an input or param change, then `pivot commit` of those outputs: refused, naming what changed; no lock, no run-cache row. The same inputs commit with the run's code, also over a lock of other code (a refactor that kept the output); a stale record (its inputs or code not on disk now) whose outputs the lock already records with the inputs of now commits, keeping the lock's manifest plus the record's rerun marks when the static code is the same | ✅ (refused; the next run runs) | `cli/test_cli_commit.py::test_commit_refuses_a_no_commit_run_whose_inputs_changed_since`, `::test_commit_refuses_a_no_commit_run_whose_dependency_set_changed_since`, `::test_commit_refuses_a_no_commit_run_of_a_directory_output_whose_input_changed` (ran and restored), `::test_commit_refuses_a_no_commit_run_whose_upstream_output_changed_since`, `::test_rpc_commit_refuses_a_no_commit_run_whose_inputs_changed_since`, `::test_commit_refuses_when_only_a_param_that_changes_no_output_differs_from_the_run`, `cli/test_map_commands.py::test_commit_refuses_an_instance_whose_file_changed_since_its_no_commit_run`, controls `cli/test_cli_commit.py::test_commit_records_a_no_commit_run_whose_inputs_are_unchanged`, `::test_commit_of_a_fresh_no_commit_run_of_refactored_code_records_its_code`, `::test_commit_records_a_stage_whose_lock_records_a_left_no_commit_runs_outputs`, `::test_commit_of_a_left_no_commit_record_keeps_the_code_its_lock_records`, `::test_commit_of_a_left_record_of_other_code_with_the_same_inputs_keeps_the_lock_code`, `fingerprint/test_code_edited_during_run.py::test_commit_over_an_unmarked_lock_of_the_same_code_keeps_the_runs_mark` |
| `pivot commit` of outputs edited by hand after a `--no-commit` run trusts the user, also on changed inputs | ✅ (cached next run) | `test_code_edited_during_run.py::test_commit_of_outputs_edited_after_a_no_commit_run_trusts_the_user`, `cli/test_cli_commit.py::test_commit_of_outputs_edited_since_a_no_commit_run_trusts_the_user_on_new_inputs` |
| A later discovery drops the earlier project's records and `linecache` pins | ✅ | `test_discovery.py::test_a_later_discovery_forgets_the_earlier_projects_loaded_source`, `test_loaded_source.py::test_prune_forgets_modules_no_longer_loaded_and_their_linecache_lines` |
| Workers get the records once; a pool whose workers hold other records is replaced | ✅ | `test_loaded_source.py::test_a_stage_carries_digests_only_after_the_record_changed`, `engine/test_worker_pool.py::test_start_replaces_workers_that_started_with_other_loaded_source_records` |
| Recorder ownership survives concurrent scans and prune; fallback records and unseen marks publish together; exact Pivot source modules are omitted before their recorder runs | ✅ | `test_loaded_source.py::test_recorder_record_wins_over_an_admitted_unseen_scan`, `::test_recorder_record_is_not_marked_unseen_after_a_scan`, `::test_prune_does_not_delete_a_record_published_after_its_old_decision`, `::test_pending_pivot_source_is_not_judged_before_recording`, `::test_only_an_unexecuted_exact_pivot_source_loader_is_deferred` |
| Worker and stage snapshots pair records with their token from one immutable publication; forked children read and record without a source lock | ✅ | `test_loaded_source.py::test_source_publication_cannot_cache_an_obsolete_token`, `::test_worker_snapshots_describe_one_publication`, `::test_stage_snapshots_describe_one_publication`, `::test_a_forked_child_reads_and_records_source` |
| Displaced module owners and cyclic-GC / weakref callbacks can reenter source reads, imports and recording during publication without hanging | ✅ | `test_loaded_source.py::test_source_owner_finalizers_can_reenter_reads_and_recording`, `::test_cyclic_gc_finalizers_can_reenter_source_recording`, `test_source_publication_callbacks.py` |
| Reloaded modules describe kept code by its compiling run's bytes, or mark unreadable when unrecorded, overlapping or marker-invalid, subject to the [forged-class-identity exception](../../../../docs/architecture/fingerprinting.md#code-edited-after-discovery); shared-slot classes keep constant identity on one run; source-free code and `owner:` contributions stay lossless; current unreadability vetoes every reuse tier | ✅ | `test_reload_execution.py::test_kept_function_code_reads_the_run_that_compiled_it`, `test_reload_class_markers.py::test_kept_and_new_classes_read_the_runs_that_built_them`, `::test_a_class_whose_first_line_equals_its_own_constant_keeps_that_constants_identity`, `test_source_free_origins.py::test_no_source_file_distinguishes_absent_and_unknown_origins`, `test_owner_contributions.py::test_owner_contributions_preserve_every_body_through_facade_collisions_and_replay`, `test_reload_reuse_tiers.py::test_no_reuse_tier_reuses_a_stage_whose_carried_source_turned_unreadable_after_fingerprinting` |
| A library wraps-decorator preserves user-helper classification; editing the wrapped body changes the manifest | ✅ | `test_source_classification.py::test_library_wraps_decorated_user_helper_stays_user_and_tracks_edits` |
| Replacing a library-class method with user code changes the manifest and reuse decision, even when source revision and class namespace lengths stay equal; restoring the library method restores the clean manifest | Yes | `test_source_classification.py::test_replacing_a_library_class_method_reclassifies_without_a_source_revision` |
| Deleting a source file does not retire its live recorded code; a cached manifest still equals the same process's uncached walk | Yes | `test_fingerprint.py::test_manifest_cache_keeps_live_recorded_code_after_its_file_is_deleted` |
| Frozen library classes add no unreadable-source mark to AST or file-hash stages | ✅ | `test_source_classification.py::test_frozen_library_classes_receive_no_unreadable_source_mark` |
| A file-hash stage's body is judged only by its declared code files' records: an unreadable helper it does not declare adds no mark | ✅ | `test_declared_file_one_run.py::test_no_fingerprint_stage_ignores_unreadable_undeclared_helper_modules` |
| File-hash stages still check their loaders' method and JSON-owner source records before lock and run-cache reuse; clean loader source keeps each tier reusable | Yes | `test_reload_reuse_tiers.py::test_no_fingerprint_loader_source_trust_precedes_every_reuse_tier` |
| Registry reuse invalidates on source-authority revisions when an unrelated holder keeps an old helper alive, including same-byte reexecution that changes a tracked global | Yes | `test_source_free_origins.py::test_registry_recomputes_rebound_helper_while_an_unrelated_holder_keeps_old_code`, `::test_registry_recomputes_same_byte_reexecution_that_changes_a_tracked_global` |
| Repeated import sessions preserve verified initial-source class readability without adding duplicate initial runs | ✅ | `test_source_classification.py::test_repeated_import_sessions_over_preimported_module_keep_row9_class_readable` |
| Verified initial modules capture contextmanager, callable-object wrapper and dict-held functions without running wrapper attribute hooks | ✅ | `test_source_classification.py::test_verified_initial_module_captures_contextmanager_and_dict_held_functions` |
| Current untrusted source vetoes reuse and retains explain diffs without promising pull-only recovery | Yes | `test_reload_reuse_tiers.py::test_current_untrusted_source_keeps_explain_diffs_and_vetoes_pull_recovery` |
| Included stages, mapped templates and handle defaults pickle without process-local source evidence; live caches and deepcopy evidence remain intact | Yes | `test_manifest_cache_cli.py::test_artifact_handle_default_is_wired_as_an_input`, `test_source_evidence_attempts.py::test_pickled_included_stages_and_templates_drop_evidence_without_mutating_live_caches` |
| Reentrant source publication during a package scan invalidates the old memo and publishes only the successful attempt's collected digests | ✅ | `test_source_evidence_attempts.py::test_a_reentrant_source_publication_invalidates_the_old_package_mapping` |
| Initial proofs capture positional and keyword callable defaults, but never authorize the same code with foreign globals | ✅ | `test_source_classification.py::test_verified_initial_source_captures_callable_defaults`, `::test_verified_initial_defaults_do_not_admit_another_globals_dictionary` |
| Declaration capture reads real types, raw globals and inherited members, and a file-hash stage walks no value it captures, without executing proxy hooks | ✅ | `test_source_classification.py::test_initial_declaration_capture_never_reads_an_unused_proxys_class`, `::test_a_file_hash_stage_never_reads_a_captured_proxys_class`, `test_source_free_origins.py::test_actual_globals_metadata_uses_raw_dictionary_reads`, `::test_nonmodule_sys_modules_entries_do_not_change_source_free_admission` |
| Closure variable reads handle `MappingProxyType` and `None` `__builtins__` namespaces without dropping global dependencies | ✅ | `test_source_free_origins.py::test_closure_vars_reads_globals_when_builtins_is_a_mapping_proxy` |
| Changing a recorded user class's module label to a library name or compiling its members under a library filename (with user or detached globals) does not hide code changes or reuse | ✅ | `test_source_classification.py::test_a_recorded_user_class_cannot_hide_behind_a_library_module_label`, `::test_a_class_member_cannot_borrow_a_library_source_filename` |
| Mutating returned source records does not change bulk source, and cached decoded text is independent of mutable linecache pins; repeated reloads without prune compact dead runs into byte-free tombstones and drop dead class markers | ✅ | `test_loaded_source.py::test_mutating_returned_records_does_not_change_bulk_source`, `::test_mutating_linecache_cannot_change_cached_recorded_text`, `::test_repeated_reloads_without_prune_release_dead_run_bytes_and_markers` |
| A helper `sitecustomize` or a `.pth` import line imports before discovery, edited mid-run (coordinator and workers) | ✅ (not cached stale) | `test_code_edited_during_run.py::test_helper_imported_before_discovery_edited_mid_run_is_not_cached_stale`, `::test_helper_a_pth_line_imports_at_startup_edited_mid_run_is_not_cached_stale` |
| A helper imported before discovery and unchanged for more than the 2 s margin when the process started: recorded from its file, reused | ✅ (cached next run) | `test_code_edited_during_run.py::test_helper_imported_before_discovery_and_left_unchanged_is_reused`, `test_loaded_source.py::test_a_module_imported_before_the_recorder_is_recorded_from_its_unchanged_file` |
| A helper imported before discovery, unchanged since before the process started, whose namespace also holds a function or method compiled from other text under the helper's file name and first line, or one whose code equals the helper's but whose defaults differ from the helper's `def` (a default the `def` lacks or one it gives missing, or a scalar or tuple literal default of other value, type or float sign; a list, dict or set literal default, also inside a tuple, of other items, dict order or set member type; a default the `def` writes as a name is read from the function, so it may differ); or whose own function filled its list or dict default (a memo, a registry) before discovery | ✅ (the file's own functions stay readable, one whose memo or registry default it filled included, and a stage of it records that default by value; the other function is unreadable and a stage of it reruns, or is refused with a `StageDefinitionError` when it carries a list, dict or set default; but one whose defaults differ from the `def`'s literals only inside a list, dict or set of the literal's exact type keeps the file's source, and a stage of it stays readable and records each such default by value) | `test_loaded_source.py::test_an_unchanged_preloaded_file_does_not_authorize_a_function_compiled_from_other_text`, `::test_an_unchanged_preloaded_file_does_not_authorize_a_function_with_other_defaults`, `::test_a_list_default_of_a_function_the_preloaded_file_does_not_authorize_refuses_its_stage`, `::test_a_function_whose_defaults_match_an_unchanged_preloaded_files_def_keeps_the_files_source`, `::test_a_function_with_other_container_defaults_keeps_an_unchanged_preloaded_files_source`, `::test_a_preloaded_modules_own_function_that_filled_its_container_default_keeps_its_source` |
| A stage reaches both a preloaded helper's own function and a function compiled from other text under the helper's file name and first line, with the same qualified name and a different default | Error naming the one definition both claim and advising a definition of its own for each | `test_loaded_source.py::test_a_stage_reaching_a_preloaded_files_function_and_other_text_with_another_default_is_refused` |
| The same stage under unsafe fingerprinting | The refusal is a warning naming the entry, and the stage is fingerprinted | `test_loaded_source.py::test_a_stage_reaching_a_preloaded_files_function_and_other_text_warns_under_unsafe_fingerprinting` |
| The same two functions with the other one given a definition of its own in the file, under a name of its own | The stage is fingerprinted, and each function has a key of its own | `test_loaded_source.py::test_a_preloaded_files_function_and_other_text_given_a_definition_of_its_own_are_fingerprinted` |
| A helper imported before discovery whose file or bytecode cannot be shown to hold its code (file changed after the process started or less than 2 s before, another loader, stale or replaced bytecode, a forked process), in the coordinator or a worker | ✅ (warns why once per process, reruns every run, no run cache) | `test_code_edited_during_run.py::test_helper_imported_before_discovery_and_edited_before_it_is_never_reused`, `test_loaded_source.py::test_a_module_whose_file_changed_since_the_process_started_is_unreadable`, `::test_a_module_another_loader_loaded_before_the_recorder_is_unreadable`, `::test_stale_bytecode_the_import_ran_makes_the_module_unreadable`, `::test_bytecode_written_after_the_process_started`, `::test_a_module_imported_without_bytecode_is_recorded_unless_bytecode_was_removed`, `::test_a_forked_process_cannot_vouch_for_modules_its_parent_loaded`, `::test_a_worker_judges_the_modules_it_imported_before_its_initializer`, `::test_a_worker_logs_the_coordinators_reason_for_an_unseen_module` |
| A finished discovery (returned, failed or interrupted) leaves no import hook installed; tests pass in any order in one process | ✅ | `test_discovery.py::test_a_finished_discovery_leaves_no_import_hook_installed`, `::test_session_end_gives_user_code_cpythons_loader_back`, `test_suite_order.py` |
| A stage's own module, and a module it imported while it ran (already loaded in the worker), count as used | ✅ (marked) | `test_loaded_source.py::test_a_stage_checks_the_module_that_defines_it`, `::test_a_stage_checks_the_modules_it_imported_while_it_ran`, `test_code_edited_during_run.py::test_module_a_stage_imports_while_it_runs_edited_mid_run_is_marked`, `::test_stage_defined_out_of_root_edited_mid_run_is_never_cached_stale` |
| A module that replaces itself in `sys.modules` while it loads keeps discovery's record | ✅ | `test_discovery.py::test_a_module_that_replaces_itself_in_sys_modules_keeps_its_record` |
| A lock a later run writes retires the `--no-commit` record | ✅ | `test_code_edited_during_run.py::test_a_lock_a_later_run_writes_retires_the_no_commit_record` |
| A change time in whole seconds (ext4 with 128-byte inodes) or a forward step of the wall clock of up to 2 s cannot show an edit made after the start came before it; a step after Pivot's import never moves the start later; after a backward step, an edit just before the start is said to change at it; a backward step after Pivot's import widens only the 'just before or while it runs' window, and a step after the start is read moves neither bound | ✅ (unreadable, not cached stale) | `test_unseen_modules.py::test_a_change_time_in_whole_seconds_cannot_show_an_edit_came_before_the_start`, `test_code_edited_during_run.py::test_helper_edited_in_the_second_its_process_started_on_a_whole_second_file_system` (needs `CI` and sudo), `test_loaded_source.py::test_a_forward_clock_step_after_an_edit_cannot_show_the_edit_came_before_the_start`, `::test_a_step_of_the_wall_clock_after_import_never_moves_the_earliest_start_later`, `::test_a_backward_step_after_the_start_is_read_leaves_an_edit_after_the_start_after_it`, `test_source_changed_near_start.py::test_a_module_saved_just_before_the_start_is_said_to_change_at_it_after_the_clock_steps_back` |
| A module a stage's module loads with a loader it calls itself (`load_module`, `spec_from_loader`), edited mid-run: the worker judges it as discovery does | ✅ (marked, not cached stale after the undo) | `test_unseen_modules.py::test_helper_a_stage_module_loads_with_its_own_loader_edited_mid_run_is_not_cached_stale`, `test_loaded_source.py::test_a_worker_judges_a_module_a_loader_called_directly_loaded`, `::test_a_process_without_the_coordinators_records_judges_no_module_after_a_stage` |
| Every production worker that checks a stage holds the coordinator's records, so the worker's judgement after each stage always runs (one worker and many, `pivot run`, `--watch`, the RPC server's warm pool) | ✅ | `test_code_edited_during_run.py::test_every_worker_that_checks_a_stage_holds_the_coordinators_records` |
| A `--no-commit` record holding only another feature's key (`pvt_members`) reads as present, with that key as stored, and `pivot commit` treats the stage as one with no record; one holding a run's manifest and outputs without the inputs it read (an older Pivot's) makes `pivot commit` refuse the stage while those outputs are on disk; applying a run's record replaces only its own keys | ✅ | `storage/test_state.py::test_a_no_commit_record_reads_each_valid_field_it_knows`, `::test_applying_a_no_commit_record_replaces_its_keys_and_keeps_every_other`, `::test_a_written_lock_removes_the_whole_no_commit_record`, `test_code_edited_during_run.py::test_commit_reads_a_no_commit_record_without_code_as_no_record`, `::test_commit_refuses_a_no_commit_record_that_holds_no_inputs` |

---

## 5. Special Naming Patterns

| Change Type                  | Detected? | Test Reference                                                     |
| ---------------------------- | --------- | ------------------------------------------------------------------ |
| Names starting with `_`      | ✅        | `test_change_detection.py::test_underscore_helper_change_detected` |
| Names starting with `__`     | ❌        | `test_fingerprint.py::test_fingerprint_skips_underscore_globals`   |
| `__name__`, `__file__`, etc. | 🚫        | `test_fingerprint.py::test_fingerprint_with_underscore_globals`    |

---

## 6. Stdlib and Third-Party

| Change Type                                | Detected? | Test Reference                                                            |
| ------------------------------------------ | --------- | ------------------------------------------------------------------------- |
| Stdlib function (e.g., `json.dumps`)       | 🚫        | `test_integration.py::test_stdlib_module_attrs_not_tracked`               |
| Stdlib via module attr                     | 🚫        | `test_change_detection.py::test_stdlib_module_attrs_not_tracked`          |
| Third-party function from a package index not listed in `core.keyed_index_distributions` (e.g., `numpy.array`) | 🚫 | `test_fingerprint.py::test_is_user_code_non_user` (pytest.fixture tested) |
| A library installed from git, a local path or a local archive (wheel or sdist), not editable, that a stage reaches: one byte changed in its installed files, by a reinstall or edited in place, in the library the stage calls or in a library installed so that it depends on; an entry point changed; a listed file deleted or unreadable (`dist:<name>`); a `.pyc` file outside `__pycache__` (a module shipped as bytecode alone) hashed, and the bytecode an installer compiles under `__pycache__` not; its RECORD paths resolved as `os.path.realpath` resolves them, through a linked package directory or file; a listed file whose path is `PATH_MAX` bytes or more owned and not refused as one that no RECORD lists (hashed as null, so a change to its bytes is not seen); a RECORD path that can name no file (a NUL character, a name the filesystem encoding cannot encode) left out | ✅ | `test_installed_distribution_fingerprint.py::test_a_changed_byte_in_a_function_the_stage_calls_reruns_the_stage`, `::test_a_changed_byte_in_a_dependency_of_the_called_library_reruns_the_stage`, `test_installed_distributions.py::test_a_byte_edited_in_place_in_an_installed_file_changes_the_value`, `::test_a_reinstall_changing_an_entry_point_changes_the_value_and_one_of_the_version_does_not`, `::test_a_local_wheel_gets_a_key_and_an_archive_from_an_https_url_gets_none`, `::test_two_installs_of_one_name_both_reached_give_one_key_that_each_changes`, `::test_defects_of_unreached_installs_refuse_nothing_and_a_deleted_listed_file_changes_the_value`, `test_installed_distributions_snapshot.py::test_distribution_keys_hash_each_reached_git_path_and_local_archive_install_from_disk`, `::test_a_pyc_file_outside_pycache_is_hashed_and_the_bytecode_pip_compiles_is_not`, `::test_a_listed_file_that_cannot_be_read_hashes_as_null_and_refuses_nothing`, `::test_a_record_path_holding_a_nul_character_hashes_as_null_and_refuses_nothing`, `::test_a_listed_file_of_path_max_bytes_or_more_is_owned_and_not_refused`, `::test_the_scan_skips_what_is_no_metadata_directory_and_reads_an_egg_info_directory`, `test_installed_distributions_rules.py::test_hashed_files_keep_each_installed_file_once_but_the_installers_and_pycache`, `::test_the_key_and_the_walk_keep_a_sourceless_packages_pyc_files_but_pycache`, `::test_content_digest_and_key_value_hash_json_arrays_in_name_order`, `::test_a_record_path_resolves_to_what_realpath_gives`, `::test_resolved_leaves_out_each_record_path_that_names_no_file_and_resolves_a_long_one` |
| The same files of such a library reinstalled: from the same path, from git at another commit, by pip into another venv where uv installed them first, or with only the version changed | 🚫 (by design) | `test_installed_distribution_fingerprint.py::test_a_reinstall_with_the_same_files_marks_nothing`, `::test_a_git_reinstall_at_another_commit_with_the_same_files_marks_nothing`, `test_installed_distributions.py::test_installs_by_uv_and_by_pip_in_two_venvs_give_one_value`, `::test_a_reinstall_changing_an_entry_point_changes_the_value_and_one_of_the_version_does_not` |
| Such a library reached through each form: a base class of a user class, a type hint, an instance inside a value, a pivot loader, a stage function the library defines, a function whose `__module__` is None; a `@no_fingerprint` stage's output loader; a namespace package shared with an index library, read by its top name; a package's `__init__` | ✅ | `test_installed_distribution_reach.py::test_a_library_reached_through_one_form_reruns_the_stage_after_a_one_byte_reinstall` (`base-class`, `type-hint`, `instance-in-a-value`, `pivot-loader`, `library-stage-function`, `function-whose-module-is-none`), `test_installed_distributions.py::test_a_no_fingerprint_stage_gets_the_key_of_its_output_loaders_distribution`, `::test_a_namespace_package_shared_with_an_index_distribution_gives_the_local_key_alone`, `test_installed_distributions_rules.py::test_owners_maps_an_origin_to_the_candidates_by_file` |
| Such a library installed as a portion of a namespace package that shares the namespace with an install in `site-packages`, into a directory under the interpreter's prefix outside every `site-packages` directory (a `uv pip install --target` directory that a `.pth` file puts on `sys.path`), reached by the namespace package's top name: one byte changed at a new commit | ✅ (stale on its `dist:` key alone, as the same install in `site-packages`) | `test_installed_distributions_namespace.py::test_a_git_install_in_a_shared_namespace_reruns_its_stage_wherever_it_lies` (`prefix-target-dir`, `site-packages`) |
| A library such a library depends on (`Requires-Dist`, or the requirement lines of an `.egg-info` directory's `requires.txt` when its metadata has none, transitively, through a package-index library too, a cycle ending; a marker or extra not evaluated); a requirement installed editable gets no key | ✅ | `test_installed_distribution_fingerprint.py::test_a_changed_byte_in_a_dependency_of_the_called_library_reruns_the_stage`, `test_installed_distributions.py::test_the_closure_follows_an_index_install_and_a_chain_of_git_installs_with_a_cycle`, `::test_a_requirement_behind_a_false_marker_still_adds_its_key`, `::test_a_requirement_installed_editable_gets_no_key`, `test_installed_distributions_rules.py::test_requirement_names_reads_the_leading_name_of_each_requires_dist_header`, `::test_requires_txt_names_reads_the_leading_name_of_each_requirement_line`, `::test_candidates_are_the_seeds_and_every_distribution_that_requires_one`, `::test_reach_meets_each_requirement_once_and_follows_none_of_a_stop`, `test_installed_distributions_snapshot.py::test_an_egg_info_whose_metadata_names_no_requirement_is_followed_through_its_requires_txt` |
| An installed library Pivot cannot read, that a stage needs: a `direct_url.json` it cannot classify, a git or local install with no RECORD, requirements it cannot read, a reached file that no RECORD lists in the deepest path entry holding it where Pivot judged it (the first of `fingerprint._places`) or where the walk listed it, nor in one holding a later file of its chain of links (`installed_distribution_io.Reads.links`, for a module's file and for a file under a package that is a link), nor in the one holding its resolved path, where a distribution Pivot looks at has no RECORD in any of them (a package-index `.egg-info` in `site-packages` that requires a git or local library included, and the `.egg-info` a build leaves in a library's checkout under the interpreter's prefix, pip's `<venv>/src`, that requires one; the checkout's part of a namespace package that a stage reaches by its top name, beside that `.egg-info` or a `--target` install there that has lost its RECORD; a module file linked from one path entry into another that holds such a distribution, also into one that is no library path, a module file linked to another file of the path entry that holds one, named where Pivot judged it, and a project file linked into such a distribution's package, included), under a reached package in its own path entry or in one under it (a `.pyc` file outside `__pycache__` too, not the bytecode under it), each package walked once until a write reaches what the walk read and only until each such entry has its file | ✅ (error, which names the stage once, first, `Stage '<name>': fingerprinting failed: `, then each refusal; a warning under unsafe fingerprinting, which starts with the stage's name and so names the stage it lets run, the result kept out of the run cache) | `test_installed_distributions.py::test_a_broken_install_the_stage_needs_is_refused_and_unsafe_fingerprinting_warns`, `::test_the_unsafe_warning_of_a_broken_install_names_the_stage_it_lets_run`, `test_installed_distributions_project_code.py::test_a_library_checkout_under_the_venv_beside_its_develop_egg_info_is_refused`, `::test_the_part_of_a_namespace_package_in_a_checkout_under_the_venv_is_refused_as_its_module_is` (`target-install-without-record`, `develop-egg-info`), `test_installed_distributions_snapshot.py::test_reached_and_required_installs_pivot_cannot_read_are_refused`, `::test_a_reached_file_no_record_lists_beside_a_recordless_install_is_refused_per_module`, `::test_a_reached_package_is_walked_once_and_only_until_each_recordless_entry_has_its_file`, `::test_a_projects_egg_info_refuses_no_library_file_uv_links_into_a_cache_under_the_root` (`egg-info-in-site-packages`), `::test_a_refusal_of_a_reached_install_fails_the_fingerprint_through_the_registry`, `::test_a_library_file_linked_from_another_path_entry_is_checked_where_its_link_reaches` (`lost`), `::test_a_library_file_linked_to_a_recordless_install_outside_every_library_path_is_refused`, `test_installed_distributions_rules.py::test_decide_gives_a_key_and_refusals_in_their_order`, `::test_the_key_and_the_walk_keep_a_sourceless_packages_pyc_files_but_pycache`, `::test_classify_gives_each_direct_url_json_its_install_form`, `::test_record_paths_lists_the_first_field_of_each_row`, `::test_requires_txt_names_reads_the_leading_name_of_each_requirement_line`, `test_installed_distributions_unlisted.py::test_a_module_file_linked_into_another_path_entry_is_refused_beside_its_recordless_install`, `::test_a_module_file_linked_to_another_file_of_its_path_entry_is_refused_as_found`, `::test_a_project_file_linked_into_a_package_of_a_recordless_install_is_refused` |
| The same defects in an install no stage needs, or with no git, local or unclassified install on the path (then no module's origin is looked up); a project's own metadata, with no RECORD and no `direct_url.json` (the `.egg-info` a setuptools build leaves, as `uv pip install -e` with build isolation does), in a path entry outside every `site-packages` and `dist-packages` directory and the interpreter's prefix (the project root, a `src/` directory, a `PYTHONPATH` entry, a source tree), also for a library file whose resolved path lies there, in uv's cache under the project root, and with the venv inside that root; project code (a `@pivot.fingerprint_by_name` helper's module, the project's part of a namespace package it shares with a library) beside such metadata, or beside a `--target` install that has lost its RECORD there, which the walk hashes as user code (a byte of a walked function changed: stale on its `func:` entry alone); an install with no RECORD in a path entry beside the venv or holding it, where a reached package is not walked; a module file, or a file under a reached package, in a path entry beside an install with no RECORD, linked to a file of another path entry that a RECORD there lists (a copy, or a link into a cache), since a RECORD of any path entry the file lies in lists it | ✅ (no error) | `test_installed_distributions.py::test_defects_of_unreached_installs_refuse_nothing_and_a_deleted_listed_file_changes_the_value`, `test_installed_distributions_project_code.py::test_a_flat_project_installed_editable_runs_as_with_its_egg_info_moved_out` (`by-name-helper`, `shared-namespace`), `::test_project_code_beside_metadata_with_no_record_outside_site_packages_is_walked` (`project-root-egg-info`, `src-directory-egg-info`, `pythonpath-egg-info`, `pythonpath-target-install-without-record`), `test_installed_distributions_snapshot.py::test_an_index_install_whose_metadata_cannot_be_read_refuses_nothing_with_no_keyed_install`, `::test_no_origin_is_found_when_no_install_on_the_path_can_give_a_key`, `::test_a_venv_inside_the_project_root_beside_the_projects_egg_info_gets_its_keys`, `::test_a_reached_module_of_a_source_tree_beside_its_egg_info_with_no_record_is_not_refused` (`requirement-in-pkg-info`, `requirement-in-requires-txt-alone`), `::test_a_projects_egg_info_refuses_no_library_file_uv_links_into_a_cache_under_the_root` (`egg-info-in-the-project-root`), `::test_a_reached_package_is_not_walked_for_a_recordless_install_in_another_path_entry`, `::test_a_package_file_linked_to_a_file_another_entrys_record_lists_is_not_refused_by_the_walk`, `test_installed_distributions_unlisted.py::test_a_module_file_linked_to_a_file_an_index_record_lists_in_another_entry_is_not_refused` (`copied`, `linked-into-a-cache`) |
| Package-index library version change (no `direct_url.json`) with the default empty `core.keyed_index_distributions`, or a remote archive (`archive_info` with an `https:` URL) | 🚫 (by design: no `dist:` key; the walk's own entries for it, such as a library loader's `load`, still count) | `test_installed_distribution_fingerprint.py::test_a_package_index_bump_behaves_as_before`, `test_installed_distributions.py::test_a_local_wheel_gets_a_key_and_an_archive_from_an_https_url_gets_none` |
| A package-index distribution named in `core.keyed_index_distributions`: its installed files change; unlisted installs stay unkeyed; the names change within one process; a reached install requires the named one; a named install loses RECORD; config names use PEP 503 spellings | ✅ (only listed, reached installs get `dist:` keys; no RECORD refuses the stage) | `test_installed_distributions_rules.py::test_decide_keys_an_index_install_only_under_a_name_the_project_keys`, `test_installed_distributions_snapshot.py::test_a_package_index_install_the_project_names_is_keyed_by_its_installed_files`, `::test_a_change_to_a_named_index_installs_files_changes_its_key`, `::test_a_named_index_install_is_keyed_only_where_a_stage_reaches_it_or_what_it_reaches_needs_it`, `::test_a_named_index_install_without_record_is_refused_when_reached_or_required`, `::test_the_registry_keys_a_package_index_install_the_project_config_names` |
| Installed distribution metadata, content or links at or below the project root changed by a held prediction, a publication or a run write; with the venv inside the root, a write outside it, a restore or a removal inside it, more batches or paths of writes than the log keeps, and a batch noted with no paths; a run write in a `.dist-info` directory that is a link elsewhere under the root, or at the target of a metadata file that is a link to a file elsewhere under the root; a second `.dist-info` of one name the run's writes add; a change of the worker path (discovery puts the root first on it); the real write sites (a tracked restore below a missing path entry or below a missing link target, a declared output restored from the cache below a missing path entry, a directory output removed by renaming it aside, a tracked restore at the target under the root of a link outside it, a restore at the target under the root of an outside `direct_url.json` link), for the keys and `is_library_file`; a worker's write of a stage's directory output that holds a local install in a `PYTHONPATH` entry the run read missing, imported by a later stage of the same `pivot repro` | Reads follow the prediction and the run's writes, each read again only once a write reaches a path it read, resolved, or at or below a path it found missing (nothing after a write elsewhere; every answer older than the log of writes or after a batch with no paths); reads of the files are kept across worker paths, each path's installs worked out again; unpublished restored metadata is refused; outside-root reads keep process reuse until reset; one key covers every install of a name in a path entry, in the run and every prediction; each write site gives one answer in the run, in a prediction asked with the disk's answers kept, and in a fresh read; the run notes its worker's write of the output, so the later stage's lock holds the install's key, which `pivot status` in a new process reads alike | `test_installed_distributions_view.py`, `test_installed_distributions_write_sites.py` (`::test_a_restore_at_an_outside_direct_url_link_s_target_keys_alike_in_the_run_and_a_prediction` among them), `test_installed_distributions_memo.py`, `test_installed_distributions_scope.py`, `test_installed_distribution_fingerprint.py::test_a_local_install_written_by_a_stage_under_the_root_keys_a_later_stage_of_the_run` |
| `pivot.api.distribution_key_values` without a project: package-index installs stay unkeyed by default, explicit names opt in using config's name validation and normalisation | ✅ | `test_installed_distributions_snapshot.py::test_distribution_key_api_works_without_a_project_and_only_keys_explicit_names`, `::test_distribution_key_api_refuses_invalid_keyed_names` |
| A library installed editable from a checkout outside the venv | ✅ (as user code: its `func:` keys; no `dist:` key) | `test_installed_distribution_fingerprint.py::test_an_editable_install_adds_no_key` |
| A library installed editable and linked into `site-packages`: flit's `install --symlink` (a package's directory or a module's file), and a setuptools editable install whose `.pth` file and finder module uv links into its cache (`uv pip install -e --link-mode symlink`): one byte changed in its checkout | ✅ (as user code: its `func:` keys, as in pivot 0.10.4, and the lock of a copied venv; no `dist:` key) | `test_installed_distributions_link_mode.py::test_an_edit_to_the_checkout_flit_links_into_site_packages_reruns_the_stage` (`package-directory`, `module-file`), `::test_an_editable_install_whose_finder_uv_links_into_its_cache_reruns_as_a_copied_one` |
| Libraries in a venv uv builds with `UV_LINK_MODE=symlink` (each installed file a link into uv's cache): the same lock as a copied venv, `dist:` keys included (a namespace package's too, and those of a package that holds a second distribution's file, which refuses the stage as in a copied venv once that distribution has lost its RECORD), no refusal of a project class whose library metaclass defines `__getattribute__`, nothing marked when a copied venv is relinked, the same lock for a module its RECORD does not list; a file whose resolved path is no library path is judged by the first file of its chain of links (followed one link at a time, its directory resolved, at most 40 links, `installed_distribution_io.Reads.links`) that is a library path (the first of `fingerprint._places`): library code unless the RECORD of an editable distribution in that site directory lists it, so a linked file is judged in `site-packages` also when it is reached through a link to its package's directory (a library package linked into the project root), through a path entry that is a link to `site-packages`, or through a module file linked by hand into the project root; the keys and refusals of every file use the file its chain reaches, also in a copied venv, so a project file linked into `site-packages` gives the same keys and refusals in both; the check of a file that no RECORD lists sees every later file of the chain, library path or not, of a module's file and of a file under a reached package that is a link, so a library or package file linked by hand from one path entry to a file of another (a `site-packages`, or a `--target` directory that is no library path) gives the same key, or the same refusal once its distribution has lost its RECORD, in both; a chain that meets a file outside every library path that is no link, loops, or needs more than 40 links is user code | 🚫 (by design: as a copied venv) | `test_installed_distributions_link_mode.py::test_a_venv_uv_links_into_its_cache_fingerprints_as_one_it_copied_into`, `::test_a_linked_module_its_record_does_not_list_is_library_code_as_a_copied_one_is`, `test_installed_distributions_snapshot.py::test_a_namespace_package_uv_links_into_its_cache_gives_the_key_of_a_copied_one`, `::test_a_file_one_install_puts_in_anothers_package_is_reached_in_a_venv_uv_links_into_its_cache`, `::test_the_editable_check_reads_only_the_records_of_editable_installs_that_list_a_linked_file`, `::test_is_library_file_asks_the_records_only_about_a_file_linked_under_a_library_path`, `::test_a_project_file_linked_to_a_recordless_git_install_is_refused_as_in_a_copied_venv` (`alone`, `beside-a-recordless-egg-info`), `::test_a_library_file_linked_from_another_path_entry_is_checked_where_its_link_reaches` (`lost`, `kept`), `::test_a_library_file_linked_to_a_recordless_install_outside_every_library_path_is_refused`, `::test_a_package_file_linked_to_a_file_another_entrys_record_lists_is_not_refused_by_the_walk`, `::test_a_project_file_linked_to_an_index_file_refuses_nothing_beside_recordless_root_installs`, `::test_a_project_file_linked_to_an_unlisted_file_refuses_nothing_beside_recordless_root_installs`, `::test_a_project_package_linked_file_by_file_gets_the_keys_of_each_install_in_its_directory`, `test_installed_distributions_unlisted.py::test_a_module_file_linked_to_a_file_an_index_record_lists_in_another_entry_is_not_refused` (`linked-into-a-cache`), `test_installed_distributions_rules.py::test_owners_maps_an_origin_to_the_candidates_by_file` (`linked-package-init-owned-through-its-directory-in-site-packages`), `test_is_library_file.py::test_is_library_file_takes_a_library_file_reached_through_a_link_to_its_directory` (`copied`, `linked-into-a-cache`), `::test_is_library_file_leaves_flits_editable_link_user_code_through_a_linked_path_entry` (`package-directory`, `module-file`), `::test_is_library_file_judges_a_project_file_linked_into_site_packages_as_in_a_copied_venv` (`copied`, `linked-into-a-cache`), `::test_is_library_file_leaves_a_project_file_linked_to_an_editable_installs_link_user_code`, `::test_is_library_file_takes_a_project_file_linked_outside_every_library_path_as_user_code`, `::test_is_library_file_takes_a_loop_of_links_in_the_project_root_as_user_code`, `::test_is_library_file_follows_at_most_40_links_to_a_library_path` (`40-links`, `41-links`), `test_installed_distributions_view.py::test_a_parent_name_after_a_link_is_judged_where_the_kernel_opens_the_file` |
| A library uv links into its cache (`--link-mode symlink`) that a stage needs and Pivot cannot read: the reached library's RECORD lost or its `direct_url.json` no JSON object, or the RECORD of a library it depends on lost or that library's `direct_url.json` no JSON object | ✅ (error, the copied venv's `Error:` line; under unsafe fingerprinting a reached library whose RECORD is lost gives the copied venv's warning and runs the stage, the result kept out of the run cache) | `test_installed_distributions_link_mode.py::test_a_linked_library_whose_record_is_lost_is_refused_as_a_copied_one_is`, `::test_a_linked_library_whose_record_is_lost_runs_with_the_copied_ones_warning_when_unsafe`, `::test_a_broken_install_refuses_the_stage_with_one_error_in_a_copied_and_a_linked_venv` (`reached-unclassified`, `dependency-without-record`, `dependency-unclassified`); `test_installed_distributions.py::test_a_broken_install_the_stage_needs_is_refused_and_unsafe_fingerprinting_warns` (a copied venv) |
| Pivot's own distribution, reinstalled from another commit | 🚫 (no `dist:` key; its requirements are not followed) | `test_installed_distribution_fingerprint.py::test_a_reinstall_of_pivot_itself_from_another_commit_changes_no_stage`, `test_installed_distributions_snapshot.py::test_pivots_own_distribution_gets_no_key_and_its_requirements_are_not_followed` |
| Locks pivot 0.10.4 wrote: every stage stale once (each lock records its output file with no executable bit); the code of only a stage that reaches a git or local-path library changes, on its `dist:` key | ✅ | `cli/test_format_compatibility.py::test_an_upgrade_from_0_10_4_reruns_every_stage_once_and_changes_only_dist_keys` |
| A reinstall while one Pivot process keeps running (`pivot repro --watch`, `--serve`): the installed files are read once per process, also across a change of the worker `sys.path` | ❌ (stated limit: seen when Pivot starts again) | `test_installed_distributions_snapshot.py::test_distribution_keys_read_the_files_once_per_process_until_reset`; documented in `docs/architecture/fingerprinting.md` |
| Files installed outside the directory that holds the `.dist-info` directory: console scripts, data files, headers, a platlib directory apart from purelib | ❌ (stated limit: not hashed) | `test_installed_distributions_rules.py::test_hashed_files_keep_each_installed_file_once_but_the_installers_and_pycache` (the console script is left out); documented in `docs/architecture/fingerprinting.md` |
| A file linked into `site-packages` that no editable distribution's RECORD lists: a link made by hand to a user's file, a link of an editable install whose RECORD is lost or that Pivot cannot read, a link that only a distribution Pivot cannot classify, or one that is not editable, lists, a module file flit before 3.0 linked with `install --symlink` (flit wrote no `direct_url.json`, so its distribution reads as an index install); also when reached through another link: one byte changed in the file it points to, or in the checkout of an editable install whose RECORD is lost | ❌ (stated limit: the file is library code, recorded by name and refused as a copied file would be; pivot 0.10.4 resolved the link and walked its target as user code; fix: reinstall) | `test_installed_distributions_rules.py::test_classify_gives_each_direct_url_json_its_install_form` (`none`), `test_installed_distributions_snapshot.py::test_the_editable_check_reads_only_the_records_of_editable_installs_that_list_a_linked_file`, `::test_is_library_file_asks_the_records_only_about_a_file_linked_under_a_library_path` (its `stray.py`, a link made by hand to a project file), `test_is_library_file.py::test_is_library_file_takes_a_library_file_reached_through_a_link_to_its_directory` (`linked-into-a-cache`), `::test_is_library_file_takes_a_link_of_an_editable_install_whose_record_is_lost_as_library_code`, `test_installed_distributions_link_mode.py::test_a_linked_library_whose_record_is_lost_is_refused_as_a_copied_one_is`; documented in `docs/architecture/fingerprinting.md` |
| One entry of uv's cache linked from two entries of `sys.path` (the same wheel installed with `--link-mode symlink` into a venv and into the environment it sees through `--system-site-packages`, or into a `--target` directory) | ❌ (stated limit: a file is owned by its resolved path, so both installs own it; a `dist:` key covers both, and a second install Pivot cannot read refuses the stage: extra reruns and refusals only) | `test_installed_distributions_rules.py::test_owners_maps_an_origin_to_the_candidates_by_file` (`file-linked-from-two-site-directories-owned-by-both-installs`); documented in `docs/architecture/fingerprinting.md` |
| uv's cache inside an entry of `sys.path` (`UV_CACHE_DIR` under the project root, for a venv uv builds with `--link-mode symlink`), beside a distribution with no RECORD there that Pivot looks at and that is no project's own metadata (a local or git install into the project root that has lost its RECORD), and a reached file no RECORD lists | ❌ (stated limit: the linked file's resolved path lies in the cache, in that entry, so the linked venv refuses the stage, naming the file in the cache, where a copied venv refuses nothing: one more refusal, for installs already broken, no change hidden) | `test_installed_distributions_snapshot.py::test_a_recordless_root_install_refuses_a_file_uv_links_into_a_cache_under_the_root_alone`; documented in `docs/architecture/fingerprinting.md` |
| A library installed editable from pip's checkout in `<venv>/src` (`pip install -e git+...`) by a build backend that leaves no `.egg-info` in an entry of `sys.path` (hatchling, flit-core, pdm, poetry-core, uv_build, and setuptools for a flat-layout package, whose editable install loads the checkout through a finder module and puts no `.pth` line naming the checkout on `sys.path`), which requires a library installed from git, a local path or a local archive: one byte changed in that library, which the stage reaches only through the checkout (the checkout's modules are library code, not walked, and its editable `.dist-info`'s RECORD lists its `.pth` file and no file of the checkout, so no distribution owns them and Pivot follows none of its requirements: no `dist:` key and no refusal; fix: install it non-editable, or keep the checkout outside the virtual environment, where its code is user code, which the walk hashes) | ❌ (stated limit) | Documented in `docs/architecture/fingerprinting.md` |
| Pivot framework code (`StageParams`, etc.) | 🚫        | `test_fingerprint.py::test_is_user_code_pivot_is_framework`               |
| `pivot_tui` installed editable by its own backend (`uv_build`) | 🚫 | `test_fingerprint.py::test_pivot_tui_installed_from_a_checkout_is_framework` |
| A user module or package named `pivot_tui` | ✅        | `test_fingerprint.py::test_pivot_tui_is_pivot_s_package_only_where_the_pivot_tui_distribution_installed_it`, `cli/test_cli_acceptance.py::test_editing_a_project_package_named_pivot_tui_reruns_its_stage` |
| The user's part of a namespace package shared with a package pip checked out under the interpreter's prefix (`pip install -e git+...`) | ✅ | `test_fingerprint.py::test_is_user_code_namespace_package_split_with_a_directory_under_the_prefix`, `cli/test_cli_acceptance.py::test_editing_the_user_s_part_of_a_namespace_shared_with_a_pip_checkout_reruns_its_stage` |
| Builtin function (`len`, `print`)          | 🚫        | `test_fingerprint.py::test_fingerprint_builtin_function_skipped`          |
| Library module read as a global or imported in a body, and the module that defines a library callable, recorded by name (`byname:`) by the walk, outside the lock | ✅ | `test_worker_imports.py::test_a_library_module_read_as_a_global_is_recorded_by_name_outside_the_lock`, `::test_a_built_in_module_a_root_file_names_needs_no_new_interpreter`, `::test_a_frozen_module_needs_no_new_interpreter`, `test_change_detection.py::test_stdlib_module_attrs_not_tracked`, `test_fingerprint_by_name.py::test_an_unmarked_project_keeps_mains_run_records_and_adds_cache_settings` |
| The library module a stage reaches through a library base class (one `__bases__` holds, or only its statement, as a `TypedDict`'s), a library class in a type hint or a class-body annotation, a library class, instance, enum member or exception inside a value, a library pivot loader class, a stage function a library defines, or a library callable whose `__module__` is not a string (named by the library module that binds it), recorded by name (`byname:`); a standard-library module, `builtins` and pivot's own packages not recorded at these places | ✅ | `test_worker_imports.py::test_the_library_module_a_stage_reaches_is_recorded_by_name` |
| A project file that shadows a library module the stage reaches only through a base class, while the program that runs Pivot holds the installed module | ✅ (error) | `test_installed_distributions.py::test_a_project_file_shadowing_a_module_reached_through_a_base_class_is_refused` |
| A module the program that runs Pivot holds from another file than a worker would import (outside the root, a notebook under the root, a root namespace directory, a package and its submodule, a library read as a module, as a callable or imported in a body, a namespace child of a library, a loader's module) | ✅ (error) | `test_worker_imports.py::test_a_module_the_program_holds_from_another_file_fails_the_stages_fingerprint`, `::test_a_submodule_the_program_holds_from_another_file_fails_the_stages_fingerprint`, `::test_a_library_the_program_holds_with_a_project_modules_name_fails_the_stages_fingerprint`, `::test_a_library_the_program_holds_and_a_stage_imports_in_its_body_fails_the_fingerprint`, `::test_a_namespace_child_the_program_holds_from_a_library_fails_the_stages_fingerprint`, `::test_a_loaders_module_named_by_name_is_compared`, `::test_a_module_from_another_file_fails_the_run_before_a_worker_runs_it` |
| A root file named like a built-in module (`time.py`), a module every interpreter imports at startup (`sitecustomize`) or a startup finder serves, the project's own file, a symlinked path to the same file, a held submodule a project package sends by value | ✅ (runs, no error) | `test_worker_imports.py::test_a_root_file_named_like_a_built_in_module_runs_the_built_in_one`, `::test_a_sitecustomize_module_with_a_root_files_name_runs_in_the_cli`, `::test_a_module_every_interpreter_imports_at_startup_is_the_one_its_worker_runs`, `::test_a_module_a_startup_finder_before_path_finder_serves_needs_no_new_interpreter`, `::test_a_module_the_program_holds_from_the_projects_file_fingerprints`, `::test_a_module_the_program_reaches_through_a_symlink_is_its_real_file`, `::test_a_submodule_the_program_holds_under_a_project_package_goes_to_the_worker_by_value` |
| A library submodule (`email.mime.text`) a worker imports from the same file, found in its package's directories | ✅ (no interpreter) | `test_worker_imports.py::test_a_library_submodule_a_worker_imports_from_the_same_file_needs_no_new_interpreter` |
| A pipeline fingerprinted after a later discovery found nothing (its session ended): still compared against what the program held | ✅ (error) | `test_worker_imports.py::test_a_pipeline_fingerprinted_after_a_later_discovery_found_nothing_is_still_compared` |
| A project file that takes over a library's name (vendored `helpers.py`): the manifest cache re-checks where each by-name module resolves | ✅ | `test_manifest_cache_cli.py::test_a_project_module_that_takes_over_a_librarys_name_is_not_hidden_by_the_cache` |
| The confirming interpreter: startup output on stdout, a `pathlib.Path` entry in `sys.path` (skipped, as imports skip it), one interpreter per session for every suspect, kept per `sys.path`, started in the working directory (a relative `PYTHONPATH`), after loky's imports, and a failure that leaves the prediction to decide; the check's error reported with the stage's other refusals; a partial over a library callable and a library submodule of a project package recorded by name; an input's or output's loader reading a held module (a library, or the program's own user module through an output field named `plain`, `byname` or `module`, which the stage's output keys place); a lock leaving out the `byname:` entries, a library-reading loader's included, but keeping every entry of a dependency or output named `byname`, so an edit to its loader reruns the stage | ✅ | `test_worker_imports.py::test_a_sitecustomize_module_with_a_root_files_name_runs_in_the_cli`, `::test_a_path_object_in_sys_path_is_skipped_as_the_import_system_skips_it`, `::test_the_suspects_of_a_session_are_confirmed_in_one_interpreter`, `::test_a_confirmation_is_kept_per_sys_path`, `::test_a_relative_startup_path_names_a_directory_under_the_working_directory`, `::test_a_module_a_worker_imports_before_it_gets_its_path_is_the_one_it_uses`, `::test_a_confirmation_that_cannot_run_fails_on_the_prediction`, `::test_the_check_is_reported_with_the_stages_other_refusals`, `::test_a_partial_over_a_library_callable_the_program_holds_fails_the_fingerprint`, `::test_a_library_submodule_a_stage_imports_from_a_project_package_is_recorded_by_name`, `::test_a_loaders_module_named_by_name_is_compared`, `::test_a_lock_keeps_every_entry_of_a_dependency_or_output_named_byname`, `::test_a_dependency_and_an_output_named_byname_rerun_when_their_loader_changes`, `::test_a_lock_records_no_byname_entry_of_a_user_loader_that_reads_a_library`, `test_fingerprint_properties.py::test_no_dependency_output_or_stage_name_is_read_as_a_module_or_by_name_entry` |
| A module the program loads by file location on another thread while discovery runs; a `sys.meta_path` finder it inserted after its interpreter started; a package whose `__init__` changes its `__path__`; a pipeline object run again after `sys.path` changed; a relative `sys.path` entry with a `chdir` inside one session | ❌ (stated limit) | Documented in `docs/architecture/fingerprinting.md` |

---

## 7. Dynamic/Runtime Patterns

| Change Type                              | Detected? | Test Reference                                                                                                                                |
| ---------------------------------------- | --------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `getattr(module, "func")`                | ❌        | **NO TEST** - can't resolve statically                                                                                                        |
| `getattr(obj, name)` (non-literal)       | ✅ (error) | `test_fingerprint.py::test_check_dynamic_name_access_rejects_dynamic_getattr` |
| `globals()` / `locals()`                 | ✅ (error) | `test_fingerprint.py::test_check_dynamic_name_access_rejects_globals` |
| `func_dict[key]()` dispatch              | ✅ (error) | `test_callback_vulnerabilities.py::test_dict_callback_in_closure_detected` |
| `eval()` / `exec()` of code reading other names | ❌        | **NO TEST** - can't analyze dynamically |
| Lambda created by `eval()` (no source) | ✅        | `test_fingerprint_gaps.py::test_eval_lambda_is_hashed_by_its_code_object` |
| `x.import_module(...)` call | ✅ (error) | `test_fingerprint.py::test_check_dynamic_name_access_rejects_import_module` (main's refusal) |
| `functools.wraps` wrapper whose own body uses a computed `getattr`, `import_module` or `globals()` (decorator in `pipeline.py` or in a helper module) | ✅ (runs, as on main: the refusals read the wrapped function's source) | `test_fingerprint_gaps.py::test_dynamic_name_refusals_read_the_wrapped_function_source` (4 cases) |
| Computed `getattr` in a function a wrapper reaches only through `__wrapped__` | ✅ (error, as on main) | `test_fingerprint_gaps.py::test_dynamic_name_refusal_reads_a_function_reached_only_through_wrapped` |
| Other dynamic spelling of a user module (alias, `__import__`, partial, default, literal `getattr`) | ✅ (not reused) | `test_fingerprint_gaps.py::test_dynamic_import_spelling_of_a_user_module_makes_result_not_reusable` |
| Relative `builtins.__import__` with package from `__name__`, `__spec__.parent` or `ModuleType` fallback | ✅ (not reused, cold or warm) | `test_fingerprint_gaps.py::test_relative_builtins_import_uses_cpythons_package_fallback` |
| Dynamic import of a library (`__import__("json")`, an `import_module` alias) | ✅ | `test_fingerprint_gaps.py::test_dynamic_import_of_a_library_runs_and_caches` |
| A resolved helper receiving `"import_module"` | ✅ | `test_fingerprint_gaps.py::test_resolved_helper_accepts_import_module_argument_name` |
| Library that creates modules without a source file (`pyexpat.errors`) | ✅ | `test_fingerprint_gaps.py::test_library_that_creates_fileless_modules_caches` |
| Body import of a loaded module that imports other user modules | ✅ | `test_fingerprint_gaps.py::test_body_import_of_loaded_module_that_imports_user_modules_is_reused`, `test_fingerprint_gaps.py::test_uncovered_dynamic_import_after_a_covered_import_still_warns` |
| Body import of a loaded module that registers a module without the hooks (`exec_module`, `EntryPoint.load()`, `importlib.__import__`) | ✅ (cached, as on main) | `test_fingerprint_gaps.py::test_body_import_of_module_that_registers_a_module_without_the_hooks_is_reused` |
| Thread the stage starts after its covered import returned | ✅ (not reused) | `test_fingerprint_gaps.py::test_thread_import_after_the_covered_import_returned_still_warns`, `test_covered_threads.py::test_d1_control_a_thread_the_stage_starts_after_the_covered_import_still_warns` |
| Body import of a loaded module whose import starts a thread that imports a user module, joined inside the import (`__import__`, `ThreadPoolExecutor` + `import_module`) | ✅ (cached, as on main) | `test_fingerprint_gaps.py::test_body_import_of_module_whose_import_thread_imports_a_user_module_is_reused` |
| Loader thread a covered import starts, importing after the import returned and joined by the stage | ✅ (cached; lib edit reruns) | `test_covered_threads.py::test_d1_body_import_of_module_whose_loader_thread_imports_after_it_returns_is_reused`, `test_covered_threads.py::test_d1_loader_thread_stage_reruns_on_a_lib_edit` |
| Covered import's thread importing a module an upstream stage loaded in the same worker | ✅ (cached, warm or cold) | `test_covered_threads.py::test_d2_covered_import_whose_joined_thread_imports_a_module_an_upstream_stage_loaded_caches`, `test_covered_threads.py::test_d2_control_without_the_upstream_import_the_same_layout_caches` |
| Hand-off shapes of a covered import: straddle (joined or working), nested thread, `threading.Timer`, `ThreadPoolExecutor`, asyncio loop on a thread, `concurrent.futures.wait`, daemon thread | ✅ (cached; lib edit reruns) | `test_covered_threads.py::test_thread_a_covered_import_hands_work_to_is_covered`, `execution/test_worker_contracts.py::test_thread_a_covered_import_starts_is_covered_after_the_import_returns` |
| Pool that existed before the covered import (stated limit) | ✅ (not reused; warning names it) | `test_covered_threads.py::test_import_handed_to_a_thread_that_existed_before_the_covered_import_is_counted`, `execution/test_worker_contracts.py::test_hooked_import_on_a_thread_no_covered_thread_started_is_counted` |
| Thread native code starts outside `_thread` (a C extension, `pthread_create` through `ctypes`) | ❌ (stated limit: not covered, so not reused) | Documented in `docs/architecture/fingerprinting.md` and `docs/concepts/fingerprinting.md`; import the module statically |
| Covered thread of one stage importing during the next stage | ✅ (counted for the next stage) | `test_covered_threads.py::test_covered_thread_of_one_stage_is_not_covered_in_the_next`, `execution/test_worker_contracts.py::test_covered_thread_of_an_earlier_stage_is_not_covered_in_a_later_stage` |
| Unhooked registration on another thread while a covered thread runs (stated limit) | ✅ (excused) | `execution/test_worker_contracts.py::test_unhooked_registration_on_another_thread_while_a_covered_thread_runs_is_excused` |
| Pipe reader, parent watcher or stop-grace timer Pivot starts inside a covered import | ✅ (not reused: later manual load is counted) | `test_fingerprint_gaps.py::test_pivot_thread_started_inside_a_covered_import_does_not_excuse_a_later_manual_load`, `execution/test_worker_contracts.py::test_pivot_owned_worker_threads_start_through_the_bypass_helper` |
| Stage registers a module without the hooks after every covered thread ended | ✅ (not reused) | `execution/test_worker_contracts.py::test_module_the_stage_registers_after_every_covered_thread_ended_is_counted` |
| Covered thread still running when the stage returns, having loaded a module by either route | ✅ (excused) | `execution/test_worker_contracts.py::test_what_a_covered_thread_loads_is_excused_when_the_thread_outlives_the_stage` |
| Every `_thread` start function hooked (`start_new_thread`, `start_new`, `start_joinable_thread`) | ✅ | `execution/test_worker_contracts.py::test_every_thread_start_function_is_hooked` |
| Stage loads a module by hand, then a covered import imports it | ✅ (not reused) | `test_covered_threads.py::test_module_the_stage_loads_by_hand_stays_counted_when_a_covered_import_then_imports_it`, `execution/test_worker_contracts.py::test_module_the_stage_loads_outside_every_window_stays_counted_when_a_covered_import_uses_it` |
| Covered import of a dependency an earlier stage loaded (warm worker) | ✅ (cached, warm or cold) | `test_fingerprint_gaps.py::test_covered_import_of_a_dependency_an_earlier_stage_loaded_is_reused_warm_or_cold`, `execution/test_worker_contracts.py::test_covered_import_of_an_already_resident_dependency_is_excused_on_its_own_thread` |
| Module a covered module loads with `exec_module`, `EntryPoint.load()` or `importlib.__import__`: excused, not fingerprinted (stated limit) | ✅ (cached, as on main) | `test_fingerprint_gaps.py::test_body_import_of_module_that_registers_a_module_without_the_hooks_is_reused` |
| Marked lock with a run-cache entry at its input hash or another (0.5.2, `pivot commit`) | ✅ (runs; entry deleted) | `test_run_cache_after_flagged_run.py::test_d1_forced_run_after_an_edit_is_not_undone_by_a_0_5_2_run_cache_entry`, `test_run_cache_after_flagged_run.py::test_d1_stage_a_forced_run_marked_reruns_on_the_next_edit`, `test_run_cache_after_flagged_run.py::test_d1_forced_run_after_no_commit_and_commit_is_not_undone`, `test_run_cache_after_flagged_run.py::test_flagged_run_deletes_the_run_cache_entry_at_its_input_hash`, `test_run_cache_after_flagged_run.py::test_status_explain_reports_a_marked_stage_as_will_run_not_run_cache`, `test_run_cache_after_flagged_run.py::test_marked_lock_is_not_satisfied_from_an_entry_at_another_input_hash`, `test_run_cache_after_flagged_run.py::test_commit_carrying_the_mark_deletes_the_entry_at_its_input_hash` |
| Body import a raising `sys.meta_path` finder rejects | ✅ (runs and caches, as on main) | `test_fingerprint_gaps.py::test_body_import_a_raising_meta_path_finder_rejects_runs_and_caches` |
| User class reached only through a pickled input | ✅ (not reused; annotation covers it) | `test_fingerprint_gaps.py::test_user_class_reached_only_through_a_loaded_input` |
| Unloaded package located only by a `sys.meta_path` finder | ✅ (error) | `test_fingerprint_gaps.py::test_unloaded_package_found_by_a_meta_path_finder_is_refused` |
| `runpy.run_path` / `runpy.run_module` of a top-level module | ❌ (stated limit) | `test_runtime_import_limits.py::test_d2_runpy_load_of_a_user_file_is_caught_or_listed_as_a_limit` |
| Result cached by 0.5.2 for a dynamic-import stage | ✅ (one `Code changed` rerun, whose run marks the stage) | `test_runtime_import_limits.py::test_result_cached_by_0_5_2_reruns_once_and_its_run_marks_the_stage` |
| This version's lock with no mark and this version's static fingerprint, for a dynamic-import stage (a result cached before the stage-import check marked the stage; an earlier Pivot's lock records its files with no executable bit, so the stage runs once) | ❌ until `repro --force <stage>` (stated limit) | `test_runtime_import_limits.py::test_result_cached_with_the_same_static_fingerprint_is_reused_until_a_forced_run_marks_it` |
| Upgrade where the static walk gains a user class method or user module | ✅ (one `Code changed` rerun, then reuse) | `test_runtime_import_limits.py::test_result_cached_by_0_5_2_reruns_once_and_its_run_marks_the_stage` |
| Method call on instance (`obj.method()`) | ✅        | `test_change_detection.py::test_method_global_change_causes_miss`, `test_change_detection.py::test_method_regex_change_causes_miss` |
| Callback/function passed as argument     | ❌        | **NO TEST** - not tracked |
| Closure capturing outer variable         | ⚠️        | `test_fingerprint.py::test_fingerprint_with_nonlocal` (value captured, not source) |

---

## 8. Closures and Nonlocals

| Change Type                       | Detected? | Test Reference                                                     |
| --------------------------------- | --------- | ------------------------------------------------------------------ |
| Nonlocal primitive constant       | ✅        | `test_fingerprint.py::test_fingerprint_with_nonlocal`              |
| Nonlocal callable (user function) | ✅        | `test_fingerprint.py::test_fingerprint_nonlocal_callable_function` |
| Closure variable value change     | ✅        | `test_fingerprint.py::test_fingerprint_callable_nonlocal`          |
| Closure cell holding a non-scalar value (a list, a method bound to an instance): refused, naming it | ✅ (error) | `test_safe_fingerprinting.py::test_non_scalar_closure_capture_raises` (`bound-method-cell`), `::test_nested_non_scalar_capture_errors_are_aggregated` |
| Two closures from one factory (`h2 = make(2)`, `h5 = make(5)`) | ✅ | `test_manifest_cache_cli.py::test_two_closures_from_one_factory_keep_their_values_in_every_process` |
| Secret in a helper default or loader field changes | ✅ | `test_manifest_cache_cli.py::test_changing_a_secret_read_by_a_stage_reruns_it`, `test_functools.py::test_secret_partial_argument_hashes_by_keyed_digest` |
| Factory-built stage under a same-named pipeline, run separately | ✅ | `test_manifest_cache_cli.py::test_same_named_pipelines_run_separately_keep_factory_closures_apart` |
| `include()` of two factory-built stages under one name | ✅ (error) | `test_manifest_cache_cli.py::test_include_refuses_two_factory_closures_under_one_stage_name` |
| `include()` of one stage read through two factory-built loaders | ✅ (error) | `test_manifest_cache_cli.py::test_include_refuses_one_stage_reading_through_two_factory_loaders` |

---

## 9. Edge Cases

| Change Type                               | Detected? | Test Reference                                                                  |
| ----------------------------------------- | --------- | ------------------------------------------------------------------------------- |
| Lambda function                           | ✅        | `test_fingerprint.py::test_lambda_function_fingerprinted`; without source, its `__code__` is hashed |
| Function without source (builtin)         | ⚠️        | `test_fingerprint.py::test_hash_builtin_function` (fallback hash)               |
| Function without `__code__`               | ⚠️        | `test_fingerprint.py::test_hash_function_no_code_object` (id-based hash)        |
| Circular references                       | ✅        | `test_fingerprint.py::test_circular_reference_handled`                          |
| Recursive function                        | ✅        | Covered by circular reference handling                                          |
| `getclosurevars` raises exception         | ✅        | `test_fingerprint.py::test_fingerprint_getclosurevars_exception`                |
| Mixed resolvable/unresolvable type hints  | ✅        | `test_fingerprint.py::test_resolve_annotations_individually_mixed`              |
| Recursive Pydantic models (self-referential) | ✅     | `test_fingerprint.py::test_recursive_pydantic_model_no_infinite_recursion`      |
| Mutually recursive Pydantic models        | ✅        | `test_fingerprint.py::test_mutual_recursive_pydantic_models`                    |
| User-defined generic origin (`MyGeneric[int]`) | ✅   | `test_fingerprint.py::test_user_defined_generic_origin_tracked`                 |
| Dotted string forward ref in class body   | ✅        | `test_fingerprint.py::test_collect_annotation_names_dotted_string_forward_ref`  |
| Module not in sys.modules                 | ✅        | `test_fingerprint.py::test_is_user_code_module_not_in_sys_modules`              |
| Attribute doesn't exist on module         | ✅        | **NO TEST** - recorded as `"unknown"` in the manifest                           |
| Function with complex AST                 | ✅        | `test_fingerprint.py::test_hash_complex_ast`                                    |
| AST syntax error fallback                 | ✅        | `test_fingerprint.py::test_hash_function_syntax_error_fallback`                 |
| Child manifest merge (no duplicate self:) | ✅        | `test_fingerprint.py::test_fingerprint_merges_child_manifest`                   |

---

## 10. Hash Stability

| Property                                | Verified? | Test Reference                                                  |
| --------------------------------------- | --------- | --------------------------------------------------------------- |
| Same function → same hash               | ✅        | `test_fingerprint.py::test_unchanged_function_same_fingerprint` |
| Hash is deterministic                   | ✅        | `test_fingerprint.py::test_hash_is_stable`                      |
| Hash format (16-char hex)               | ✅        | `test_fingerprint.py::test_hash_format`                         |
| Multiple runs stable                    | ✅        | `test_change_detection.py::test_multiple_runs_stable`           |
| Same logic, different names → same hash | ✅        | `test_fingerprint.py::test_identical_functions_same_hash`       |
| Dict key order doesn't affect hash      | ✅        | `test_determinism.py::test_a_dict_partial_argument_has_one_fingerprint_in_any_insertion_order` |
| Same source → same manifest in fresh processes (any hash seed) | ✅ | `test_fingerprint_properties.py::test_same_source_gives_same_manifest_in_fresh_processes` |
| Formatting that keeps the syntax tree → same manifest | ✅ | `test_fingerprint_properties.py::test_formatting_that_keeps_the_syntax_tree_keeps_the_manifest` |
| Any one-token body change → changed manifest | ✅ | `test_fingerprint_properties.py::test_changing_one_token_of_the_body_changes_the_manifest` |
| Param override changes run-cache key iff effective params change | ✅ | `test_fingerprint_properties.py::test_override_changes_run_cache_key_exactly_when_effective_params_change` |
| Override for one stage leaves other stages' keys | ✅ | `test_fingerprint_properties.py::test_override_for_one_stage_leaves_other_stages_run_cache_keys` |
| Project at another absolute path → same manifest | ✅ | `test_portable_run_key.py::test_the_project_at_two_paths_keeps_one_code_manifest` |
| A row pushed from one path restores at another → no run | ✅ | `test_portable_run_key.py::test_a_row_pushed_from_one_path_restores_the_stage_at_another` |

---

## 11. Loader Fingerprinting

| Change Type                     | Detected? | Test Reference                                                              |
| ------------------------------- | --------- | --------------------------------------------------------------------------- |
| Loader load() method change     | ✅        | `test_fingerprint.py::test_loader_fingerprint_includes_load_method`         |
| Loader save() method change     | ✅        | `test_fingerprint.py::test_loader_fingerprint_includes_save_method`         |
| Loader config field change      | ✅        | `test_fingerprint.py::test_loader_config_change_changes_fingerprint`        |
| Different loader types          | ✅        | `test_fingerprint.py::test_different_loader_types_different_fingerprint`    |
| Custom loader code change       | ✅        | `test_fingerprint.py::test_custom_loader_code_change_detected`              |
| Custom loader fingerprinting    | ✅        | `test_fingerprint.py::test_custom_loader_fingerprint`                       |
| Fingerprint stability           | ✅        | `test_fingerprint.py::test_loader_fingerprint_stable`                       |
| Config collision between outputs| ✅        | `test_compose.py::test_output_loader_change_detected[same-class-different-config]`     |
| YAML→CSV with existing CSV out  | ✅        | `test_compose.py::test_output_loader_change_detected[yaml-to-csv-with-existing-csv]`   |
| @no_fingerprint loader collision| ✅        | `test_compose.py::test_no_fingerprint_output_loader_collision`                          |
| Dep config collision            | ✅        | `test_compose.py::test_dep_loader_config_collision`                                     |
| Scalar read in custom loader's own `save()` | ✅ | `test_manifest_cache_cli.py::test_editing_scalar_read_by_custom_loader_method_reruns_stage` |
| Non-scalar read in custom loader's own `save()` | ✅ (error) | `test_manifest_cache_cli.py::test_non_scalar_read_by_custom_loader_method_is_an_error` |
| Scalar read by a function in loader config | ✅ | `test_manifest_cache_cli.py::test_value_read_by_loader_config_function_reruns_stage` |
| Pydantic model class in loader config edited | ✅ | `test_manifest_cache_cli.py::test_editing_model_class_used_by_loader_reruns_stage` |

---

## 12. Callback/Function Argument Detection

Tests in `test_callback_vulnerabilities.py` document edge cases where callback changes may not be detected.

| Change Type                                        | Detected? | Test Reference                                                                          |
| -------------------------------------------------- | --------- | --------------------------------------------------------------------------------------- |
| Module-level callback variable change              | ✅        | `test_callback_vulnerabilities.py::test_module_variable_callback_change_detected`       |
| Dict callback in closure                           | ✅        | `test_callback_vulnerabilities.py::test_dict_callback_in_closure_detected`              |
| Multi-layer wrapped callbacks via closure          | ✅        | `test_callback_vulnerabilities.py::test_multilayer_closure_callbacks_detected`          |
| Async/generator callback change                    | ✅        | `test_callback_vulnerabilities.py::test_async_callback_change_detected`                 |
| `@functools.wraps` decorator logic change          | ✅        | `test_functools.py::test_decorator_change_triggers_fingerprint_change`                  |
| Manual `__wrapped__` attribute detection           | ✅        | `test_callback_vulnerabilities.py::test_manual_wrapped_attribute_hides_code`            |
| `functools.partial` arguments tracked              | ✅        | `test_functools.py::test_partial_args_change_triggers_fingerprint_change`               |
| `functools.partial` wrapped function tracked       | ✅        | `test_functools.py::test_partial_underlying_func_change_triggers_fingerprint_change`    |
| Instance/container state callbacks not tracked     | ❌        | `test_callback_vulnerabilities.py::test_container_callback_change_detected`             |
| Class attribute callbacks (runtime modified)       | ✅        | `test_callback_vulnerabilities.py::test_class_attribute_callback_change_detected`       |

---

## 13. `@no_fingerprint` Decorator (File-Level Hashing)

When a stage uses `@pivot.no_fingerprint()`, its body bypasses AST fingerprinting and keeps whole-file hashing. A recorded file keeps its loaded digest when Pivot can show one execution. Once its module object repeats, every file-hash stage declaring that affected origin or loaded spelling reruns until interpreter restart, even after all old values and stages disappear or a fresh object loads the file once. Fork without exec inherits this refusal. Small per-affected-file/name metadata remains; source bytes and run histories reclaim independently. A fresh interpreter, unrelated direct files and genuine AST/code-specific recovery keep their positives. No value the stage captures is walked.

The coordinator sends original absolute declared spellings as transient `WorkerStageInfo.declared_code_files`, preserving links and `..`, not reconstructing them from portable manifest keys. The coordinator and worker use the shared directional file readers before reuse and after execution, so local repeated-file facts veto lock and local/remote run-cache reuse and mark the outgoing lock after ordinary helper records disappear. Neither the facts nor the transient paths add persisted fingerprint authority.

| Change Type                                    | Detected? | Test Reference                                                                  |
| ---------------------------------------------- | --------- | ------------------------------------------------------------------------------- |
| Stage source file content change               | ✅        | `test_no_fingerprint.py::test_no_fingerprint_reruns_on_source_file_change`      |
| `code_deps` file content change                | ✅        | `test_no_fingerprint.py::test_no_fingerprint_reruns_on_code_deps_change`        |
| `code_deps` via `Pipeline`, `@no_fingerprint` inside `@stage` | ✅ | `test_no_fingerprint.py::test_no_fingerprint_code_deps_tracked_through_pipeline[no_fingerprint-inside-stage]` |
| `code_deps` via `Pipeline`, `@no_fingerprint` outside `@stage` | ✅ | `test_no_fingerprint.py::test_no_fingerprint_code_deps_tracked_through_pipeline[no_fingerprint-outside-stage]` |
| Unrelated file change (no re-run)              | ✅        | `test_no_fingerprint.py::test_no_fingerprint_skip_unrelated_change`             |
| Comment/whitespace change in source file       | ✅        | Not separately tested — file hash changes on any content change                 |
| Helper function in different file              | ❌        | Not detected unless listed in `code_deps`                                       |
| Missing `code_deps` file raises error          | ✅        | `test_no_fingerprint.py::test_no_fingerprint_missing_code_deps_file`            |
| `code_deps` file the run's start removes, or leads elsewhere by removing a link on its path or in a link's target, or restores (`--checkout-missing`) | ✅ (every prediction and a watch session's run decide it as a one-shot run does) | `tests/cli/test_code_file_predictions.py` |
| Mixed pipeline (AST + no_fingerprint)          | ✅        | `test_no_fingerprint.py::test_no_fingerprint_mixed_pipeline`                    |
| Skip on unchanged (second run)                 | ✅        | `test_no_fingerprint.py::test_no_fingerprint_stage_skips_when_unchanged`        |
| A default added to the stage or to a helper it calls, also as a `__defaults__` or `__kwdefaults__` subclass whose methods run code, while a retained pipeline holds the stage's memo | 🚫 (memo kept, equal to an uncached file-hash fingerprint: the stage reads no default and the memo check runs no code of one) | `test_registry_default_values.py::test_file_hash_stage_keeps_its_memo_and_reads_no_defaults` |
| The project's module in a package it shares with an installed library, read through the package's name in the stage's own code, a lambda in it, a closure cell (also beside a cell its factory left empty) or a deeper shared namespace package | ✅ (the stage runs in the worker: a scan of its code finds the module, which the coordinator sends with the stage) | `test_installed_distributions_namespace_worker.py::test_a_no_fingerprint_stage_reads_the_projects_part_only_where_its_worker_binds_it` (`own-code`), `test_worker_imports.py::test_the_scan_of_a_no_fingerprint_stage_finds_what_its_own_code_reads_through_a_package` (`own-code`, `lambda`, `as-a-lambda`, `closure-cell`, `empty-cell`, `deeper-chain`) |
| Such a module read so only by a helper module in a `PYTHONPATH` entry that the stage calls and that imports the module itself | ✅ (the scan does not read the helper, but the worker's import of the helper imports the module) | `test_installed_distributions_namespace_worker.py::test_a_no_fingerprint_stage_reads_the_projects_part_only_where_its_worker_binds_it` (`helper-importing-it-by-name`) |
| Such a module read so only by a helper module under the project root, or only by a helper module in a `PYTHONPATH` entry that imports the package alone (`import company`) | ❌ (stated limit, as in 0.10.4: the scan does not read the helper, nothing in the worker binds the module, and the stage fails there with `AttributeError`) | `test_installed_distributions_namespace_worker.py::test_a_no_fingerprint_stage_reads_the_projects_part_only_where_its_worker_binds_it` (`limit-helper-under-the-root`, `limit-helper-importing-the-package-alone`), `test_worker_imports.py::test_the_scan_of_a_no_fingerprint_stage_finds_what_its_own_code_reads_through_a_package` (`helper-not-read`) |
| A `code_deps` entry, or the stage's own file, outside the project root | refused where the stage is declared, so `pivot list` refuses it too (its key would hold an absolute path); one load names every such file of every stage | `test_portable_run_key.py::test_a_code_deps_entry_outside_the_project_root_is_refused`, `::test_a_no_fingerprint_stage_defined_outside_the_project_root_is_refused`, `::test_pivot_list_refuses_a_code_deps_entry_outside_the_project_root`, `::test_every_code_file_outside_the_project_root_is_reported_at_once` |
| A `code_deps` entry through a link inside the project to a file outside it | ✅ (recorded as it is spelled, `file:linked/helper.py`, and read where the link leads) | `test_portable_run_key.py::test_the_project_at_two_paths_keeps_one_code_manifest` |
| A `code_deps` entry spelled with `..` | ✅ (each `..` placed as the kernel places it, other parts as spelled: `sub/../inside.py` is `file:inside.py`, `sub/../linked/x` and `inlink/sub/../x.py` keep their link, `linked/../x` beside a link leading outside is refused) | `test_portable_run_key.py::test_a_code_deps_entry_inside_the_project_root_spelled_with_dotdot_is_kept`, `::test_a_dotdot_before_a_link_keeps_the_link_as_it_is_spelled`, `::test_a_dotdot_after_a_directory_reached_through_a_link_keeps_the_link`, `::test_a_code_deps_entry_with_dotdot_after_a_link_is_placed_where_the_kernel_resolves_it` |
| The link a stage's module was imported through is retargeted before fingerprinting | ✅ (hashed as it was loaded, the code the worker runs; retargeted declared symlinks keep the matched record's unreadable mark, twice-run mark, or clean once-run digest) | `test_portable_run_key.py::test_a_no_fingerprint_stage_is_hashed_as_it_was_loaded_through_a_link_retargeted_since`, `test_file_hash_source_owners.py::test_file_hash_retargeted_symlink_uses_the_matched_records_module_and_runs` |
| A declared file's module object runs a second time (retaining first-run functions or redefining every reached function beside an unrelated old holder), an unrecorded/unverified first run precedes a trusted one (also one that erased every name it bound), Pivot's loader runs a module object no Pivot loader created for the import (also through `importlib.reload`), or a live `_RecordingLoader`-wrapped untrusted loader stays alive after prune or clean same-file replacement; same-file replacement, popped-and-pruned code, live methodless markers and data-only owners keep the refusal; a clean different file under the same name does not clear the old file's refusal; project and zip routes | ✅ (`file:` entry empty, native `unreadable-source:` mark; affected declarations rerun until interpreter restart, including warm workers) | `test_declared_file_one_run.py::test_row23_file_hash_rejects_a_second_run_that_retains_the_called_function`, `::test_row23_file_hash_rejects_redefined_reachable_code_with_an_unrelated_old_holder`, `::test_row23_file_hash_counts_an_unverified_run_before_the_first_recorder` (`unjudged`, `judged-unreadable`), `::test_row23_file_hash_counts_a_first_run_that_deleted_its_builtins` (`unjudged`, `judged-unreadable`), `::test_row23_file_hash_counts_a_first_run_that_erased_its_names` (`unjudged`, `judged-unreadable`), `::test_run_evidence_is_whether_a_pivot_loader_created_the_module_object` (`no-pivot-loader-created-it`), `::test_a_reload_counts_the_earlier_run_of_a_first_import_that_erased_its_names`, `::test_run_evidence_runs_no_code_of_a_namespace_key`, `::test_run_evidence_reads_one_view_of_a_namespace_another_write_changes`, `::test_a_body_run_in_a_created_object_that_deleted_its_builtins_shows_its_run`, `test_reload_cli_repro.py::test_a_no_fingerprint_stage_whose_declared_module_ran_twice_runs_on_every_repro`, `test_file_hash_source_owners.py::test_file_hash_keeps_the_declared_files_owner_after_same_named_replacement`, `::test_file_hash_keeps_unreadable_after_same_file_replacement_while_old_code_lives`, `::test_file_hash_keeps_unreadable_after_twice_run_module_is_popped_and_pruned`, `::test_file_hash_keeps_unreadable_for_live_markers_and_data_only_owners_after_prune` (`methodless-class`, `data-only`; `popped-and-pruned`, `same-file-replaced-and-pruned`), `::test_file_hash_keeps_unreadable_for_live_wrapped_untrusted_loader_after_prune_or_replacement` (`pop-prune`, `same-file-clean-replacement`) |
| A live class outlives its failed run, with no module object, code, record or repeated-file fact left; only its marker remains | ✅ (declared file stays natively unreadable while the class holds the marker; project and zip routes) | `test_file_hash_source_owners.py::test_file_hash_keeps_unreadable_while_a_failed_runs_class_holds_its_only_marker` |
| A failed run's class dies before prune, leaving an orphan marker entry and no repeated-file fact | ✅ (the orphan supplies no declared-file refusal even while its entry remains recorded; project and zip routes) | `test_file_hash_source_owners.py::test_file_hash_ignores_an_orphan_marker_of_a_failed_run_that_prune_has_not_reclaimed` |
| A twice-run file's classes, markers, code, module object and file record retire | ✅ (the repeated-file fact still refuses declared-file reuse after prune; project and zip routes) | `test_file_hash_source_owners.py::test_file_hash_keeps_unreadable_for_a_twice_run_file_after_its_markers_and_code_die` |
| All helper/code and old stages retire after a repeat, with or without an intervening fingerprint request; a fresh object or stage declares the same file; fork without exec; retargeted A formerly loaded F, then loads clean G through A with old F code alive or dead | ✅ (persistent refusal for A and F; direct G stays clean; a fresh interpreter recovers) | `test_file_hash_retirement.py::test_file_hash_run_history_survives_retirement`, `test_declared_file_one_run.py::test_row23_file_hash_stays_unreadable_after_a_fresh_module_replaces_the_pruned_owner` |
| A frozen clean coordinator payload meets worker-local repeat/collection/prune, through a direct declaration, a symlink, or a symlink followed by `..`, including retargeting before the first fingerprint | ✅ (pre-reuse native refusal at every tier and post-execution outgoing-lock refusal; payload unchanged; direct clean G and genuine AST controls stay clean) | `test_file_hash_retirement.py::test_worker_file_hash_retirement_refuses_frozen_clean_payload` |
| A declared file whose module object ran once, an object one of Pivot's loaders created for the import: its recorded digest, the hash a fresh interpreter computes; the next CLI run caches it; each of Pivot's loaders (project, zip, the recording wrapper around CPython's source loader) leaves only module creation's keys before a fresh module's or package's body runs, so a fresh import counts one execution; a captured native view rebound in a loop (`value = value.T`) | ✅ (cached; fingerprinting walks no captured value, so it ends) | `test_declared_file_one_run.py::test_row23_file_hash_of_one_recorded_run_matches_a_fresh_process`, `::test_run_evidence_is_whether_a_pivot_loader_created_the_module_object` (`pivot-loader-created-it`), `::test_a_namespace_only_module_creation_filled_shows_no_earlier_run`, `test_reload_cli_repro.py::test_row23_file_hash_of_one_import_is_cached_by_the_second_cli_run`, `test_declared_file_one_run.py::test_row23_file_hash_of_a_native_transpose_loop_finishes_and_is_reusable` |

---

## Summary: Remaining Gaps

| Gap                                              | Priority | Difficulty                    |
| ------------------------------------------------ | -------- | ----------------------------- |
| Decorator on stage function not tracked          | Medium   | Easy                          |
| Nested module attribute (`X.sub.func`) full test | Low      | Easy                          |
| `eval()`/`exec()` limitation                     | Low      | Easy                          |
| Files a git or local library installs outside the directory that holds its `.dist-info` (console scripts, data files, headers, a platlib directory apart from purelib) are not hashed | Low | Medium (a console script names its own venv) |
| A library reinstalled while `pivot repro --watch` or `--serve` runs is seen only when Pivot starts again | Low | Medium |
| A pip `-e git+...` checkout in `<venv>/src` is library code and editable: no `dist:` key, so a change to it is seen only where the walk hashes library code | Low | Medium |
| A pip `-e git+...` checkout in `<venv>/src` whose build leaves no `.egg-info` in an entry of `sys.path` (hatchling, flit-core, pdm, poetry-core, uv_build, and setuptools for a flat-layout package, whose editable install loads the checkout through a finder module): no distribution owns its modules, so Pivot follows none of its requirements, a git or local library it requires gets no `dist:` key through it and nothing is refused, and a change to that library reruns no stage that reaches it only through the checkout (fix: install it non-editable, or keep the checkout outside the venv) | Medium | Medium |
| A git or local library with compiled extensions has platform-tagged files whose bytes differ by platform and build, so its `dist:` value differs between machines | Low | Hard (the bytes are the installed code) |
| A version file that setuptools-scm or hatch-vcs writes holds the commit, so every commit of the library reruns the stages that reach it | Low | Hard (the file is installed code) |
| A library installed from git on one machine and from a package index on another gives a `dist:` key on one and none on the other, so each machine's lock reads stale on the other | Low | Medium |
| A linked file that the RECORD of a distribution with no `direct_url.json` lists (flit before 3.0's module-file link, a link made by hand over an index library's file) is library code: an edit to its target is not seen, where pivot 0.10.4 walked the target as user code | Low | Hard (Pivot reads no second sign of an editable install) |
| One entry of uv's cache linked from two `sys.path` entries makes both installs own its files: a `dist:` key covers both, and a second install Pivot cannot read refuses the stage | Low | Medium |
| uv's cache under the project root, beside a local or git install there that has lost its RECORD, makes the linked venv refuse a reached file no RECORD lists that a copied venv does not refuse | Low | Medium |
| Type alias change with `from __future__`         | Low      | Hard (alias only in string annotation, not in bytecode) |

---

## Design Decisions

1. **Dunder name filtering**: Names starting with `__` are skipped to filter `__name__`, `__file__`, `__doc__`, etc. Single-underscore names like `_private_helper()` are tracked normally.

2. **Library code recorded by name, not hashed**: The walk records stdlib and third-party code by name (`ext:`, `byname:`) and does not hash it, because package version changes should not trigger rebuilds (too sensitive); a stage function a library defines is still hashed by its own body (`self:`), and a loader's `load`, `save` and `empty` by theirs (`loader:`). A distribution installed from git, a local path or a local archive (wheel or sdist), not editable, is the exception, since it can change with no new version: each stage that reaches it, or reaches a library that depends on it, directly or through others, gets a `dist:<name>` key that hashes the distribution's own installed files, read from disk (`fingerprint.add_distribution_keys`, `installed_distributions`; section 6). A reinstall of the same files from another commit, path, installer or venv, or a change of the version alone, keeps the key's value. A package-index install, a remote archive, an editable install and pivot's own distributions get no key.

    Tests: `test_installed_distribution_fingerprint.py` (its eight tests), `test_installed_distributions.py`, `test_installed_distributions_project_code.py`, `test_installed_distributions_rules.py`, `test_installed_distributions_snapshot.py`, `test_installed_distribution_reach.py`

3. **Function name normalization**: Function names are normalized to `"func"` in AST to allow renaming without cache miss.

4. **Docstrings/comments ignored**: These don't affect behavior, so they're stripped from AST.

5. **Imports inside function bodies are walked**: each `import` and `from ... import` statement in a user function's body is resolved (a relative one against the function's package) and what it binds is walked as a module-level import would be. A call `x.import_module(...)` is refused, as on main; other dynamic spellings are left to the worker's stage-import check.

6. **Non-scalar module values are refused**: A stage may capture module-level `bool`, `int`,
   `float`, `str`, `bytes`, and `None` values, a `tuple` or `frozenset` whose members are all
   such scalars (one level deep), and a compiled regex (recorded by full pattern and flags).
   Any other module-level value—including a list, dict, set, a tuple holding a collection or
   object, enum member, frozen model, or class instance—raises `StageDefinitionError`.

7. **Portable bytecode fallback**: When source is unavailable or a function is wrapped,
   `marshal.dumps(__code__)` captures bytecode and constants. Pivot replaces every
   `co_filename` (including nested code objects) before marshalling, so the result is stable
   across checkout paths.

8. **Module-qualified manifest keys**: `func:`, `class:`, `const:`, `schema:`, `partial:`,
   `ext:` and `loader:` keys use the definition or binding module. A value read as
   `settings.NAME` gets the key it would get as a global (`const:settings.FACTOR`,
   `func:settings.helper`, `ext:settings.AGG`). A manifest can therefore
   contain `func:project.alpha.helper` and `func:project.beta.helper` without one overwriting
   the other. A closure cell is keyed under the function that holds it: the stage function's
   own cells under its definition (`const:project.make_stage.<locals>.make.factor`), a local
   helper's cells under the binding it was reached through (`const:project.h2.factor`, with the
   helper at `func:project.h2`), so two closures from one factory keep their own values.

9. **Class body dependency tracking**: When `getclosurevars()` fails on a class, the class body
   is parsed to capture base classes and field annotations. Resolved user-code classes are
   fingerprinted transitively; a third-party base or annotation class is not walked, and its
   module is recorded by name (`byname:`, decision 20); a stdlib or pivot one is ignored.

10. **Pydantic schemas ARE tracked**: Pydantic model classes used in type hints are automatically
    detected and their JSON schemas are hashed via `model_json_schema()` (with titles/descriptions
    stripped to avoid false invalidation from docstring changes). The fingerprint includes a
    module-qualified class-AST key and schema key, e.g.
    `class:project.params.Model` and `schema:project.params.Model`.

    Nested model types are discovered by walking `model_fields` annotations, so changes to nested
    models propagate. A placeholder is inserted before field walking to prevent infinite recursion
    on self-referential models.

    Tests: `test_pydantic_defaults.py::test_pydantic_default_data_captured`,
    `test_pydantic_defaults.py::test_pydantic_class_captured_from_type_hint`,
    `test_pydantic_defaults.py::test_pydantic_default_change_triggers_different_hash`,
    `test_fingerprint.py::test_recursive_pydantic_model_no_infinite_recursion`

11. **`functools.wraps` / `__wrapped__` ARE tracked**: Functions decorated with
    `@functools.wraps` are fingerprinted using portable bytecode hashing. Since
    `inspect.getsource()` follows the `__wrapped__` chain and returns the original function's
    source, Pivot hashes the wrapper's bytecode and still tracks the wrapped function through its
    closure.

12. **`functools.partial` IS tracked**: Partial objects include module-qualified bound-argument
    keys and the underlying user function's definition key. A user function or class bound as
    an argument, directly, inside a nested partial, or inside a list, tuple, set or dict, gets
    the stage-helper walk: its globals, closure values and defaults are tracked, and a
    non-scalar it reads is refused. Loader config fields get the same walk.

    Tests: `test_functools.py::test_function_in_partial_argument_collection_is_walked`,
    `test_manifest_cache_cli.py::test_value_read_by_partial_argument_function_reruns_stage`,
    `test_manifest_cache_cli.py::test_value_read_by_loader_config_function_reruns_stage`,
    `test_manifest_cache_cli.py::test_non_scalar_read_by_bound_function_is_an_error`

13. **StageParams classes fully tracked**: `StageParams` subclasses used in type hints are tracked
    via `_process_type_hint_dependencies()`. The entire class definition is hashed, including
    properties, regular methods, and `ClassVar` declarations.

    Tests: `test_change_detection.py::test_stageparams_property_change_causes_miss`,
    `test_change_detection.py::test_stageparams_method_change_causes_miss`,
    `test_change_detection.py::test_stageparams_class_variable_change_causes_miss`

14. **Builtin types ARE deterministic**: Builtin types (`list`, `dict`, `set`, `tuple`, etc.)
    used as `default_factory` in Pydantic fields are hashed using their qualified name (for
    example, `builtin:list`) rather than `id()`.

    Tests: `test_determinism.py::test_builtin_default_factory_deterministic_across_processes`,
    `test_determinism.py::test_builtin_type_deterministic`

    Set and frozenset values are ordered by their canonical form, not by iteration order,
    which follows `PYTHONHASHSEED`. This covers `StageParams` schema defaults, `default:`
    values, loader config, `functools.partial` arguments, and the params recorded in the
    lock file.

    Tests: `test_determinism.py::test_set_valued_params_are_deterministic_across_hash_seeds`,
    `test_manifest_cache_cli.py::test_set_valued_params_stay_cached_across_processes`

15. **Mutable and nested module collections are refused**: A stage reading a list, dict,
    set, or a tuple or frozenset containing a non-scalar raises `StageDefinitionError` unless
    unsafe fingerprinting is explicitly enabled, in which case Pivot warns instead of
    pretending to track its contents. Exact tuples and frozensets of scalars and compiled
    regexes are recorded by canonical value.

    A method bound to an instance is refused the same way (`apply = Scaler(3).apply`,
    `normal = np.random.default_rng(SEED).normal`): the instance it carries is state no code
    hash records. A method bound to a module, a class, a scalar or a `logging.Logger`, or a
    library module's own export such as `np.random.normal`, is recorded by name instead.

    Tests: `test_integration.py::test_non_scalar_module_attribute_raises`,
    `test_safe_fingerprinting.py::test_immutable_capture_is_tracked_by_value`,
    `test_safe_fingerprinting.py::test_non_scalar_closure_capture_raises`

16. **Watch-mode reloads keep cached manifests; each lookup validates them**: A reload removes no cached manifest, pending or stored, also when it is cancelled or rejected before it produces a replacement. A lookup admits a cached manifest only while its source digests, recorded reads, origins, projections and manifest revision still match, so a manifest kept across an edit is a miss for the changed code, and the manifest computed then replaces it under the same key. `fingerprint.invalidate_manifests_for_paths` removes only the cached manifests whose source maps include the paths it is given, leaving the others intact.

    Tests: `test_fingerprint.py::test_manifest_cache_miss_on_source_change`, `test_fingerprint.py::test_cached_manifest_misses_when_a_recorded_file_changes_keeping_its_stat`, `integration/test_state_dir_exit_flush.py::test_aborted_reload_preserves_completed_manifest_candidates`, `integration/test_state_dir_exit_flush.py::test_successful_reload_keeps_its_replacement_manifest_candidate`, `test_fingerprint.py::test_invalidate_manifests_for_paths_selective`, `test_fingerprint.py::test_invalidate_manifests_for_paths_recomputes_affected_stage`, `test_fingerprint.py::test_invalidate_manifests_for_paths_cold_start`

17. **Pivot framework excluded from `is_user_code`**: `fingerprint.is_library_path` decides which resolved paths are library code rather than user code, for a directory by itself and for a file through `fingerprint.is_library_file` (third paragraph): a path in a library location (`installed_distributions.in_library_location`: under the interpreter's prefix, the stdlib or a virtualenv, or in a `site-packages` or `dist-packages` directory), or in one of pivot's own packages. `pivot`'s directory is the one `fingerprint` itself is loaded from. `pivot_tui`'s are the directories the installed pivot-tui distribution records that hold it: its site directory, and each directory a path line of its `.pth` file adds to `sys.path`. They never come from looking the name up on `sys.path`, so a user's own module or package named `pivot_tui` is user code, and an editable install of pivot-tui that records neither (a `.pth` file that installs an import hook or adds a link tree) leaves `pivot_tui` user code. This keeps framework internals (e.g., `StageParams`, `stage`, `Pipeline`, the TUI) out of manifests under an editable install, where neither package is in `site-packages`. A package installed from a source checkout outside the interpreter's prefix is user code. A namespace package is library code when one of its directories is in `site-packages` or `dist-packages` or in one of pivot's own packages; a directory under the interpreter's prefix alone, as pip's checkout of a `pip install -e git+...` package in `<venv>/src`, leaves a namespace the user shares with it user code.

    Library code is recorded by name (decision 2); a distribution installed from git, a local path or a local archive, not editable, also gets a `dist:` key that hashes its installed files. An editable install of a checkout outside the interpreter's prefix and every `site-packages` or `dist-packages` directory is user code, walked like the project's, and gets no `dist:` key, since its `direct_url.json` says editable. pip's checkout of a `pip install -e git+...` package in `<venv>/src` lies under the prefix, so it is library code, and it is editable, so it gets no key either: a change to it is seen only where the walk hashes library code (decision 2). Where its build leaves no `.egg-info` in an entry of `sys.path` (hatchling, flit-core, pdm, poetry-core, uv_build, and setuptools for a flat-layout package, whose editable install loads the checkout through a finder module), its editable distribution's RECORD lists no file of the checkout, so no distribution owns its modules and Pivot follows none of its requirements: a git or local library it requires gets no key through it, and nothing is refused (a stated limit, `docs/architecture/fingerprinting.md`, the Limits of "Libraries Installed from Git or a Local Path"; fix: install it non-editable, or keep the checkout outside the venv). Pivot's own distributions (a RECORD file in one of pivot's packages) get no `dist:` key, and their requirements are not followed. User code never meets a rule made for an installed distribution: `fingerprint.add_distribution_keys` gives `installed_distributions` no module whose file is user code (`is_library_file`), which the walk hashes or the user names by name (`@pivot.fingerprint_by_name`), and of a namespace package only its directories that are library paths (`fingerprint.is_library_path`, each resolved: the rule `is_library_file` gives the files in them, so a directory under the interpreter's prefix outside `site-packages`, as a `--target` install that a `.pth` file puts on `sys.path` or pip's checkout in `<venv>/src`, is keyed and refused as the same install in `site-packages` is, though the rule above for whether a namespace package is itself library code does not count it), so a project's helper and the project's part of a namespace package shared with a library (in the project root, a `src/` directory, a `PYTHONPATH` entry) give no `dist:` key and no refusal, as in pivot 0.10.4. And a project's own metadata, with no RECORD and no `direct_url.json` (the `.egg-info` a setuptools build leaves), refuses nothing in a path entry that is no library location (`installed_distributions.in_library_location`, the rule `is_library_path` reads too: no name of it is `site-packages` or `dist-packages`, and it is not under the interpreter's prefix). The same metadata in a library's checkout under the prefix (pip's `<venv>/src`, where a develop build writes it) is no project's: the checkout's files are library code, and a reached one that no RECORD lists is refused beside it, a module of the checkout or a file of its part of a namespace package that a stage reaches by its top name alike (fix: install it non-editable, or set `core.unsafe_fingerprinting`; an editable reinstall leaves the `.egg-info` there, and the refusal stays).

    A file (a module's `__file__`, a spec's origin, a code object's file) is decided by `fingerprint.is_library_file`, in this order: library code when its resolved path is a library path, as above (every file of a copied venv); else Pivot follows the file's chain of symbolic links one link at a time (`installed_distribution_io.Reads.links`), from its path with its directory resolved and its last name kept (the file as the import found it, joined to the working directory as spelled, so a `..` after a link leaves the link's target, as the kernel opens it) to the file each link names, its directory resolved and its last name kept, and judges it by the first file of the chain that is a library path (the first of `fingerprint._places`): library code unless the RECORD of an editable distribution in that file's site directory (the deepest entry of the worker's `sys.path` that holds it) lists it, compared as written and normalised, never resolved (`installed_distributions.editable_record_lists`, which reads only the RECORDs of that directory's editable distributions), and then the resolved path decides: user code; a file of the chain outside every library path that is no link, a loop of links, and a chain that reaches no library path within 40 links (as Linux's path lookup) make the file user code. `fingerprint.reached_module_of` gives `installed_distributions`, beside a module's origin, the places of its file (`ReachedModule.places`): the judged file, found by that chain for every file, also one whose resolved path decides it, then every later file of the chain, library path or not. So the keys and the refusals name the site directory and the package directory where the chain reaches a library path, in a copied venv as in a linked one; a file whose own path, its directory resolved, is a library path already, as every file of a venv is, is its own judged file. The check of a file that no RECORD lists sees the path entry of each place, and a file it walks under a reached package that is a link lies in each file of its chain too, so a file linked by hand from one `site-packages` to a file of another, or of a path entry that is no library path (a `--target` directory), lies in both, whether that file is a copy or a link into uv's cache. So a venv uv builds with `UV_LINK_MODE=symlink`, which links each installed file into its cache from real directories, fingerprints as a copied one does, with the same `dist:` keys (a namespace package's included: a candidate owns each directory above a path its RECORD lists, as the RECORD names it; and those of a package that holds another distribution's file: a package's directory is the one the import searched, taken from its judged `__init__` file, not from that file's resolved path) and the same refusals (a linked file of a reached distribution whose RECORD is lost, or whose `direct_url.json` Pivot cannot classify, is refused as its copy is), and so do a library package linked into the project root, a path entry that is a link to `site-packages`, and a module file or a package's files linked by hand into the project root to files of `site-packages`. A link that an editable distribution's RECORD lists keeps the resolved path's decision, so flit's `install --symlink` (a linked module file, or a linked package directory, whose files resolve into the checkout) stays user code, as in pivot 0.10.4, also through a project file linked to it, and so does the finder module of a setuptools editable install that uv links into its cache. A directory (a namespace package's, a path entry) is decided by its resolved path alone, since uv keeps directories real. Three stated limits (`docs/architecture/fingerprinting.md`, "Files Linked into site-packages"): a link into `site-packages` that no editable distribution's RECORD lists (a link made by hand to a user's file, a link of an editable install whose RECORD is lost or that Pivot cannot read, a link that only a distribution Pivot cannot classify, or one that is not editable, lists, a module file flit before 3.0 linked, since flit wrote no `direct_url.json` before 3.0) is library code, recorded by name and refused as a copied file would be, also when reached through another link, where pivot 0.10.4 resolved the link and walked the target as user code, so an edit to the target, or to the checkout of an editable install whose RECORD is lost, reruns nothing; one entry of uv's cache linked from two path entries makes both installs own its files, so a key covers both and a second install Pivot cannot read refuses the stage; and uv's cache inside a path entry (`UV_CACHE_DIR` under the project root), beside a local or git install there that has lost its RECORD and is no project's own metadata, makes the linked venv refuse a reached file no RECORD lists that a copied venv does not refuse.

    Tests: `test_fingerprint.py::test_is_user_code_pivot_is_framework`, `test_fingerprint.py::test_pivot_tui_installed_from_a_checkout_is_framework`, `test_fingerprint.py::test_pivot_tui_is_pivot_s_package_only_where_the_pivot_tui_distribution_installed_it`, `test_fingerprint.py::test_pivot_tui_pth_file_python_cannot_read_adds_no_directory`, `test_fingerprint.py::test_pivot_tui_pth_file_that_is_not_utf_8_is_read_in_the_locale_s_encoding`, `test_fingerprint.py::test_is_user_code_namespace_package_in_a_library_directory`, `test_fingerprint.py::test_is_user_code_namespace_package_split_with_a_directory_under_the_prefix`, `cli/test_cli_acceptance.py::test_editing_the_user_s_part_of_a_namespace_shared_with_a_pip_checkout_reruns_its_stage`, `test_installed_distribution_fingerprint.py::test_an_editable_install_adds_no_key`, `::test_a_reinstall_of_pivot_itself_from_another_commit_changes_no_stage`, `test_installed_distributions_project_code.py::test_a_flat_project_installed_editable_runs_as_with_its_egg_info_moved_out` (`by-name-helper`, `shared-namespace`), `::test_project_code_beside_metadata_with_no_record_outside_site_packages_is_walked` (`project-root-egg-info`, `src-directory-egg-info`, `pythonpath-egg-info`, `pythonpath-target-install-without-record`), `::test_the_part_of_a_namespace_package_in_a_checkout_under_the_venv_is_refused_as_its_module_is` (`target-install-without-record`, `develop-egg-info`), `::test_a_library_checkout_under_the_venv_beside_its_develop_egg_info_is_refused`, `test_installed_distributions_namespace.py::test_a_git_install_in_a_shared_namespace_reruns_its_stage_wherever_it_lies` (`prefix-target-dir`, `site-packages`), `test_installed_distributions_snapshot.py::test_pivots_own_distribution_gets_no_key_and_its_requirements_are_not_followed`, `::test_a_reached_module_of_a_source_tree_beside_its_egg_info_with_no_record_is_not_refused` (`requirement-in-pkg-info`, `requirement-in-requires-txt-alone`), `::test_a_projects_egg_info_refuses_no_library_file_uv_links_into_a_cache_under_the_root` (`egg-info-in-the-project-root`, `egg-info-in-site-packages`), `::test_a_recordless_root_install_refuses_a_file_uv_links_into_a_cache_under_the_root_alone`, `::test_the_editable_check_reads_only_the_records_of_editable_installs_that_list_a_linked_file`, `::test_is_library_file_asks_the_records_only_about_a_file_linked_under_a_library_path`, `::test_a_namespace_package_uv_links_into_its_cache_gives_the_key_of_a_copied_one`, `::test_a_file_one_install_puts_in_anothers_package_is_reached_in_a_venv_uv_links_into_its_cache`, `::test_a_project_file_linked_to_a_recordless_git_install_is_refused_as_in_a_copied_venv` (`alone`, `beside-a-recordless-egg-info`), `::test_a_library_file_linked_from_another_path_entry_is_checked_where_its_link_reaches` (`lost`, `kept`), `::test_a_library_file_linked_to_a_recordless_install_outside_every_library_path_is_refused`, `::test_a_package_file_linked_to_a_file_another_entrys_record_lists_is_not_refused_by_the_walk`, `::test_a_project_file_linked_to_an_index_file_refuses_nothing_beside_recordless_root_installs`, `::test_a_project_file_linked_to_an_unlisted_file_refuses_nothing_beside_recordless_root_installs`, `::test_a_project_package_linked_file_by_file_gets_the_keys_of_each_install_in_its_directory`, `test_installed_distributions_unlisted.py::test_a_module_file_linked_to_a_file_an_index_record_lists_in_another_entry_is_not_refused` (`copied`, `linked-into-a-cache`), `test_installed_distributions_rules.py::test_owners_maps_an_origin_to_the_candidates_by_file`, `test_is_library_file.py::test_is_library_file_takes_a_library_file_reached_through_a_link_to_its_directory` (`copied`, `linked-into-a-cache`), `::test_is_library_file_leaves_flits_editable_link_user_code_through_a_linked_path_entry` (`package-directory`, `module-file`), `::test_is_library_file_takes_a_link_of_an_editable_install_whose_record_is_lost_as_library_code`, `::test_is_library_file_judges_a_project_file_linked_into_site_packages_as_in_a_copied_venv` (`copied`, `linked-into-a-cache`), `::test_is_library_file_leaves_a_project_file_linked_to_an_editable_installs_link_user_code`, `::test_is_library_file_takes_a_project_file_linked_outside_every_library_path_as_user_code`, `::test_is_library_file_takes_a_loop_of_links_in_the_project_root_as_user_code`, `::test_is_library_file_follows_at_most_40_links_to_a_library_path` (`40-links`, `41-links`), `test_installed_distributions_link_mode.py::test_a_venv_uv_links_into_its_cache_fingerprints_as_one_it_copied_into`, `::test_a_linked_module_its_record_does_not_list_is_library_code_as_a_copied_one_is`, `::test_an_edit_to_the_checkout_flit_links_into_site_packages_reruns_the_stage` (`package-directory`, `module-file`), `::test_an_editable_install_whose_finder_uv_links_into_its_cache_reruns_as_a_copied_one`, `::test_a_linked_library_whose_record_is_lost_is_refused_as_a_copied_one_is`, `::test_a_linked_library_whose_record_is_lost_runs_with_the_copied_ones_warning_when_unsafe`, `::test_a_broken_install_refuses_the_stage_with_one_error_in_a_copied_and_a_linked_venv` (`reached-unclassified`, `dependency-without-record`, `dependency-unclassified`)

18. **Non-scalar closure values are refused**: Values outside the permitted scalar,
    one-level immutable collection, and compiled-regex set raise `StageDefinitionError`.

19. **Per-annotation type hint fallback**: When `typing.get_type_hints()` fails (e.g., one unresolvable `TYPE_CHECKING` import kills resolution for all annotations), each annotation string is evaluated individually via `eval()` in the function's global namespace. Resolvable annotations are still tracked; unresolvable ones are skipped.

    Tests: `test_fingerprint.py::test_resolve_annotations_individually_mixed`

20. **Library callables are recorded by name**: A stdlib or third-party function or class read
    through a global, closure cell, default or partial (`agg = np.mean`,
    `from numpy import median as agg`) gets an `ext:<binding>` entry holding its definition
    name (`numpy.mean`); the walk does not hash its code. The module its `__module__` names is
    recorded by name (`byname:`), or, when its `__module__` is not a string (scipy.special's
    ufuncs), the library module that binds it under its own name, if any; when that module comes
    from a distribution installed from git, a local path or a local archive, not editable, the
    stage gets that distribution's `dist:` key (decision 2). Rebinding the name reruns the stage, and a
    cache hit re-reads the name. In loader config and partial arguments a library function's
    canonical form is `["external", name]`, since its `repr()` can hold a memory address.
    Reached through its module (`typing.cast`), a library callable adds no `ext:` entry; the
    module, read as a global, is recorded by name.

    Tests: `test_fingerprint.py::test_stdlib_callable_in_closure_does_not_raise`,
    `test_manifest_cache_cli.py::test_rebinding_a_library_function_reruns_stage`,
    `test_worker_imports.py::test_the_library_module_a_stage_reaches_is_recorded_by_name`,
    `test_installed_distribution_reach.py::test_a_library_reached_through_one_form_reruns_the_stage_after_a_one_byte_reinstall` (`function-whose-module-is-none`)

21. **Loggers silently skipped**: `logging.Logger` instances captured in closures are skipped. Module-level loggers (`_logger = logging.getLogger(__name__)`) are functionally irrelevant for cache invalidation — their repr can change based on logging configuration.

22. **User-defined generic origins tracked**: For generic types like `MyContainer[int]`, the origin class (`MyContainer`) is now fingerprinted if it's user code. Previously only the type arguments were walked.
