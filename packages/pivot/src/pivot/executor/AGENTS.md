# Pivot Executor

Runs stages in worker processes from loky's reusable executor; `WorkerPool`
(`engine/worker_pool.py`) owns the pool for an Engine's lifetime. Pool sizing, idle timeouts,
warm workers and stopping mid-stage: `docs/architecture/execution.md`.

Tests: `uv run pytest packages/pivot/tests/execution -n auto`.

## Contracts

- `WorkerStageInfo` (`worker.py`) is everything the coordinator sends a worker, and all of it is
  pickled: stage functions, output TypedDicts and loader instances are module-level, and queues
  are manager queues, not `multiprocessing.Queue()` (`docs/contributing/gotchas.md`,
  Multiprocessing).
- loky's pickler replaces cloudpickle's reducer for bound methods with `getattr(obj, name)`, which
  fails for a class sent by value: the worker rebuilds it empty and sets its attributes last, so a
  pydantic model's classmethod validator, held in its own schema, is not there yet. The
  executor's `job_reducers` (`core._reduce_bound_method`), which loky also uses for results,
  pickle a bound method as cloudpickle does when cloudpickle sends its class by value
  (`core._sent_by_value`: `__main__`, a registered module, or a class no module holds by its
  qualified name), unless the first class of its MRO that defines the name is sent by reference
  and gives this method by that name: while the worker rebuilds a subclass that the dictionary
  of a base sent by value reaches, the base still lacks the attributes that reach it (next item).
  Every other bound method keeps loky's form, since a Cython classmethod such as
  `pd.Timestamp.now` pickles no other way.
- loky pickles each call and result with `core.Pickler`, which `_get_executor` names to
  `loky.set_loky_pickler`; loky's pickler is process-wide, and nothing sets it back. It is
  cloudpickle's, except for a function, a module and a class sent by value, and for an object
  that is none of these by its own type (next item). Its function hook
  (`_dynamic_function_reduce`, which overrides cloudpickle's private method) and its module hook
  (`_module_object_reduce`, which `reducer_override` calls for an exact `ModuleType`) load a
  function sent by value and the module it belongs to on one dictionary: one pickle makes one
  module at load for each sender dictionary it reaches, as a function's globals or as a module's
  `__dict__`, whether it reaches the function or the module first. The worker builds every class
  sent by value only where it does not hold it yet, and a class whose dictionary reaches one of
  its subclasses also sent by value gets its state in two steps. An `__init_subclass__` registry
  is one way to reach a subclass; a classmethod whose code names the subclass, or a class
  variable that holds it, are others.
  - A class whose dictionary reaches such a subclass gets its state in two steps
    (`core._class_state_in_two_steps`): every attribute that reaches no such subclass, then those
    that do, with its `__init_subclass__` and `__pydantic_init_subclass__`. In one step the worker
    built those subclasses while the class was empty, and pydantic's metaclass, reading the empty
    base, failed a middle class's validator for a field the base declares, or a subclass of a
    subclass that inherits the base's validator. A probe pickler with the same dispatch table
    finds those attributes: on every submit it pickles the dictionary of each class that has
    subclasses, and runs the reducers of what it reaches, once per such class. An object that
    many such classes hold is pickled once for each, so the cost grows with the square of their
    number: where each of 400 middle classes (each with one subclass) holds the base's registry of
    all 800 classes, one submit took 8.98 s, against 54 ms with cloudpickle's pickler.
  - The worker builds every class sent by value only where it does not hold it yet
    (`core._make_class_once`). cloudpickle builds a new empty class each time, through the
    metaclass, and only then returns the class it tracks, and the bases' hooks run on the empty
    class. A warm worker unpickles each class again with each call, and pickle builds a class a
    second time when its base's state reaches it while the class is still being pickled, so a
    registry, or a class variable a hook sets, kept empty classes, and a hook that reads what a
    subclass's body or class statement sets failed.

  So a base whose dictionary reaches its subclasses at any depth works, in cold and warm workers,
  including a registry (a dict or a list, keyed by name, class variable or class keyword, filled
  by either hook). Still failing, as with cloudpickle alone:
  - The first build of a class runs its bases' hooks on the empty class, so a hook that reads the
    subclass's body or a class keyword fails where the base's dictionary does not reach that
    subclass.
  - A middle class's own `__init_subclass__` that writes the base's registry directly.
  - A hook on a class above the class that holds the registry: it is not in that class's state,
    so it runs on the subclasses the worker builds before the registry is set.
  - A base validator whose code names a subclass of a subclass, or a base validator in a base
    whose registry holds one: the second step builds that class after its middle class, and
    pydantic binds the middle class's validators from a base that lacks them yet.

  Both read cloudpickle internals: the reduce value its private `_dynamic_class_reduce` gives a
  class, which any other form leaves alone, and its private class tracker
  `_DYNAMIC_CLASS_TRACKER_BY_ID`, which `core.py` reads at import, refusing a release without it
  with an `ImportError` that names the supported range (`core._SUPPORTED_CLOUDPICKLE`).
  `packages/pivot/pyproject.toml` caps cloudpickle below 3.2 for them, for the internals of a
  function's and a module's reduce that `core.py` reads (`core._FunctionReduce`,
  `core._MAKE_FUNCTION`, `core._FUNCTION_SETSTATE`, `core._MODULE_REDUCE`) and for its original
  global-name extractor (`core._CODE_GLOBALS`, cloudpickle's `_extract_code_globals`), which
  `core._globals_sent` extends. Keep `core._SUPPORTED_CLOUDPICKLE` in step, and check each before
  widening it. Also check the metadata cloudpickle's `_function_getnewargs` already supplies in
  `base_globals`: `__package__`, `__name__`, `__path__` and `__file__`. The selector must not add
  these again for a class body's prologue (`core._BASE_GLOBAL_NAMES`);
  `test_the_skipped_base_global_names_are_those_cloudpickle_carries` checks this contract.
  `test_worker_pickling.py` fails on a cloudpickle release that changes either class internal, a
  function's reduce or whether a module of the four kinds that
  `test_pivot_sends_a_module_by_value_where_cloudpickle_does` lists goes by value, and its control
  fails on one that builds such a class by itself. No test covers an unregistered module whose
  name `sys.modules` gives to another module: `core._module_sent_by_value` sends it by reference,
  as cloudpickle does by reading the name alone, so read that branch of a release's
  `_should_pickle_by_reference` before widening the cap.
- `core._globals_sent` selects the globals a function sent by value carries.
  `core._cloudpickle_function_reduce` replaces the function state's `__globals__` before
  `core._Bindings.add_function` inventories it; `core._Bindings._add_carried` uses the same
  selector for functions carried by a module or class. It preserves cloudpickle's original
  names, values and order, then adds module globals read through nested class-body `LOAD_NAME`
  and class annotation-scope `LOAD_FROM_DICT_OR_GLOBALS`. Only names present in the function's
  globals add values; absent names and ordinary builtins add nothing. Its tests are in
  `tests/execution/test_worker_pickling.py`; an id below is a parameter id of
  `test_a_class_body_in_code_sent_by_value_reads_its_globals_in_a_fresh_interpreter` (its table
  `_CLASS_BODY_READS`) unless another test is named with it.
  - `core._class_body_states` tracks names definitely bound before each instruction. A local
    shadow suppresses capture only where it is definitely bound at the read: branch joins
    intersect bindings, and deletion removes one. Exception-table edges carry the state before
    each protected instruction, so a handler keeps only what is bound at every instruction that
    can raise. Neither an empty handler-entry state nor the final try-block state is correct.
    `SETUP_ANNOTATIONS` binds `__annotations__`. Definite assignment follows no correlation
    between conditions, and a binding made only inside a loop is not definitely bound after it.
  - `core._class_body_global_reads`, `core._eager_class_annotation_reads` and
    `core._lazy_class_annotation_reads` distinguish evaluation points. Generic method
    annotations read when the method is defined; lazy aliases are judged at later instructions
    that may run code and force them, and at class completion: `core._class_annotation_points`
    collects those points, and `core._judge_class_annotation_reads` judges each read against
    them. `core._CLASS_SCOPE_READS` caches ordered `(name, falls_back, triggers)` facts per code
    object, never values or the names held by `builtins`. `falls_back` says whether the class
    statement can leave the read to the module; `triggers` are the names of `LOAD_NAME`
    instructions that leave the read to the module only where the `builtins` module lacks those
    names when the stage is pickled (an exit by exception, below). `core._globals_sent` reads
    `builtins` at each pickle and sends a read that falls back, whose name `builtins` holds, or
    one of whose triggers `builtins` lacks.
  - `core._plain_class_statement` and `core._plain_build_call` read the enclosing code's build
    call, without evaluating bases or metaclasses. A statement with no bases and no keywords
    builds as `__build_class__(body, name)` and gets `type.__prepare__`'s exact-dict namespace.
    Its name operations run no code, also for a decorated class or one with a closure
    (`w4e-binding-after-a-lazy-alias`, `w14-decorated-plain-class-with-a-closure-read`). A bare
    generic class `class Cap[T]:` is such a statement too (`w14b-bare-generic-class-is-plain`,
    `w14b-bare-generic-class-nested-in-a-plain-class-is-plain`):
    its build call adds only the compiler's `.generic_base`, a `typing.Generic[...]` whose
    metaclass is `type`, within the bound on run-time replacements in the excluded events below.
    Other statements (bases, keywords or `*`/`**` arguments, on a generic class too), and a body
    whose build call is unidentified, can take a metaclass's `__prepare__` namespace. For these,
    `core._class_scope_quiet` treats each of
    `core._CLASS_NAMESPACE_OPS` as a possible forcing point: `LOAD_NAME`, `STORE_NAME`,
    `DELETE_NAME`, `SETUP_ANNOTATIONS` and `LOAD_FROM_DICT_OR_DEREF`. The alias is judged
    against bindings before the instruction
    (`test_a_class_namespace_operation_can_force_an_alias_before_a_later_binding`). Name
    analysis reads code only, never executing user code.
  - `core._class_scope_quiet` counts every other instruction as a possible forcing point unless
    it knows the instruction to be code-free: those of `core._CLASS_SCOPE_QUIET_OPS`, among them
    `BUILD_LIST`, `LIST_APPEND`, `BUILD_CONST_KEY_MAP` (the constant keys of a dict display or
    of keyword-only defaults) and `BUILD_STRING` (a joined string; each `FORMAT_*` of its fields
    is a point); the intrinsics that make type parameters and aliases
    (`core._CLASS_SCOPE_QUIET_INTRINSICS`); `LIST_EXTEND` only of the compiler's constant tuple
    with no jump to it (`w5e-alias-forced-by-unpacking-a-conditional-into-a-list` jumps there
    with another operand); and, in a plain statement, the `STORE_SUBSCR` of an annotated
    attribute into the body's own `__annotations__`. That store stays code-free only while three
    conditions hold (`core._compiler_owned_annotations`): the body never binds or deletes
    `__annotations__`; it loads it only for annotation stores with a constant string key; and no
    annotation scope of the body names it, nor does any scope of the body (an annotation scope, a
    function, a nested class body or the body itself) read `__classdict__`, which holds the class
    namespace, other than as the compiler does (`core._compiler_owned_classdict`): to build a
    closure, to store `__classdictcell__`, to set the cell up, and to look up one name other than
    `__classdict__` and `__annotations__` for an annotation scope. Any other use makes every
    annotation store a point, since a key put into `__annotations__` that way can compare by user
    code (`w21-annotation-store-after-the-body-stores-its-own-key`,
    `w21-annotation-store-after-an-alias-escapes-the-annotations`,
    `w21b-annotation-store-after-an-alias-reaches-the-class-namespace`,
    `w21b-annotation-store-after-a-nested-class-reaches-the-class-namespace`,
    `w21b-annotation-store-after-a-method-reaches-the-class-namespace`). So in a plain statement a
    list display, a dict display with constant keys, a keyword-only default and an annotated
    attribute are no forcing points of their own (`w19-common-class-body-shapes` and the other
    `w19-…` ids). A one-key dict display compiles to `BUILD_MAP`, which hashes its keys, and
    stays a point.
  - A class statement that ends by an exception it does not handle lets the stage force a lazy
    alias that escaped, against the namespace as the raise left it. So in a plain statement
    `core._class_annotation_points` also counts a `DELETE_NAME` of a name not definitely bound
    (`w20-class-statement-ended-by-a-delete`), and a `LOAD_NAME` of a name not definitely bound:
    that load's name becomes a trigger of each lazy read whose name is not bound there, and
    `core._globals_sent` sends the read where the `builtins` module lacks the trigger when the
    stage is pickled (`w20b-class-statement-ended-by-a-deleted-global`). The function's globals
    at pickle time prove nothing, since the stage can delete a global before the statement
    runs. Instructions that run code, and explicit raises, are points already, and in a
    statement that is not plain each name operation is one. Builtins added or removed at run
    time, and a closure read of an unbound enclosing variable, add no point (excluded events,
    below).
  - Body bindings remain the proof even with bases or keywords
    (`w12-binding-proven-in-a-class-with-a-base`). The analysis does not follow namespace
    changes by a custom mapping, a metaclass's `__prepare__` or `__new__`, `__set_name__` or
    `__init_subclass__` hooks, `locals()` or `exec`. A name only `__prepare__` seeds is a module
    read (an accepted cost, below). Nor does it follow changes after the class statement.
    `_CLASS_BODY_READS` keeps these boundary controls:
    - `w10-binding-deleted-after-the-class`: the class binds `LIMIT = 3` and defines
      `type A = LIMIT`; deleting `Cap.LIMIT` after the statement, before forcing the alias,
      keeps the loud `NameError`, since no other read or point selects `LIMIT` and no builtin
      holds it. No module fallback, stale class value or placeholder is substituted, and no
      selected global is ever dropped to produce the error.
    - `w10b-binding-replaced-after-the-class`: rebinding that existing class name to
      `Cap.LIMIT = 9` before forcing the alias uses the live value `9`, without capturing the
      same-named module lock.
    - `w15-namespace-drops-a-body-binding`: a custom namespace that drops the body's `LIMIT`
      binding keeps the loud `NameError` on the same terms. The analysis does not follow what
      the namespace does with a body binding.
  - A module global whose name the `builtins` module holds when the stage is pickled is sent
    whenever a class scope reads that name, whatever the body binds. A lost class binding then
    reads the module value, never the builtin, including after the statement or when a
    namespace drops the binding (`w17-builtin-named-global-after-a-deleted-class-binding`,
    `w17-builtin-named-global-after-a-dropped-class-binding`).
  - The boundary has four accepted costs, each a contextual `UnsendableValueError` naming the
    module value, for a stage that plain Python runs. They permit no stale value, placeholder or
    broader refusal. `test_the_accepted_class_scope_costs_refuse_the_module_lock_by_name` covers
    each, by the ids named here:
    - A name only other code binds, after or during the statement, still sends the module value
      (`w10c-binding-added-after-the-class-statement`,
      `w16-name-only-the-metaclass-namespace-binds`). A sendable module value lets the alias
      return the later class value `3` (`w10c-binding-set-after-the-class`, in
      `_CLASS_BODY_READS`), but a module lock is refused. Binding the name in the class body
      avoids the refusal, also when only `__prepare__` would otherwise bind it.
    - In a statement with bases or keywords, generic or not, a lazy scope created before the
      body binds its name sends the module value; an unsendable one is refused. The alias's own
      store can force it before the binding
      (`w13-alias-before-the-binding-in-a-class-with-a-base`,
      `w13-alias-before-the-binding-in-a-generic-class-with-a-base`). Bind the name before the
      lazy scope to avoid the refusal.
    - An unsendable module global sharing a builtin's name is refused when a class scope reads
      that name, even with a class binding (`w17b-builtin-named-global-under-a-class-binding`).
      Rename the module global, or the class binding and its reads, to a non-colliding name to
      avoid the refusal.
    - Definite assignment follows no correlation between conditions and no binding made only
      inside a loop, and any instruction not known to be code-free counts as a point. Where that
      leaves a possible read or point without a proven class binding, the module value is sent,
      and an unsendable one is refused (`w18-binding-under-a-correlated-condition`,
      `w18-binding-only-inside-a-loop`, and `w18-one-key-dict-display`, whose `BUILD_MAP` is
      not shown code-free). Bind the name unconditionally before the read or the lazy alias, or
      rename the class binding and its reads to a name no module global has, to avoid the
      refusal.
  - Excluded events add no point and select no name: builtins added or removed at run time, a
    closure read of an unbound enclosing variable, finalizers and weakref callbacks, garbage
    collection, other threads, signal handlers, trace/profile/monitoring hooks, and namespace
    changes that other code makes through `__classdict__`, `locals()` or `exec` (such as a key
    whose comparison runs code put into the namespace). Code that replaces or changes at run time
    `__build_class__`, or a `typing` object or attribute that a bare generic class's build runs,
    is not modelled either: what a type-parameter intrinsic calls, such as `typing._GenericAlias`,
    and the `__mro_entries__` that `__build_class__` calls on the compiler's `.generic_base`. No
    other run-time replacement is excluded. The function still carries one set of sent globals,
    the union of the names every other read and point selected, so a lazy alias such an event
    forces looks a name up as Python does (class namespace, sent globals, the worker's
    builtins): it finds a module value another rule selected, or a builtin the stage added at
    run time, and otherwise raises `NameError`.
  - The bytecode and annotation-scope patterns are CPython 3.13's, including the immediate call
    of a generic-parameter scope, `dis.Bytecode.exception_entries`, the code-free instructions
    of `core._class_scope_quiet` and the two build-call patterns in `core._plain_build_call`.
    Both start with `MAKE_FUNCTION`, any `SET_FUNCTION_ATTRIBUTE` instructions and the name's
    `LOAD_CONST`. A class with no bases and no keywords then has `CALL 2`; a bare generic class
    has `LOAD_DEREF` or `LOAD_FAST` of `.type_params`, or `LOAD_DEREF __classdict__` then
    `LOAD_FROM_DICT_OR_DEREF .type_params` when the generic class is nested in a class body.
    These are followed by `CALL_INTRINSIC_1 INTRINSIC_SUBSCRIPT_GENERIC`,
    `STORE_FAST_LOAD_FAST` of `.generic_base` (or `STORE_FAST` then `LOAD_FAST` of it), then
    `CALL 3`. Before a change that widens `requires-python` in `packages/pivot/pyproject.toml`
    lands, run these tests of `test_worker_pickling.py` with
    that change, under the proposed Python version. Their names hold `class_body`,
    `class_namespace`, `class_scope` or `base_global`, and no other test's name there does:
    ```bash
    uv run --python <version> pytest packages/pivot/tests/execution/test_worker_pickling.py \
      -k 'class_body or class_namespace or class_scope or base_global'
    ```
    - `test_a_class_body_in_code_sent_by_value_reads_its_globals_in_a_fresh_interpreter`: every
      row of `_CLASS_BODY_READS`, the bare generic classes (`w14b-bare-generic-class-is-plain`,
      `w14b-bare-generic-class-nested-in-a-plain-class-is-plain`) among them.
    - `test_a_class_namespace_operation_can_force_an_alias_before_a_later_binding`: ids
      `store-name`, `load-name` and `delete-name`.
    - `test_the_accepted_class_scope_costs_refuse_the_module_lock_by_name`, the generic class
      with a base (`w13-alias-before-the-binding-in-a-generic-class-with-a-base`) among them.
    - `test_the_skipped_base_global_names_are_those_cloudpickle_carries`: the base globals.
    - `test_the_pickler_sends_cloudpickles_globals_where_no_class_body_reads_another`:
      cloudpickle's original globals, in their order.
    - `test_a_class_body_reading_a_lock_is_refused_on_each_route_a_nested_function_is`: the
      refusal for a function carried by a module or a class (`w6b-module-sent-whole`,
      `w6b-method-of-a-class-sent-by-value`).
    - `test_a_module_and_its_function_whose_class_body_reads_a_global_share_one_dictionary`: the
      shared module dictionary.

  This is a serialization rule, not broader acceptance of captured values. The stage pickle is no
  part of a fingerprint or cache key (`run_history.compute_run_key`).
- `core.Pickler.reducer_override`, `core._SubclassProbe.reducer_override`, `core._JobPickler`
  and `core._ModuleTrialPickler` share one serialization policy: a change to one affects all.
  Read their docstrings and `docs/architecture/execution.md`, "Library wrappers and values Pivot
  cannot send", before changing it.
- `core._init_worker` sets each worker's default start method to `spawn` and installs
  `core._forking_reducer_override` on `multiprocessing.reduction.ForkingPickler` for
  standard-library stage pools. `worker._execute_with_joblib_protection` separately binds the
  override to an already-loaded `joblib.pool.CustomizablePickler` in the worker.
  `core._load_by_value` binds it in a child before loading task code, so result queues can send
  that code by value too. Neither joblib binding imports joblib into a process that has not
  loaded it. How they work and their limits: their docstrings and
  `docs/architecture/execution.md` ("Why Spawn?", "Module globals in a stage's pool"). Their tests:
  `tests/execution/test_worker_pickling.py`, `tests/execution/test_joblib_reducers.py`,
  `tests/integration/test_stage_process_pools.py` and
  `tests/integration/test_stage_joblib_multiprocessing.py`.
  Rules an agent would miss:
  - The override, the job-code search (`core._code_reached`), `core._sent_by_value` and the
    `reducer_override` of `core.Pickler` and `core._SubclassProbe` sort an object by `type(obj)`
    alone (`core._of_type`), never by its `__class__`. `core.py` reads the dictionary of each
    module it keeps, makes for a job or sends only through `core._MODULE_DICT`.
  - `core._JobPickler` subclasses `core.Pickler`, so a change to `core.Pickler` changes both what
    the coordinator sends and what a worker's pools send by value. Its function and module hooks
    keep versioned namespaces (`core._module_version`); without a version they take
    `core.Pickler`'s path. Its default `ModuleType: core._reduce_module` table entry lets
    `core._SubclassProbe` follow the same versioned contents.
    Joblib's non-function queue reducers take priority for one send; see `core` docstrings and
    `tests/execution/test_joblib_reducers.py`. Coordinator and stdlib precedence stay unchanged.
  - Without an explicit joblib queue registration, each type of
    `core._TYPES_ONLY_CLOUDPICKLE_PICKLES` arrives in a pool's child as an object of its own type,
    but a `memoryview` as `bytes`, an `abc.abstractproperty` as a `property` and a text file open
    for reading only as an `io.StringIO`, and a `weakref.WeakSet` with only the members the
    loading process already holds by another reference (a function or an instance sent by value
    beside it in the same message arrives as another copy).
  - loky's own queues and process start use loky's pickler, so the override never reaches them.
- A job waits for its process pools and child processes right after the stage function returns or
  raises, before outputs are read or written (`worker._wait_for_stage_pools`). How it works and
  its limits: `docs/architecture/execution.md`, "Waiting for a stage's pools and children";
  `tests/integration/test_stage_process_pools.py` runs it end to end. Rules an agent would miss:
  keep the wait inside `_stop.stage_running`, so a stop interrupts it; leave open executors and
  pools open; never set `_global_shutdown` or run a finalizer; leave every `LokyProcess` alone, of
  loky and of joblib's copy, without importing joblib. A module added to
  `worker._EXECUTOR_MODULES` needs a case in the executor record cases of
  `test_worker_pickling.py`; run that file's private-record tests before the CPython
  (`requires-python`) or loky bound in `packages/pivot/pyproject.toml` moves.
- A worker takes its paths from `WorkerStageInfo`: it changes into `project_root` and opens
  `state_dir`. `cache_dir` is a separate `execute_stage()` argument; derive no path from another.
- Workers open StateDB read-only and return `DeferredWrites` for the coordinator to apply; the one direct worker
  write is the `*.pvt` member record (`storage/AGENTS.md`, StateDB).

## Worker lifecycle

- Stop a worker with `worker.terminate`, which sends SIGTERM to its main thread (tgkill), not
  with `os.kill`: the kernel can give a process signal to another thread, such as a NumPy
  OpenBLAS thread, and the stage then never stops. Call `worker.permit_exit` first, and only
  once the worker is out of the executor's `_processes`.
- Workers start with SIGTERM and SIGINT blocked until their handlers are installed
  (`core._WorkerProcess`, `worker.unwind_when_stopped`).
- Ask loky for an executor only through `core.py` (`create_executor`, `create_fresh_executor`),
  and replace a pool's executor only through `WorkerPool._replace_executor`, which stops the held
  executor first. loky 3.7 keeps one reusable executor per thread, and a watch reload restarts
  from an anyio worker thread.
- `WorkerPool.start` is async: its check of what the run's child processes import
  (`admission.refuse_hidden_dependencies`), which can wait for probe interpreters, runs on a
  worker thread, and the executor is acquired after it on the caller's thread. The Engine checks
  the cancel event again after that await, before it submits a stage.
- Keep `reuse=False if kill_workers else "auto"`. loky replaces a live pool whose creation
  arguments differ; `core._init_worker`'s arguments carry the digests of the loaded user code,
  so a worker never runs an edited module's old code.
- Before widening `loky>=3.5.6,<3.8` in `packages/pivot/pyproject.toml`, run
  `packages/pivot/tests/integration/test_watch_stop_signals.py`. The loky internals Pivot reads
  are named in comments beside the code that reads them.
- Read `joblib.pool.CustomizablePicklingQueue._make_methods` before changing joblib versions.

## Nested parallelism

Stages run under joblib's threading backend, so a stage's `n_jobs > 1` does not start a second
process pool that races Pivot's over `resource_tracker`. `PIVOT_NESTED_PARALLELISM=processes`
selects loky with memmapping off (`worker._execute_with_joblib_protection`).
