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
    (`core._class_state_in_two_steps`), including one reconstructed by a registered metaclass
    reducer: every attribute that reaches no such subclass, then those that do, with its
    `__init_subclass__` and `__pydantic_init_subclass__`. In one step the worker built those
    subclasses while the class was empty, and pydantic's metaclass, reading the empty base, failed
    a middle class's validator for a field the base declares, or a subclass of a subclass that
    inherits the base's validator. A probe pickler with the same dispatch table, queue policy and
    shared bindings finds those attributes: on every submit it pickles the dictionary of each
    class that has subclasses, and runs the reducers of what it reaches, once per such class.
    It detects direct subclasses selected by a metaclass entry before running that reducer, and
    follows other reducers' arguments. An object that many such classes hold is pickled once for
    each, so the cost grows with the square of their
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
  `core._MAKE_FUNCTION`, `core._FUNCTION_SETSTATE`, `core._MODULE_REDUCE`) and for the names of
  the globals it sends with a function by value (`core._CODE_GLOBALS`); keep
  `core._SUPPORTED_CLOUDPICKLE` in step, and check each before widening it.
  `test_worker_pickling.py` fails on a cloudpickle release that changes either class internal, a
  function's reduce or whether a module of the four kinds that
  `test_pivot_sends_a_module_by_value_where_cloudpickle_does` lists goes by value, and its control
  fails on one that builds such a class by itself. No test covers an unregistered module whose
  name `sys.modules` gives to another module: `core._module_sent_by_value` sends it by reference,
  as cloudpickle does by reading the name alone, so read that branch of a release's
  `_should_pickle_by_reference` before widening the cap.
- `core.Pickler.reducer_override` and `core._SubclassProbe.reducer_override` share one
  actual-type policy and one resolver. Each takes only what is its own (`core.Pickler` an exact
  module; the probe the subclasses it looks for and the classes its sender's stream holds), then
  reduces a class through `core._cloudpickle_class_reduce` and ends every other object in one
  call of `core._reduce_other_object`: a function by its own type goes as cloudpickle sends it,
  a module of a subclass of `ModuleType` as cloudpickle sends it, and any other object by
  reference where the module it advertises holds it as the same object
  (`core._sent_by_reference`, `core._load_reference`); any other object with function metadata
  (`core._function_metadata`), and a value read directly (`core._Bindings`), go with their own
  reduction: `core._own_reduction` calls the dispatch table entry for the type, else
  `__reduce_ex__`, else `__reduce__` only where the former's lookup raises `AttributeError`.
  A present `None` is called; other lookup errors propagate. `core.Pickler.__init__` interprets
  an explicit protocol once with `operator.index`, before cloudpickle can call its `__int__`;
  the C constructor validates it and selects the protocol. Pivot normalizes negative aliases
  to `pickle.HIGHEST_PROTOCOL` for its reducers and header checks. `None` keeps cloudpickle's
  default, and accepted nonnegative protocols use their C integer value.
  `core._prepared_reduction` then makes, in Python and once, every check the C pickler makes of
  that reduce value, without pickling its parts or consuming its iterators: its shape
  (`core._check_reduction`: the value's
  type, the tuple's length, a callable constructor, a tuple of arguments, each items iterator's
  type through its MRO dictionaries for `__next__`, read through `type`'s own descriptors, and a
  callable state setter), and the checks that read metadata, as `_pickle.c`'s `save_global` and
  `save_reduce` make them: a string's module (its `__module__`, else the module that holds it),
  import, global, identity, extension code and protocol encoding (`core._prepared_global`); a
  tuple's constructor `__name__`; for `copyreg.__newobj__`, the object's `__class__` and the
  argument checks (`core._prepared_new`); for `copyreg.__newobj_ex__`, the class, argument tuple
  and keyword dictionary (`core._prepared_new_ex`).
  It returns a form the C pickler writes without any of those reads: a private loader of `core`
  (`core._load_called`, `_load_new`, `_load_new_ex`, `_load_global`, `_load_extension`) with
  the reduction's own parts, items, state and state setter, in their order. Each loader runs
  pickle's own C unpickler over one fixed program of `core` (`core._TrustedLoad`; never build a
  program from pickled data) with the parts already loaded, so REDUCE, NEWOBJ, NEWOBJ_EX and
  STACK_GLOBAL build the object exactly as from pickle's own stream: a `tuple` subclass is never
  iterated, and a class's `__new__` is never read through its metaclass. Never rebuild one in
  Python (`cls.__new__(cls, *args)`, `func(*args)`): both differ. Never hand the C pickler the
  original reduce value either: it would read that metadata a second time. The form is private to
  Pivot's pickles, which only Pivot loads; the worker's entry, `core.StageCall` and the engine's
  events do not change with it. An object with function metadata or already read directly gets
  `exceptions.UnsendableValueError` if its reduction or any check fails; the continuation rule
  below handles other failures. A failure while pickle saves what the form holds belongs to that
  part and keeps its own error.
  A change to one hook is a change to both,
  and to `core._JobPickler` and `core._ModuleTrialPickler` (a sent submodule's trial,
  `core._pickles_alone`), which inherit it with `_refuses_unsendable_reads` off, keeping pickle's
  error for direct reads without continuing past it. A trial counts only the refusal of an object with
  function metadata as sent. How it reads to a user: `docs/architecture/execution.md`, "Library
  wrappers and values Pivot cannot send". Rules an agent would miss:
  - Never send a refused wrapper as the function it wraps: a `wrapt` wrapper reports that
    function's class as its `__class__`, which cloudpickle's `isinstance` takes for a function.
  - `core._Bindings` holds a function's direct reads before pickle reaches them: in
    `core._cloudpickle_function_reduce`; for a module sent whole, in `_Bindings.add_module`, for
    each function and method it carries (`core._functions_carried`), before any attribute; and
    for a class sent by value, in `_Bindings.add_class` (`core._cloudpickle_class_reduce`), for
    each of its functions, static and class methods and property accessors that goes by value
    itself (`core._functions_sent_with_class`, `core._sent_by_value`), before any entry of its
    dictionary, each with the globals cloudpickle sends with it (`core._CODE_GLOBALS`).
    Otherwise the module's definition order, or the names of the class's entries, which
    cloudpickle sends sorted, decide whether a value is refused. A function the class holds that
    goes by reference, as a library's does, sends nothing it captures, so its captures stay unread.
  - `core._reduce_other_object` runs each object's own reduction when reads are kept. If it or a
    check fails before a direct read is known, it retains that exact object and error in the
    shared bindings. Only then, when the dump is certain to fail, it substitutes a placeholder
    and continues the same serialization to find later function bindings, including through the
    subclass probe. Later failures cannot replace the first, and the failed object's reducer is
    never called again, including through the probe. At dump exit, if traversal finished and a
    function sent by value reads that object directly, `core.Pickler.dump` raises the named
    refusal from the retained error. Otherwise it keeps cloudpickle's outward error: a
    `RecursionError` becomes its `PicklingError` for excessively deep recursion, chained to the
    original; every other error stays unchanged. It never starts a second serialization for
    diagnosis, so neither successful nor failed reducers are replayed. Refusal type names use
    `type`'s own module and qualified-name descriptors and `str`'s own implementation, never a
    metaclass lookup or a string subclass's overrides. Only a string module other than `builtins`
    prefixes the type's qualified name. Absent or non-string module values omit the prefix and
    are never compared or formatted.
  - The refusal reaches the engine through `core.StageCall`, one per submission:
    `core.Pickler.dump` records the first refusal's message in it (loky's `_CallItem.fn`), whether
    raised immediately or after collecting later direct reads, since loky's feeder replaces the
    error with its generic `PicklingError`, and the engine reads `StageCall.refusal_for` on failure.
    `StageCall.__reduce__` sends only a reference that loads as `core.execute_stage_as_job`,
    never the slot.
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
    Joblib's non-function queue reducers take priority for one send, including before the
    importable-identity reference of an object with function metadata; see `core` docstrings and
    `tests/execution/test_joblib_reducers.py`. Without a queue entry, the shared own-type reference
    and refusal policy still applies. Coordinator and stdlib precedence stay unchanged.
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
  OpenBLAS thread, and the stage then never stops.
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
- `core.py` reads loky internals (`_executor` on 3.5.6 and 3.6, `_executor_storage` on 3.7,
  `_max_workers`, `_flags`, `queue_size`, and `_pending_work_items` with each record's `fn`,
  by which `core.submit` leaves `core.keepalive_ping` records out of the pending stage count),
  and `_CallItem.fn`, by which `Pickler.dump` finds a `StageCall`'s parent-only refusal slot.
  Check them against a new loky release before widening `loky>=3.5.6,<3.8` in
  `packages/pivot/pyproject.toml`.
  Read `joblib.pool.CustomizablePicklingQueue._make_methods` before changing joblib versions.

## Nested parallelism

Stages run under joblib's threading backend, so a stage's `n_jobs > 1` does not start a second
process pool that races Pivot's over `resource_tracker`. `PIVOT_NESTED_PARALLELISM=processes`
selects loky with memmapping off (`worker._execute_with_joblib_protection`).
