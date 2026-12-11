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
  once the worker is out of the executor's `_processes`: before its grace expires, a worker
  whose coordinator still lives waits for that release before exiting. The grace watchdog
  remains unconditional, including when the coordinator never detaches the worker.
- Every worker starts with SIGTERM and SIGINT (`worker.STOP_SIGNALS`) blocked and unblocks them
  once its handlers are installed (`worker.unwind_when_stopped`): loky lists a worker before its
  initializer runs, and a stop to the whole process group that killed it then would make loky
  SIGKILL every other worker, cutting their cleanup off. `core._WorkerProcess` starts each worker
  through `core._WorkerPopen`, which blocks them in the starting thread, whichever thread that
  is, only across `fork_exec`, and writes the worker's bootstrap to an anonymous temporary file,
  not loky's pipe, so a starting worker that has not read it cannot block the coordinator.
  `core._WorkerProcess` is the `Process` of `core._WORKER_CONTEXT`, which `core._get_executor`
  passes to loky; pass that one instance, never a new context, so loky's reuse comparison still
  matches.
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
  and so do `WorkerPool._stop_workers` (`_processes`, `_processes_management_lock`) and the
  worker's stop (`worker._ExitLock`): each worker process's `_worker_exit_lock`, the semaphore
  `ProcessPoolExecutor._adjust_process_count` gives it acquired, which the worker inherits.
  Loky releases it when accepting a clean worker exit (`process_result_item`) or shutting down
  the executor (`shutdown_workers`). `core._WorkerProcess` overrides `LokyProcess._Popen`
  (`loky/backend/process.py`) to start each worker with `core._WorkerPopen`, which adapts
  `popen_loky_posix.Popen._launch` and relies on its child entry point's `--pipe` reader
  (`loky/backend/popen_loky_posix.py`), on `spawn.get_preparation_data`, `reduction.dump` and
  `fork_exec`; `core._WorkerContext` replaces `LokyContext.Process` (`loky/backend/context.py`).
  Both rely on every worker start going through `_adjust_process_count`'s
  `self._context.Process(...).start()`, and `_WorkerPopen._launch` ensures both resource
  trackers run (`getfd`, `get_preparation_data`) before it blocks the signals because loky
  3.5.6's `ResourceTracker._launch` unblocks them (`loky/backend/resource_tracker.py`). Check
  these against a new loky release before widening `loky>=3.5.6,<3.8` in
  `packages/pivot/pyproject.toml`: read those functions in its `process_executor.py` and
  `backend/`, and run `packages/pivot/tests/integration/test_watch_stop_signals.py`.
  Read `joblib.pool.CustomizablePicklingQueue._make_methods` before changing joblib versions.

## Nested parallelism

Stages run under joblib's threading backend, so a stage's `n_jobs > 1` does not start a second
process pool that races Pivot's over `resource_tracker`. `PIVOT_NESTED_PARALLELISM=processes`
selects loky with memmapping off (`worker._execute_with_joblib_protection`).
