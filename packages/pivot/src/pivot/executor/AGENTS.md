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
  (`core._sent_by_value`, which judges a function as well as a class: `__main__`, a registered
  module, or a class or function no module holds by its qualified name), unless the first class
  of its MRO that defines the name is sent by reference and gives this method by that name: while
  the worker rebuilds a subclass that the dictionary of a base sent by value reaches, the base
  still lacks the attributes that reach it (next item).
  Every other bound method keeps loky's form, since a Cython classmethod such as
  `pd.Timestamp.now` pickles no other way.
- loky pickles each call and result with `core.Pickler`, which `_get_executor` names to
  `loky.set_loky_pickler`; loky's pickler is process-wide, and nothing sets it back. It is
  cloudpickle's, except for a class sent by value: the worker builds every such class only where
  it does not hold it yet, and a class whose dictionary reaches one of its subclasses also sent by
  value gets its state in two steps. An `__init_subclass__` registry is one way to reach a
  subclass; a classmethod whose code names the subclass, or a class variable that holds it, are
  others.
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
  `packages/pivot/pyproject.toml` caps cloudpickle below 3.2 for them and for the function
  internals below (keep that constant in step); check each before widening it.
  `test_worker_pickling.py` fails on a cloudpickle release that changes either, and its control
  fails on one that builds such a class by itself.
  The worker's pools also read cloudpickle's private reduce value of a function
  (`Pickler._dynamic_function_reduce`, `core._FunctionReduce`), which
  `core._JobPickler._dynamic_function_reduce` refuses with a `PicklingError` in any other form for
  a function that has a module version, and its private `_make_function`, `_function_setstate` and
  `_module_reduce`, which `core.py` reads at import with the same refusal as the class tracker.
  `test_cloudpickle_reduces_a_function_it_sends_by_value_in_the_form_pivot_reads` calls that method
  directly, so it fails on a release that renames it or changes its reduce value.
- `core._init_worker` sets each worker's default start method to `spawn` and installs
  `core._forking_reducer_override` on `multiprocessing.reduction.ForkingPickler`, with which a
  stage's `concurrent.futures` and `multiprocessing` pools pickle. Why each is there, what goes by
  value and how a pool's child loads it: the docstrings of `core._init_worker`,
  `core._forking_reducer_override`, `core._JobPickler`, `core._load_by_value` and
  `core._module_version`, and `docs/architecture/execution.md` ("Why Spawn?", "Module globals in a
  stage's pool"). Keep:
  - The override returns `NotImplemented` for every object it does not send by value, so that
    object pickles as the standard library pickles it, byte for byte
    (`test_a_stage_pool_pickles_everything_else_as_the_standard_library_does`).
  - The override sorts an object by `type(obj)` alone and hashes no type itself
    (`core._CLASS_FUNCTION_OR_TYPEVAR`, `core._TYPE_IDS_ONLY_CLOUDPICKLE_PICKLES`), and the search
    for a module version's namespace (`core._imported_namespace`, `core._module_version`,
    `core._code_reached`) judges by type too (`core._of_type`). `core.py` reads every module
    dictionary it keeps, makes for a job or sends through `core._MODULE_DICT`. Guards:
    `test_a_stage_pool_pickles_an_object_whose_class_read_raises_as_the_standard_library_does`,
    `test_a_stage_pool_hashes_the_type_of_what_it_leaves_to_the_standard_library_as_it_does`,
    `test_a_module_whose_dict_read_raises_takes_what_its_version_loads_next`.
  - `core._JobPickler` subclasses `core.Pickler` and keeps the `reducer_override` it inherits,
    whose class state goes through `core._class_state_in_two_steps` and `core._SubclassProbe`, so a
    worker sends by value by the rule the coordinator sent by: a change to `core.Pickler` changes
    both what the coordinator sends and what a worker's pools send by value. `core._sent_by_value`,
    which the coordinator's pickler, `job_reducers` and the override share, answers as cloudpickle
    would (`test_sent_by_value_agrees_with_what_cloudpickle_sends`); it and `core._module_holding`
    read `__class__` through `isinstance`, as cloudpickle does, which no test pins.
  - `core._JobPickler` uses the reducers of the `ForkingPickler` dump it serves, but not its
    reducer of `functools.partial` (its docstring says why):
    `test_a_stage_pool_sends_a_connection_a_copy_captures_as_the_standard_library_does`,
    `test_a_stage_pool_sends_a_partial_a_copy_holds_with_its_attributes`.
  - A worker keeps nothing for a module version outside a job, and a pool's `spawn` or
    `forkserver` child keeps one namespace per version, which its loads share:
    `test_a_worker_between_jobs_keeps_nothing_it_loads`,
    `test_a_module_global_an_initializer_sets_is_the_one_its_tasks_read`.

  What a pool's child gets for the listed types: a `memoryview` as `bytes`; an
  `abc.abstractproperty` as a `property`; a `weakref.WeakSet` with only the members the loading
  process already holds by another reference (a function or an instance sent beside it in the same
  message is another copy, which it does not keep); a text file open for reading only as an
  `io.StringIO` of its whole decoded text at the character the sender had read to
  (`core._reduce_text_file`, `core._copy_splitting_as`); every other listed type as an object of
  its own type. The samples in `_ONLY_CLOUDPICKLE_PICKLES` of `test_worker_pickling.py` check what
  each loads as, a code object and a cell by their contents.
  A `typing.TypeVar` that no module holds by its name goes by value (`core._sent_by_value`).
  `sys.stdin`, `sys.stdout` and `sys.stderr` keep cloudpickle's handling. Any other text file
  whose mode holds `+` is refused: `TypeError` where the override meets it, `pickle.PicklingError`
  holding that message inside what goes by value.
  `test_the_types_only_cloudpickle_pickles_are_its_table_less_what_forking_pickler_pickles` holds
  `core._TYPES_ONLY_CLOUDPICKLE_PICKLES` to cloudpickle's table less the types plain
  `ForkingPickler` pickles, so it fails on a cloudpickle release that adds a type to that table,
  and `test_plain_forking_pickler_refuses_each_type_only_cloudpickle_pickles` checks that plain
  `ForkingPickler` refuses each listed type.

  Limits:
  - The job-code search follows dict, list, tuple, set, frozenset and `collections.deque` and
    their subclasses, and no other container family (`array`, a library container): a
    module-level captured value of such a type requires `PIVOT_UNSAFE_FINGERPRINTING=1`. It does
    not find job code held only by an object of a class sent by reference, or only in an
    instance's `__dict__` that its classes keep no C descriptor for (`core._code_reached`).
  - `core._sent_by_value` reads a class's or a function's metadata through its metaclass, and a
    lookup by name runs a colliding stored key's `__eq__` (`docs/architecture/execution.md`,
    "Module globals in a stage's pool").
  - A pool's `fork` child copies the worker's job (`core._job`) and keeps the job's two
    dictionaries for one module (`core._Job`), so a task can read a module's values through the
    module object and through its functions' globals differently (same section).
  - Through `core.Pickler`, cloudpickle's `isinstance` checks read the `__class__` of what they
    meet, as under cloudpickle alone: a proxy that reports a function's class (a `wrapt` wrapper)
    goes as that function
    (`test_the_pickler_sends_a_wrapt_wrapped_global_function_as_cloudpickle_does`), and a lazy
    proxy loads its target (`core._of_type` says why the override's own reads avoid it).
  - The override does not reach loky's own queues and process start, which use loky's pickler.

  Tests: `tests/execution/test_worker_pickling.py` (the override's unit tests) and
  `tests/integration/test_stage_process_pools.py` (each kind of pool a stage can start, under
  `pivot repro` and `pivot run`).
- A job waits for its process pools and child processes right after the stage function returns or
  raises, before outputs are read or written (`worker._wait_for_stage_pools`). How it drains
  executors, pools and children: the docstrings of `worker._drain_executors`,
  `worker._sync_manager_loop`, `worker._drain_pools`, `worker._owned_children`,
  `worker._sweep_children` and `worker._join_unowned`, and `docs/architecture/execution.md`,
  "Waiting for a stage's pools and children". Keep:
  - The wait runs while `_stop.stage_running` is true, so SIGINT and SIGTERM raise
    `WorkerTerminated` in it; an already-stopped stage skips it; it never exits the worker itself.
  - Open executors and open pools stay open. Never set `_global_shutdown`, and never run a
    finalizer. Find a pool by its `_terminate_pool` finalizer, matched by the class it is bound to.
  - Read candidate children before their owners, and an executor's workers under the lock
    `worker._EXECUTOR_MODULES` names. Leave every `LokyProcess` alone, of loky and of joblib's
    copy. Never import joblib, and read nothing of its copy but that class.
  - A module added to `worker._EXECUTOR_MODULES` needs a case in `_EXECUTOR_RECORD_CASES` of
    `test_worker_pickling.py`
    (`test_job_end_wait_executor_record_cases_cover_every_executor_module`).
  - `test_job_end_wait_process_executor_private_records_match_cpython_and_loky`,
    `test_job_end_wait_process_pool_private_records_match_cpython` and
    `test_job_end_wait_process_manager_private_records_match_cpython` check the CPython 3.13 and
    supported loky records on live executors, pools and managers; run them before moving those
    version bounds.

  Its four limits, stated in that section: a thread that outlives its stage; module state in the
  children of a pool kept open across jobs; a message a child left in a queue, pipe or connection
  that outlives the job; and loky processes outside a `loky` executor the stage shut down.

  Tests: the job-end wait's unit tests in `tests/execution/test_worker_pickling.py`, and
  `tests/integration/test_stage_process_pools.py`.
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
- Keep `reuse=False if kill_workers else "auto"`. loky replaces a live pool whose creation
  arguments differ; `core._init_worker`'s arguments carry the digests of the loaded user code,
  so a worker never runs an edited module's old code.
- `core.py` reads loky internals (`_executor` on 3.5.6 and 3.6, `_executor_storage` on 3.7,
  `_max_workers`, `_flags`, `queue_size`). Check them against a new loky release before
  widening `loky>=3.5.6,<3.8` in `packages/pivot/pyproject.toml`.

## Nested parallelism

Stages run under joblib's threading backend, so a stage's `n_jobs > 1` does not start a second
process pool that races Pivot's over `resource_tracker`. `PIVOT_NESTED_PARALLELISM=processes`
selects loky with memmapping off (`worker._execute_with_joblib_protection`).
