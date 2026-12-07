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
  `packages/pivot/pyproject.toml` caps cloudpickle below 3.2 for them and for those the next item
  names (keep that constant in step); check each before widening it.
  `test_worker_pickling.py` fails on a cloudpickle release that changes either, and its control
  fails on one that builds such a class by itself.
- `core._init_worker` sets the worker's default start method to `spawn` and installs
  `core._forking_reducer_override` on `multiprocessing.reduction.ForkingPickler`, with which a
  stage's `concurrent.futures` and `multiprocessing` pools pickle: a class or a function outside
  module `builtins` that `core._sent_by_value` accepts goes as a pickle `core._JobPickler` makes
  of it, which holds it by value, and a failure to make that pickle raises `PicklingError` naming
  it. The override leaves every builtin type to `ForkingPickler`, though `_sent_by_value`
  accepts some (`NoneType`, which cloudpickle sends as `type(None)`). In a worker no module is
  registered by value, so what goes by value is code no module holds by its qualified
  name, such as the copies the coordinator sent by value (among them the functions and classes of
  the root's modules whose dotted names map to their files, `discovery._track_root_modules`) and
  the lambdas and nested functions a stage makes. A function or a class that a module the worker
  imported by name (a `src` layout's, one a stage body imports) holds by its qualified name goes
  by name, and the pool's child imports it from its file. A pool's child unpickles a
  copy through `core._load_by_value`, which installs the override there too, so a pool the child
  starts sends its copies by value as well.
  - A pool's `spawn` or `forkserver` child keeps one module per module version (`core._MODULES`,
    process state by nature, as `sys.modules` is). A function sent by value whose module has a
    version loads into that module's dictionary (`core._make_function_in_namespace`), and a module
    sent by value that has one loads as that module (`core._reduce_module`); each message (all one
    `ForkingPickler` dump sends) sets only the names the dictionary did not hold before it
    (`core._names_not_held`), and a module's own values win over the possibly stale globals its
    functions add during the message, whichever comes first (`core._HELD_BEFORE_MESSAGE`), so a
    pool's initializer and per-child state in module globals, `helpers.MODEL = m` included, work
    as in a plain `multiprocessing` program. A `fork` child differs (end of this item). In a
    worker, a version's namespace is the job's own for the length
    of the job (`core._job_scope`, which `core.execute_stage_as_job`, what the engine submits for
    each stage, enters around `worker.execute_stage`): the globals dict of the job's own code of
    that version and its module the job's own copy, found in the stage info the coordinator sent
    (`core._code_reached`: through functions, module copies, classes sent by value and their
    instances, bound methods, static and class methods and properties, partials, and dict, list,
    tuple, set, frozenset and `collections.deque` containers and their subclasses).
    The search reads elements through base implementations, including dict keys and values, a
    function's defaults, keyword defaults, attributes, globals and closure, and a class's
    namespace and bases: no subclass iteration method, reader or truth test runs. A class's
    namespace and bases are read through `type`'s own descriptors and each class is recorded by
    its id, so a metaclass's `__getattribute__` and `__hash__` do not run for them. This includes
    `OrderedDict`, `defaultdict` and list/dict subclasses.
    By-value container subclasses retain instance-state traversal too. Where the search finds
    no namespace or module, the job makes one. All are dropped when the job ends. Outside a job,
    each versioned function or module the worker loads gets a new namespace or module, which
    the worker keeps nowhere (`core._namespace_of_version`, `core._module_of_version`).
    The search does not follow elements of another container family, such as `array`
    or a library container outside these six families. A module-level captured value of
    such a type requires unsafe fingerprinting (`PIVOT_UNSAFE_FINGERPRINTING=1`).
    Job code held only by an object of a class sent by reference
    (a `SimpleNamespace`, a `functools.cache` wrapper) is not found.
    Nor is code held only in an instance's `__dict__` when its classes keep no C descriptor for it.
    Examples are a class defining `__dict__` without a base descriptor,
    or a class whose only base is `asyncio.Future`.
    So what a pool returns reads the stage's current module values. The job-end wait below
    keeps those results within the job, subject to its four limits.
    The version is the one whose module's dictionary is the function's globals or the module's
    own, found by identity, so a child sends on the version it got, else the worker's coordinator
    record of the module (`loaded_source.coordinator_record`). With neither, and for code of a
    module `sys.modules` holds by its name (its globals are `sys.modules[name].__dict__`, made at
    run time or imported from a file that can be newer than the record), cloudpickle's own reduce
    gives each load a new namespace. Class attributes stay a snapshot: each load sets the
    sender's again, so a class attribute a task changes in a child is reset by the next load.
    A pool's `fork` child copies the worker's job (`core._job`) and never runs its end, so for its
    life a function or a module of a version loads into that job's namespace or module, and the
    pool's initializer runs there as copied, not loaded: a global it sets with `global`, and an
    attribute it sets through a module object, reach the tasks that read that global or that same
    module object. The job's code can hold a module's copy and its functions' globals as two
    dictionaries (`core._Job`), and the child inherits both, so there what a task reads through
    the module object and what the module's own functions read as their globals can differ.
  - The override also sends with that pickler each object whose exact type is in
    `core._TYPES_ONLY_CLOUDPICKLE_PICKLES`: the types of cloudpickle's own dispatch table that
    plain `ForkingPickler` refuses (a module, a mapping proxy, a code object, ...). A text file
    open for reading only arrives as an `io.StringIO` of its whole decoded text at the character
    the sender had read to; `core._reduce_text_file` says which files go to cloudpickle as they
    are. A `memoryview` arrives as `bytes`, and a `weakref.WeakSet` with only the members the
    loading process holds by other references, such as a class it imports: the override pickles
    the set in a pickle of its own, so a function or an instance sent beside it in the same message
    loads as another copy and does not keep it. A text file whose mode holds `+` raises `TypeError`
    (`core._reduce_text_file`), since writes to that copy would be lost, both where the override
    meets it and where `core._JobPickler` meets it inside what it sends by value (a function's
    global, a class attribute, a module's dictionary); the override's `PicklingError` naming what
    it sent then holds that `TypeError` in its message, and as its cause where it is raised (the
    comment on that `raise` in `core._forking_reducer_override` says why the message too). A text
    file with no `mode` (over an in-memory buffer or a `subprocess` pipe) is left to cloudpickle,
    which refuses it. A `typing.TypeVar` that no module holds by its name, such as a worker's
    copy, goes by value as a class does (`core._sent_by_value`).
    Inside what goes by value, `core._JobPickler` keeps the reducers of the `ForkingPickler` dump
    it serves, so a `Queue` or a `Pipe` that a nested process target captures still passes its
    descriptors to the child as the standard library does, but for its reducer of a
    `functools.partial`, which drops the attributes `functools.update_wrapper` sets, so a partial
    goes as pickle sends it; a module copy that has a version goes by value even where
    `sys.modules` holds another module of its name (one a stage body imported); a read-only file
    arrives as a copy whose `readline()` splits its text as the file's own `readline()` does from
    its start and from where the sender had read to, so each `readline()` of it from there returns
    the file's (`core._copy_splitting_as`); and `sys.stdin`, `sys.stdout` and `sys.stderr` keep
    cloudpickle's handling whatever their mode, before the `+` refusal can reach them.
    Under loky's start method a stage's default-context `Queue`, `SimpleQueue` and `Process`
    pickled with loky's cloudpickle-based pickler; under `spawn` they use `ForkingPickler`.
    `test_the_types_only_cloudpickle_pickles_are_its_table_less_what_forking_pickler_pickles`
    fails on a cloudpickle release that adds a type to that table.
  - The coordinator pickles each call with `core.Pickler` and the executor's `job_reducers`
    (`core._reduce_bound_method`), and `core._JobPickler`, with which a worker sends what goes by
    value, inherits their behaviour, `core._SubclassProbe`'s included. cloudpickle's own override
    asks `isinstance` whether each object it meets is a function, which reads the `__class__` of
    any whose type is not one through the object's own `__getattribute__`. So it takes a proxy
    that reports a function's class, such as a `wrapt` decorator's wrapper, for a function, and
    one it sends by value goes as the function whose attributes the proxy forwards, as with
    cloudpickle alone; a lazy proxy answers the read by loading its target, so a target that fails
    to load fails the payload, as under cloudpickle alone. cloudpickle also reads `__class__`
    while it scans the captured globals and closure values of a function it sends by value, and
    for any class it classifies, by value or by reference. The override's first gate
    (`core._forking_reducer_override`, `_CLASS_FUNCTION_OR_TYPEVAR`) judges by `type(obj)` alone,
    so no object other than a class, a function or a `TypeVar` is asked for its `__class__`
    there. The search for a module version's namespace (`core._imported_namespace`,
    `core._module_version`, `core._code_reached`), which only a worker or a pool's child runs,
    judges by type too (`core._of_type`). `core._sent_by_value`, which the override then asks
    about a class, a function or a `TypeVar`, keeps `isinstance`, as `core.Pickler`'s probe and
    `job_reducers` share it; so does `core._module_holding`, for the entries of `sys.modules`, as
    cloudpickle's `_whichmodule` does: it resolves the module that holds an object, not a
    payload's type. The override's second gate tells the types only cloudpickle pickles apart by
    their ids (`_TYPE_IDS_ONLY_CLOUDPICKLE_PICKLES`), so the override hashes no type itself and
    `ForkingPickler`'s own dispatch hashes the type of what it is left once. `core.py` reads the
    dictionary of each module it keeps for a version, makes for a job or sends through
    `ModuleType`'s own `__dict__` descriptor (`core._MODULE_DICT`), since a task can change a kept
    module's class. `docs/architecture/execution.md` names where a handed-over object's code still
    runs, among them the two reads accepted as a limit: `core._sent_by_value`'s reads of a class's
    or a function's metadata (through a class's metaclass) and the string methods it calls on them,
    and a stored key's `__eq__` when a lookup by name meets a key of the same hash.
  - The namespaces read cloudpickle internals: the reduce value its private
    `Pickler._dynamic_function_reduce` gives a function (`core._FunctionReduce`), which
    `core._JobPickler` overrides and, for a function that has a version, refuses with a
    `PicklingError` in any other form; its private `_make_function` and `_function_setstate`; and
    its private `_module_reduce`, which a module without a version keeps (`core._reduce_module`
    builds a versioned module's contents itself, as `_module_reduce` does for a module it sends by
    value). `core.py` reads `_make_function`, `_function_setstate` and `_module_reduce` at import
    with the same refusal as the class tracker.
    `test_cloudpickle_reduces_a_function_it_sends_by_value_in_the_form_pivot_reads` fails on a
    release that changes the reduce value of a function.
  - A job waits for its process pools and child processes immediately after the stage function
    returns or raises, before outputs are read or written (`worker._wait_for_stage_pools`).
    `_stop.stage_running` stays true so SIGINT and SIGTERM raise `WorkerTerminated` during the
    wait. An already-stopped stage skips it. The wait never exits the worker on its own.
    A shut-down or unreferenced `concurrent.futures` or `loky` executor has its manager thread
    woken and joined, without waiting on its futures. An open executor finishes pending futures,
    counts cancelled ones as done through callbacks, and stays open. A future's result can be
    ready while its callbacks still run: once no unfinished futures remain, the worker wakes the
    executor's `_ThreadWakeup` and waits for the manager to clear its pipe on returning to its
    wait for results. Recheck shutdown, pending futures and the executor's submission count
    after syncing. Never set `_global_shutdown`, which would refuse later submissions.
    An open `multiprocessing.Pool` or subclass finishes pending work and stays open; a closed
    one is joined. Match its `_terminate_pool` finalizer by the bound class so inherited methods
    count, and never run any finalizer, which would abort pending work. Read candidate children
    before their owners. Read executor workers under `shutdown_lock` in CPython or
    `processes_management_lock` in loky; wait for an open pool's worker handler to append any
    replacements it started. Leave open executors' workers, open pools' workers and managers'
    servers alone. Terminate unowned daemon children, then join each unowned child once its exit
    code is set or its sentinel is ready, rechecking ownership during the wait. A grandchild
    holding the sentinel pipe open does not hold the wait unless another reaper collected the
    child (then only the sentinel ends the wait, and a grandchild holding it open holds the
    wait). Keep each swept child for this job-end wait so an already-reaped child still in
    `active_children()` is not joined again. Leave every `LokyProcess` alone, loky's or that of
    joblib's copy: both copies register the `loky` start method, and joblib's workers carry the
    class of whichever registration stands.
    An open executor's workers stay its own through its manager thread's `processes`, so an open
    `loky` executor on the `spawn` context keeps its `SpawnProcess` workers; a shut-down `loky`
    executor's manager thread joins its workers. Repeat after a pass that waited
    or changed live executors or their submission counts, including work a callback submits to
    another or new executor.
    `test_job_end_wait_process_executor_private_records_match_cpython_and_loky`,
    `test_job_end_wait_process_pool_private_records_match_cpython` and
    `test_job_end_wait_process_manager_private_records_match_cpython` check the CPython 3.13 and
    supported loky records on live executors, pools and managers before their version bounds
    change.
    Four limits remain: a thread that outlives its stage, including what it loads from pipes,
    queues, manager proxies or subprocess output; module state in children of pools kept open
    across jobs; messages children left in queues, pipes or connections that outlive the job;
    and loky processes outside a `loky` executor the stage shut down: a task pending in an
    executor of joblib's vendored `loky`, and a `LokyProcess` the stage started itself outside
    any executor or pool, which the sweep leaves alone. Never import joblib here, and read
    nothing of its copy but the already-loaded `joblib.externals.loky.backend.process.LokyProcess`
    class.

  Everything else pickles as the standard library pickles it, byte for byte. loky's own traffic
  does not use `ForkingPickler`: its queues and its process start use loky's pickler. Tests:
  `tests/execution/test_worker_pickling.py` (the override's unit tests) and
  `tests/integration/test_stage_process_pools.py` (each kind of pool a stage can start, under
  `pivot repro` and `pivot run`).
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
