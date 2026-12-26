# Joblib backends inside a stage

Joblib is optional. When installed, Pivot runs a stage under joblib's threading backend by
default, so an unqualified `joblib.Parallel(n_jobs=2)` uses threads in the stage's worker.
`PIVOT_NESTED_PARALLELISM=processes` instead selects loky with `max_nbytes=None`: disabling
memmapping avoids resource-tracker cleanup races between Pivot's and joblib's loky pools.
A stage can override either context with its own `parallel_config` or an explicit backend.
A worker that finds joblib absent keeps that answer for its life: each publication of a stage's
outputs clears the import system's caches, so asking again before each stage would list every
directory of the search path. A joblib installed into the running environment after that reaches
no later stage of that worker.

An explicit `joblib.Parallel(backend="multiprocessing", n_jobs=2)` keeps that backend.
`worker._execute_with_joblib_protection` binds the pool override to an already-loaded
`joblib.pool.CustomizablePickler`, and `core._load_by_value` binds it in a child before loading
the task's code. Both task and result queues can then send project functions and instances by
value, back into the current stage's namespace with the
[code and class identity described in the execution model](execution.md#module-globals-in-a-stages-pool).
Neither binding imports joblib into a process that has not loaded it.

For a joblib `CustomizablePickler` send only, registered non-function reducers in the sending
pickler's actual dispatch table take priority over Pivot/cloudpickle defaults, including inside
a function or class sent by value. This includes explicit reducers for `ModuleType`, `memoryview`,
`functools.partial` and update-open text files, even where function metadata would otherwise send
the object by its importable identity. Without a queue entry, the
[reference and own-type refusal policy](execution.md#library-wrappers-and-values-pivot-cannot-send)
still applies. Exact functions and exact-type class objects still bypass table
entries, as in CPython's pickler. The per-send policy reaches only the inner pool pickler and its
class-state probe; it holds no stage object. The probe also shares the sending pickler's bindings
for reference and refusal decisions. Before running a queue reducer, the probe detects direct
subclasses sent by value or selected by a non-`type` metaclass entry in the actual dispatch table,
including importable subclasses that a registered reducer reconstructs.
The base gets its state in two steps: attributes that reach no such subclass first, then those
that do, so reconstruction can read the base's first-step state. Other importable subclasses stay
by reference. For other objects, the probe follows reducer arguments, including deeper subclasses'
bases. The coordinator's pickler and standard-library pools keep their existing precedence and
file policy.

An explicit `ModuleType` reducer works on a real `CustomizablePickler`, but its reducer-map key
cannot cross the unchanged default standard-library `spawn` transport because `builtins.module`
is absent.

Joblib's array reducers still choose memmapping: an array's `nbytes` must be strictly greater
than `max_nbytes`, and `max_nbytes=None` disables automatic memmapping. The explicit
multiprocessing backend keeps the call's `max_nbytes` and `temp_folder` settings, including when
Pivot's surrounding context selects loky with memmapping disabled. Invalid registered reducers,
serialization, task and memmap-storage errors propagate; Pivot does not retry them on another
backend or send the original value when its registered reducer fails.
