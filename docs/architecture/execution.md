# Execution Model

Pivot uses a parallel execution model with warm worker pools for maximum performance.

## Execution Flow

```
┌──────────────┐
│ pivot repro  │
└──────┬───────┘
       │
       ▼
┌──────────────────┐
│  Engine          │  ← Central coordinator
│  (run)           │
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│  Build Bipartite │
│  Graph           │
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│  Check           │
│  Fingerprints    │
│  vs Lock Files   │
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│  Engine          │
│  Orchestration   │──────────────┐
└──────┬───────────┘              │
       │                          │
       ▼                          ▼
┌──────────────┐          ┌──────────────┐
│  Worker 1    │          │  Worker N    │
│  (Process)   │   ...    │  (Process)   │
└──────┬───────┘          └──────┬───────┘
       │                          │
       ▼                          ▼
┌──────────────────────────────────────────┐
│  Per-Stage Lock Files                    │
│  (Parallel writes, no contention)        │
└──────────────────────────────────────────┘
```

## Engine Orchestration

The Engine uses event-driven orchestration for maximum parallelism:

1. **Stage States** - Each stage has its own state (PENDING → READY → PREPARING → WAITING_ON_LOCK → RUNNING → COMPLETED)
2. **Scheduler** - `Scheduler` owns stage state, upstream/downstream sets, and resource permits
3. **Ready Queue** - Engine asks Scheduler for eligible stages
4. **Event Emission** - StageStarted/StageCompleted events to sinks

As stages complete, their downstream stages become ready. The Engine handles both batch (`exit_on_completion=True`) and continuous (`exit_on_completion=False`) execution through the same orchestration code.

## Stage Execution States

Stages have individual states tracked by the Engine:

```python
class StageExecutionState(IntEnum):
    PENDING = 0      # Not yet considered
    BLOCKED = 1      # Upstream failed
    READY = 2        # Can run, waiting for worker
    PREPARING = 3    # Engine clearing outputs
    WAITING_ON_LOCK = 4  # Worker waiting for artifact locks
    RUNNING = 5      # Stage function executing
    COMPLETED = 6    # Terminal
```

The IntEnum allows ordered comparisons (e.g., `state >= PREPARING` means execution has begun).

### State Transitions

```
PENDING ──(deps complete)──▶ READY ──(worker available)──▶ PREPARING ──▶ WAITING_ON_LOCK ──▶ RUNNING ──▶ COMPLETED
    │                                                           │
    └──(upstream failed)──▶ BLOCKED                             └──(failed)──▶ COMPLETED
```

### Output Filtering by State

During watch mode, the Engine filters filesystem events based on stage state:

- **PREPARING**: Silence events for this stage's outputs (Engine is preparing them)
- **WAITING_ON_LOCK**: Defer events while worker waits on artifact locks
- **RUNNING**: Defer events for outputs (collect, don't act yet)
- **COMPLETED**: Process deferred events, compare output hashes, trigger downstream

## Worker Pool

Pivot uses `loky.get_reusable_executor()`, which starts each worker with loky's own `loky` start
method, a fresh interpreter as with `spawn`. `WorkerPool` owns workers and the manager process
for the Engine lifetime. Each run gets its own manager-backed output queue and drain shutdown
event, so logs cannot cross run boundaries. A manager that cannot be reached when a run starts
(it died, or its socket was removed) is replaced then.

### Why ProcessPoolExecutor?

- **True parallelism** - Not limited by Python's GIL
- **Isolation** - Each stage runs in its own process
- **Memory efficiency** - Workers can be recycled

### Why Spawn?

- **Safety** - Avoids fork() issues with threads (Python 3.13+ deprecates fork in multithreaded contexts)
- **Compatibility** - Works on macOS and Linux
- **Clean state** - Each worker starts fresh without inherited state
- **Stage pools** - Inside a worker the default start method is `spawn` (`core._init_worker`),
  so a stage's default-context pool starts fresh interpreters, and the children of its `spawn`
  and `forkserver` pools start: a loky worker starts with `loky` as its default, which such a
  child, never having imported loky, cannot set
- **Stage code by value** - A stage's pool sends by value the code the worker got by value
  (`core._forking_reducer_override`), and its children run that copy; a function or a class that
  a module the worker imported holds by its qualified name goes by name, and the child imports it
  from its file

Inside what goes by value, `ForkingPickler`'s own reducers still apply, so a `Queue` or a `Pipe`
that a nested process target captures passes its descriptors to the child, but for its reducer of a
`functools.partial`, which drops the attributes `functools.update_wrapper` sets; a module copy
that has a version goes by value even where `sys.modules` holds another module of its name; a text
file open for reading arrives as a copy whose unbounded `readline()` calls return the sender's
lines from its start and from where the sender had read to. `sys.stdin`, `sys.stdout` and
`sys.stderr` keep cloudpickle's handling, while any other file open for update is refused.

`TextIOWrapper` exposes no attribute for its `newline` argument. Pivot infers the copy's mode
from how the sender splits its text. Some text, such as a file with only CRLF line endings,
does not distinguish modes. A later bounded `read(n)` or `readline(n)` that ends between CR
and LF can then make the copy's next `readline()` split differently from the sender's.
Unbounded `readline()` sequences still match.

### Bound methods

Pivot's bound-method reducer (`core._reduce_bound_method`) uses `getattr(owner, name)` only
when the worker can reconstruct that binding before the receiver's state loads. Otherwise it
sends `types.MethodType(func, owner)`, preserving the original function, receiver and aliases
within the pickle. The same reducer handles coordinator tasks, results and bound methods inside
code that `core._JobPickler` sends by value to a stage's process pool (unless a joblib queue
registers its own bound-method reducer). It does not change `ForkingPickler`'s top-level
bound-method dispatch.
The shared dictionary check and referenced binding proof require exact-string method names,
callable type names and namespace keys before comparison.

Every instance receiver must have no dictionary entry under the method's name. Pivot reads the
real dictionary through a native descriptor, even when a property hides it. A present entry,
including a false value or the bound method itself, requires `MethodType`: loading by name could
return that value, or ask for state that the worker has not rebuilt yet. A missing native
descriptor proves absence only when the native `type.__dictoffset__` is zero. A nonzero offset
with no applicable native descriptor requires `MethodType`. A native read that raises
`AttributeError` or returns an object whose actual type is neither `dict` nor a subclass also
requires `MethodType`: its storage is opaque. Pivot accepts real dictionary subclasses but uses
native iteration and membership to bypass their hooks. Before this dictionary check makes keyed
lookups, native iteration checks that every class-namespace and instance-dictionary key is an
exact `str`, so a colliding key's equality cannot run.

For a referenced receiver class, Pivot proves the binding without calling custom getters.
The first `__getattribute__` entry in the receiver type's native MRO must be
`object.__getattribute__` for an instance or `type.__getattribute__` for a class; an explicit
native-getter alias is valid. Pivot then reads class namespaces in MRO order, verifying
exact-string keys in each class, metaclass and descriptor namespace before keyed membership.
For a class receiver, a metaclass data descriptor takes precedence; otherwise the class's first
entry wins, then the metaclass's first entry if the class has none. Descriptor flags come from
the descriptor type's native MRO, without reading the descriptor's attributes.

An exact plain Python function, an exact `classmethod`, or a raw Cython function can prove the
binding, with function identity and the receiver that native lookup would bind. A plain Python
function in a class's own namespace does not prove a method manually bound to that class, and a
classmethod does not prove a method bound to an instance. A metaclass-only Python function binds
its class receiver, while a metaclass-only classmethod binds the metaclass instead.

For a raw Cython entry, its exact type must be named `cython_function_or_method` or
`fused_cython_function` and hold its own native `__get__` wrapper. A name alone, a borrowed slot or
a subclass does not prove native binding. Pivot calls that wrapper with the arguments of normal
lookup: `(owner, type(owner))` for an entry in an instance's class MRO or a class's metaclass MRO,
and `(None, owner)` for an entry in a class receiver's own MRO. The result must be an exact
`types.MethodType` with the identical function and receiver. This is the proof's only invocation
of a candidate binding descriptor; native descriptors also read metadata and storage. Properties,
custom descriptors, descriptor subclasses, raw bound methods, static methods, missing entries and
mismatches use `MethodType`. The proof runs no receiver hook and compares no methods for equality.

For a receiver class sent by value, two reconstruction checks apply: the first MRO class
defining the name must be sent by reference, and `getattr(super(owner_class, owner), name)`
must give the same method. A class sent by value loads empty and receives its attributes last;
its own pydantic validator can be needed before that, as can a method of a base whose dictionary
reaches a subclass. The native instance-dictionary condition also applies to this branch.

Ordinary `pandas.Timestamp.now` and `fromordinal` keep `getattr`: their exact classmethod
descriptors wrap the same functions. Unchanged inherited versions on a by-value subclass keep it
too, since `Timestamp`, sent by reference, defines the name and `super` gives the same method.
Stock Cython instance methods such as `pandas.NaT.floor` and
`pandas.offsets.BusinessHour().rollforward` also keep `getattr`: their class entries are the
methods' own functions, and native Cython binding gives the same receiver and function.

Pickle finds these Cython functions only through the class. The accepted boundary is a Cython
function behind a descriptor other than classmethod, or under a custom getter. If the proof
fails, Pivot uses `MethodType`; serialization can then raise `exceptions.UnsendableValueError`
in the coordinator before any worker runs. A raw Cython function manually bound to its own class
also uses `MethodType` when native lookup leaves it unbound. For
`types.MethodType(type(pandas.NaT).__dict__["floor"], type(pandas.NaT))`, the coordinator refuses
the raw function with `UnsendableValueError`; Pivot adds no raw Cython-function serializer.
This refusal is safer than risking a wrong attribute at load. The metadata reads of
`core._sent_by_value` can run metaclass code; the binding proof reads no receiver hook.

### Joblib backends inside a stage

Joblib is optional. Pivot runs a stage under joblib's threading backend by default; a stage can
select another backend.
See [Joblib backends inside a stage](joblib.md) for backend selection, task and result
serialization, queue reducer precedence and memmapping.

### Module globals in a stage's pool

In the worker, a module that the coordinator sends by value and the functions of it that a stage
reaches load on one dictionary (`core.Pickler`), a module made at run time (`types.ModuleType`)
included: a value the stage sets on the module object is the one the module's functions read as
their globals, and a global that one of those functions sets is the one the module object holds.
The worker loads them again with each stage, so a value one stage sets on them reaches no later
stage.

A function sent by value carries cloudpickle's selected globals plus module values read by
class bodies and annotation scopes nested in it (`core._globals_sent`). Except for builtin
names below, a class-local binding avoids sending the same-named module value only when it is
definitely bound when the read can occur. Generic method annotations read when the method is
defined; lazy type aliases read when forced.

A class statement with no bases and no keywords builds as `__build_class__(body, name)`. Its
namespace is an exact dict, whose name operations run no code, also with a decorator or closure.
A bare generic class `class Cap[T]:` is such a statement too: its build call adds only the
compiler's `.generic_base`, a `typing.Generic[...]` whose metaclass is `type`, within the bound on
run-time replacements stated below. Other statements (bases, keywords or `*`/`**` arguments, on a
generic class too), and an unidentified build call, may use a metaclass's `__prepare__`
namespace. Pivot then counts `LOAD_NAME`,
`STORE_NAME`, `DELETE_NAME`, `SETUP_ANNOTATIONS` and `LOAD_FROM_DICT_OR_DEREF` as points where
other code can force a lazy alias, using the bindings before each instruction. Pivot reads only
code to decide this; it never evaluates bases or metaclasses.

In a plain statement, one with no bases and no keywords or a bare generic class, these
class-body shapes run no code either, so they are no points where a lazy alias can be forced:
list displays (`BUILD_LIST`, `LIST_APPEND`, and `LIST_EXTEND` only of the compiler's constant
tuple with no jump to it), dict displays with constant keys (`BUILD_CONST_KEY_MAP`), the join of
an f-string (`BUILD_STRING`; formatting each field calls its `__format__` and is a point),
keyword-only defaults, and the store of an annotated attribute into the body's own
`__annotations__` (`STORE_SUBSCR`). That store stays code-free only while three conditions hold
(`core._compiler_owned_annotations`): the body never binds or deletes `__annotations__`; it loads
it only for annotation stores with a constant string key; and no annotation scope of the body
names it, nor does any scope of the body (an annotation scope, a function, a nested class body or
the body itself) read `__classdict__`, which holds the class namespace, other than as the
compiler does: to build a closure, to store `__classdictcell__`, to set the cell up, and to look
up one name other than `__classdict__` and `__annotations__` for an annotation scope. Any other
use, such as `__annotations__[key] = 0`, `type B = __annotations__`, `type B = __classdict__` or a
method that returns `__classdict__`, makes every annotation store a point, since a key put into
`__annotations__` that way can compare by user code. A one-key dict display such as `{"k": 1}`
compiles to `BUILD_MAP`, which hashes its keys, and stays a point, as does every instruction Pivot
does not know to be code-free.

A class statement can also end by an exception it does not handle, and the stage can then force
a lazy alias that escaped, such as one the body appended to a list, against the namespace as the
raise left it. So in a plain statement Pivot also counts as such points a `del` of a name not
definitely bound, and a read of a name not definitely bound that the `builtins` module lacks
when the stage is pickled. That the function's globals hold the name when the stage is pickled
proves nothing, since the stage can delete the global before the class statement runs.
`SETUP_ANNOTATIONS` binds `__annotations__`, so an annotated attribute's load of it is no such
point. Builtins added or removed at run time, and a closure read of an unbound enclosing
variable, add no point; the rule for such excluded events follows below.

Body bindings remain the proof in either kind of statement. Pivot does not follow namespace
changes by mappings, metaclasses, hooks, `locals()` or `exec`, or changes after the statement.
With unsafe fingerprinting enabled so the captured lock reaches serialization, this stage is
refused with `exceptions.UnsendableValueError` naming `LIMIT`:

```python
import threading

LIMIT = threading.Lock()


def stage():
    class Cap:
        type A = LIMIT

    Cap.LIMIT = 3
    return Cap.A.__value__
```

Plain Python returns `3` here, but Pivot selects the module lock because
the class statement never binds `LIMIT`. A name only `__prepare__` seeds likewise counts as a
module read. Binding the name in the class body avoids both refusals; in this example, put
`LIMIT = 3` before `type A = LIMIT`.

Three other shapes send the module value although the class body binds the name:

- In a statement with bases or keywords, generic or not, a lazy scope created before the body
  binds its name sends the module value. If that value is unsendable, bind the name before the
  lazy scope.
- A module global whose name the `builtins` module holds when the stage is pickled is sent
  whenever a class scope reads it, whatever the body binds. If it is unsendable, rename the module
  global, or the class binding and its reads, to a non-colliding name.
- Pivot proves a binding by definite assignment, which follows no correlation between conditions
  (`if flag: LIMIT = 3`, then `if flag: size = LIMIT`) and no binding made only inside a loop,
  and it counts every instruction it does not know to be code-free as a point where a lazy alias
  can be forced. A possible read or point without a proven class binding sends the module value.
  If that value is unsendable, bind the name unconditionally before the read or the lazy alias,
  or rename the class binding and its reads to a name no module global has.

All these refusals are contextual `UnsendableValueError`s naming the module value: accepted
compatibility costs, not corrected failures. They permit no stale value, placeholder or broader
refusal.
Absent module globals, including ordinary builtins, add nothing; module metadata already
supplied by cloudpickle is not sent twice.

A class binding remains live: rebinding `Cap.LIMIT` to `9` before forcing the alias makes it
read `9`. Deleting the binding, or a namespace dropping a body binding, keeps a loud `NameError`
where no other read or point selected that name and no builtin holds it; Pivot never drops a
selected global to produce that error. If a module global shares the lost binding's name with a
builtin held at pickling, the read uses the sent module value, never the builtin.

Some events add no point and select no name: builtins added or removed at run time, a closure
read of an unbound enclosing variable, finalizers and weakref callbacks, garbage collection,
other threads, signal handlers, trace/profile/monitoring hooks, and namespace changes that other
code makes through `__classdict__`, as through `locals()` or `exec`. Code that replaces or
changes at run time `__build_class__`, or a `typing` object or attribute that a bare generic
class's build runs, is not modelled either: what a type-parameter intrinsic calls, such as
`typing._GenericAlias`, and the `__mro_entries__` that `__build_class__` calls on the compiler's
`.generic_base`. No other run-time replacement is excluded.
The function still carries one set of sent globals, the union of the names every other read and
point selected. A lazy alias such an event forces looks a name up as Python does: in the class
namespace, then in those sent globals, then in the worker's builtins. It finds a module value
another rule selected, or a builtin the stage added at run time, and otherwise raises
`NameError`.

These are serialization rules, not broader acceptance of captured values by fingerprinting.
The stage pickle is no part of a fingerprint or cache key.

Each `spawn` or `forkserver` child of a stage's pool keeps one namespace per version of a module
whose copies the worker holds with the coordinator's record of it (`core._MODULES`): a function
sent by value loads into it and a module object sent by value loads as its module, so a pool's
initializer and per-child state in module globals work as in a plain `multiprocessing` program;
without a record each load gets its own. A `fork` child differs (below). In the worker, a
version's namespace is the job's own for the length of the job (`core.execute_stage_as_job`, as
which the `core.StageCall` the engine submits for each stage loads there): what a pool returns
loads into the globals the stage's own code of that module runs in, found in the stage info the
coordinator sent (`core._code_reached`: through functions, module copies, classes sent by value and
their instances, bound methods, static and class methods and properties, partials, and dict,
list, tuple, set, frozenset and `collections.deque` containers and their subclasses).
The search reads container elements through base implementations, including dict keys and
values, a function's defaults, keyword defaults, attributes, globals and closure, and a class's
namespace and bases, without invoking a subclass's iteration methods, readers or truth tests. It
reads a class's namespace and bases through `type`'s own descriptors and records each class by
its id, so a metaclass's `__getattribute__` and `__hash__` do not run for them. This includes
`OrderedDict`, `defaultdict` and list/dict subclasses. By-value container subclasses also retain
instance-state traversal.
The returned code and an instance the stage built read the stage's current module values.
Where the search finds no namespace or module of a version, the job makes one. Its end drops
the namespaces and modules it found or made. Outside a job, each versioned function or module
the worker loads gets a new namespace or module, which the worker keeps nowhere.
Job code held only in the elements of another container family, such as `array` or a library
container that subclasses none of those six types, is not found through its elements.
A module-level captured value of such a type requires unsafe fingerprinting
(`PIVOT_UNSAFE_FINGERPRINTING=1`). Code held only by an object of a class sent by reference
(a `SimpleNamespace`, a `functools.cache` wrapper), or only in the `__dict__` of an instance
whose classes keep no C descriptor for it, is also not found. Examples of the latter are a class
that defines `__dict__` itself without a base descriptor, or a class whose only base is
`asyncio.Future`.
A class sent by value gets the sender's class attributes on each load, undoing a task's change
to one.

For standard-library pools, the override sorts an object by `type(obj)`, never by its
`__class__`, and hashes no type itself: it tells the types it sends with cloudpickle apart by
their ids, so `ForkingPickler` hashes a nonintercepted object's type once, as without the override.
The joblib path likewise leaves nonintercepted types to its C-pickler table without an extra
lookup, both outside and inside by-value code. Pivot reads the
dictionary of each module it keeps for a version, makes for a job or sends through `ModuleType`'s
own `__dict__` descriptor, since a task can change a kept module's class. Code of what a stage
hands over still runs in these places: the pickle of what goes by value, which runs the reducers
of what it reaches, as cloudpickle's does, and reads the `__qualname__`, then the `__module__`, of
an object that is no function, class or module by its own type, through the object's own
attribute lookup (`core._function_metadata`, see the next section); the text-file rule above,
which reads a file's `mode` and `name`; the error that names an object whose pickle by value
failed; and two reads that Pivot accepts as a limit, although plain `ForkingPickler` or plain
Python can succeed where they fail.
To decide whether a function, a class or a `TypeVar` goes by value, in the override, and for a
class or an instance's class in the search, `core._sent_by_value` reads its `__module__` and its
`__qualname__` or `__name__`, a class's through its metaclass, and calls the methods of the
strings it reads (`==`, `hash`, `split`), as cloudpickle does, where plain pickling reads only a
class's `__module__` and `__qualname__`; it tells a `TypeVar` by its type alone (`core._of_type`).
A lookup of `__name__`, `__dict__` or `__slots__` in a dictionary a stage handed over (a
function's globals, a class's namespace) compares a stored key of the same hash by that key's own
`__eq__`.

A `fork` child copies the worker, its job (`core._job`) included, and never runs the job's end,
so for its life what it loads goes into that job's namespaces and modules, not into ones of its
own, and those hold a module copy and its functions on one dictionary, as the worker loaded them.
Its pool's initializer runs as copied from the worker, not loaded, so a global it sets with
`global` or through a module object, in a module the worker holds with the coordinator's record,
reaches the tasks that read it, as a global of that module's functions or through the module
object.

Two limits remain, in the worker and in a pool's child of each start method, which Pivot accepts
and leaves as they are:

1. A module without the coordinator's record, such as one made at run time, has no version. In
   a pool's `spawn`, `forkserver` or `fork` child, each load of one of its functions gets a
   namespace of its own, also where one message sends a function and its module as two objects
   (a task and its argument). So an initializer's write to such a module does not reach a task
   that is a function of it. A function and its module that one sent object reaches still load on
   one dictionary. In the worker, such a module and the functions of it that the coordinator sends
   load on one (above), but a function of it that a pool returns to the worker gets a namespace of
   its own, as in a pool's child.
2. A function that pickles by reference, such as a `functools.cache` or `functools.lru_cache`
   wrapper of a project module's function, goes by its module's name and its qualified name. It
   reads the module object that the worker imports from the module's file, not the copy sent by
   value, so a value the stage sets on that copy does not reach it.

### Library wrappers and values Pivot cannot send

The coordinator pickles each stage's call with `core.Pickler`, which sorts what it pickles by the
object's own type (`type(obj)`), never by the `__class__` the object reports. cloudpickle's own
hook takes an object for a function by `isinstance`, which reads that `__class__`, and a `wrapt`
wrapper reports there the class of the function it wraps. A class or a module by its own type
goes as cloudpickle sends it, with Pivot's changes for one sent by value (`core.Pickler`; a class
through `core._cloudpickle_class_reduce`). `core._reduce_other_object` decides for every other
object that reaches the hook (`reducer_override`) of `core.Pickler` or of `core._SubclassProbe`,
which pickles a class's state to find its subclasses. A function by its own type goes there as
cloudpickle sends it, as does a module of a subclass of `ModuleType`; any other object goes:

- **By reference.** An object that advertises a module and a qualified name as a function does
  (each a non-empty string, normalized to `str` through `str`'s own implementation, so a
  subclass's methods never run) goes by reference, whatever its own type, where the worker can
  import it by them as the same object: the qualified name names no function's local, neither
  the module nor a package of it is registered for pickling by value, and the module holds the
  object itself under that dotted name. The worker imports the module and reads each part of the
  name (`core._load_reference`). So a function of an installed library behind a `wrapt` decorator
  runs as in plain Python however the stage holds it: as a global, under another name, as a
  default, a closure variable or a partial's function, in a class's namespace, or, under
  `PIVOT_UNSAFE_FINGERPRINTING=1`, in a list (default fingerprinting refuses a list global that a
  stage reads). So does a wrapped static method that the stage reads by its dotted name
  (`Holder.static_square`), where each read of it on the class gives the same object.
- **By its own type, or refused.** Any other object that advertises such a name, and any value
  that a function the coordinator sends by value reads directly, as a global, a positional or
  keyword-only default, or a closure variable, goes with its own reduction: the pickler's dispatch
  table entry for the type, else the object's `__reduce_ex__`, else its `__reduce__` where the
  `__reduce_ex__` lookup raises `AttributeError`. A present value of `None` is called, not treated
  as absent; any other lookup error propagates. Pivot then makes every check the C pickler makes
  of that reduction (`core._prepared_reduction`), without pickling its parts or consuming its
  listitems or dictitems iterators: its shape (a string, or a tuple of 2 to 6 items whose first
  is callable, whose second is a tuple, whose fourth and fifth are iterators or None and whose
  sixth is callable or None), and the checks that read metadata, each read once: for a string,
  the module the object's `__module__` names and the global there, which must be the object
  itself, with the extension code and the name encoding of the pickle's protocol; for a tuple,
  the constructor's `__name__`, and the object's `__class__` for `copyreg.__newobj__`. So an
  object whose own code answers those reads goes as pickle sends it. For a module sent whole,
  Pivot takes the reads of each of its
  functions, and of each plain, static and class method and property accessor of its classes,
  before any of its attributes, so the order of the module's definitions does not change the
  outcome. For a class sent by value, also one sent without its module, Pivot takes the reads of
  each of its functions, static and class methods and property accessors that goes by value
  itself before any entry of its dictionary, which cloudpickle sends in the order of the entries'
  names, so a lock that sorts before the static method whose default it is, as `LOCK` does
  before `use`, is refused too; a library's function that the class holds goes by reference, and
  what it captures is not read. Where that reduction and its checks succeed, the object loads as
  the reduction says (the form it goes in is below), with no second call to its reducer: a
  `functools.cache` wrapper of a project module's function goes by its name (the second limit
  above). Where either fails, the stage fails before anything of it runs, with one
  error, `exceptions.UnsendableValueError`, that names the binding through which the stage
  reaches the object (where it finds none, it says that a value the stage reads holds the
  object), the object's own qualified type, the module and qualified name it advertises, if any,
  and the fix, as in the example below. The type's names come from `type`'s own descriptors, not
  metaclass lookups. String subclasses use `str`'s own implementation. Only a string module
  other than `builtins` prefixes the type's qualified name. Absent or non-string module values
  omit the prefix and are never compared or formatted. Pivot never sends, in place of a wrapper
  it refuses, the function that the wrapper wraps. A submodule that
  the coordinator sends with the stage because the stage reads it through its package goes only
  where its trial pickle succeeds or refuses an object that advertises such a name: the trial
  keeps pickle's own error for a lock that one of the
  submodule's functions reads, which leaves the submodule out (see
  [Imports a Stage Makes While It Runs](fingerprinting.md#imports-a-stage-makes-while-it-runs)).
- **Pickle's error.** An object that no function sent by value reads directly, reached only inside
  another value (a lock in a list global, in a module sent whole that nothing in it reads, or in a
  class sent by value that no function it sends by value captures), keeps pickle's own error, which
  loky gives as `Could not pickle the task to send it to the workers.`

The direct global reads above include those of nested class bodies and annotation scopes that
`core._globals_sent` selects under the class-statement rules above, which read builtin names
when the stage is pickled.

The pickle can reach an unsendable value before a helper whose code reads it directly. If the
value's own reduction or one of its checks fails before a direct read is known, Pivot retains
that exact object and error. Only then, when the dump is certain to fail, it substitutes a
placeholder and continues the same serialization to collect later function bindings. The
subclass probe shares those bindings. Later failures cannot replace the first one, and that
object's reducer is never called again, including through the probe. If traversal finishes and
a function sent by value reads that object directly, Pivot raises the named refusal, caused by
the retained error. If traversal cannot finish, or finds no such read, Pivot raises that first
error with cloudpickle's outward contract: a `RecursionError` becomes
`PicklingError("Could not pickle object as excessively deep recursion required.")`, chained to
the original error; every other error stays unchanged. A failure while pickle saves what a
reduction holds (a part, an items iterator, the state) belongs to that part, never to the object
whose reduction holds it. An existing contextual `UnsendableValueError` keeps its message and
cause, even when that cause is a `RecursionError`. With no retained failure or contextual refusal,
excessive recursion while sending a stage task raises `UnsendableValueError`: `Pivot cannot send a
value the stage carries to the worker: it is nested too deep to pickle`. Automatic GC is paused
for that task's dump. Other pickles and errors keep their outcomes. Pivot never starts a second
serialization for diagnosis: neither successful nor failed reducers are replayed.

`core.Pickler.__init__` interprets an explicit protocol once with `operator.index`, as the C
constructor does, before passing it to cloudpickle. The C constructor still validates it and
selects the protocol; Pivot normalizes negative aliases to `pickle.HIGHEST_PROTOCOL` for its
own reductions. The object's `__reduce_ex__` and the reduction's header checks use that same
protocol, including for an `int` subclass whose `__int__` returns a different number. `None`
keeps cloudpickle's default.

Once a reduction and its checks succeed, Pivot gives the C pickler a form of it that needs none
of those reads again: a private loader of `core` with the reduction's own parts, items
iterators, state and state setter, which pickle saves as it saves them from the reduction, in
the same order. In the worker, each loader builds the object with pickle's own C unpickler,
which runs one fixed program of `core` over the parts the load has made already
(`core._TrustedLoad`): REDUCE for a call, NEWOBJ for `copyreg.__newobj__`, NEWOBJ_EX for
`copyreg.__newobj_ex__` from protocol 4, STACK_GLOBAL for a global under the pickle's protocol,
and `copyreg`'s registry for an extension code. So the object loads as from pickle's own
pickle: a `tuple` subclass of arguments is passed as it is, never iterated, and a class is
built through its own allocator, with no read of `__new__` through its metaclass. Only Pivot
loads these pickles, in a worker or in a stage's pool's child; the stage's arguments, the
worker's entry (`core.execute_stage_as_job`), `core.StageCall` and the engine's events are
unchanged.

For `W = wlib.runtime()`, a wrapper of `wlib.plain_square` that a library `wlib` makes at run
time, which a stage reads as a global, the stage fails with:

```text
Pivot cannot send 'W' to the worker: it is a FunctionWrapper standing for wlib.plain_square, which the worker cannot import as the same object and which its own type cannot pickle. Make it inside the stage's code.
```

So is a `wrapt` wrapper of a function of the project, whose modules go by value; the new bound
wrapper that each read gives of a `wrapt` decorator applied over `@staticmethod`, held as a global
(`sq = wlib.ReboundHolder.static_square`); and, under `PIVOT_UNSAFE_FINGERPRINTING=1`, a
`threading.Lock` that the stage reads as a global, or that a static method of a class the stage
reads captures as its default, named through the class (`'Holder.LOCK'`). Making the object
inside the stage's code, which runs in the worker, sends nothing of it: a stage whose body calls
`ReboundHolder.static_square(3)` runs as in plain Python.

A stage's process pools pickle what goes by value with `core._JobPickler`, a subclass of
`core.Pickler`: an object that advertises a module and a qualified name goes as above, but a
value read directly keeps pickle's own error, without continuing past it. The submodule trial's
`core._ModuleTrialPickler` also keeps that error and never continues a failed dump.

loky pickles each call in its feeder thread, and where that pickle raises, it fails the call's
future with its own `PicklingError`, `Could not pickle the task to send it to the workers.`, whose
cause holds the refusal only as formatted traceback text. So the engine submits for each stage a
new `core.StageCall` with the arguments `core.execute_stage_as_job` takes. Its pickle is a
reference that loads as `execute_stage_as_job` in the worker, so its `refusal` slot never leaves
the coordinator. While the feeder pickles the call, `core.Pickler.dump` finds that `StageCall` in
loky's queued call (`_CallItem.fn`) and records in it the message of the first refusal. Once the
future fails, the engine takes the stage's error from `StageCall.refusal_for`: the recorded
refusal where there is one and the future's error is a `pickle.PicklingError`, else the future's
own error. The stage fails with that error as any stage whose call fails does: one log line names
the stage and the refusal, its reason (the `stage_complete` event's under `--json`) is the
refusal's line, its dependents are blocked, and the run's error mode decides whether other stages
start.

### Waiting for a stage's pools and children

Right after the stage function returns or raises, and before Pivot reads or writes its outputs,
the worker waits for process-pool work and child processes (`worker._wait_for_stage_pools`).
The wait runs inside the job while `_stop.stage_running` is still true, so Ctrl-C or SIGTERM
interrupts it with `WorkerTerminated`. An already-stopped stage skips the wait and unwinds
immediately. The wait never exits the worker on its own.

- For `concurrent.futures.ProcessPoolExecutor` and `loky.ProcessPoolExecutor`, the worker wakes
  and joins the manager thread of an executor shut down with `wait=False`, or one that no object
  holds. It waits on none of that executor's futures, so `cancel_futures=True` does not leave
  the wait stuck on a cancelled task.
- An open executor finishes its pending futures and stays open for the next job. Cancelled
  futures count as finished; the wait uses done callbacks, not `concurrent.futures.wait()`,
  which never returns for a future left in `CANCELLED`. A future's result can be available while
  its callbacks still run on the manager thread. Once no unfinished futures remain, the worker
  wakes the executor's `_ThreadWakeup` and waits for the manager to clear its pipe on returning
  to its wait for results. It then rechecks shutdown, pending futures and the executor's
  submission count, so callbacks and work they submit finish before the job ends. It never sets
  `_global_shutdown`, which would make every later `submit()` fail.
- An open `multiprocessing.Pool`, subclasses such as `joblib.pool.MemmappingPool` included,
  finishes its pending `apply_async`, `map_async` and `imap` work and stays open. A closed
  pool is joined. The worker finds pools through their `_terminate_pool` finalizers but never
  runs any finalizer: a pool's finalizer would abort pending tasks.
- Of the processes in `multiprocessing.active_children()`, the worker joins each non-daemon
  child and terminates then joins each daemon child that no open executor, open pool or manager
  owns. Open pools and executors retain their workers, and managers retain their servers.
  The worker reads candidate children before their owners. It snapshots an executor's workers
  under its worker-spawn lock (`shutdown_lock` in CPython, `processes_management_lock` in loky),
  and waits for an open pool's worker handler to append any replacements it has started.
  While waiting for an unowned child's exit, `_join_unowned` stops waiting once `child.exitcode`
  is set or its sentinel is ready, so a grandchild holding the sentinel pipe open does not hold
  the wait unless another reaper collected the child (then `Popen.poll()` returns `None` on
  `ECHILD`, only the sentinel ends the wait, and a grandchild holding it open holds the wait).
  It rechecks ownership and leaves a child that has become owned alone. Each unowned child
  is joined only once per job-end wait, even if another reaper collected it and
  `multiprocessing` still lists it as active.
  The sweep leaves every `LokyProcess` alone, of `loky` or of joblib's copy: both copies register
  the `loky` start method, and joblib's workers carry the class of whichever registration stands.
  It also leaves alone the workers that an open executor's manager thread holds in `processes`,
  so an open `loky` executor on the `spawn` context keeps its `SpawnProcess` workers. A shut-down
  `loky` executor's workers are joined through its manager thread.

Within the four limits below, and unless the stage was stopped, results load before the job
ends, not during the next stage. The worker repeats the checks after a pass that waited for
work or changed the live executors or their submission counts, since a callback can submit to
an executor checked earlier or create another. With no pools or children it returns after one pass.
The records it reads are private to CPython 3.13 and loky below 3.8;
`test_job_end_wait_process_executor_private_records_match_cpython_and_loky`,
`test_job_end_wait_process_pool_private_records_match_cpython` and
`test_job_end_wait_process_manager_private_records_match_cpython` check their form on live
executors, pools and managers.
Pivot has no stage timeout: work that never finishes holds its stage until Ctrl-C or the
coordinator stops the worker.

This wait has four limits:

1. A thread that outlives its stage (`threading.Thread`, a `ThreadPoolExecutor` or a timer),
   including what it later loads from a pipe, queue, manager proxy or subprocess output.
2. Module state in the children of a pool that stays open across jobs. Those children keep
   their module globals from one job to the next.
3. A message a child left in a queue, pipe or connection that outlives the job. If the next
   job reads it, its values fill names that job's namespace does not yet hold. Fingerprinting
   refuses a project's module-level channel unless `PIVOT_UNSAFE_FINGERPRINTING=1`; a library
   can still keep such a channel.
4. Loky processes outside a `loky` executor that the stage shut down. That is a task still
   pending in an executor of joblib's own copy of loky (`joblib.externals.loky`, joblib's `loky`
   backend under `PIVOT_NESTED_PARALLELISM=processes`), whose records Pivot does not read, since
   joblib is not a Pivot dependency and bounds no version of the copy it vendors; and a
   `LokyProcess` that the stage started itself, outside any executor or pool, through
   `multiprocessing.get_context("loky")` or loky's backend, which the sweep leaves alone with
   every other `LokyProcess`.

### Pool Size

`get_width()` gives the Engine an upper bound from the run's stage graph, capped by
`core.max_workers`. It limits admission and the workers that the run's first submission starts.

The worker pool starts processes when the run submits work. The run's first submission starts
the run's resource width: the most of its stages that one replayed schedule runs at once,
within resource capacities (`Scheduler.resource_width`). The width counts every stage of the
run, including stages that are cached or skipped later. A `local_grade: 2` limit therefore
starts at most two workers for an otherwise-wide grade wave, and a chain starts one. The replay
has a step budget: 10,000 steps plus 8 per stage, dependency and requested resource. Below it
the width is exact. A run that needs more starts `get_width()`'s pool size, the most workers it
may hold at once. Random runs of 400 or more stages whose stages each ask for several small
resources can need more. After the first submission, a dispatch starts a worker when an admitted
stage finds every live worker busy, or for the scheduler-admissible direct consumer wave of the
parent it dispatches. For a parent that runs past half the one-shot idle timeout, the pool pings
idle workers pre-started for that wave. The ping restarts the worker’s idle clock without
blocking it on the parent. When the parent resolves, pings stop and those workers become
ordinary idle workers. A run whose stages all skip in the coordinator starts no workers.

A submission sizes the pool from the stage work loky still holds: every record of its
`_pending_work_items` except those of keep-alive pings, which `core.submit` tells apart by their
callable (`_WorkItem.fn is core.keepalive_ping`), never by its name or by a count the pool keeps.
A ping's record counts zero for as long as loky holds it, also once the pool has dropped the
ping's future: at a consumer release, when the pool stops every ping at a run's end, and in the
next run. A cancelled stage record still counts until loky removes it. A loky upgrade must
recheck that `_WorkItem.fn` holds the submitted callable itself.

For a one-shot Engine, an idle worker exits after the 10-second idle timeout, or occasionally
after a second one, when loky's worker loses its process-lock race. The timeout is 116 times the
largest coordinator handoff gap of five 100-stage pandas/NumPy chains, 70.959 to 86.164 ms,
measured at `3f72f1f2` on a 32-CPU cloud machine, while remaining short compared with
remote-stage waits. A persistent watch, serve or TUI Engine keeps idle workers alive between its
runs for a warm next run.

### Textual Startup

Before Textual captures `sys.stderr`, Pivot starts loky's and `multiprocessing`'s resource
trackers. Textual's captured stream has no valid file descriptor, and those tracker launchers
need one. Workers can start after the TUI begins and use the already-running trackers.

### Warm Workers

Workers stay alive across runs in one long-lived Engine, so imports from earlier stages remain
available. Before a later run reuses workers, Pivot replaces them if a user-code module they
imported changed; a module loaded from a zip archive changes with its archive. A watch-mode code
reload starts the reloaded run's width of fresh workers together, so that run starts its stages at
once.

The executor's `pivot.executor.admission` check refuses a top-level project or working-directory
module only when a child would select it instead of a library module. When those folders and a
library share a top-level name, Pivot measures each kind of child's imports in a new interpreter
before starting the real children. For each measured name, a probe reports the selected spec's
origin and whether it is a project candidate, a canonical alias or a library module, before any
clean substitution. A non-alias candidate counts once the probe starts loading its clean
substitute. The first candidate record for a name stays the winner for that phase, even if the
load fails and an optional-import handler, a startup library or a required loader catches the
exception. A later caught retry that selects another candidate does not replace that record.
A spec-only query, such as `importlib.util.find_spec`, starts no load and records no winner.

Selection metadata is associated with the returned spec object, with the loader and the name it
was selected for. The probe records a candidate when a loading entry of its clean spec's loader
starts: `create_module`, `exec_module` or the legacy `load_module`, called by the import system or
by other code, in a custom loader's override as in the standard implementations. It also records
it when CPython's `_load_unlocked` starts with that selected spec, and when `module_from_spec`
does so for a loader with no statically observable Python `create_module`. These two record points
match the spec object's identity and keep its name from selection, even if `spec.name` changes;
another spec is another load. The probe observes the Python code of those functions and methods
with local `sys.monitoring` `PY_START` events, under a free tool id, and enables no other event.
Calls through a saved bound method or a saved `module_from_spec` are observed too.
Registration reads class namespaces and MROs through built-in descriptors and inspects each
namespace's keys by native iteration before any keyed lookup. It runs no custom attribute hook,
`__dict__` property, metaclass property, dictionary-subclass hook or key equality. A binding whose
resolution needs a namespace with a key that is not an exact `str`, or an instance dictionary that
no built-in descriptor reads, is outside observation, even when the entry is an ordinary Python
function. After ruling out an unknown getter and checking every needed namespace, a built-in
attribute lookup binds the entry, preserving Python methods held in data slots or on a metaclass.
A data slot read through its built-in descriptor does not read the instance dictionary and stays
observed. An opaque non-data getter is bypassed only when a built-in dictionary descriptor exposes
a readable instance override; an inaccessible dictionary is not treated as empty.
`module_from_spec` still records a selected spec whose loader has no observable `create_module`.
The loader object, its class and its state stay unchanged, and each call runs with its own
arguments, result, cache writes and exceptions. So a caught failure keeps its candidate when an
extension module's creation fails, when a module object that already exists is executed, and when
a required loader loads the module itself. The probe sees `_load_unlocked`, `module_from_spec` for
a loader with no observable Python `create_module`, and Python-function loading entries whose
bindings resolve within that storage rule. A direct call that bypasses all three to another kind
of entry (such as a `functools.partial`, callable object, or C method), a C-to-C call, an opaque
getter, an entry whose binding needs unsafe or inaccessible dictionary storage, or a change of a
loader attribute after selection is outside it. Such a load behaves as it would without the check.
One loader object that serves both a name's clean candidate and a library spec of that name (such
as a ZIP archive's `zipimporter`) must be allowed to run its own entry on the library spec, and a
call carrying that library spec therefore reads the same in the probe whichever spec's loader
attribute the caller used, so a direct call through the candidate spec's loader cannot be told
apart and is not refused.
A namespace package's spec from the path finder has no loader: an import statement records it when
`_load_unlocked` starts, and a direct `module_from_spec` of it records nothing.

A loading entry's call counts only when its loader, module name and spec match one selection: at
creation, the spec it is given; at execution, the module's name and `__spec__`; at `load_module`,
which takes only a name, the library or alias spec that the import system's legacy caller
holds when every matched entry is a shared binding that passes the checks below, and otherwise
the one winner that the loader's selections of that name agree on. Target
arguments are recovered from positional parameters, `*args`, and protocol-named keyword-only
parameters or `**kwargs` (`spec`, `module` or `fullname`). A shared loader, such as a ZIP archive's
`zipimporter`, serves several names and several specs of one name, so a library spec of that name
does not inherit an earlier candidate query. A call that matches a candidate selection's loader,
name and spec starts that candidate whoever makes it. A call that matches a library or alias
selection's loader, name and spec counts when every matched entry belongs to that loader, whatever
its binding, or when that loader's entry bound to the loader itself matched and the import system
called it for that spec.
A bound entry shows its receiver, not whose attribute the caller read, and a shared binding, an
entry not bound to the loader itself (a static method, a class method of an instance loader, or a
bound method of another object), does not show which loader object the caller used.
Otherwise, a call whose matched entries are all shared bindings counts as that library or alias
selection's own load only when the import system calls it for that spec, the name matches, the
spec's own loader resolves the entry to the binding the call runs (the same code, closure contents
and receiver), and the binding-source rule holds.
Those callers are `module_from_spec` for `create_module`, `_load_unlocked` or `_exec` (used by
`importlib.reload`) for `exec_module`, and `_load_backward_compatible` (the legacy fallback) or
`_exec` for `load_module`.
The binding-source rule compares where the entries come from: the spec's own loader and every
matched entry must resolve the entry from the same class namespace to the same stored object.
It adds to the binding check and does not replace it: a class method that loaders of two
subclasses take from one base class has each loader's own class as its receiver, so the same
namespace and stored object do not show the same receiver.
The rule reads class namespaces only. If the spec's own loader or any matched entry takes the
entry from its loader instance, in the instance dictionary or a slot, the whole rule is skipped
for the call, not only for that entry, and the binding, caller, spec and name checks still apply.
So a shared entry copied from the candidate spec's loader onto a library loader instance after
selection is an allowed limit outside the check, although a real child runs the root's file
through that copied entry: inside the probe it is the same state as a loader whose `__init__`
sets a shared function on each instance, which must be allowed.
By contrast, a copy of the candidate loader's own bound method onto a library loader instance
stays refused by the binding check, since it is bound to the candidate loader itself, not shared.
A limit: a library loader class that stores in its own namespace the same binding another observed
loader takes from another class (such as `exec_module = Base.exec_module`) is refused, although an
ordinary run loads only the library file. Inside the probe it is the same state as a copy of the
candidate loader's entry into a library loader class, which runs the root's file in a real child.
Renaming the root file lets such a project run.
Any other call keeps the strict rules below: the named attribution failures and no change once
that name's candidate has started.
A spec query, a method lookup or a retrieved method starts no load, and another method of the
loader, such as `get_filename`, is not a loading entry.
Once a name's candidate has started in a phase, a later entry for that name changes nothing, such
as one for the fresh spec Python's legacy `load_module` shim makes inside that call, except in the
first two failing cases here. The probe fails with the loader, the entry and the reason, so the
check refuses every suspect, for an observed call with no recoverable target or non-string module
name on a loader that served an unstarted candidate, for an observed call given another unstarted
candidate's selected spec with a mismatched loader or module name, and for any other entry of a
loader that served a candidate of that name that matches no single selection (such as
`exec_module` on a module with no spec).

A loader that bypasses the probe's finder is classified from the loaded module's own located
origin, not from its name alone. Its physical filename distinguishes a regular module from a
package initializer. Mutable runtime package flags do not.

The probe measures startup imports on the child's start path and later imports on the
coordinator's worker path. A module held from the earlier phase keeps that phase's winner.
A later load with a different winner is measured in the later phase. An earlier alias or
library module prevents refusal of a later project candidate of the same name.

The probe follows the worker's optional-import fallback for NumPy and joblib: it catches every
`ImportError`, including `ModuleNotFoundError` for the optional module or one of its dependencies,
and continues measuring modules left loaded by the attempt and retained candidate winners. It
catches no other exception from an optional import. Loader modules are required, even when also
listed as optional, and are imported outside that handler. Any required-loader import failure fails
the probe, so the check refuses every suspect.

Pivot repeats the measurement at each check: those imports depend on code that can read any
file, the program's main module, which the output-queue manager runs again, and the loader
modules a worker imports, so no measurement is kept for a later check.

A project link is an alias only when it has the library module's loader kind and resolved file,
with the same package status and resolved package search locations. The probe imports an alias
normally, through its project path, only when the child would select it on that phase's path.
Only a winning project candidate that is not an alias is replaced by its clean library spec in
the probe. An earlier library winner runs unchanged, and Pivot measures the dependencies it
imports. Alias code can read files beside `__file__`, inspect `__cached__` and import its own
dependencies. Pivot measures those imports too.
Ordinary imports may create bytecode before the module body runs. Pivot neither suppresses those
writes nor changes the child's bytecode settings, and it does not compare code objects.

A failed path-finder lookup of the manager's main module does not stop later meta-path finders,
such as a setuptools editable mapping. Normal alias imports also preserve loader-created dotted
modules such as `six.moves`.

## Stage resources

Stages can reserve scheduler-held resources while they execute:

```python
@stage(resources={"gpu": 1})
def train(data: pd.DataFrame) -> Model: ...


@stage(resources={"cpu": "all"})
def compact(data: pd.DataFrame) -> pd.DataFrame: ...
```

Resource names are case-insensitive. Every scheduled stage, including bare `@stage` functions, holds one `cpu` unit. The `cpu` capacity is the configured worker count (`core.max_workers`), not the pool size, so `cpu: "all"` runs without another stage. Other resources default to capacity 1, which serializes stages sharing that resource.

Set a project capacity in `.pivot/config.yaml` or override it for one command:

```yaml
resources:
  gpu: 2
```

```bash
pivot repro --resources gpu=2
pivot run --resources gpu=2 report/train
```

The scheduler acquires every permit immediately before submitting a stage and releases them when it completes. A stage waiting for a resource does not consume a worker. Resource declarations tune concurrency only; they are not part of stage fingerprints.

## Stage Execution

The coordinator settles each ready stage before dispatching it to a worker
(`executor.settle.settle_stage`). Settling uses `pivot.skip.decide`, the same
function as predictions. Its six outcomes and tier order are described under
[The skip decision](../concepts/caching.md#the-skip-decision).

The settle computes the effective source fingerprint and the stage's effective
params (`skip.effective_params`) before taking artifact locks. Params nested too
deep refuse there, and params that do not validate fail the stage, so neither
makes a lock file. The settle then holds the locks while reading the lock file,
hashing inputs, deciding and applying a cached result.

1. Except for a stage with no lock file (step 3), take READ artifact locks on
   dependencies and outputs, then read the stage's lock and decide from the
   effective fingerprint, params and workspace inputs.
2. Apply `skip` or `cannot_run` in the coordinator. A skip records membership
   unless `--no-commit`; a refusal fails the stage and starts no worker.
3. For `restore`, `run_cache` or `run`, release READ, take READ on dependencies
   and WRITE on outputs, read the lock again and decide again. Another process
   may have changed the stage while the locks were released. A stage with no
   lock file where its decision reads one (its state directory, and the
   project's other one during a `core.state_dir` move, looked up through the
   decision's own view: the disk in the run, the walk's view in a prediction)
   starts here and decides once. With no lock it cannot skip, and the
   `cannot_run` that step 2 could apply is the decision under WRITE's too, on
   the same inputs; a lock another process writes before the WRITE locks are
   held is read under them. Such a stage that cannot run waits for WRITE on its
   outputs, where another process holds a lock on them, before its refusal.
4. Restore lock outputs or a run-cache row in the coordinator. A row restore
   rechecks the local row and restores inside a naming unit, writing its lock
   there when committing. Hashing and downloads happen before the naming unit;
   `--no-commit` records the restored result for a later commit instead.
5. For `run`, keep the artifact-lock handle in the coordinator until the worker
   completes. Send `artifact_locks_held` and the decision's reason and run key
   with the worker info.
6. The worker runs the function, caches outputs and writes its lock when
   committing. It still reads the old lock for incremental restores and source
   marks, and hashes inputs for the lock it writes, but decides no skip.
   After the function it looks at each input again (`input_looks.changed_inputs`)
   and compares the stats with those the hashes went by
   (`input_looks.InputLooks`). One that changed gives a warning and a
   `changed-input:<files>` key in the lock, which works as an
   [`edited-source:`](fingerprinting.md) key does: no run-cache entry is filed,
   and the next run reruns the stage.
   A direct worker caller that supplies no held-lock flag takes its own locks.

If an observed restore can no longer be applied, settling decides again under
WRITE; two failed applications raise `CacheRestoreError`, not a fallback to a
worker that makes another decision. The coordinator releases retained artifact
locks on completion, failure, cancellation and run cleanup. A run that ends
with a stage still running (its task group cancelled, as a serve stop or a TUI
quit does) stops its workers first, so no worker writes after its locks go.

### Concurrent settle tasks

`Engine._start_ready_stages` reserves resources and starts one settle task per
ready stage in the run's task group. Each task calls the synchronous settle on
a coordinator thread, so one stage waiting for an artifact lock or a remote
download does not block an independent stage. Stages settling in their turn
plus running futures stay within the configured worker count.

While every worker is busy, a pass also settles ready stages ahead of their
start (`Engine._settle_ahead`): at most one for each running stage, whose
resources must hold the waiting stage's own, so at most the worker count. Until
it starts, a stage settled ahead is a ready stage to the scheduler, to its
events and to the run's records: it holds no resource, shows no state change
and keeps none of the file hashes its settle read (a settle the run's stop ends
saves them, as any stopped settle does). Until a worker takes it, its duration
counts the time its settle took plus the time from its start: only the wait
between the settle's end and the start is left out. A stage that goes to a
worker counts from its submission, as a stage settled in its turn does. A watch
session defers a change to its outputs while its settle is under way, as it
does while a stage settles in its turn, so a restore by that settle queues no
rerun. A cached or failed result needs no worker, so its stage starts and
completes at once; while the stage it follows still runs, it holds its
resources and a place past the run's capacity until its completion
lets them go, which only keeps other stages from starting meanwhile. A stage
settled to run waits, holding its artifact locks, for a worker. Once the result
of the running stage it follows has taken its path, it takes that stage's worker
and resources before any other stage starts, and goes to the pool. Where another
worker and the stage's resources are free before, a pass starts it there, in the
order of the ready stages: a long stage it follows keeps no other worker idle. A
stage whose settle ahead is still under way, perhaps waiting for an artifact
lock, leaves such a place to the next ready stage, and starts once that settle
has returned and a worker is free, or once the stage it follows has ended. A
stage may start at either place because its settle names neither the stage it
follows nor a worker. What that settle decided, the code and file hashes it read
and the artifact locks it took stay with the stage, and the worker's call is
built at the start (`Engine._dispatch`). A stage that holds artifact locks thus
waits at most for a running stage, which waits for no lock, never for a place or
a resource a settle holds. With one worker no stage settles ahead: each settles
once the stage before it has ended, as the run's predictions assume.

Ready-stage passes are serialized. A settle failure fails its own stage through
the normal result path, without cancelling sibling settles. Fail-fast still
applies: settles already in flight finish, cached results can apply, and a
result that would start a worker after scheduling stops releases its locks. A
stage settled ahead to run and not started ends as the ready stage it is:
fail-fast blocks it and a cancel cancels it, its settle's locks are let go and
none of the hashes it read is saved. A settle ahead still under way when
fail-fast or a cancel lands goes on as a settle in its turn does, and fail-fast
reports nothing for its stage meanwhile: a cached or failed result completes
the stage, its records written; a decision to run ends it then as a ready stage
no settle reached, blocked or cancelled, nothing it read saved. The run ends
only once such a settle has returned; the run's stop ends its waits as it ends
any settle's.
The worker pool starts only when a decision needs execution, under a pool-start
lock so concurrent settles start one pool. Its check of the workers' imports and
its output-queue manager's spawn run on worker threads, so the event loop goes
on settling other stages; a stop that lands meanwhile waits for them.

The run's main loop collects worker results, and each pass waits at most
0.1 s. A stage's result is collected only once its settle task has ended, so
its start is announced first, even when its worker has already returned. With
such a result in flight, a coordinator thread waits on those futures and on a
wake-up of that wait's own. A settle task resolves it on the event loop once
it has announced a stage it dispatched and once it ends. The pass then reads
the current futures, so a stage dispatched during the wait is collected
without waiting for an older stage or for the timeout. With none in flight,
the pass waits on the event loop for a settle task's notification.

A completion reads the stage's lock for the output summary its event carries
on a task of its own, once its StateDB writes and the record of the lock it
wrote are in place, since those order a stage's locks in two state
directories. The read runs from the completion's first await, the emit of its
state change, and the completion event waits for it where it is emitted. A
failed read leaves the event without a summary; an error the read does not
catch is raised where the completion awaits it, so the run ends with that
error.

The settle tells the engine each decision as soon as it makes it, and the run
keeps the stage's latest decision until the stage completes. A stage that
fails after its decision, as a restore that raises or a submission the pool
refuses, keeps that decision's outcome and run key, with the error's text as
its reason. An error before any decision gives `cannot_run` and no run key,
as every prediction names it.

Once the pool takes a stage, the run records the call and the artifact locks
it holds before it announces the stage. A cancellation or an error during
that announcement leaves the locks with the call: an error ends the run, and
the run's cleanup stops the workers before it lets the locks go.

## Decision observations

### Dependency Hash Lookup

Before skip checks, dependency hashes are looked up via StateDB. Each cached hash entry stores file metadata from a `stat()` that follows symlinks:

- the change time in nanoseconds, or 0 for a read-only file with two or more links
- `mtime_ns` - Modification time in nanoseconds
- `size` - File size in bytes
- `dev` - The device of the filesystem that holds the file
- `inode` - Filesystem inode number

When all five match the current file's `stat()` result, the cached hash is returned in O(1) without re-reading the file. The change time detects an edit in place that keeps the size and sets the modification time back: every write moves it, and no program can set it back. The inode check detects file replacement (delete + create with same name), which keeps mtime/size but changes inode. The device check detects a path that now reaches another filesystem (a directory symlink re-pointed at another mount), where an inode number can repeat. A linked output's entry holds no change time: a new hard link moves it, so every hardlink checkout would invalidate the entries of the files it links (`cache._change_time_ns` says which edit that leaves unseen). Only files with changed metadata require actual hashing.

The cached hash is of the file's bytes. A single file's executable bit (`stat.S_IXUSR`, the owner's execute bit) is part of its record too, and it is read from that same `stat()`, never from StateDB: a `chmod` moves the change time, so the file is read once again to the same hash, while the record takes the new bit. The group and other bits are not read.

A dependency is hashed only when it is a regular file or directory, symlinks
followed. `storage.cache.hash_file` checks its stat before reading StateDB and
never opens a FIFO, socket or device. The decision reports such an input as
`cannot_run` with `Unreadable deps: ...`, even without a previous lock.
`storage.regular_file.open_regular_file` also rejects an entry swapped in
between the stat and the read.

### Lock and run-cache observations

`decision_inputs.Observer` supplies dependency hashes, restart refusals,
read-object availability, output checks and row reads to `skip.decide`; it
chooses no outcome itself. `decide` asks `lock_record` whether the lock's code,
params and inputs are still those of now. That module writes both sides as
questions and answers, and the engine (`incremental_python.holds_now`) says what
changed. `pivot commit` asks the same module.

Predictions walk the run's plan with `status.walk_plan`, in producer order, with one
read-only StateDB per state directory. A local or remote row contributes its
restored output hashes to consumers. A stage whose direct producer must run
gets `waits` and no guessed run key. Single-stage predictions hash inputs
outside the selected targets from workspace bytes; with no targets, the API
decides as `pivot run` with every stage named, so a reader of a stage that runs
waits on it. `pivot commit` decides each stage alone from the workspace bytes.

Local rows are considered when eligible and no lock matches. A matching lock
whose outputs are unavailable makes the stage run, without reading either
row tier. Only a key with no filed local row may read the remote; a filed but
unusable local row leaves the stage to run. `--remote-run-cache` or
`remote.run_cache: true` enables remote row reads for one-shot `repro` and its
predictions. `pivot run` never reads them.
Predictions use `remote.run_cache.lookup_row` without downloading objects into
the cache, foreseeing each download `fetch_row` makes there: where staging an
object in the cache would fail, the prediction names the run's miss (`object …
could not be downloaded: …`) and the stage runs; an object whose path in the
cache another entry holds stays missing, as the download keeps that entry.
A walk keeps what the run's downloads put in the cache (`storage.cache.Published`): from the
stage whose row it read on, each object and listing that row's download lands, a miss's
included (each transfer of the run's batch stands alone), and, once that stage's step
succeeds, the remote index entries its restore records. A later walk of the same command
takes these on where it reaches that stage. Each later read that decides a stage counts them,
as the run reads the cache its earlier downloads left: hashing a symlink checkout's link to
such an object (whose size a listing records, else the remote's size read gives), reading a
`*.pvt` such a link names (its bytes read from the remote into memory once per command), an
output's or a read object's presence, a listing the cache lacks, also past a committed listing
the run refuses, the index, and a later row's read (`lookup_row`): an object or listing an
earlier row's read downloads counts as held there, so the later read asks the remote nothing
about its presence and names no download of it, as the run's read of that row finds them in
the cache. A listing that earlier read took is read from what the walk keeps; the bytes of any
other object such a download puts at a directory's hash, which a read of the listing there
takes, are read from the remote into memory once per command (`cache.Published.object_bytes`,
`storage.listing._downloaded_bytes`), where the run reads the object its download left. The
walk applies an earlier stage's
download before it decides a later one,
which is the run's order for a stage's ancestors, and for every stage when one worker runs
them (`max_workers: 1`); with more workers the run settles stages the DAG does not order at
the same time, so whether one of them finds another's download in the cache is the run's own
race.
Execution uses `fetch_row` and verifies downloaded objects before the
coordinator restores them.

A settle reads the remote's row only in its decisions under WRITE: a row only
turns `run` into `run_cache`, and both go on to WRITE, so the decision under
READ downloads nothing. It remembers each remote read by run key across those
decisions.
A remote-unreachable result sets the run's thread event; later settles that
see it make no row request. Reads already past the check may still finish
their retries. The coordinator names the first unreachable report once.
Workers neither read remote rows nor send remote-unreachable messages.

Force, unsafe fingerprints, incremental stages, outputs the run cache does
not restore and source-trust rerun marks bypass rows. `--watch`, `--serve` and
`--tui` accept neither `--remote-run-cache` nor `--push`, including with
`--dry-run` or `--explain`. RPC `explain` predicts with the session's run
options, so it reads no remote row either.


## StateDB Architecture

StateDB is an LMDB-backed key-value store for all pipeline state. Its key prefixes and the `.pvt` discovery memo are described in [Storage](storage.md).

### Multi-process safety

- Workers open StateDB in `readonly=True` mode (no write contention)
- Workers collect `DeferredWrites` and return them to the coordinator
- Coordinator applies all writes atomically in a single LMDB transaction
- Before a worker writes a `*.pvt` member into a directory output, it adds that
  member to the stage's `nocommit:` record in its own transaction, so a crash
  never leaves the member unrecorded. Coordinator restores use the same
  ownership rule.
- StateDB holds no output or dependency generation state. Stat-validated file
  hashes are the fast path for unchanged files.

## Concurrency Safety

Pivot uses a "check-lock-recheck" pattern to prevent TOCTOU (Time-of-Check-Time-of-Use) race conditions between concurrent `pivot` processes on one project.

### The Problem

Without locking, two processes could both read a stage's lock file, both decide the stage must run (or that a missing output must be restored), and conflict on output writes; or one could overwrite an output while another process's stage is reading it.

### Artifact Locks

Each artifact has a lock file under the stage state directory's `locks/`, taken with `flock` (`storage/artifact_lock.py`): READ is `LOCK_SH`, WRITE is `LOCK_EX`. `expand_lock_requests` turns a stage's deps and outs into requests, one per artifact at the strongest mode asked for, and `acquire_many` takes them in sorted key order (no lock-order deadlocks), retrying a non-blocking `flock` until it succeeds. Before it makes the `locks/` directory or opens any lock file, `acquire_many` runs the check each prediction runs in its place (`acquire_problem`): a lock directory or lock file it cannot make or open fails the acquisition with that check's error, before it takes or waits for any lock.

| Who | Deps | Outs | Held |
|-----|------|------|------|
| Coordinator settling a stage that will run | READ | WRITE | retained through worker completion and its lock write |
| Coordinator checking a possible skip (a stage with a lock file) | READ | READ | for the decision |
| Coordinator restoring lock outputs or a row | READ | WRITE | for the recheck and restore |

A stage lock is read only after its artifact locks are held, so a waiting process evaluates the state committed by the writer ahead of it.

A possible skip takes READ on its outputs, so it does not wait for the runs reading them as deps: a widely read output is held READ by every running consumer, and WRITE would wait until none is running. When the first decision is `restore`, `run_cache` or `run`, the settle releases its locks, takes WRITE on the outputs, and decides again from the start, since another process may have restored or rebuilt them in between. A stage with no lock file cannot skip, so it takes WRITE on its outputs at once and decides once, under it. Locks are never upgraded in place: two processes each holding READ and waiting for WRITE would wait on each other.

## Multi-Process Safety

### Concurrent `pivot repro` is Safe

Multiple simultaneous `pivot repro` invocations on the same project are safe and supported:

- Each invocation gets its own loky worker pool and StateDB instances
- LMDB enforces at most one writer at a time (via mutex), unlimited concurrent readers
- Read transactions use MVCC snapshots—readers never block or see partial writes
- Writes are per-stage lock files (distinct files) plus centralized StateDB (atomic updates)

### State Database Access Pattern

The coordinator-worker pattern ensures multi-process safety:

1. **Worker processes** (readonly): Open StateDB in readonly mode, see consistent MVCC
   snapshots. Collect deferred writes locally instead of writing directly. The one direct
   write is the `nocommit:` record of a `*.pvt` member, made before the member is written.
2. **Coordinator settles** (readonly decisions): Open StateDB read-only to decide. A skip,
   restore or refusal returns its deferred writes in the stage result; the hashes read before
   a WRITE recheck or a worker dispatch are saved best-effort.
3. **Coordinator process** (read-write): Applies the deferred writes of each worker or settle
   result in a single atomic transaction via `apply_deferred_writes()`.

This avoids write contention between workers while maintaining consistency.

### Concurrent Scenarios

| Scenario | Result |
|----------|--------|
| Two `pivot repro`, same stage | WRITE on its outputs lets one run it; the other waits, then finds it cached |
| Two `pivot repro`, different stages | Both execute independently, writes serialize |
| `pivot repro --no-commit` + `pivot commit` | Independent operations, no lock needed |
| Cache writes by both processes | Idempotent (check exists before writing) |

## Error Handling

Two error modes:

| Mode | Behavior |
|------|----------|
| `fail` (default) | Stop on first error |
| `keep_going` | Continue with independent stages |

See `pivot.types.OnError` for the enum definition.

### Missing inputs

The checks a run makes before its first stage are one function, `engine.start.plan`: the run calls it with the writing cache registration and tracked-file restore, and each prediction (`repro --dry-run`, `repro --explain`, `run --dry-run`, `run --explain` and the leave-out dry run) calls it with the run's options and its writes off (`naming.check_use`, which foresees each write of `naming.register_use` from reads and refuses where one would fail, and `executor.core.verify_tracked_files` without `writes`, which finds, opens the state database, hashes and plans as the run's pass does and writes nothing). So a prediction refuses before any stage exactly when, and with the message, its run does; only a failure that the write alone tells (a full disk, an I/O error, a change between the read and the write) is the run's own. A watch or serve session invalidates its pipeline where a run raises (`engine.start.StartInvalid`).

Before any stage runs, the engine looks for missing inputs in two steps:

1. After the [`.pvt` discovery](storage.md#pvt-discovery) walk, the pre-flight (`executor.core.verify_tracked_files`) finds each tracked file (`.pvt`) that does not exist, as a file or a directory (symlinks followed). One rule decides it, by `stat` alone (`storage.track.present_kind`): anything else at the path, such as a socket or a FIFO, is missing, and the path is never opened. Each present one it hashes, through the state database (`storage.track.hash_tracked`); one that this user cannot read, or that holds a member or a link that cannot be read, refuses nothing here: the pass warns naming it, as it warns for a tracked file that changed since it was tracked, and a stage that reads it is `cannot_run` (`storage.track.UNREADABLE_ERRORS`, the rule `hash_dependencies` follows). With `--checkout-missing`, it first restores each missing one that the cache holds.
2. `engine.graph.get_runnable_stages` finds each dependency that no stage produces and that does not exist on disk.

When step 2 finds a missing dependency, a run across all pipelines (`Engine(all_pipelines=True)`, as `pivot repro --all` builds it) with `OnError.KEEP_GOING` (`engine.graph.skips_missing_dependencies`) excludes the stage that has it, and every stage downstream of it. It logs one `Skipping:` warning for each missing dependency and runs the other stages. When no stage is left, or in any other run, the run stops with the missing-dependency errors. A watch run waits for the input instead (see [Watch Mode](watch.md)).

A missing tracked file stops the run at step 1 with `TrackedFileMissingError`, except in two kinds of run. A run given target stages outside a watch session (no `--watch` or `--serve`; `pivot repro <stage>`, `pivot run <stage>`), and not in leave-out mode, takes the missing files from the pre-flight as leave-out mode does (`tolerate_missing=True`). It stops after step 2 with `TrackedFileMissingError` naming only those that a loaded stage reads (`engine.graph.read_tracked_files`, by the rule below), before any stage runs. A missing tracked file that no loaded stage reads, such as another pipeline's input, does not stop it. A missing tracked file that overlaps an output of a loaded stage stops it at step 1, as below, and one that overlaps a mapped stage's planned instance output fails that stage at expansion, as in leave-out mode, after its producer may have run. Its `--checkout-missing` restore stays the one outside leave-out mode (`tolerate_failed_restore=False`): a restore that fails stops the run, and the restore replaces a socket or a FIFO in a tracked file's place. A run with no target stops on every missing tracked file. The other exception is leave-out mode (`engine.graph.is_leave_out_mode`, which the engine and `pivot repro` both call): `skips_missing_dependencies` is true and the engine has no `FilesystemSource` (no `--watch` or `--serve`). `pivot run` and `executor.core.run` never set `all_pipelines`. In leave-out mode:

- The pre-flight returns the missing files (`tolerate_missing=True`) instead of raising. They are the one source of which tracked paths are missing: `get_runnable_stages` excludes each stage with a dependency that is such a file, lies inside one, or is an existing input directory that holds one, by their paths or by their resolved paths (`os.path.realpath`), so a dependency that reaches the file through a symlink reads it too, and a dependency on a socket or a FIFO where a tracked file belongs is excluded though an entry exists there. A stage gets one error, and one `Skipping:` warning, for each missing tracked file it reads.
- A `--checkout-missing` restore that fails leaves its path missing, with a `Cannot restore` warning, instead of stopping the run (`executor.tracked_restore`). It fails for a tracked directory whose listing is unavailable (`exceptions.ListingUnavailableError`, whose docstring names the cases): its committed listing is stale, empty or unreadable (a file this user cannot read, or a directory where the file belongs) while the cache holds no copy of that listing (a fresh clone), with the warning that `pivot checkout` gives; or the listing's object in the cache cannot be read, even beside an intact committed listing (the read checks the cache's copy for a collision), with a warning naming the path and the error and no listing remedy. It fails too for a read or write that fails with `OSError`, naming the path and the error: a write into a read-only directory, or a cache prefix directory this user cannot search, whose `OSError` the listing read raises as it is. A refusal (a restore that would replace a user's file or a control path, or link into a cache that refuses this process's links with no copy among the checkout modes) and any other corrupt listing still stop the run: a collision, a cached listing object whose bytes do not hash to its record, and a listing that does not parse or does not match its record. Outside leave-out mode, every one of these failures stops the run too, as in 0.10.4: an unreadable cache prefix directory with its raw `PermissionError`. In leave-out mode only, the restore also fails, before it reads the cache, where an entry it does not replace stands at the path: a socket, a FIFO or a device, or a symlink to one, which it neither replaces nor opens, and the warning names it (`executor.tracked_restore._occupied`). Outside leave-out mode the restore replaces such an entry, as in 0.10.4.
- A missing tracked file that is, lies inside or holds an output of a loaded stage, by their paths or their resolved paths, still raises `TrackedFileMissingError` at step 1, naming the output and its stage, and, for a file whose `--checkout-missing` restore failed, naming it as one, not as one the local cache lacks (`ownership.MissingTracked.failed`, which the pre-flight returns). A mapped stage whose planned instance outputs overlap one fails at expansion and adds no instance. `ownership.tracked_output_refusal` builds the error in both places, and in the dry run, which predicts the same failed restores (`executor.core.MissingTrackedFiles.missing`). One function plans a mapped stage's instances for the run and the dry run (`expansion.plan_instances`): the keys that instance targets name, the outputs over a missing tracked file, and the incremental outputs that the run would lose. The dry run reads the keys as the run does (under `--no-commit`, for a producer that the run skips, from the directory in the workspace where no listing is committed or cached, `expansion.workspace_keys`). It shows a mapped stage that this plan, or any other refusal of its expansion, stops (`expansion.Expansion`'s `refused`: the run fails it alike) as one row of a stage the run fails (in the JSON, `outcome: cannot_run`, a null run key and `would_run: true`; `would fail` in text, `WILL FAIL` in `--explain`), with the reason the run fails it with. The dry run expands a mapped stage only over a producer that `pivot.skip.decide` names `skip`, `restore` or `run_cache`. A mapped stage whose producer the run runs, also one that `pivot pull` would bring up to date, is not one: the run, which never pulls, runs that producer first, so the dry run shows the mapped stage as not yet expanded, waiting on its producer, and names none of its instances, even where the run then refuses its expansion. Each mapped stage that the run blocks behind a refused one (`cli/status.py` `_refused_upstream`) is one row that waits below it (in the JSON, `outcome: waits` with the `waits_on` that `stage_decisions` names, a null run key and `would_run: true`; `would be blocked`, `WILL BE BLOCKED`), whose reason names the refused one. The dry run shows both kinds of row by one rule, in leave-out mode too (`cli/status.py` `explain_rows`).
- A named target whose stage, or a stage upstream of it, is excluded does not stop the run. The engine runs the other targets and keeps the excluded ones in `Engine.left_out_targets` (`expansion.keep_targets`, which the dry run calls too). `pivot repro` then raises `TargetsLeftOutError` (exit 1) after its summary. When every target is excluded, the engine runs no stage.
- `pivot repro --dry-run` and `--explain` make the same decisions and restore nothing (`cli/status.py`'s `explained`, the walk of `engine.start.plan` with the pre-flight's writes off, `executor.core.verify_tracked_files` without `writes`, which finds the missing files with the same walk and existence rule and only reads the walk's memo). Of the restore, the dry run shares the run's plan of it (`executor.tracked_restore.check_tracked`), which the run's restore makes before it writes; the agreement tests, which give a dry run and a run the same tree, guard that plan, and `tests/engine/test_start_writes_agree.py` compares the run's start and the prediction's under a fault at each path either reads.

## Cancellation

The engine supports graceful cancellation via a `CancelRequested` event. When set:

1. **Running stages complete** - The currently executing stage finishes normally
2. **Pending stages are skipped** - No new stages are started
3. **Results include cancellation** - Skipped stages report reason "cancelled"

This cancellation is **stage-level**, not mid-stage. This ensures outputs are always in a consistent state (either fully written or not started).

The Agent RPC `cancel` command sends a `CancelRequested` event, so an external tool can stop a run between stages. In run mode, the TUI sends `cancel` once, when the person confirms its quit prompt. The command then also stops the running stages mid-stage, as the next section tells.

### Stopping mid-stage

These events stop running stages mid-stage:

- `Ctrl+C` at a terminal (outside the TUI), and a `SIGTERM` to the `pivot` command's `repro --watch` (plain watch, without `--tui`) or `repro --watch --serve`, which those modes handle as `Ctrl+C`.
- A confirmed quit of the TUI in run mode (`pivot run --tui`, `pivot repro --tui`). The command stops its engine, and `Engine.__aexit__` stops the workers with `WorkerPool.hard_cancel`, as on `Ctrl+C`.
- The death of the Pivot process: `SIGKILL`, or a `SIGTERM` to any other command or mode, which Pivot leaves at its default.

During startup discovery, before the watch loop or engine starts and before workers exist,
SIGTERM keeps its default action and ends Pivot immediately.

A `SIGTERM` that a launcher made Pivot ignore (`trap '' TERM`, `env --ignore-signal=TERM`)
stops nothing. Pivot keeps it ignored, and its workers, which inherit it ignored, also ignore
a `SIGTERM` sent to the whole process group, as both keep an inherited ignored `SIGINT`
ignored. The workers keep taking stages; Pivot's own stop and its death still stop them.

A stop sent to the whole process group (systemd, GNU `timeout`, `Ctrl+C` at a terminal) while a
worker is still starting waits until that worker can handle it, so it cannot break the pool: each
worker starts with `SIGTERM` and `SIGINT` blocked and unblocks them once its handlers are
installed, then takes the stop as an idle worker does. The worker's bootstrap goes through a
file, so a stalled starting worker never blocks Pivot's stop.

Pivot sends the stop to the warm reusable worker that runs the stage exclusively.
`worker.terminate` sends SIGTERM to its main thread (`tgkill`, falling back to `os.kill`).
The handler raises `pivot.executor.worker.WorkerTerminated`, a `KeyboardInterrupt`, once,
subject to ordinary Python signal delivery. The stage's `except KeyboardInterrupt` handlers,
`finally` blocks and context managers run only where ordinary exception unwinding reaches them
and within the remaining grace.

- Nothing a stopped stage produced is committed: no output enters the cache and no lock is
  written, even if the stage catches the exception or Python discards it and the stage returns.
- The worker's hard-stop timer starts at the first SIGTERM it takes, or when Pivot dies, and
  ends the worker `worker.TERMINATION_GRACE_S` (10 s) later. A SIGINT alone raises the
  exception and starts no timer; Pivot's own stop then sends SIGTERM. Later signals neither
  raise the exception again nor restart the timer. Forced termination may cut cleanup short.
- The worker exits once the stage has unwound and Pivot has let it go. Pivot lets a worker go
  after taking it out of loky's executor (`WorkerPool.hard_cancel`, before permitting its exit
  and signalling it), or when Pivot dies. A process-group SIGTERM can reach a listed worker
  first: it waits, running no further stage, until Pivot takes it out or dies. Otherwise loky
  would treat its exit as a broken pool and kill the other workers during their cleanup.
- Pivot's own stop waits up to its own 10 s after it signals the workers, then SIGKILLs
  remaining workers and their descendants. A worker's hard-stop timer also enforces the
  deadline if Pivot cannot stop it.
- Before exiting, the worker kills every process still descended from it. Detached processes
  (double-forked, daemonized, or orphaned when their parent exited) and containers run by the
  Docker daemon are outside that tree; stopping them needs stage cleanup.

CPython may discard the stop exception in a weakref callback or `__del__` finalizer, or defer
signal handling during a C call. A stop in these cases need not enter user cleanup before the
deadline. Ordinary delivery cannot return to a protected region that has already ended.
The hard-stop deadline and output guards still apply. Pivot does not replace or reset monitoring,
tracing, profiling or unraisable hooks for cancellation. Discarded exceptions keep Python's normal
reporting.

## Explain Mode

Preview what would run and why:

```bash
pivot status --explain [STAGES...]
# or
pivot repro --explain [STAGES...]
```

Shows:

- Code changes
- Parameter changes
- Dependency changes

## Checkout Missing Mode

The `--checkout-missing` flag restores missing tracked files (`.pvt`) from the cache before running:

```bash
# Restore missing tracked files, then run pipeline
pivot repro --checkout-missing
```

This is useful when:

- A branch switch leaves the data that the new branch's `.pvt` files name missing from disk
- After `git clean` or an accidental deletion of tracked files

Without this flag, a missing tracked file stops the run, except in leave-out mode and, for a file no loaded stage reads, in a run given target stages (see [Missing inputs](#missing-inputs)). The error (`TrackedFileMissingError`) suggests how to restore the files:

- For one missing file: `pivot checkout <path>`, or `pivot checkout --only-missing` to restore all missing files.
- For more than one: `pivot checkout --only-missing` (restore without running), or `pivot run --checkout-missing` (restore and run).
- After a `--checkout-missing` restore: the error says `These files are not in local cache.` and suggests `pivot pull`. In leave-out mode, a file whose restore failed is named as one whose restore failed instead, and the `Cannot restore` warning before the error names the cause.

**How it works:** the pre-flight restores each missing file from the hash that its `.pvt` records, and a directory from its listing. It never replaces a file that exists, and no stage runs during the restore. The cache must hold the objects (`pivot pull` fetches them from a remote). After the restore, the normal execution flow continues and may skip stages if nothing else changed. In leave-out mode, the run then excludes only the stages that read a file that the pre-flight could not restore.

`--dry-run` and `--explain` restore nothing. With `--checkout-missing`, a missing tracked path
is restorable when the local cache holds every object its restore needs, the user can read
those objects, and the restore can write the destination. The check takes the same order as
`cache.restore_from_cache` (`executor.tracked_restore.check_tracked`, `cache.restore_problem`).
A directory whose listing is unavailable is not restorable. The tracked restore does not take
the extra preflight checks a stage's restore takes (`cache.restore_preflight_problem`).

An object lookup precedes its read open. A symlink restore of a directory whose whole tree the
cache holds opens no member once it can stat the tree's files; otherwise it restores file by
file. It makes the directory holding the destination before reading the tree or looking up
member objects (`cache.restore_tree`), so an error making that directory wins over a missing
cache object. Where that directory exists but cannot be written, linking the whole tree fails;
the restore then looks up every member before attempting file-by-file staging. A missing member
leaves the tracked path absent without a warning.

Before checkout, the restore removes the temporaries a killed restore left beside the path,
keeping a backup that holds a user's file (`ownership.refuse_swap`). A prediction reports the
same removal error: a read-only filesystem, an unwritable directory, or a sticky-directory
entry owned by neither the user nor the directory's owner. Other write checks require the
nearest existing directory above the destination to be writable and searchable
(`state_dir.nearest_entry_problem`).

Where cache registration refuses this process's links, the restore copies every object.
Predictions foresee the registration's writes from reads (`naming.check_use`,
`naming.register_refuses_links`) without registering the project. A registration error is the
same refusal in the run and its prediction. With no copy among the checkout modes
(`cache.refused_link_modes`), a refused link stops the run and its prediction at the same
point: the link of a file object, a whole directory tree once its parent can be made, or the
first file of a file-by-file directory restore once staging can be made beside it. Where the
parent or staging directory cannot be made, the restore fails with a `Cannot restore` warning.
A directory listing with no files needs no link and can still be restored.

Where registration allows links and no checkout mode copies, a file-by-file restore stats each
object's owner execute bit before opening it for the link. An object missing at that lookup,
even after an earlier availability check found it, leaves the path absent without a warning
and ends the check before a later collision. A file whose bit differs from its `.pvt` or
listing entry causes `CacheModeCollisionError` before any read open, even when the object is
unreadable; no later object is opened. For a file, this check follows making its parent; for a
directory, it follows making staging beside the path. A whole tree linked as it is keeps the
tree members' bits and refuses no such collision.

In leave-out mode, an unreadable cache object or listing gets the run's `Cannot restore`
warning. An unwritable destination gets one warning naming the directory. The run plans these
checks before writing, so it and its prediction meet the same error.

Each successful predicted restore records the entry it writes in the start's workspace view
(`workspace.Foreseen`): its hash, a directory's listing, and the checkout form the shared
predictor chose (`cache.restore_problem` returns that entry). The form names each symlink the
restore writes and its target (a whole cache tree linked at a directory, a single file linked to
its object, or each member of a file-by-file directory restore linked to its object), each file
it copies, and the modification time each copy or hard link takes from its object. The same view
records earlier cleanup removals, write bits and the cache sweep's touch of a prefix lock, all
in the run's order, and later start steps and the stage walk read that one record. A later
removal deletes a restored entry; a later restore can recreate a removed path. A path through a
restored symlink resolves through its target, as the run's reads do; two restores that link one
object each keep it reachable. A directory that a restore creates because it holds a restored
entry reads as a directory whose listing holds the restored entries below it. A restored entry
reads with the status its checkout leaves: its size from its record (a symlink's own, the length
of the path it holds), a copy writable by its owner and a hard link or a symlink's object
read-only, a copy's or a hard link's time its object's. A read whose resolution meets nothing
the view records is the run's own read of the disk. The dependency check reads existence
through the same view (`engine.graph.validate_dependency_sources`).

Dependency and output hashing read restored entries through the shared cache hash
(`cache.hash_file_record`, `cache.hash_directory`): a restored file takes its recorded hash,
size and executable bit, and a directory holding restored entries takes their records in place
of any pre-restore disk entry, which the directory's walk does not read. The input's
`.pivotignore` rule applies to that result. Entries are placed where the view resolves their
parent, then their name. Hashing follows no symlink below the directory root, so a directory
restored as a whole-tree symlink adds no members to its parent's hash. Object presence and bytes
come from the run's cache as the earlier steps leave it (`cache.Published`), including a listing
an older lock's read stores. A link to an object only a download publishes is that object's
file, sized from the listing the check reads, also where a restore of the run links that object.

A restore can make a user-owned directory writable when its removal of an abandoned temporary
or replacement of a file needs that bit. The temporary may be left by a killed restore or be
an hour-old directory temporary cleared before the restore's other checks. An existing
checkout is different: when SYMLINK mode already points at the cache object, or HARDLINK mode
already links it, the restore leaves that entry alone and sets no write bit
(`cache._already_checked_out`). A prediction takes the same shortcut.

Once set, the bit stays set for the rest of the run, whatever that restore meets afterward.
The dry run records it at that write point (`workspace.Foreseen.keep_write_bit`) for later
checks. A stage's restore preflight also sees bits its own temporary cleanup would set
(`cache.restore_preflight_problem`). Tracked paths are planned in sorted order, the order the
run restores those its plan brings back. Only a rescuer before another path can make that
path's parent writable; an earlier path stays missing. A successful path's effects join the
later paths and stages (`MissingTrackedFiles.effects`).

A directory restored file by file checks its staging against the listing before it swaps it in
(`cache._directory_restore_mismatch`): each member's size, then its content hash. The
prediction reads each member's object size, and takes the content hash where the object shares
its inode with a workspace file that an earlier output check of the walk found changed, of any
output, the hash that check read (`workspace.Foreseen.changed_hash`): an edit through a hard
link of the object changed the object too, so the run's staged member holds the edited bytes
and the restore fails with the run's reason. An object changed any other way, or through a
file no check before the restore read, only the restore's own read tells.

An untargeted `pivot checkout` starts tracked restores in discovery order and, with `--force`,
also replaces present paths. Its mapped-stage expansion foresees those restores in start order
through one view (`executor.tracked_restore.foresee_restore`, the `workspace.Effects` of
`cli.helpers.restorable_tracked_files`). Stage-output restores wait for tracked restores that
set a write bit; otherwise they can run together.

Removal reads permissions as the restore's own checks do (`storage/removal.py`): write and
search through effective `os.access`, including recorded write bits (`state_dir.writable`);
read and search through effective `os.access`; and sticky-directory restrictions through
`removal.swap_problem`. The rmtree handler decides chmod from `os.lstat`, never chmodding a
symlink to a directory. An unlink retry and file checkout use `os.stat`
(`removal.chmod_makes_writable`). Directory removal is CPython 3.13's `shutil.rmtree` walk by
file descriptors (`removal._rmtree`), but in three ways: each directory is listed in sorted name
order (`dir_entries.scandir_entries`), so what a removal that fails partway has deleted turns on
names alone, and its model (`removal.clear_problem`) lists in the same order (`View.entries`);
each descriptor still open once the walk fails is closed and the walk's own error propagates;
and no `shutil.rmtree` audit event is raised. Read-only mounts are checked where each write
lands, as the view resolves the path (`View.read_only`): unlinking a symlink writes its parent,
not its target (`state_dir.entry_on_read_only`), and an entry a restore writes, a directory or a
hard link, stands on the mount of the directory that holds it, not where a link it replaced led.

The restore takes its own lock under the state directory's `locks/` (`cache.restore_lock`).
Its plan checks making that directory, opening the lock file, then probing the file's
destination filesystem for a `flock()` refusal. An unwritable or read-only state directory, a
FIFO or symlink loop where `locks` belongs, or a missing parent below an unsearchable directory
fails the run and prediction alike: a `Cannot restore` warning in leave-out mode, otherwise
the same refusal. The probe creates nothing; where no regular file on that filesystem can be
probed safely, the run's eventual create-and-lock result is not predicted
([The skip decision](../concepts/caching.md#the-skip-decision)).

Outside leave-out mode, a run given targets included, the restore replaces a socket, a FIFO or a device in a tracked file's place and stops on its first failure, raising its error (`verify_tracked_files`' `tolerate_failed_restore`). Each prediction of such a run predicts that restore (`verify_tracked_files` without `writes`, and `check_tracked`, with the tolerance off): it counts such an entry as replaced, and raises the error of the first path, in the run's order, whose restore fails, where leave-out mode warns. The restore plans each path with that check before it writes, so for a path it cannot write, because the nearest existing directory above it is not one this user can write in and search (a read-only mount included), the run and each prediction raise the same error, naming that directory. A write that fails after the check, on a full disk, an I/O error or a change between the check and the write, is a failure of the run that no prediction tells.

## Deferred Commit Mode

The `--no-commit` flag runs stages without writing durable state:

```bash
# Run stages — outputs land on disk; no locks, no cache, only a record of what each stage ran and wrote
pivot repro --no-commit

# Inspect results, then snapshot current workspace state
pivot commit
```

### How It Works

1. `--no-commit`: stages execute and outputs are written to disk. No lock files, cache copies or run-cache entries are written, with one exception: a stage restored from the remote's run-cache row (`--remote-run-cache`) keeps that row in the local run cache, with the run id `__remote__`, as `pivot pull --remote-run-cache` files it. The row is a record the remote holds, not a result of this run, as the remote index entries for the objects the run's reads fetched are (`engine._deferred_writes_to_apply`); the restore still writes no lock, and the cache gains only the objects it fetched from the remote. StateDB keeps one record per stage (`nocommit:<stage>`): the code manifest the run's lock would have held, rerun marks included, the inputs it read (each dependency's hash, with a single file's executable bit in `dep_isexec`, and the effective params) and the hashes of the outputs it wrote, with a single file's executable bit in `output_isexec`; and the `*.pvt` files Pivot wrote in its directory outputs since its lock was last written, with their content hashes. A stage the run cache serves gets the same record, of the outputs restored and the inputs that chose them. Each `*.pvt` is added before the file is written, as every path that writes a stage's `*.pvt` member without writing its lock does (a run-cache restore, `pivot get` of the stage), so a crash leaves at worst a record without a file. Until a lock is written, each such file that still holds the recorded content is the stage's own: a later run or restore replaces it, and `status` does not warn about it. The stat-validated file hashes of dependencies and outputs the run read are also saved best-effort, so a later status need not read them again.
2. `pivot commit [stage_names...]`: computes current workspace state (hashes deps and outputs), writes production lock files, saves outputs to cache, and updates StateDB. Without arguments, commits each stage whose decision from the workspace as it stands, each stage decided alone, is not skip or restore, and each skipped or restored stage whose outputs a `--no-commit` run wrote (its `nocommit:` record); a stage that cannot run (`cannot_run`) fails with its reason. With stage names, unconditionally commits those stages. It takes as the stage's own only the `*.pvt` files its lock lists, or that its `nocommit:` record lists and that are unchanged since; it refuses, naming it, any other `.pvt` in an output, which may be a user's sidecar. A refusal fails that stage alone; the other stages are still committed, and the CLI and the RPC `commit` both report the full result. A written lock removes the record. The code manifest it writes depends on the outputs:
   - The outputs on disk are the ones a `--no-commit` run wrote (its record): those outputs came from the inputs that run read, so when a dependency or a param differs from its record now, `pivot commit` refuses the stage, naming each one that changed (`params.<name>` for a param), and writes no lock and no run-cache entry; run the stage again. The one exception is a stale record, one whose inputs or code are not the ones on disk now: a run that skips a stage from its lock writes no record and removes none, so when the lock already records these same outputs with the inputs of now (a param that changes no output, set and reverted), the stage commits with the lock's code manifest and `reads`, where those outputs came from, which retires the record; when the lock's static code is the record's, the record's rerun marks are kept too, since a mark only adds reruns. With the same inputs it writes the manifest that run recorded, also over a lock of other code (a refactor that kept the output). The run's code is the code the stage ran, which can differ from the code on disk now (a helper edited while the run continued), and a rerun mark the run set stays. An unmarked record files a run-cache entry under that manifest. A marked record stays non-reusable: it files no entry and deletes one at its static input hash.
   - A record that holds the run's code manifest and output hashes but not the inputs it read, or not its single files' executable bits (`dep_isexec`, `output_isexec`), as an older Pivot wrote it, while the outputs on disk are still those: `pivot commit` refuses the stage, since those outputs cannot be checked against the inputs of now; run the stage again. The stale-record exception above applies to it too.
   - No record, a record missing its code manifest or output hashes (one that holds only another feature's key), or outputs that differ from it (edited by hand after the run): `pivot commit` fingerprints the code on disk now and records the outputs against it, as below, with the rerun marks of the previous lock and of the record that were set for the same static code. The lock and the record each speak for a run of their own code on their own inputs, and which modules a run imports can depend on its inputs. When neither is of the static code and the inputs on disk now, and one of them carries an `uncovered-import:` or `unreadable-source:` mark for other code (its run imported a module its fingerprint does not cover, or used one whose source Pivot cannot read) that nothing carried holds, `pivot commit` refuses the stage instead, naming it, and writes no lock and no run-cache entry: the fingerprint never sees what the mark records, and the mark was set for the old code, so the commit has no mark to record; run the stage again. An `edited-source:` mark alone refuses nothing: it says only that the run's modules changed after Pivot loaded them, and a run of the code on disk now in a new pivot process records the same fingerprint without it. The same holds for a stage's own outputs committed after an edit to its code with no record. A limit: over a lock of the code now on other inputs, with no mark anywhere, the commit records no mark, since no run saw the code now on the inputs now.

### Use Case

This workflow avoids caching overhead during rapid iteration. `pivot commit` is also the "trust me" path — if you change code but know outputs are still correct, `pivot commit` records the current state without re-running stages, except a stage whose lock or `--no-commit` record carries an uncovered-import or unreadable-source mark set for the old code while neither is of the code and the inputs now and the commit carries no such mark, which it refuses, as above. For outputs that a `--no-commit` run wrote and nobody changed since, it records the code that run ran instead, so an edit made during or after that run still reruns the stage; and if an input or a param of that run has changed since, it refuses the stage, since those outputs came from the old inputs.

## See Also

- [Architecture Overview](overview.md) - System architecture
- [Fingerprinting](fingerprinting.md) - Code change detection
