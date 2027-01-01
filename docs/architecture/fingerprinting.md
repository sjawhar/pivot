# Code Fingerprinting

Pivot automatically detects when your Python code changes using a combination of AST hashing and `getclosurevars()` analysis.

## How It Works

```python
def helper(x):
    return x * 2  # Change this...

def process():
    return helper(load_data())  # ...and Pivot knows to re-run!
```

Pivot's fingerprinting system:

1. **Parses your function** into an Abstract Syntax Tree (AST)
2. **Discovers dependencies** using `inspect.getclosurevars()`
3. **Recursively fingerprints** all transitive dependencies
4. **Hashes the result** for fast comparison

## What Gets Tracked

| Pattern | Tracked? | How |
|---------|----------|-----|
| Same-module helpers | Yes | `getclosurevars()` discovers reference |
| Globals read only by nested code | Yes | A lambda, a generator expression, a nested function or class body, or an annotation scope (a `type` alias, a generic method's annotations) is a code object of its own. Its globals are the names of its instructions that read a global by name (`LOAD_GLOBAL`, `LOAD_NAME`, `LOAD_FROM_DICT_OR_GLOBALS`), tracked or refused like the function's own globals (`fingerprint._collect_nested_code_globals`). An attribute name (`split` in `w.split()`) or a name the nested code only assigns or deletes is not a read, so a module-level function, stage or value of that name is not reached through it |
| Module imports | Yes | AST scanning for attribute access |
| Imports in a function body | Yes, or error | Pivot never executes a body import while defining a pipeline. A user module discovery loaded is walked like a module-level import, and the manifest covers it, its packages and a submodule a `from` import names (`module:<name>` keys). A body import of a user module discovery did not load is refused with `StageDefinitionError` naming the module: import it at module level (or in `pipeline.py`), or move the value into `StageParams`. A prediction locates each such module, and resolves a function's file, through its view of the workspace, so a module file the run restores or removes first counts as the run's fingerprint finds it; for setuptools' editable finder it reads the finder's table and resolves the files it would try through the view. The one exception is a module that Python's own finder does not find through the view and that an import finder neither Python's nor Pivot's own maps, one that looks for files on the disk in its own code or through Python's own finder that it calls and whose lookup Pivot does not model (any such finder but setuptools' editable finder, and that finder where Pivot does not recognise its table), where the run restores or removes a file that finder would try ([The skip decision](../concepts/caching.md#the-skip-decision)). See [Imports a Stage Makes While It Runs](#imports-a-stage-makes-while-it-runs) for the worker's check |
| Class definitions | Yes | Full class AST hashed. A class with no source of its own (`collections.namedtuple`, `dataclasses.make_dataclass`, a functional `enum.Enum`, `type(...)`, `pydantic.create_model`; one without `__firstlineno__`) is hashed by its module, name, bases and namespace: fields, members, and the code of the functions it holds (by source when they have one, by code object when `exec` made them, by name when a library defines them), so its hash is the same in every process (`fingerprint._sourceless_class_hash`). The namespace leaves out the empty `__annotations__` dict CPython writes on the first read of `cls.__annotations__`, and the `__slotnames__` list a copy or a pickle of an instance writes where it is the list `copyreg._slotnames` computes from the `__slots__` on the class's MRO and Pivot can compute that list without running code of the class or its metaclass; a non-empty dict or a dict subclass under `__annotations__`, and any other `__slotnames__` value, stay in (a list set there by hand changes which slots a copy or a pickle keeps). Its hash is computed in each process, never cached in `state.lmdb` by its module's file, because what defines it may come from another file (a factory's arguments, a default read from a config module); and reached by a name it is keyed `class:<module>.<name>@<hash>`, because one factory makes many classes with one module and one name (inside a value, `@<identity>`: see below). A pydantic model is hashed by what its author declared: each field's `FieldInfo` (annotation, default, default factory, alias, constraints), its config, the code and settings of its validators, serializers and computed fields, its private attributes and class variables; never by the core schema, validator or serializer pydantic builds, whose reprs hold addresses. No text in the form is rewritten, so a string keeps its content (an address-like `"0xabcdef"` from a settings module included). An `object()` sentinel or a `__slots__` object in an entry is written by its type and its slots, with no address, so a value another module built reaches the hash through its state. The hash never refuses: a value whose state no form reads (a `random.Random`, whose state is in C) is written by its type. The class's walk reads each value of its namespace (`ns:` steps) and refuses each stage that uses the class, naming the class and the entry |
| Callable members of user classes | Yes | User-defined methods, classmethods, staticmethods, property accessors, cached properties, `functools.partial`/`partialmethod` members, nested user classes, and dataclass default factories are walked like stage helpers. Callable instances and other user-defined descriptors are refused because their state is not reliably fingerprintable. Generated and library members are skipped. A dataclass's own class-level field defaults (a `ClassVar`'s too) are hashed by their form, with no memory address and no repr of user code run: a string, `bytes` or a path by its content (identity-looking text such as `at 0x...`, `Py(0x...)` or `<object at 0x...>` included), an exception by its type, `args`, `__dict__` and value descriptors (`OSError.filename` included), an `object()` sentinel or a `__slots__` object by its type and its slots, an instance of a user class by its attributes and slots, so it is the same in every process and changes with what it holds; a base's defaults are the base's, walked as its own class. A user function or method held in a default or in an instance's state (a callback a `__slots__` object holds) gets a stage helper's walk, so the module values it reads count and refuse as they would; a classmethod is walked as its underlying function. A callback is a node of the stage's walk, so one that reads its enclosing dataclass meets that class's node and stops there. One `__wrapped__` follower handles every callable route, including native caches held in partial arguments, defaults or state. It stops at a by-name mark and refuses identity loops and chains past `sys.getrecursionlimit()` above that boundary, even in unsafe mode: break the loop, shorten the chain or move the value into `StageParams`. A terminating chain inside the limit keeps every Python function's own code and reads; C cache wrappers include the settings exposed by the stdlib `cache_parameters` closure, read without calling it (see the stacked-cache limit below); library helpers are recorded by name. A default whose state no form reads (a `random.Random` or a numpy `Generator`, whose state is in C; a `threading.Lock`) refuses the stage, naming the field: for a field, build the value with `dataclasses.field(default_factory=...)`; a `ClassVar` takes no factory, so create its value in the method that uses it; or move the value into the stage's `StageParams`. A pivot loader in a default reports such a value in its config through its form |
| StageParams subclasses | Yes | Type hint analysis + full class AST + Pydantic field defaults + `default_factory` functions |
| Custom loaders | Yes | Loader method ASTs hashed. A user loader's `load()`, `save()` and `empty()`, the user members their code reaches through `self` in a static form, transitively, and functions and classes in its config fields, are walked like stage helpers: module values they read are tracked or refused. The static forms are `self.<name>`, `getattr(self, "<name>")` (and `hasattr`, `setattr`, `delattr`), `type(self).<name>`, `self.__class__.<name>`, `super().<name>`, and the dunders a builtin call on `self` runs (`str(self)` and `f"{self}"` run `__str__`); the body a `functools.wraps` helper wraps is read too, along the chain `wrapper_chain` reads. A class constant read so (`self.SUFFIX`) is recorded or refused as a global is. When reached code uses `self` in any other way (`self` given to a function, `vars(self)`, an operator, `type(self)(...)`), every user member of the class is walked; `getattr(self, name)` with a computed name is refused, as any computed `getattr` is. A method whose `__wrapped__` chain loops is refused by name. Otherwise a member no such code reads is not walked, so it adds no entry and no refusal; a dataclass field is config, not a member. Methods inherited from `pivot.loaders` are hashed only. A loader that its own walk reaches again (a dataclass default its `load` reads holds it) is not walked again |
| Loaders held in bound values | Yes (as a top-level loader's class) | A pivot loader (an instance of `loaders.Reader` or `loaders.Writer`) that a loader's config, a stage-level `functools.partial`, the field default of a dataclass the walk reaches, or a `StageParams` default holds, at any depth of the value's form (`Outer(Inner())`, a second field, a list, tuple, set or dict value, a partial's arguments or keywords, a dataclass or pydantic model in a field), is recorded in the holder's form (its class's key and its config), and its class gets the entries a top-level loader of that class gets: its `load`, `save` and `empty` hashes and the walk of the code they reach (`loader:<class key>:load`). The class is keyed as a class inside a value is (below), so two classes one factory made keep apart. A loader class is walked once for a stage's loaders, however many loaders of it the values hold. A held loader whose class defines `__call__` is refused: a call runs code the loader walk does not read. A cache hit reads the holder's form again, so a new config, class or position is a change |
| User class instances held in bound values | Yes (as the class a stage names) | An instance of a user class that is not a pivot loader, held where a held loader is (above), is recorded by its form: its class's key, its instance `__dict__`, its slots and the value of a built-in base (`["inst", key, {...}]`), read through C descriptors, so no code of the instance, its class or its metaclass runs; a class whose metaclass defines `__getattribute__` or `__getattr__` in user code is refused, naming the class and the metaclass, since reading anything of it would run that code. Its class gets the walk a named class gets: its AST hash, each member of its own namespace walked as a stage helper, each user base an edge walked for its own members (a `TypedDict`'s or `NamedTuple`'s bases as its class statement names them, `__orig_bases__`), its own dataclass and pydantic field defaults, and the class attributes its members read through `self`. A class is walked once per stage, and a class the walk reaches again (a cycle) is not walked again. Values are formed on an explicit stack, and class identities computed inside one another nest no deeper than a fixed limit, so neither a value nested deeper than the recursion limit nor a class on a chain of 1,100 bases fails the walk. A class reached inside a value keeps its name as its key when it has source and its module's name holds it, else it is `<name>@<identity>` (`_class_key`), the start of a digest of its code and its namespace's forms, so two classes one factory made keep apart wherever they are held. That identity leaves out the empty `__annotations__` dict CPython writes on the first read of `cls.__annotations__`, and the `__slotnames__` list a copy or a pickle writes where it is the list `copyreg._slotnames` computes and Pivot can compute that list without running code of the class or its metaclass, so neither write changes a key; any other `__slotnames__` value stays in. Each class namespace a walk iterates is copied in one C call first, so an entry that another thread or the walk's own reads add meanwhile fails no walk. The walk's refusals are a named class's (a member that reads a non-scalar global fails the stage, though the stage may never call it), and each is named once with up to three of the ways the stage reaches the value (`Reached through: ...`). A value whose layout keeps state no descriptor shows (`random.Random`, a lock, a numpy `Generator`) is refused. A manifest cache hit reads each value's form again and replays the reads its classes' walks recorded, under the path through the value (`pa:0`, `at:NAME`, `cls`), so it walks no class again: a thousand distinct classes in one partial (ten thousand instances) cost a warm `pivot status` about what a stage that names them costs, and add three thousand lock entries. An instance held as a global, or in a non-partial global value, is refused |
| Unknown library objects in bound values | No — error | A value in a partial argument or keyword, a loader config field, a field or `StageParams` default, or a nested container there must have a built-in value form or expose all of its state through attributes and slots that C descriptors read. Pivot refuses one that keeps unreadable C state (`random.Random`, a lock, a numpy `Generator`, `lazy_object_proxy.Proxy`), one whose class hides its instance dict behind a `__dict__` property, and a library proxy, an instance of a library class that defines `__getattr__` or `__getattribute__` (`celery.local.Proxy`, a `unittest.mock.MagicMock`), since what it forwards to is built by code no form reads (pydantic's `BaseModel.__getattr__`, which answers from the fields the model's slots hold, does not count). Pivot runs none of the value's code, so it never calls `model_dump()`. Move the value into `StageParams` or read it from a pipeline input. A user class that defines `__getattr__` is formed by its state and walked as a class |
| Native values with Python subclasses | Yes, or error | Exact known type expressions (`types.GenericAlias`, `types.UnionType`, and the stdlib alias type returned by `collections.abc.Callable[[int], str]`) use their origin and arguments; a user `GenericAlias` subclass is refused because those native fields omit its Python behavior and state. A numpy scalar subclass records its native bytes, attributes and readable slots, with replay through the same slot descriptors. An `OrderedDict` preserves logical order only for exact scalar keys (`bool`, `int`, `float`, `complex`, `str`, `bytes`, `None`); its native iterator hashes keys, so other key types refuse before iteration, including through a subclass or mapping proxy. |
| Module-level immutable values | Yes (value) | Scalars, exact tuples and frozensets of scalars, and compiled regexes are recorded by value |
| Other module-level values | No — error | Use `StageParams` instead. Lists, dicts, sets, nested collections, enum members, and class instances are refused. This includes a method bound to an instance (`apply = Scaler(3).apply`, `normal = np.random.default_rng(SEED).normal`): the instance's state is not hashed. A method bound to a module, a class, a scalar or a `logging.Logger` is allowed |
| Closure variables | Yes (value) | `getclosurevars()` nonlocals checked like module-level values, keyed under the binding the closure was reached through, so two closures from one factory (`h2 = make(2)`, `h5 = make(5)`) keep their own values |
| Default arguments | Yes (value) | `__defaults__`/`__kwdefaults__` checked like module-level values. A default the `def` writes as a literal records nothing while its live value equals that literal with the same types at every level (the AST hash covers it); once it differs (a `__defaults__` assigned after load, a literal list or dict the function mutates) it is recorded by value and its stage reruns. See [Module-Level Values](#module-level-values) |
| `functools.partial` | Yes | Bound args + underlying function; functions and classes in bound args walked like stage helpers |
| Library functions and classes | Yes (name) | A global, closure cell, default or partial holding `np.mean` records `ext:<binding>` → `numpy.mean`, so rebinding it to `np.median` reruns the stage; the walk does not hash the callable's code (when it comes from a library installed from git, a local path or a local archive, the library's installed files are hashed: see the `dist:` row below) |
| Library modules | Yes (name, not in the lock) | A library module read as a global (`np` in `np.mean(x)`) or imported in a function body, and the module that defines each library callable, is recorded by the walk as `byname:<module>`, which the worker-import check and the manifest cache read. So is the module of the library code a stage reaches where no other entry names it (`fingerprint._reached_library_module`): a library base class of a user class, a library class in a type hint or a class-body annotation, a library class, instance, enum member or exception inside a value (a partial, a default, a loader's config), each library class on a pivot loader class's MRO, a stage function that is library code, and a library callable whose `__module__` is not a string (recorded as the library module that binds it under its own name). At those places a standard-library module (`builtins` included) and a module in one of pivot's own packages are not recorded. The worker-import check covers these entries too, so a project file that shadows such a module is refused as one that shadows a module read as a global is. The stage fingerprint a lock records leaves these entries out (`fingerprint.as_locked`), so locks written before they existed stay current. Its attributes and code are not read, but for a submodule bound on it through which user code is reached (`fingerprint.bound_submodule`: a plain module, not a module subclass such as six's lazy `six.moves`, that `sys.modules` holds under its name; user code there is a user module with a source file, or a package that holds one): the project's part of a package it shares with an installed library, read through the package's name (`company.local.f()` after `import company.local`, where `company` is a namespace package with a directory in `site-packages`, or a library package whose `__init__` extends its `__path__`), is walked as a user module read as a global is (`module:company.local`, `func:company.local.f`), and a library submodule on the way (`company.sub` in `company.sub.local.f()`) is recorded by name and followed in turn (`fingerprint._process_user_submodules`). Each submodule read so gets a `submodule:<name>` key, which a lock leaves out as it leaves out the `byname:` entries, and the coordinator sends each such module with the stage, by name where cloudpickle pickles it by reference, for the worker to import before anything of the stage runs, and as the module where cloudpickle pickles it by value and Pivot's own pickler pickles it alone or refuses an object it holds that advertises a function's name, tried once per engine run; the worker binds each on its package (see [Imports a Stage Makes While It Runs](#imports-a-stage-makes-while-it-runs)); a manifest cache hit re-reads which such submodules each package holds, so one bound on it since is walked |
| Libraries installed from git, a local path or a local archive; configured package-index installs | Yes (installed files, `dist:<name>`) | Each distribution that owns one of the stage's `byname:` modules (a loader's included), and each distribution a reached one requires transitively, gets `dist:<name>` when it is installed from version control, a non-editable local directory, a local archive, or a package index under a name in `core.keyed_index_distributions`. The value hashes its installed files from RECORD. See [Libraries Installed from Git or a Local Path](#libraries-installed-from-git-or-a-local-path) |
| Other package-index installs; remote archives; editable installs; pivot | No key | A package-index install not listed in `core.keyed_index_distributions`, a remote archive and an editable install get no `dist:` key. The walk's own entries for their code, such as a library stage function's `self:` hash or a loader's methods, still count. Pivot's own distribution gets no key and its requirements are not followed. An editable install outside library locations is user code, walked like the project's own |
| Secrets outside a stage's params | Yes (digest) | A `SecretStr`, `SecretBytes` or `Secret[T]` in a `StageParams` default on a helper, a loader config field or a partial argument hashes as its keyed `hmac:` digest, the one the lock file records (`parameters.secret_digest`), so changing it reruns the stage without its value in any manifest |
| Class attributes a stage reads | Yes (value) | `Cls.NAME` read directly on a user class, through a user module (`settings.Config.SCALE`), or from a user class member through `self.NAME`, `cls.NAME`, `type(self).NAME`, `self.__class__.NAME`, or literal `getattr` follows the module-level rule. The value is the one the class body holds, read from the namespace of the nearest class on the real MRO that holds it, so no descriptor `__get__` and no metaclass code runs. Scalars, exact tuples and frozensets of scalars, and compiled regexes are recorded; mutable or nested values (a dataclass's or a `StageParams` class's `ClassVar` list or dict too) and instances, a descriptor object included, are refused; a plain function is walked; and a member of a user Enum is recorded by name and value. A pydantic or `StageParams` class read directly is covered by its schema hash, field defaults included; its `model_config`, read through `self` by a method, is recorded by its form (`default:<class>.model_config`), since the schema leaves parts of it out (`title`). Attributes a library base or the language defines, and descriptors (property, classmethod, staticmethod), are left to the class Abstract Syntax Tree (AST) hash. |
| Other class-level and module reads | No | Not tracked: `Outer.Inner.X`, a `ClassVar` on a `StageParams` class read as `Params.NAME` (through `self` it follows the row above), a module read through a local alias (`s = settings; s.SCALE`) or through the object a dynamic import returns (`load("settings").SCALE`), a literal `getattr(settings, "SCALE")`, and a module held in a class attribute (`Holder.lib.SCALE`). Put such configuration in the stage's `StageParams`. |

**Note:** The class AST and callable-member walk cover a class's code and the module values callable members read. Non-callable class attributes are tracked only in the direct and static receiver forms above, plus dataclass and Pydantic field defaults. A value read as `module.NAME` follows the rule it follows as a global: a library function is an `ext:` entry, a `functools.partial` is walked, and a logger is ignored.

A function whose source is nested too deep to hash refuses fingerprinting at the field or binding
that holds it. Other loader fields, defaults and bound values are still checked, so their refusals
are reported together. A refused walk is not kept as a cached manifest.

Python's recursion limit bounds a source's parse, a type hint, a pydantic schema and every other
nested part of the walk at a place set by the frames above it. So each stage's fingerprint is
computed at the caller's depth first, and where the walk reaches such a bound, the attempt ends
there and the whole fingerprint is computed again on a thread started for it
(`registry.compute_fingerprint`, `depth_bound.first_at_caller_depth`), in the caller's context
and under its trace and profile functions. No caller's stack is shallower than that thread's, so
a walk that reached no bound gives the answer the thread would give: the run, each prediction and
`pivot status` accept the same inputs and name the same refusals, each made at the fixed depth.

Receiver-attribute analysis reads each Python method body reached through a wrapper chain,
including cached methods, partialmethod targets and the function beneath a forwarding decorator.
It stops at a `@fingerprint_by_name` mark.

Library helpers and their wrappers are recorded by name without inspecting private closure
state. A library-defined stage root keeps its globals, closure values and defaults; a native
cache on that root follows the terminal Python body for those reads. User wrapper code is
walked even when `functools.wraps` copied a library target's module metadata.

For stacked native caches, only the settings visible on the outermost wrapper are recorded.
CPython's `functools.update_wrapper` copies the inner cache's `cache_parameters` onto the
outer cache, so an edit to the outer `typed` or `maxsize` is not seen. This shape remains
accepted; put cache configuration in the stage's `StageParams` when it must trigger a rerun.
Native cache settings are recorded only for caches over user code. A cache over library code
(`functools.lru_cache(...)(pow)`) is recorded by name, so changes to its `typed` or `maxsize`
do not trigger a rerun.

For Pydantic models, both static defaults and `default_factory` functions are tracked:

- **Static defaults** (e.g., `threshold: float = 0.5`): The value is hashed by its form (`_form`), the same value form a partial's arguments take, with the model's schema
- **Factory functions** (e.g., `items: list[str] = Field(default_factory=list)`): The factory function's AST is hashed, so changes to the factory logic trigger re-runs

Schema hashes and default forms are reused only within `fingerprint_pass()`, keyed by object
identity. The pass owns their model references; nothing in a process-lifetime schema cache
keeps a model or its validator alive. The next pass reads a rebuilt model and its live defaults
again.

Each stage's walk is its own, and the stages of one pipeline reach the same helpers, often through
closures one factory makes for each stage. So within one `fingerprint_pass()` a function's or
method's source is parsed once for each code object, and anything else's (a class's, even one that
sets `__code__`) once for the object. A reloaded module's functions have new code objects, so they
are parsed again. A source file's resolved path is still worked out on each use, so a symlink
retargeted during the pass is followed.

## Normalization

AST normalization ensures stable hashing:

- **Function names** → Normalized to `"func"`
- **Docstrings** → Removed
- **Whitespace** → Ignored (AST doesn't capture it)
- **Comments** → Ignored (AST doesn't capture them)

This means:

```python
# These two functions have DIFFERENT fingerprints
def process(x): return x + 1
def process(x): return x + 2

# These two have THE SAME fingerprint
def process(x):
    return x + 1

def process(x): return x + 1  # Same logic
```

## Transitive Dependencies

Pivot tracks the entire dependency chain:

```python
def level_3(): return 1
def level_2(): return level_3() + 1
def level_1(): return level_2() + 1

def main():
    return level_1()
```

If `level_3()` changes, Pivot detects it and re-runs `main`.

## Import Patterns

Both import styles are supported:

```python
# Direct import
from helpers import process_data
# Tracked via getclosurevars()

# Module import (Google style)
import helpers
result = helpers.process_data(x)
# Tracked via AST scanning for module.attr patterns
```

## Known Limitations

Some patterns cannot be tracked automatically:

### Imports by a Runtime Name

```python
def process():
    return importlib.import_module(name).run()  # Module chosen at run time
```

An import whose module is named at run time cannot be resolved statically. A call
`x.import_module(...)` is refused with `StageDefinitionError`, as are `getattr()` with a
computed name and `globals()`/`locals()` (`fingerprint._check_dynamic_name_access`). For a
`functools.wraps` wrapper these refusals read the source `inspect.getsource` returns, which is
the wrapped function's, so a computed `getattr` in the wrapper's own body is not refused and one
in the wrapped function is, even when the wrapper reaches it only through `__wrapped__`. Other
spellings (`__import__`, an alias of `importlib.import_module`, a `functools.partial` of it,
`vars(module)[name]`, `operator.attrgetter`, `exec`, and `importlib.util` loader APIs) are not
refused at definition. A user module one of them loads and registers while the stage runs is
caught by the worker's check below, and a library module costs nothing. `runpy.run_path` and
`runpy.run_module` of a top-level module run the file without registering it, so the check does
not see them (see its limits); an attribute read on a module already loaded is not seen either.

**Workaround:** Import the module statically.

### Imports a Stage Makes While It Runs

The worker initializer (`executor.core._init_worker`) wraps `builtins.__import__`,
`importlib.import_module`, and every thread start function `_thread` exposes: `start_new_thread`,
`start_new` and `start_joinable_thread`, the last also at `threading._start_joinable_thread`, the
binding `threading.Thread.start` calls (`worker.install_import_hooks`). Importing
`pivot.executor.worker` alone changes none of them, and a stage executed in a process without
that initializer gets the hooks for its call only. For a relative `builtins.__import__`, the hook
uses CPython 3.13's `_calc___package__` order (`__package__`, `__spec__.parent`, then
`__name__`/`__path__`) before it records the absolute module. An import the hooks' own recording
makes goes through the hooks at once, under the covered thread rule below, and is recorded once,
after that recording, as the stage's import when a stage runs and the thread was not covered as
the import returned (`worker._record_hooked_import`).

Pivot-owned threads start through `worker._start_pivot_thread`, which bypasses coverage: a pipe
reader, parent watcher or stop-grace timer is not user work and cannot excuse a later user module
registration. While a stage runs, the import hooks record each user module (and its user
packages) the stage requests, including one already in `sys.modules`, and the worker compares the
`sys.modules` keys before and after the stage, counting a newly resident module only when it has
a `__file__` that `is_user_code` accepts. The modules a manifest covers come from one function,
`fingerprint.covered_user_modules`: `module:<name>` keys, and the `dep:<parameter>:module:<name>`
and `out:<output>:module:<name>` keys a user loader's walk adds. The prefix of a loader's key ends
where the dependency's name (a parameter, which holds no `:`) or one of the stage's output keys
(`<stage>` or `<stage>:<field>`) ends, never at a word in the key, so an output field named
`module` (whose tag is `out:<stage>:module:tag`) covers no module `tag`
(`fingerprint.manifest_entries`).

What a covered module's first import starts belongs to that import, whichever thread runs it and
whenever it runs during the stage, as a module-level import of the module would have made it
before the stage ran (the covered thread rule, `_StageImports`):

- **Covered threads.** A thread is covered while it is inside a covered module's first import. A
  thread started while its starting thread is covered is covered for the rest of the stage, and so
  is a thread such a thread starts, through any of those start functions: `threading.Thread` and
  its subclasses, `threading.Timer`, `ThreadPoolExecutor` workers and raw `_thread` threads count.
  A thread native code starts outside `_thread` is not covered (see the limits below).
  A thread covered for one stage is not covered for a later stage in the same worker.
- **Hooked imports** (`__import__`, `importlib.import_module`). One made on a covered thread is
  excused, whether or not the module was already resident, so a warm worker and a cold one give
  the same answer. One made on any other thread is counted, whether or not the module was already
  resident: the stage's own thread outside a covered import, and threads the stage started outside
  one.
- **Unhooked registrations** (`importlib.util` and `exec_module`, `EntryPoint.load()`,
  `importlib.__import__`, a manual `sys.modules` insertion), seen only by the `sys.modules`
  comparison. A module that becomes newly resident while any thread is inside a covered import,
  or any covered thread of the stage is running, is excused; one that becomes resident at any
  other time is counted, even when a covered import later imports it. The comparison cannot tell
  which thread registered a key, so this part is by time.

A covered module is never imported ahead of the stage: discovery pickles `pipeline.py` and other
modules under the project root by value, and importing one of them in the worker would run it
again there.

That includes the project's part of a package it shares with an installed library: a module under
the root in a namespace package that also has a directory in `site-packages` (`company`, with
`company/client` installed and `company/local.py` in the project root), or in a library's regular
package whose `__init__` extends its `__path__` over the project's directory
(`pkgutil.extend_path`). cloudpickle pickles such a module by value and the library's package by
reference, which the worker imports by name as it unpickles the stage. Code that reads the
project's module through the package (`import company.local`, then `company.local.f()` in a
stage, a helper, a loader's `save` or a `StageParams` method) finds there only what something
bound. A plain run finds what the import in the code's module bound. In the worker, code that
cloudpickle pickles by value runs none of its module's imports, and cloudpickle builds a module it
pickles by value as a new module object, which no package holds.

So the walk records each submodule a stage reads through a library package (`submodule:` keys,
outside the lock, see [Manifest Key Prefixes](#manifest-key-prefixes)). For a `@no_fingerprint`
stage, whose code the walk does not read, a scan of the stage function's own code and its nested
code finds them by the same rules (`fingerprint.submodule_entries`); its loaders are walked as any
stage's are. The registry keeps their names beside the stage's fingerprint
(`RegistryStageInfo.read_submodules`), and the stage's step carries them from its decision
(`stage_code.StageCode.read_submodules`). At each dispatch of such a stage, the coordinator
sends with it (`WorkerStageInfo.sent_submodules`, `core.add_sent_submodules`) each such module that its
package holds bound (`fingerprint.bound_submodule`), a package before its submodules, in one of
two ways, by cloudpickle's own rule for a module: by value where it or one of its packages is
registered for pickling by value, else by reference (`loaded_source.pickled_by_value`). Nothing
else is pickled again, and a stage that reads none pays nothing.

- A module cloudpickle pickles by value (the project's part, which discovery registers) is sent as
  the module where Pivot's own pickler (`core.Pickler`, with which the coordinator pickles the
  stage's call) pickles it alone, and where that pickler refuses an object the module holds that
  advertises a function's name, as it refuses a wrapper the worker cannot import as the same
  object (see
  [Library wrappers and values Pivot cannot send](execution.md#library-wrappers-and-values-pivot-cannot-send)):
  the stage's own pickle then raises that refusal before anything of the stage runs. The
  coordinator tries that once for each module object in an engine run (`core.PickleTrials`): it
  pickles the module's whole namespace with a subclass of that pickler
  (`core._ModuleTrialPickler`), writing nothing, on the engine's event loop, so a module that many
  stages read, as a matrix's stages do, is tried once, and the next run, whose module may hold
  other values or be another object after a reload, tries again. The trial counts only that
  refusal as sent: it keeps pickle's own error for a value that a function of the module reads
  directly, so a module that holds an ordinary object pickle cannot send, such as a
  `threading.Lock`, is not sent even where one of its functions reads it (the first limit below).
  A function that the stage's own pickle sends by value still has such a value that it reads
  directly refused. A sent module travels in the stage's pickle, so its whole namespace is pickled
  and sent again with each stage that reads it, and pickle's memo makes it the module whose
  functions and classes the rest of that pickle carries by value: the stage, and the helpers and
  loaders it holds, see one copy of each of its functions and classes; those functions load with
  the sent module's dictionary as their globals (`core.Pickler`), so a value the stage sets on the
  module is the one they read.
  Where a helper the worker imports by name imports the module itself, the sent copy is not bound
  on the package, as that import bound the module first (below); what the stage holds of it stays
  the sent copy (the second limit below).
- A module cloudpickle pickles by reference (`company/local.py` in a `PYTHONPATH` entry) is sent
  by its name alone, with no trial. The worker imports it (`importlib.import_module`) before
  anything of the stage runs, not as loky unpickles the call, where an import that raises would
  break the worker pool and fail every stage it ran. `sys.modules` holds what that import put
  there, as after any import. The worker imports each module sent by name whether or not this run
  of the stage reads it: the walk records what the stage's code can read, not what one run reads.
  An import that fails in the worker after it worked in Pivot's own process (import-time code
  that cannot run twice, a file broken during the run) logs one warning in the stage's output,
  naming the module and the error's type and message, on one line (`Could not import module
  'company.local', which the stage reads through its package: RuntimeError: a second import. The
  module is not bound on its package, so code that reads it through the package fails.`; in place
  of the type and message, the error class's qualified name alone, without its module
  (`Raised.Error`), where describing the error itself raises, as for an error class whose
  `__notes__` property raises `SystemExit`), binds nothing for it, and the stage runs. A stage
  that reads the module then fails with
  `AttributeError: module 'company' has no attribute 'local'`, as in Pivot 0.10.4, which binds
  nothing on the package, with the warning in its output; a stage that does not read it in that
  run runs, as in 0.10.4. Other stages run on.

Before anything of the stage runs (parameter overrides, input loaders, the stage, output writers),
the worker imports each module sent by name and binds each sent module on its package, as an
import binds a submodule, where it holds the package and the package holds no attribute of that
name, read through `vars` (`worker._sent_submodules_bound`); the import of a module sent by name
binds it there itself where it loads it. A module that an import in the worker bound there stays:
a helper the worker imports by name that runs `from company.local import Mode` holds that copy's
`Mode`, and reads the same copy through the package. Binding a module sent by value imports
nothing and adds nothing to `sys.modules`, so the import checks see what they see without it.
After the stage, also when it fails, the worker removes each binding it made where the package
still holds that module, so no later stage of the worker finds it.

Stated limits, which Pivot 0.10.4 has too, with the same outcome unless the item says otherwise:

- A submodule whose trial pickle raises an error other than Pivot's refusal of an object that
  advertises a function's name (it holds a `threading.Lock`, which a function of it may read) is
  not sent. Code the worker gets by reference that reads it through its package (a helper in a
  `PYTHONPATH` entry) finds it where that code's module imports it itself (`import company.local`),
  which loads it from its file in the worker; where that module imports the package alone
  (`import company`), the stage fails there with
  `AttributeError: module 'company' has no attribute 'local'`. A stage whose own code reads such a
  module through its package fails before it runs, since cloudpickle carries, with a function it
  pickles by value, each submodule of a package the function holds where the function's own code
  names the submodule: with Pivot's refusal naming the lock where a function of the module reads
  it, else as its worker's call fails to pickle
  (`Could not pickle the task to send it to the workers.`).
- Code that cloudpickle pickles by value and code the worker imports by name that both hold such
  a module hold two copies of it: the stage holds `Mode` (`from company.local import Mode`),
  pickled by value, while a helper the worker imports by name runs `import company.local` itself,
  which loads the module from its file, so `company.local.run(Mode.FAST)` in the stage compares
  the stage's `Mode.FAST` with the other copy's `Mode`.
- A module cloudpickle pickles by value does not run its import-time code in the worker:
  `company/other.py`, which registers its `Kind` in a library's registry as it is imported
  (`company.client.REGISTRY["kind"] = Kind`), registers nothing in the worker. Pivot 0.10.4 fails
  here earlier, with `AttributeError`, as it binds neither module on the package.
- A stage body that imports such a library package itself (`import company` inside the stage,
  which no function the stage's pickle holds reads as a global) gets it without the module. Only
  a library's regular package whose `__init__` extends its `__path__` (`pkgutil.extend_path`)
  reaches this, since Pivot refuses such a body import of a namespace package with a directory in
  the project.
- The scan of a `@no_fingerprint` stage does not read a helper module the stage calls, so a module
  that only such a helper reads through its package is not sent. It is in the worker only where
  an import there binds it: the helper's own import of it, where the helper is a module the worker
  imports by name (in a `PYTHONPATH` entry), or cloudpickle's, where cloudpickle pickles the module
  by reference; otherwise the stage fails there with
  `AttributeError: module 'company' has no attribute 'local'`.
- A function of a sent module that rebinds one of the module's globals (`global COUNT`, then
  `COUNT += 1`) rebinds it in the dict cloudpickle built for the module's functions, so code that
  reads that global through the package (`company.local.COUNT`) does not see the change: a stage
  that writes what such a function returns and then that global read so writes `1:0`, where a
  plain run writes `1:1`. Pivot 0.10.4 fails here earlier, with `AttributeError`, as it binds
  nothing on the package; for a top-level module of the project it writes `1:0` too.
- A regular package of the project below the shared one (`company/proj/__init__.py`), sent by
  value, one of whose submodules a helper the worker imports by name imports
  (`import company.proj.other`): that import loads the package from its file in the worker and
  binds it on `company` first, so the copy sent with the stage is not bound, and a submodule the
  stage reads through it that the helper's import did not load is missing there. The stage fails
  with `AttributeError: module 'company.proj' has no attribute 'mod'`, where a plain run works.
- cloudpickle imports by name, as the worker unpickles the stage's call, each module the call
  holds that it pickles by reference, among them a submodule of a package that a function it
  pickles by value names in its own code (`company.local.value()` in the stage function, not
  inside a lambda), where cloudpickle pickles that submodule by reference. An import that raises
  there breaks the worker pool, and each stage the pool runs fails with loky's `A task has failed
  to un-serialize`.

A recorded module outside the covered set makes the result not reusable: the stage succeeds and
logs one warning naming the modules; its lock carries an `uncovered-import:<modules>` key no
fingerprint matches, so the next `repro` reruns it and `status --explain` and
`repro --dry-run --explain` report "Previous run imported modules its fingerprint does not cover";
and no run-cache entry is filed. A marked lock is never satisfied from the run cache
(`skip.decide` takes no row for it), and the flagged run deletes any
run-cache entry at its own input hash, so an entry an earlier run or `pivot commit` filed there
cannot restore an output the check never saw. `pivot commit` carries that key into the lock it
writes when the static fingerprint is otherwise unchanged, files no run-cache entry for it, and
deletes any entry at its input hash (`skip.carry_rerun_marks`). A commit that records outputs
against the code on disk now (the "trust me" path: outputs placed by hand, or a run's own outputs
after an edit to the stage's code) keeps the mark the previous lock or a `--no-commit` run's record
holds for that code: each speaks for a run of its own static code on its own inputs, and which
modules a run imports can depend on its inputs. When neither is of the code and the inputs on disk
now, one holds this mark for other code, and nothing the commit carries holds it, `pivot commit`
refuses the stage, naming it, and writes no lock and no run-cache entry: the fingerprint never
sees the import and the mark was set for the old code, so the commit has no mark to record, and
the bare fingerprint would let an edit to the imported module serve those outputs as cached;
`pivot repro` runs the stage instead. A limit: over a lock of the code now on other inputs, with no
mark anywhere, the commit records no mark, as before, since no run saw the code now on the inputs
now. `pivot verify` reports a marked stage as failed, with the uncovered-import reason, until it
reruns without an uncovered import.
Under `--no-commit` the warning adds that `pivot commit` keeps the mark when it records these
outputs. A user class reached only through a loaded input (an object in a `loaders.Pickle()` input
whose class the stage never names) counts as a module the stage imported, because unpickling
imports its module while the stage runs; naming the class in the parameter's annotation
(`Annotated[Box, loaders.Pickle()]`) covers it.

The warning's fix is a static import with the module read by name in the stage's own code
(`pkg.mod.NAME`, or `pkg.mod` passed itself), which the walk then covers, or `StageParams`. An import
in `pipeline.py` alone does not add the module to a stage that never reads it, and a body import
that only silences the warning leaves values read through the object a dynamic import returned
untracked, like the local-alias read in [What Gets Tracked](#what-gets-tracked). A
`@no_fingerprint` stage is not checked (`WorkerStageInfo.no_fingerprint`): its `code_deps`
declaration is its contract.

The check does not see these paths. Most behave as they would without it; three rerun a stage that
would otherwise be reused: a thread that existed before a covered import, a thread left from an
earlier stage (a covered thread of that stage included) that imports while a later stage runs, and
a thread native code starts outside `_thread`. Each has a remedy:

| Path | Remedy |
|------|--------|
| Reading a module already in `sys.modules` without an import; `importlib.reload` | Import the module where the stage reads it |
| A warm `EntryPoint.load()` or `importlib.__import__` of a user module another stage already made resident | It does not create a new `sys.modules` key, and the loader may hold an importer before the hook: it is not fingerprinted, as on main. Import the module statically |
| Private import machinery; a loader that replaces a key already in `sys.modules` or never registers one, such as `runpy.run_path("helpers/lib.py")` and `runpy.run_module("toplib")` for a top-level module | Import statically, or move the value into `StageParams` |
| An import in a child process | Declare the code the child runs as an input, or use `@no_fingerprint(code_deps=[...])` |
| An import from a thread that outlives its stage | Join the thread before the stage returns. Its import is charged to whichever stage is running, which then warns and reruns where it would otherwise be reused, or to none. A covered thread still running in a later stage is not covered for that stage |
| A covered module hands work at import time to a thread that existed before its import, such as a pool an earlier import created | That thread is not a covered thread, so its imports are counted: the stage warns and reruns. When an earlier stage in the same worker started the thread, whether the stage warns depends on which stage ran first there: where the covered import itself starts the thread, the thread is covered and the stage caches. Start the thread or pool inside the module, or import the module statically |
| A thread native code starts outside `_thread`, such as one a C extension starts or `pthread_create` called through `ctypes` | No start hook sees it, so it is not a covered thread: its imports are counted, and the stage warns and reruns where it would otherwise be reused. Import the module statically |
| A covered thread imports a user module unrelated to the covered module | It is excused and not fingerprinted, as on main: an edit to it is seen only through values the stage reads from the covered module, or when the covered module changes. Import user modules statically |
| While any thread is inside a covered import, or any covered thread of the stage runs, another thread registers a user module without the hooks (`importlib.util` and `exec_module`, `EntryPoint.load()`, `importlib.__import__`) | It is excused with the covered import's own, so an edit to it is seen only through values the stage reads from the covered module, or when the covered module changes. A hooked import on that thread is counted. Import user modules statically, or before starting threads |
| A user module that a covered module loads at import time through `importlib.util` and `exec_module`, `EntryPoint.load()` or `importlib.__import__` | It is excused, as on main, and not fingerprinted itself: an edit to it is seen only through values the stage reads from the covered module, or when the covered module changes. Import it statically |
| A package resource read through `importlib.resources` (`files(helpers).joinpath("table.txt")`) | It is data, not code: declare it with `pipeline.input` |
| A module created without a source file (CPython's `pyexpat.errors`, Cython's `_cython_3_3_0`) | It has no source to fingerprint; a change to it is a change to the library or interpreter that created it |
| `pivot repro --no-commit`, then `pivot commit` of outputs edited by hand since that run | `pivot commit` records them against the static fingerprint, the "trust me" path, with the marks of the lock and of that run's record that were set for the same static code. When neither the lock nor the record is of the static code and the inputs on disk now, it refuses the stage over an `uncovered-import:` or `unreadable-source:` mark either holds for other code, which the commit has no source for, unless it carries such a mark anyway; an `edited-source:` mark alone refuses nothing, since it says only that the run's modules changed after Pivot loaded them, and a run of the code on disk now in a new pivot process records the same fingerprint without it. Outputs the run wrote, unchanged since, are recorded with the manifest the run kept in StateDB (`nocommit:<stage>`), its mark included, so the stage still reruns; when an input or a param of that run changed since, `pivot commit` refuses the stage, unless the record is stale and the lock already records those outputs with the current inputs: then it records the lock's manifest plus the run's marks when the static code is the same (`skip.carry_rerun_marks`) |
| A result cached by an earlier Pivot version | If its static fingerprint is unchanged, it may be reused from its lock, which Pivot reads as it is, when that lock records only directories. An earlier Pivot recorded no executable bit for a single file, so a lock that records one holds a file entry with no `isexec`: `skip.check_stage`, the lock comparison within `skip.decide`, calls its stage changed, with the reason `Lock written before Pivot recorded executable bits` when no other reason applies (`--force`, code, params, a dependency's bytes, output paths, a rerun mark, unavailable reads), so the stage runs once and the check sees that run. No run-cache entry or shared row an earlier Pivot wrote is read: every run key holds each file dependency's executable bit and a marker of this key format (`run_history.stage_run_key`), so it matches no key an earlier version computed. `_CACHE_SCHEMA_VERSION` keys only the fingerprint caches in state.lmdb, not the lock or run cache. A stage whose static walk reaches a user class method or a user module gains entries in its manifest, so it reruns once as Code changed after the upgrade. That accepted one-time rerun writes the current manifest; later runs reuse it until code or inputs change. Run `pivot repro --force <stage>` once to re-check a stage you know imports dynamically. Upgrading from 0.10.4, a stage that reaches a library installed from git, a local path or a local archive gains that library's `dist:` key, so it reruns once as Code changed; so does a stage that reads the project's module through a library package (`company.local.f()` after `import company.local`, where `company` is a namespace package shared with an installed library), which gains that module's `module:` and `func:` entries (0.10.4 ran such a stage without them where its worker imported the module by name, from a `PYTHONPATH` entry or a `src` layout, and failed it in the worker where discovery sent the module by value); a stage that reaches neither keeps its code manifest, unless its recorded class identity or sourceless hash included an exact empty `__annotations__` dict, or an exact `__slotnames__` list of exact strings matching the list Pivot computes from `__slots__` without user or metaclass code. Those entries no longer count, so it reruns once as Code changed. A stage whose nested code (a lambda, a generator expression, a nested function or class body) reads an attribute named like a module-level value, or only assigns or deletes a global, loses that value's false entry and reruns once as Code changed (a stage Pivot refused for that value now runs). A global that nested code reads is still recorded. The same upgrade moves `_CACHE_SCHEMA_VERSION` from 43 to 49, so each stage's manifest and each function's AST hash are computed once more instead of read from their caches; that alone reruns nothing, because the `byname:` and `submodule:` entries the new version records never reach a lock, and the names of each function's defaults, which a manifest-cache entry now records, are in no manifest. Upgrading from 0.5.6 or earlier, every stage with outputs reruns once as Code changed, because each output's tag (`out:<key>:tag`) joined the manifest; that run is checked, so it marks a stage that imports dynamically |

### Held pipelines and programmatic predictions

`pivot.api.stage_decisions` predicts a held pipeline without running or restoring
stages. It returns stages and mapped instances in execution order, plus templates
not yet expanded, and excludes orphaned instances. Each `StageDecision` has
`stage`, `outcome`, `source`, `reason`, `run_key` and `waits_on`. The outcomes
are described under [The skip decision](../concepts/caching.md#the-skip-decision);
`source` is `local`, `remote` or null, independently of CLI JSON's optional field.

The call checks the pipeline's root source files and the load-time digest of
each source record used by each decided stage's fingerprint. That includes the
stage's own function and transitive user helpers outside the project root.
Declared-file fingerprints also contribute their recorded file digests.
A stage whose fingerprint fails is held to each file the failed attempt read and
to the file of the module that defines its function, from the same records.
The baseline is the bytes compiled at load, not a later read of the edited file.
If a tracked file changed, disappeared or cannot be read, the call raises
`PipelineConfigError` naming it before returning any decisions. Load the
pipeline again; this API never reloads it. A state-directory move since load
also refuses the call.

`single_stage=True` predicts `pivot run` from workspace input bytes. Selected
targets wait only on an earlier selected target; with `targets=None`, it
decides as `pivot run` with every stage named, so a reader of a stage that runs
waits on it, and later stages read what earlier restores leave. It never reads
remote rows, and combining it with
`remote_run_cache=True` raises `ValueError`. Otherwise `remote_run_cache=None`
uses `remote.run_cache`; false disables only remote rows, never local rows.
Unknown targets raise `StageNotFoundError`, mapped targets refuse single-stage
mode, and an unusable requested remote raises `RemoteError`.

A value reassigned within the caller's process, with unchanged source files,
is outside this file-based promise. The
[Programmatic API reference](../reference/pivot/api.md) is generated from the
`pivot.api` docstrings by `docs/gen_ref_pages.py`.

### Code Edited After Discovery

A stage's fingerprint describes the code its worker runs, and that code is the code discovery
loaded, not the files as they are when the stage starts. Discovery pickles `pipeline.py` and the
other modules under the project root by value, so a worker runs the functions the coordinator
compiled when it imported them. Fingerprinting reads source through `inspect.getsource`, which
reads `linecache`, and `linecache` reads a file again when its size or mtime changes. Outside
watch mode a stage is fingerprinted when it is ready to run, so a file edited after discovery (by
an upstream stage, or in an editor while the run continues) would be hashed as edited while the
worker ran the loaded version, and the next run would report the old output as cached.

So the record is about the module, not the loader. `discovery._ProjectSourceLoader` records the
bytes each user module was compiled from (`loaded_source.record`). Every other user-code module
(`fingerprint.is_user_code`) that an import finds passes the recorder, which wraps its loader
(`discovery._RecordingLoader`): an editable install's meta-path finder, a zip on `sys.path`,
`importlib.util.spec_from_file_location`, and the loader any finder on `sys.meta_path` returns. A
module the recorder loaded without recording it is recorded at the end of discovery
(`loaded_source.record_user_modules`) and in a worker at each import its hooks see
(`loaded_source.record_modules`, also run for the modules unpickling a stage imports) and when a
stage returns.

The source record belongs to the module object a recorder loaded, not just its name or current
`__file__`. `loaded_source` publishes complete immutable payloads through a forward link
(`dict.setdefault(None, candidate)`), taking no source lock. Readers snapshot one payload;
writers prepare outside publication and rebase against any newer payload before publishing.
A scanner cannot replace a record already claimed for that object, whether the record is
readable, provisional or unreadable. A recorder always replaces the previous execution's
record, including a readable-to-unreadable reload, and clears any unseen mark in the same
published payload. A fallback record gains its unseen mark in the same payload, not afterward.
Because publication holds no lock, displaced module finalizers, cyclic-GC callbacks, weakref
callbacks and reentrant imports can read and record source without deadlocking against the
import lock. `test_source_owner_finalizers_can_reenter_reads_and_recording`,
`test_cyclic_gc_finalizers_can_reenter_source_recording` and
`test_source_publication_callbacks.py` cover these boundaries.

Both scanners leave an exact `discovery._ProjectSourceLoader` module unclaimed while its
namespace has no `__builtins__` key and its recorder has not claimed it. `get_code` records the
compiled bytes before returning code for `exec`, and `exec` installs that key before running
the body. Snapshots omit that pending module instead of judging it unreadable. Subclasses,
same-named foreign loaders and a present but empty `__builtins__` do not qualify.
`_RecordingLoader` keeps its provisional rule; a fallback judgment does not count as an inner
recorder's result for `recorded_since`.

Code provenance follows each compiled run rather than a filename's latest record. Functions and
methods select their recorded run by code-object identity and actual `__globals__` namespace.
Classes carry an exact fresh integer marker in place of the compiler-generated `__firstlineno__`
constant when that constant slot is not shared with user code, so classes keep the source of
the run that built them while `C.VALUE is int("1")` remains intact on shared slots. A shared-slot
class is readable only while its resident module object has completed exactly one execution; a
class with no `__firstlineno__` keeps structural hashing; code with no source file of its own
takes the code-object hash; unknown user code and overlapping executions of one module object
take the native `unreadable-source:` path.

Runs kept only for verified or shared-slot class lines require a live resident module owner.
Dead code and classes release obsolete source bytes; retired origin names remain excluded from
source-free admission. A user function's actual globals or recorded code also establish its
classification when its source is a ZIP member rather than a filesystem file. This classification
does not bypass its code-object source check.

For a module imported before recording began, verified source captures functions through raw
wrapper metadata, closure cells, containers and partials. Only functions whose globals are that
module's namespace and whose code equals the code its verified bytes compile to gain its source
authority (CPython's code equality compares bytecode, constants, names and line table). A `def`
computes its defaults outside the function's code, so such a function must also carry the
defaults of its `def` in those bytes: the same parameters have defaults, and each default the
`def` writes as a literal matches that literal. A scalar matches by value and exact type, a
float's sign included, and a tuple by its exact type, its length and each item: the bytes give
such a value whole, so a function that carries another one did not get it from them. A list, a
dict or a set, also one inside a tuple, matches by its exact type alone. That is safe because the
fingerprint compares each literal default's live value with its literal and records one that
differs by value (see [Module-Level Values](#module-level-values)), so a container default from
other text, or one the module filled before Pivot recorded its file (a memo dict, a registry
list), still changes the stage's manifest. A check of a container's items would make a preloaded
module's own memo or registry function unreadable, and a container default of an unreadable
function makes its stage fail. A lambda's defaults, and a default the `def` writes as any other
expression, are read from the live function by the fingerprint, so they need not match. A
function compiled from other text under the same file and first line, or carrying defaults that
do not match its `def`'s, stays unreadable. The identity-checked walk visits the complete finite
graph, skipping exact source-free scalars, so unrelated data cannot hide later declarations. It
does not call wrapper attribute hooks. Library classes, including frozen standard-library
classes, need no user-source witness and add no unreadable-source mark.

Limits of this authority, which arise only when other text compiled under a preloaded module's
file name gives a function the same code as the file's:

- The content of such a function's annotations is read from the file's text, not from the
  function.
- The bounds and constraints of such a function's type parameters are read from the file's text,
  not from the function.
- Such a function and the file's own function of the same qualified name take the same manifest
  key. When one stage reaches both and their values under one entry differ, the stage is refused,
  and the error says that both claim the file's definition
  ([Objects That Share a Manifest Key](#objects-that-share-a-manifest-key)).

An ordinary edit of an annotation or a bound changes the file's bytes, so the stages that use the
file rerun. Even for such a function, other annotations, bounds or constraints change behavior
only for code that reads annotations or type parameters at run time; the fingerprint already
reads the live classes and modules that annotations name.

Registry reuse is invalidated by every source-authority revision, even if the old functions
remain alive. A reload can rebind a helper that the stage reads through its module, or
reexecute identical bytes and change a tracked global. Live checks of the old subjects alone
do not prove those bindings stayed the same. Pin and transport bookkeeping do not advance
this revision.

Registry reuse also checks default arguments (`SourceEvidence.reusable`). A library caller that
keeps one `Pipeline` object across calls can assign a function's `__defaults__` or
`__kwdefaults__`, or change a list default in place after the first fingerprint. A `pivot`
command builds a new pipeline, as does each engine reload, and stage code runs in workers. No
command-line or engine path is known to change a coordinator default after the first fingerprint.
Before returning a kept fingerprint, `StageRegistry.ensure_fingerprint` checks the defaults its
computation read, on a cold walk, a successful manifest-cache hit or a loader-method walk:

- Each function whose defaults the computation listed still has defaults of exactly the same
  names, the empty set included. A default added, also a function's first, or removed makes the
  lookup compute again although every default the computation read still matches. Removing a
  default and later restoring it computes again at each step.
- An exact `bool`, `int`, `float`, `str`, `bytes` or `None` default compares by exact type and value
  (`fingerprint.equals_literal`): `-0.0` does not match `0.0`, nor `True` match `1`.
- A default that equaled its file literal when the memo was made compares with an independent
  snapshot of that literal, with exact types at every level. The snapshot comes from
  `ast.literal_eval`, not from the live default, so the first in-place change to a literal list
  is detected. Each container's size is compared before its items. A tuple, list or dict
  compares item by item; a set requires equal sizes and member coverage in both directions.
  Each live member must match a literal member, and each literal member must match a live
  member. Matches need not be one-to-one: distinct NaNs with the same repr compare alike.
  Every member comparison keeps the literal member as its second argument. Member-comparison
  work in Python is linear in the source literal's size without sets and at most quadratic
  with sets, including sets inside lists or tuples. It does not grow with the replacement's
  width or depth. Native iteration has a separate cost: CPython scans the live set's or dict's
  storage, which can exceed its member count after removals. Each set comparison snapshots
  immediate member references in one native scan before pairwise matching; dict keys and
  values use separate ordered passes.
- Every other valid default compares by identity (`is`) with the actual object the computation
  read. This includes a changed literal container, a `StageParams` instance, any scalar subclass,
  a tuple or frozenset of scalars named by the `def`, a regex, a function, a class, a module, a
  partial, an enum member and `ArtifactHandle` wiring, including a list or tuple of handles. The
  same object keeps the memo; assigning another object makes it compute again. No valid default
  category requires recomputation at every lookup.

The memo check runs no code of a default, a parameter name or a defaults container. A parameter
name must be an exact `str` before the evidence retains, hashes or compares it. During a lookup,
`__defaults__` and `__kwdefaults__` must be an exact `tuple` and `dict` before enumeration, and
every current name must be an exact `str` before the check builds its actual-default index.
Otherwise, or if a function has died, the names of its defaults differ from those the
computation listed, or a default is absent or mismatches, the lookup computes the fingerprint
again. Each function's defaults are enumerated and indexed at most once per memo lookup: O(D)
work for D defaults, the comparison of their names included, plus the source-bounded literal
comparisons. The actual index is local to that lookup, not a persistent cache of values.

The evidence holds each function weakly. For an identity comparison it holds the actual default
object strongly, not just its id, so a replacement cannot match by reusing a dead object's id.
That object may itself be or contain code, which then stays alive while the memo retains it.
In-process deep copies (`Pipeline.include` copies a stage's info) share these expectations,
default names included, rather than copying the identity objects.

Memo reuse is separate from source consistency. `until_current` checks only
`SourceEvidence.current`, so an unwitnessed default prevents later memo reuse, not completion of
the computation that read it. Default evidence merges through nested attempts; a failed
manifest-cache candidate does not contribute it. Generic source observations do not inspect
defaults. These checks change no manifest entry and no rule about which values are accepted.
A successful manifest-cache hit records the same expectations as a walk; it reads the source
literal for each default that is not a scalar, handle, `StageParams` instance or user scalar
subclass. The function's definition is parsed once per `fingerprint_pass()`, and at each such
read outside one.

A manifest-cache entry records one read of each walked function's defaults (`ds`): their sorted
names that are exact `str`s and the count of all its defaults, so a name that is a `str` subclass,
which `__kwdefaults__` accepts as a key, is counted but never sorted or compared. A hit lists them
again, as the walk and the `d:` read list them, inside the computation, and records them for the
memo, so an entry written before a default was added or removed misses, also inside one
`fingerprint_pass()`, where a helper read as a global keeps the identity token it had when the
pass first read it. A defaults container that is not an exact `tuple` or `dict` is listed too,
but it leaves the attempt's defaults unwitnessed, so no memo of that attempt is reused. Entries
written by `_CACHE_SCHEMA_VERSION` 46 or earlier hold no such read, and the version is part of
every entry's key, so none of them is read.

For a library caller retaining one `Pipeline`, an in-place change to an identity-compared
default is not detected. In particular, once a list differs from its literal and the memo
records it by identity, a second in-place change keeps that memo, although an uncached walk
would record the changed value. This is an accepted retained-pipeline limit, alongside the
existing limit for other captured state: a module attribute or closure cell that the caller
changes is not checked here. The check covers default arguments only, not generic captured-value
replay.

Pickling a registry or pipeline omits live source checks and invalidates the corresponding
fingerprint caches, including included stages and mapped templates. Definitions, parameters,
handles and wiring remain. These serialization copies do not change the live objects;
in-process deep copies retain their own evidence with the same copy-safe source identities.

Source selection follows non-code wrapper metadata iteratively, checking object identity for
cycles rather than limiting chain length. Metadata cycles cannot exhaust Python's recursion
limit. The fingerprint walk retains its existing loop and by-name boundary decisions.
Unreadable records retain the recorder's specific reason.
A failed import removed from
`sys.modules` supplies no resident module for a separate source-trust warning; escaped partial
code still fails its own source-provenance check.
Bound-method layers are normalized iteratively before wrapper metadata is read, retaining the
terminal function's globals; the fingerprint walk still owns receiver and state semantics.

For `@no_fingerprint`, the declared-file scope applies to the stage body. Its normal loader
walks still contribute code and `owner:` entries, and their source trust is checked before
lock and run-cache reuse. An unreadable or edited loader source cannot bypass
those checks just because the stage body uses file hashes. Undeclared helpers reached only
by that body do not gain source-trust checks.

A `@no_fingerprint` stage's body keeps whole-file hashing and walks no value the stage captures:
apart from the submodule scan above, which checks the type of each global and cell its own code
names, nothing reads its globals, cells, instances or containers, so its cost does not depend on
what the stage reaches. Each declared file is the stage's own file or a `code_deps` entry.
Both source readers (`loaded_source.modules_from_files` and `modules_without_one_run`) select
paths in one direction: the original spelling and its absolute spelling take precedence over
current resolution, and a matched record adds only its captured real origin, not other aliases
or its other filename. Absolute spelling preserves symlinks and `..` after them. With no record
under either spelling, the caller supplies the resolution through its workspace view: the disk
for the run, the run's earlier writes for a prediction. Thus, if F ran twice through A and A is
retargeted to G, declaring A or F remains refused, while declaring G directly stays clean even
after G loads once through A. A link the run removes cannot supply a module record through its
old disk target to a prediction.

The file takes the native `unreadable-source:` path when its record has no readable bytes or
Pivot cannot show that its recorded module objects ran exactly once. The latter check reads one
payload's module records, resident owners, retained runs, live class markers, live module owners
and persistent repeated-file facts, never captured values. A second execution records the fact
for the owner's captured origins, loaded spellings and module names in the same atomic
source-authority publication as its execution or claim, whether or not a fingerprint is
requested. A clean replacement owner cannot erase it. Original-spelling facts are read before
resolving a declaration, so a retargeted link retains its refusal after ordinary records vanish.
These refusals produce an empty `file:` entry and native mark before disk fallback or a
missing-file error. A clean once-run file keeps its recorded digest
(`fingerprint.source_file_record`); a truly unrecorded file keeps its disk hash or missing-file
error.

A run before Pivot saw the object counts as one: one whose bytes `_verified_source` accepted, or
one Pivot cannot rule out when its loader starts on an object it has not seen run. The evidence is
whether one of Pivot's loaders created this module object for the import it executes. Every fresh
import calls its loader's `create_module` before `exec_module` (the import system and
`importlib.util.module_from_spec` both do), so `_ProjectSourceLoader` and `_RecordingLoader` note
each object they create (`loaded_source.note_created`), and the claim of the object's first
execution clears the note. Module code defeats that record only by calling Pivot's own
`loaded_source.note_created` on purpose: a forged identity of the same kind as forged class
identity (below), which Pivot does not defend against. `importlib.reload`, an
`exec_module` call on an existing object and an import by another loader before Pivot's recorder
create no object through Pivot's loaders, so each counts an earlier run unless Pivot recorded the
object's runs itself, also when that earlier run deleted every name it bound and `__builtins__`.
An object one of Pivot's loaders created shows a run only in its namespace. Module creation
(`types.ModuleType` and `module_from_spec`) sets only `__name__`, `__doc__`, `__package__`,
`__loader__`, `__spec__`, `__file__`, `__cached__` and `__path__`; `exec` adds `__builtins__` and
the body adds the names it defines, so any other key shows a run, and a body that deletes
`__builtins__` still leaves its own names. The rule reads the namespace's keys once, so a key
another thread adds while it reads cannot hide an earlier run, and it counts a key that is no exact
string (a `str` subclass included) as a run's without running that key's code. The note lasts from
the object's creation until Pivot's first execution of it, however long that is: the import system
puts the object in `sys.modules` before `exec_module`, `importlib.util.LazyLoader` runs
`exec_module` only at the module's first attribute access, and a caller that runs the body without
Pivot's loader leaves the note in place until then. Code that runs in a noted object in that window
and leaves no key there is not counted. User code that gives a fresh module any other key before
its first run causes a rerun, never a stale result.

The coordinator checks declared-file source state before reuse through
`worker.effective_source_fingerprint`; workers check their own state before and
after execution through the same readers (`stage_code.used_modules`). Required
transient `WorkerStageInfo.declared_code_files` holds the original absolute
spellings from `code_files.declared_files`, not reconstructed `file:` paths; AST
stages carry `()`. Native refusals join loader code and `owner:` trust checks.
Current evidence vetoes matching locks and local or remote row reuse; worker
evidence marks the outgoing lock even after ordinary helper records disappear.
The checks do not mutate the incoming fingerprint. The paths add no fingerprint
content, and repeated-file facts are neither serialized nor synchronized.

The cost is reruns in a long-lived interpreter. In `pivot repro --watch` or `--serve`, once a
module object of a declared file runs a second time, every `@no_fingerprint` stage declaring its
affected origin or loaded spelling reruns until interpreter restart, even when nothing it reads
changed. This includes new stages and fresh replacement module objects after all old values and
stages disappear. Fork without exec inherits the refusal. Small metadata remains per affected
file origin, loaded spelling and recorded module name, not per execution. Dead source bytes,
code and class markers still reclaim independently: each source-authority publication checks a
bounded number of them, the reloaded owner's own first, and `loaded_source.prune` reclaims all of
them and owner/run histories. A fresh interpreter can cache an ordinary once-run file again.
Unrelated direct files, including a clean different file under the same module name, stay clean.
AST-fingerprinted stages keep code-specific reuse and fresh-object recovery when all reached
code has valid provenance; shared-slot classes keep their one-execution rule. The cost is a
rerun, never a stale result.

Forged class identity is a documented limit of class-body attribution: copying a class body's
namespace (marker included) onto another class, compiling a foreign class body with the module
and admitted line of a verified initial-source class or a shared-slot class, or replacing a
marker with another admitted class's line can cause Pivot to describe that class body with
bytes that did not compile it. Functions and code objects inside that class keep their own
independent code-object provenance checks.

`test_loaded_source.py` covers ownership and deferral in
`test_recorder_record_wins_over_an_admitted_unseen_scan`,
`test_recorder_record_is_not_marked_unseen_after_a_scan`,
`test_pending_pivot_source_is_not_judged_before_recording` and
`test_only_an_unexecuted_exact_pivot_source_loader_is_deferred`.
`test_reload_execution.py` and `test_reload_class_markers.py` cover per-run function and class
provenance, class markers and shared slots; `test_source_free_origins.py` covers source-free code;
`test_owner_contributions.py` covers `owner:` contributions; `test_reload_reuse_tiers.py` and
`test_reload_cli_repro.py` cover native unreadability across reuse tiers; and
`test_declared_file_one_run.py` covers the `@no_fingerprint` one-run rule through both trusted
routes (`test_row23_file_hash_*`, one of them through the CLI in `test_reload_cli_repro.py`).
`test_covered_threads.py` exercises the discovery and post-stage scanner paths through the CLI;
`test_startup_import_respects_recorder_order_in_the_initializer` covers worker startup.

The recorder trusts a loader's source only where Pivot can show the code that ran is the code it
read (`discovery._RecordingLoader.exec_module`), and records every other loader's module as
unreadable. A list of loaders to distrust leaks: each loader shape it does not name (a proxy
around CPython's loader, a loader that runs CPython's inside it, CPython's own `SourceFileLoader`
definition on its private bases, a `FileLoader` that caches its own bytecode, a zip holding a
`.pyc` beside its `.py`) serves a stale result as cached. So the rule names what is trusted, and
a new loader shape is unreadable by default:

- CPython's exact `SourceFileLoader`, which accepts mtime-checked bytecode for an edit that keeps
  the size and whole-second mtime, is replaced with `_ProjectSourceLoader`, which records the bytes
  it compiled or validated checked-hash bytecode against.
- A zip importer (`zipimport.zipimporter`) whose spec names the `.py` member as its origin: Pivot
  compiles the member's bytes it read and runs them itself, as zipimport compiles a source member
  (line endings normalized), and records those bytes. The spec's origin is the word of whoever
  built the spec, not the member zipimport runs: zipimport's `exec_module` searches the archive
  again, tries a `.pyc` member first (CPython 3.13 `zipimport.py:290`) and runs it when its header
  matches the `.py` member's zip time, to within 1 s, and size (`:658-660`, `:690-695`), or when it
  is hash-based and either unchecked or matching the source's hash. A finder that builds the spec
  itself (`spec_from_file_location(name, "<archive>/m.py", loader=zipimporter(archive))`) gets a
  `.py` origin while zipimport would run the `.pyc`; running the bytes Pivot read closes that, and
  the gap between Pivot's read and zipimport's. A spec zipimport's own finder built with a `.pyc`
  origin (it found such a member) is unreadable.
- A module Pivot's own loader recorded during this execution, inside another loader that wraps it:
  a finder modelled on dd-trace-py's ModuleWatchdog finds the module through the rest of
  `sys.meta_path`, Pivot's recorder among it, and wraps the loader it gets. The record that inner
  recorder made stands: readable where Pivot's loader compiled the source, and unreadable, with
  the reason that names the real loader, where it judged one Pivot does not trust. A record from
  before the execution (an earlier import, before `importlib.reload`) does not count, nor the one
  a worker's import hook makes while the module's body imports a submodule. Pivot trusts that such
  a wrapper runs the code its own loader compiled for the module, and nothing else: a wrapper that
  asks Pivot's loader for the code (which records it) and then runs other code is not detected, a
  stated limit no known tool reaches.

Current unreadable-source evidence vetoes lock and run-cache reuse, even when the
stored lock has no `unreadable-source:` mark. An unreadable module's record carries its reason.
The first stage in each process that uses it logs that reason and the fix: import without that
loader, or accept that the stage reruns.

A failure discovered only during execution cannot prevent that execution from being skipped
until Pivot observes it. Once an observed run uses the unreadable module, its lock carries the
mark and later runs rerun. Each rerun still runs what that loader runs, possibly stale bytecode.
A `pivot commit` of outputs no run recorded (the "trust me" commit) preserves marks from a
previous lock or `--no-commit` record for the current static code. It refuses the stage if
neither record describes the current code and inputs, one holds a mark for other code, and the
commit would carry no mark. If a failure is visible only during execution and neither record
has its mark, that commit can write an unmarked lock. The next run can then report the stage
as cached. This limitation does not override unreadability already observed by current
fingerprinting.

A loader with only PEP 302's `load_module` and no
`exec_module`, which CPython 3.13 still imports with an `ImportWarning` (its import system calls
`load_module` "slated for removal in Python 3.15"), is left unwrapped, so the import works as
without Pivot; no recorder sees its module compile, and it is judged as below, where its loader
makes it unreadable. A loader a module calls itself (`SourceFileLoader(...).load_module()`, or
`spec_from_loader` and `exec_module`) passes no import hook, so its module is judged as one no
recorder saw compile.

A user module that no recorder saw compile was imported before discovery installed the recorder,
by `sitecustomize` or a `.pth` import line (in the coordinator, and in each worker before its
initializer runs), by the program that runs Pivot or by a finder ahead of the recorder, or it was
loaded by a loader a module called itself. `loaded_source.record_unseen_modules` runs at the end
of discovery, in `core._init_worker`, and in a worker after each stage
(`worker._untrusted_modules`), so a worker judges every user module it loaded, whatever loaded
it, as the coordinator does, and marks a stage that used one whose record there is unreadable or
differs from the coordinator's. Each such module is judged by `loaded_source._verified_source`,
which records the module's file when those bytes are shown to be the bytes it was compiled from:

- its loader is CPython's own `SourceFileLoader` (a subclass may run transformed text);
- the file's change time (`st_ctime`) is at least 2 s older than the process start. The start is
  read on Linux from `/proc/self/stat` against the boot clock, added to the boot's wall-clock
  time, the smaller of its value when Pivot was imported and now, so a step of the wall clock
  after the import cannot move the start later (psutil elsewhere); a change time from that start
  to one clock tick past the start as the clock read at Pivot's import gives it, both from one
  reading, is said to be just before the start or while the process runs. The three errors that can make
  an edit look older than it is share those 2 s: a file system that keeps whole seconds (ext4
  with 128-byte inodes stamps a change up to 1 s before it happened), the kernel's coarse
  timestamps, and a forward step of the wall clock between an edit and Pivot's import, which the
  margin covers up to 2 s where change times are exact and to about 1 s where they are whole
  seconds. A file system that keeps change times in 2-second steps (FAT, Linux's `vfat`) spends
  the whole margin: on a FAT32 loop mount every change time is an even second, so an edit reads
  as up to just under 2 s early (1.7 s in eight edits measured). There the margin covers no clock
  step and no kernel tick, and an edit made in the first milliseconds of a process, before the
  interpreter's own startup has reached any import, can read as older than the start. Linux's FAT
  driver also keeps no change time on disk: it sets an inode's change time to its modification
  time when it reads the inode (`fs/fat/inode.c`, `fat_fill_inode`), so once the inode is read
  again, an edit whose modification time a tool put back has its change time put back too, and
  only the bytecode check below can catch it. Both are stated limits for a project on such a file
  system. Every import in the process then read these bytes;
- the bytecode that loader may have run instead is the code of these bytes. A cached file that
  has not changed since the start is the one the import saw: either CPython's check rejects it
  for this source, or its code (`marshal`) equals the source compiled now, which catches the
  edit that keeps the size within the second its predecessor was cached. A cached file written
  since the start must be mtime-checked bytecode of these bytes: CPython's import writes that
  only after rejecting the file it found for this same source. With no cached file, its directory
  must not have changed since the start.

Otherwise the module is recorded as unreadable, with the reason in its record
(`path\0\0reason`), and `check_stage` logs the reason once per process when a stage uses it, in
addition to the stage's own warning. The cases that fall there: a file edited after
the process started or less than 2 s before it (an edit during startup, a module a long-lived
process loaded and then edited, or an edit just before `pivot` ran, which costs that one run), a
module loaded by any other loader, stale or replaced bytecode, a cached file that cannot be read,
a platform that does not report the process start, and a process forked without exec after it
imported Pivot (`os.register_at_fork`), whose modules its parent loaded before it started. Each
costs the same as a sourceless module: the stages that use it rerun on every run in that process
and file no run-cache entry.
Two cases are not detected. A process forked without exec from a parent that imported the module
before it imported Pivot: start Pivot in a process of its own, as the `pivot` command and its
workers are. A forward step of the system clock between an edit and the start of a pivot process
can make that edit look older than the start once it passes what the 2 s margin leaves after the
file system's timestamp granularity (about 1 s where change times are whole seconds, 2 s where
they are exact, none where they are in 2-second steps); so can a file system that stamps change
times with another machine's clock (a network file system's server) that far behind this one.
These fallback records belong to the import session: `loaded_source.prune` drops them when it
ends, so the next discovery judges the modules again. Prune prepares a candidate payload from
the current snapshot, resolves resident module ownership outside publication, and rebases on
retry so a concurrent recorder publication keeps its record, aliases and pinned lines, as
`test_prune_does_not_delete_a_record_published_after_its_old_decision` checks. A recorder's
record stays while its owned module object stays resident, even if its `__file__` disappears or
changes. A new object at the same path does not inherit ownership unless `record_modules`
performs its supported same-file self-replacement transfer.
`test_source_ownership_follows_the_loaded_module_object` covers the object lifetime and transfer.

Discovery's path hook and the module recorder are installed only while a discovery imports;
`discovery._remove_import_hooks` gives CPython's machinery back when it returns, fails or is
interrupted. The session itself (its modules, its `sys.path` entry and its records) lasts until
the next discovery ends it. A worker installs its own loader and recorder for its life
(`discovery.install_user_code_loader`).

Fingerprinting reads the recorded bytes selected by each code or class witness, not the file on
disk: `loaded_source.getsource` decodes lines from the witness's captured bytes and extracts
the block with `inspect.getblock`, updating `linecache` pins only as a derived cache reconciled
after publication; `fingerprint._source_digest` returns the recorded digest; and a
`@no_fingerprint` stage hashes each declared code file by its record's digest, or takes the
native unreadable-source path under the one-run rule above. A file no module was recorded from (a
`code_deps` entry that is not a module) is read through the decision's workspace view. Each
settle and prediction checks that file after the run's earlier ordered writes
(`code_files.current`). A restored file takes the digest recorded by `View.restored`; a later
removal makes it absent. A disk-file digest is reused only while its resolved path names the file
the cached fingerprint hashed, unwritten since: the same change time, modification time, size,
device and inode (`cache.is_unwritten`, `RegistryStageInfo.hashed_code_files`).

If a run's disk fingerprint is no longer current, the registry refreshes it together with its
source evidence, unsafe flag and hashed-file identities (`registry.refresh_fingerprint`).
A prediction instead computes through its own view without replacing that disk fingerprint
(`registry.fingerprint_through`). A failed disk fingerprint is not computed a second time
through the same disk view.
The lines are split as `linecache` splits a file (`tokenize.open`, universal newlines, a final
newline added), so an unedited project keeps its recorded fingerprints.
A worker imports by name each module discovery did not register by value, with the `sys.path`
loky gives it (the coordinator's, `""` replaced by the directory the coordinator started in; it
starts in the coordinator's working directory, and its `PathFinder` skips an entry that is not a
`str`), where an import session puts the project root first. A program that runs Pivot in its own
process (a notebook, a script, a test suite) may hold a module of that name loaded from another
file, which `import` in `pipeline.py` returns from `sys.modules`; the stage would then be
fingerprinted
from one module while its worker runs another, and an edit to the project's file would leave a
stale `cached`. So when a stage's fingerprint is computed, `loaded_source.check_worker_imports`
takes each module the manifest names (`fingerprint.by_name_modules`: the `module:` entries and
the `byname:` entries, a loader's included) that `sys.modules` held when the latest import session
started (`loaded_source.note_held_modules`; kept after the session ends, so a pipeline fingerprinted
after a later discovery found nothing is still compared) and still holds, leaving out a module
cloudpickle
sends by value and the program's `__main__` (a worker gets its functions by value). For each it
predicts, without importing anything, where a worker would import it (`loaded_source.worker_origin`,
`import_origin.find_spec`): a built-in or frozen module first, which no file shadows, then each
finder of `sys.meta_path` in order, `PathFinder` searching the worker's `sys.path` (its `str`
entries as loky gives them, `""` the directory the program started in and a relative entry as it
stands, each entry's finder asked by the module's full name), a submodule in its package's spec's
directories. Origins compare by resolved file, by kind for a built-in or frozen module, and for a
namespace package by its sorted resolved directories. Only where the prediction differs from the
held module does it start an interpreter as loky starts a worker (the same executable,
environment and working directory; `loky.backend.popen_loky_posix` imported before it is given
the worker's `sys.path`). That interpreter runs what a worker's start runs, `site` with
`sitecustomize` and the `.pth` files and loky's own imports, so their code runs once more. It
reports, on a file descriptor of its own, since startup code may write to stdout
(`import_origin.report_worker_origins`), the module its start already imported or else the spec
an import would find, and whether site's startup (`site`, a `sitecustomize`, a `.pth` import line
or a `usercustomize`) imported it, which a refusal names as its cause; a module only loky's start
imports is not marked so. To find a submodule it imports the packages holding it,
as a worker's import does, so their `__init__` runs there. Every suspect goes to that
interpreter, also one a prediction's view places elsewhere than the disk does (a module file a
restore of the run's earlier writes leaves, or one they remove): the interpreter is given every
change those writes make (`view_finder.overlay_records`), and each of its import lookups reads a
changed path as they leave it. A module the interpreter's start imported keeps that origin, as
in a worker; that start runs through the run's earlier writes, so the origin is the file a worker
started after those writes imports. A file that code it runs reads
itself, outside the import system, it reads from the disk: through a prediction's view, as the
disk stands before the run (an accepted case of
[the skip decision](../concepts/caching.md#the-skip-decision)).
The session's first such interpreter, for one `sys.path` and working directory, also confirms
every other held module the check's stores place elsewhere (`loaded_source._held_suspects`), so
a later check through the same changes takes its answers: a prediction starts an interpreter for
that first check and for each later one whose suspects no kept confirmation answers (a check
through other changes, or one of a module the first check's stores placed where it was held), a
restored file counted by its object's digest, not by where the interpreter reads its bytes
(`restored_records.confirmation_key`: an extension module's private copy is made again for each
check), and a run one for each stage check that follows a write of its own.
The check refuses the stage only when that interpreter also places the module elsewhere, naming
both origins, with the stage's other refusals (`fingerprint.refuse`); the remedy is renaming one
of the modules, or a new process when the program imported its own module of that name. When the
interpreter cannot run, the prediction decides and the error says so. A prediction is made once
per fingerprint pass (one `pivot status` walk, one run), and again after a write of the run that
changes it, and kept with the stage's fingerprint as a workspace read; a confirmation is kept per
`sys.path`, working directory, the place the check's stores give the module and the changes a
prediction's view gives it, and only until the run's next write (`run_writes.disk_writes`): the
files that interpreter's own code reads at import (an `__init__` that opens a data file) are not
recorded, and any write of the run can change one. A stage fingerprint whose check took such a
confirmation is reused only at the write generation it was computed at
(`RegistryStageInfo.confirmed_at`), so a run that wrote since checks it again, also in a session
whose snapshot or explain computed it first. A prediction makes no write, so its confirmations
are kept for the session. A module
nothing would find, or whose finder raised, is left alone: the worker's import fails loudly. A
submodule of a namespace package is predicted in the package's portions, those each entry's
finder of its parent's directories reports for it (a directory, a directory inside a zip archive,
the paths an editable install's table names) joined in a list, never in the import system's own
search path for it, which looks the parent up in `sys.modules`, where an unimported parent is
not. Pivot changes nothing in the program's `sys.modules`.

Cost: every by-name module of every stage is predicted once per fingerprint pass (memoized by
name in the pass's memo; after a write of the run, asked again unless each fact its lookup read
answers as it did and none marks it unmodelled, as below). On a 1,000-stage project with three
by-name modules per
stage, `pivot status` took 3.0% longer (95% interval 2.5% to 3.6%) and an all-cached `pivot repro`
1.7% longer than on main; on `fan-1000` (1,000 stages, each reading one library module, `zlib`),
`pivot status` took 2.3% longer (95% interval 1.6% to 2.7%; 10 paired runs against main
64c5db6c). An interpreter starts only when a held module is suspect: in a prediction for the
session's first check and for each later one whose suspects no kept confirmation answers, in a
run once for each stage check that follows a write of its own (above). In the
worst case measured, 20 stages that each cover such a module and restore their output, a run
started 9 to 18 interpreters and took 4.34 s (median of nine runs in a gVisor Job); a program
that holds no suspect module starts none. The count varies with the schedule: stages with no order
between them settle on several threads at once, each checking its stage before it restores, so
how many checks come after another stage's restore ended differs from run to run. A stage's
settle starts only once the stages whose outputs it reads have settled, their restores ended, so
a confirmation it reuses was started after those writes in every schedule.

The manifest cache records where each of those modules resolved when the walk ran (`o`, the
prediction above), and whether each name the walk looked for as a user module located one (`u`,
the lookup that decides whether a body import is refused or recorded by name, asked once per
fingerprint pass), and a hit asks
both again with the reusing walk's own lookups: a project file that takes over a name a library
held (vendoring `helpers.py` where `helpers` was installed) changes no file the walk read and no
value it re-reads, so without this the cached manifest of the library would answer for the
project's code; and a module a body import names that stands now where the walk found none (the
run's restore of it, behind a row any earlier command wrote) makes the row miss, so the walk
refuses the import as it would without the row.

Every workspace read a stage's fingerprint makes goes through the view of its stage scope
(`fingerprint.stage_fingerprint_scope`): one `storage.lock.ForeseenStores` holds a prediction's
view of earlier writes and its model of downloaded cache objects; None means the run's disk.
That covers resolving a function's file
(`_portable_path`), locating a module by name, for a body import and for a worker
(`view_finder.path_spec`, through `import_origin.find_spec`), whether a file stands at a code
object's file name, which decides whether its code is user code or a library's
(`_is_user_source_file`, `_sourceless_function_form`) and whether code no record holds has no
source file or a source Pivot cannot read (`loaded_source._no_source_file`, which decides the
`unreadable-source:` mark), the manifest cache's re-checks
of source digests and of where each by-name module resolves, and the bytes of a source file the
process did not load (`_source_digest`). Through a prediction's view, a module file or package a
restore of the run leaves, or a link the restore makes whole, is found, and one a removal deletes
is not, as the run finds them at the stage's turn, except in the two accepted cases of
[the skip decision](../concepts/caching.md#the-skip-decision): a finder that looks a module up
on the disk in code of its own is asked as the disk stands before the run, and a file that code
a prediction's child interpreter runs reads itself, outside the import system, is read as the
disk stands. Each such read is kept with its answer in the fingerprint's evidence
(`SourceEvidence.located`). The registry's memo is reused only where each
recorded read answers again on the disk (`SourceEvidence.reusable`), and one whose check took a
worker-import confirmation only at the write generation it was computed at, so a session's run
after its own writes does not take a fingerprint its prediction computed before them; a
prediction takes the memo only where each read answers the same through its view, and computes
the fingerprint through the view otherwise (`registry.fingerprint_through`). A value computed
through a prediction's view never reaches the run or another stage's computation: such a stage
scope has a pass memo of its own, the manifest cache queues no row from it, the function-hash
cache neither
reads nor queues an AST-hash row, the memory caches of function hashes and of user-code verdicts
(`_hash_function_ast_cache`, `_is_user_code_cache`) neither keep nor give a value there (on
the disk each entry keeps the reads it rests on, which a hit asks as the attempt asks its own
reads: once per fingerprint pass and again after a write of the run), and the registry keeps
the disk's fingerprint. Only the answers of the workspace reads themselves outlive a stage
scope: the view keeps each one (`workspace.Foreseen.answers`) for later reads through that same
view, with the import facts its ask observed, while the view, the run's writes and the walk's
model of the cache stay as they were, since an answer rests on nothing else. Every change of the
view drops them, a trial's included, as a trial's writes are the view's own. The checks an
attempt makes again of live code take the workspace answers the attempt got
(`SourceEvidence.current`), so a fingerprint computed through a view
is current outside the stage scope too. A fingerprint computed with no pass open is a pass of
its own, which makes each read once, and once it ends each read is made again with no memo, so
a write no run notes during it makes it compute again (`until_current`); inside an open pass
it takes the pass's answers. Inside a pass, a re-check of a memo's reads through the stage
scope's own view takes the pass's answers too (`SourceEvidence.holds_through`).
`status.walk_plan` shares one pass across the stages of status, dry-run and explain walks.
`api.stage_decisions` also decides every stage in one pass, its source check made after it on
the disk itself. A prediction's module lookups leave the import system's caches as they found
them, and call neither zipimport's path hook nor Python's filesystem finder's: a search path
entry for which `sys.path_importer_cache` holds a finder no path hook would make for it (one
that loads bytecode alone, a third-party finder) is read by that finder, Python's own
filesystem finder listing it through the view; zipimport's own finder answers as it is for an
archive that stands and that the run's writes leave alone, and for any archive where the program
replaced zipimport code on the data path, which it then reads from the disk as it stood before
the run (the accepted file-read case); one the writes change, or one that no longer stands, is
read through the view: as that finder reads it once the run drops its directory, where no path
hook makes it for the entry (its own archive and prefix; nothing where no archive stands there),
else as the finder a new worker's path hooks make; any other entry is read as the finder a new
worker's path hooks make would read it, through the view alone, an archive, one the run's writes
leave untouched included, with Pivot's own loader over a table of the lookup's own, unless the
program replaced zipimport code on the data path, where zipimport's own finder reads the archive
as it is (`view_finder._held_finder`, `restored_load.Overlay._route`; a third-party hook is asked
as it is), whether or not this process holds that finder yet, or dropped it since (an import
session's end drops the project's). The view keeps an archive's digest, size and directory for
every lookup while it stands as it is, and no finder that met no directory is kept for a directory
only the view holds. A namespace package the program loaded has, through the view, the portions the
run computes again after its writes (`view_finder.held_origin`). If lookup finds a regular package
instead, Python keeps the held namespace's stored portions; the prediction reads that stored list
without iterating or recomputing the program's lazy namespace path.

The run, in turn, reads what its own writes leave. After each restore and removal it makes (the
start's restore of a tracked path, `executor.tracked_restore.restore_tracked`; a stage's restore
of its outputs, `storage.stage_files.restore_outputs_to_hashes`; a removal,
`storage.removal.clear_path` and `unlink`), after output checkout
(`storage.store.WorkspaceStore.finish_commit`, also after a partial failure), and when each worker
result reaches the coordinator (`engine.Engine._collect`), it drops the import system's caches
(`importlib.invalidate_caches`, `storage.run_writes.disk_written`, one note at a time, as the
checkout restores note from many threads), so its next lookup finds a module the write left as a
new process does, and starts a new generation of disk reads, also where a finder refuses the
drop: the generation moves after the drop, so no read takes the new generation through caches
not yet dropped. Each such site notes its writes whatever they raise (`run_writes.noting`), and
keeps the write's own error, a refused note raised only after a write that succeeded. An entry of
its pass memo made before the write (a path's resolution, a worker's lookup, a source file's
digest, a memoized value with the reads its computation made) is taken only where each of those
reads answers as it did (`fingerprint._memo_hit`), and is made again otherwise. A worker's
lookup (`loaded_source.find_worker_spec`) is not made again to ask that: its entry keeps each
fact the lookup read, recorded where it read it (each search path entry's kind, listing, link
target and file bytes, each restore a prediction's view was asked for, the worker's `sys.path`,
the working directory a relative entry is taken against, `sys.meta_path`, `sys.path_hooks`, and
each entry's finder with its loader table), and its answer holds where each of those facts
answers as it did (`fingerprint.located_hold`), since it rests on nothing else. A lookup that
asked or made a finder, path hook or loader Pivot does not model as it is, or met an error
other than a missing entry, is marked
unmodelled and made again in full. Two fixed-table finders are modelled, each named in its fact
with its table: `_distutils_hack`'s, which answers None for every name it has no method for, and
`_virtualenv`'s (the module virtualenv, and uv before 0.13, puts in a virtual environment), which
answers None for every name off its `_DISTUTILS_PATCH`, each only as its module ships it (no
subclass, no `find_spec` of an instance's own, for `_virtualenv` a tuple of names); a name in its
table is asked as it is. A user-module lookup is never taken by its facts: whether the module it
finds is a library's reads the disk past its facts. In a prediction its answer is kept in the
view's kept answers while the view, the run's write generation and the walk's cache model stand
(`workspace.Foreseen.answers`). No memo keeps a computation one of whose reads got two answers.
The import tests run in check mode through the `fact_check` fixture of
`packages/pivot/tests/conftest.py`, which also makes each lookup a memo takes by its facts in
full and fails where its answer or its facts differ. An output checkout's removal note
precedes its new links, so the checkout notes again once those links stand. A worker can leave
partial outputs even when it fails, so every worker completion starts a generation before
dependents are released.
A later stage reads an earlier stage's outputs or restore, as each prediction reads a restore
through its view, and an attempt never pairs a memo's old answer with the new one a read beside
it gets, which would make the attempt and each of its retries unusable
(`fingerprint.until_current`). An attempt that saw a read change, by a write no generation counts
yet (a user's edit during the run, a folder a running stage makes), starts a generation itself, so
the next attempt reads past a change made once. A read that keeps changing ends the fingerprint
after eight attempts with an error that names each read that changed.

Limits of the comparison:

- A module the session imported itself resolved on the worker's `sys.path` when it was imported,
  so it is not compared; a file that appears or changes after that, during a run, is the worker's
  to report (below). A module a program loads by file location or through its own finder while
  the session runs (another thread of a notebook, between discovery's start and `pipeline.py`'s
  import) is not compared, and the worker's own check does not see it either, because the worker
  imports it when it unpickles the stage, before the stage's window opens.
- A finder the program inserted in `sys.meta_path` after its interpreter started is assumed to be
  in the worker too; one a `.pth` file or a `sitecustomize` installs is.
- The prediction reads a package's spec, so a package whose `__init__` changes its `__path__`
  (`pkgutil.extend_path`, or an append) has its submodules predicted in the directories of the spec,
  not of the loaded package. A submodule found elsewhere is then confirmed in a new interpreter,
  which imports the package as a worker does, its `__init__` run, and searches the `__path__` that
  import leaves, so an `__init__`'s extension counts there and a later append by the program does
  not. Through a prediction's view, that interpreter is given every change the run's earlier writes
  make, as they leave each path (`view_finder.overlay_records`, read by `restored_load`'s overlay,
  the one the pool check's probe reads too): it runs an `__init__` those writes restore from its
  restored bytes, finds none they remove, and its `pkgutil.extend_path` lists the portion
  directories and reads the `.pkg` files as those writes leave them. The confirming interpreter's
  executed-parent result decides; this process's spec-list prediction does not replace it. The
  shared overlay records the actual entries, links, directory searches and listings, and bytes that
  the import consults, after each read (`fingerprint.record_import_answer`). An archive on a search
  path that the run's writes leave alone is imported from by zipimport's own finder and loader, as a
  worker imports from it, and its bytes, read whole once, are its one recorded fact; one they change
  is read through the records (`restored_load.Overlay.entry_spec`). The interpreter hashes the bytes
  each read of the disk gives it, initializers, bytecode, archive members and `.pkg` files included,
  and reports the hash, not the bytes (`restored_load.read_answer`); none becomes a loaded-source
  baseline. Reads under `.pkg`-listed directories and empty-overlay disk imports are included. The
  parent takes the bytes it reads there again where they hash alike, and keeps no confirmation where
  they changed since. Both sides record a restored file's bytes as its object's digest, but for the
  cache's own object a symlink checkout names, where that object stands: the run reads it through
  the link, and both sides read it on the disk (`restore_record.Restores.mode`,
  `view_finder.ViewBackend`). Each restored file's record names where the interpreter reads its
  bytes: an extension module's private copy (`e`), made where any name of a link to the object is an
  extension module's, unless the object stands where the link leads, as the interpreter then loads
  it there; the cache's file of its object (`f`); or, where only a download of the run publishes the
  object or a lock read stores it, the digest alone (`h`), whose bytes the interpreter asks the
  parent for over a pipe of its own when a read needs them (`object_answers.asked`,
  `restored_records.serve`). A read the parent does not answer fails, and the parent ends its
  answers once the interpreter ends, also where a process the interpreter started still holds a copy
  of the pipe (`object_answers.asked`). In the interpreter each finder keeps its own spec and
  loader, except zipimport's for an archive the writes change, whose loader is a `zipimporter`
  subclass (`restored_archive.Loader`) that reads the recorded bytes, so code that tests for a
  zipimporter takes the branch it takes in the run. That archive's modules load and read resources
  from those bytes; `pkgutil.get_data` and `importlib.resources` use those bytes too. File loaders
  (`FileLoader.get_data`, `SourceFileLoader.path_stats`, `ExtensionFileLoader.create_module`) read
  changed files through the overlay and take no cached bytecode of them. Loaders in Python's
  `FileFinder` tables also undergo a separate check. Pivot checks the class that supplies `get_data`
  and `path_stats`; an override is unmodelled even when it calls `super()` and reaches the overlay.
  For a custom `get_code`, Pivot checks whether the patched `get_data` read the module's own file
  during its load, from any calling frame. Reading another file does not satisfy that check; reading
  the bytecode Python's source loader cached of the module's own file does. Python's
  `importlib.util.LazyLoader` is checked through its inner loader, and the pool probe and the
  confirming interpreter run each module it defers before their imports end, judging that load then;
  other wrappers keep their own class. A name whose package ran an unmodelled loader has origin
  `("unmodelled", <why>)`, and the worker-import check places that name's module by this process's
  lookup, in both the run and every prediction. The confirming interpreter starts in the environment
  a worker starts in (`PYTHONHASHSEED` set to `0` where unset, in a prediction too), without site's
  startup, which it then runs through the run's earlier writes, each site directory's listing and
  each `.pth` file read included, so a module startup imports is the file a worker started after
  those writes imports, in the run and every prediction alike. It imports each asked name's package
  apart, from the state that startup left: in a forked copy, or, where another thread may run there
  (or its threads cannot be counted), in a new interpreter started in that environment. A module
  startup loaded is answered without running a deferred body, its path resolved through those
  writes; a refusal of one names startup's import as its cause. Each package's import runs in a
  process group of its own, killed once its process has given its report or ended, or at its
  deadline: 30 s, cut to what is left before the time Pivot sets when it starts the confirming
  interpreter, before its own timeout. The deadline holds while an ask for an object's bytes waits,
  because the confirming interpreter reads Pivot's answers as they come; a process the import put in
  a session of its own escapes that kill. A package whose import, or the run of a module it or
  startup deferred, raises an `Exception` or `SystemExit` gives the names below it `("unknown",
  <why>)`, which the check skips, as the worker's import fails. A package whose process cannot
  start, gives no report, runs past its time, or is left no time gives its names no answer: the
  check places them by this process's lookup and keeps no confirmation of them. Each forked copy or
  new interpreter asks Pivot for an object's bytes through the confirming interpreter, on pipes
  Pivot gives for those asks alone, one ask at a time, and gets only its own answer. Pivot reads
  each object once, apart from the others, and answers a line that comes while an answer is still
  due by failing that ask at once (`restored_records.serve`): the ask of a process that ends mid-ask
  is ended and its answer dropped (`restored_records.Relay.leave`), so no later process's ask waits
  for that object's read. The confirming interpreter's own asks go on pipes of their own, and Pivot
  writes each answer on a thread of its own, so they and the relayed asks wait for no answer of the
  other's, even a relayed answer nothing reads once the last package ended. An own ask whose answer
  has not come when the interpreter's report is due fails then, as does every later own ask
  (`restored_records.RecordsBackend.bound_asks`). An own ask an exception cuts short (a signal
  handler that raised at any point of the ask, while it waited for its answer or for the pipes
  another own ask held, or a pipe that ended mid-answer) also fails, and after a cut answer every
  later own ask fails at once. Each own ask holds a lock of its own while it is out, and keeps the
  path and exception of a read so cut before the exception's code runs; on CPython 3.13, which Pivot
  requires, taking the lock and keeping the read run no Python code, so a handler raising anywhere
  leaves no ask out once it left and no cut read unkept (`restored_records._OwnAsks`). The
  interpreter's report names the first such read, with the exception's type and its message on one
  line unless Pivot's answer deadline expired, and the type alone where the exception's own
  `__str__` fails (`restored_records.RecordsBackend.failed_read`,
  `restored_records.UNANSWERED_READ`). Before reporting, it waits for every own ask still out, on
  any thread, a daemon thread's included, until the report is due at the latest, and names one still
  out then as an answer that did not come in time; it writes the read on a line of its own on
  standard error too, once that ask let the pipes go, for an end with no report. A package's
  process, a forked copy or a new interpreter, bounds its own asks by that same due time
  (`restored_records.RecordsBackend.ask_through`; for a new interpreter, the time its ask field
  gives, `restored_records.asking`) and waits for them alike before it reports, so it names such a
  read in its report as well, unless Pivot ends it at its deadline first, which leaves its names
  unanswered for this process's lookup to place. The confirming interpreter keeps the first read a
  package's process names, which its report names where it names none of its own
  (`import_origin._Facts.merge`, `import_origin._Facts.report`). Pivot takes no answer of that
  child, whatever its code did with the failed read (`view_finder.named_failure`): site's startup
  goes on past a `sitecustomize` or `.pth` line that raised, and a thread's code can catch the
  error. The worker-import check places each name by its own lookup, refusing only where that place
  differs from the module this process holds (`loaded_source.check_worker_imports`). A probe child
  of the pool's check bounds its own asks by the time its report is due too
  (`import_origin.report_due`: Pivot ends it 120 s after it starts it, its report due 10 s before).
  It names such a read in its report the same way, and the check refuses every suspect, naming the
  read once. A child that also met a platform limit names the limit instead, and one Pivot ends at
  its timeout is named by that timeout; neither names the read. A slow read never holds confirmation
  past its time, and Pivot takes no answer computed without the file of a read the child names. A
  process its import forks without exec asks nothing, and an interrupt as a process starts kills its
  group too. So a name's origin and note do not depend on the other names it is asked with, except
  where the time runs out. For a note that startup's code did not make, the pool probe refuses every
  suspect and names the module, loader and reason, even if user code catches the first refusal. A
  note counts for nothing in either child when startup's code made it
  (`restored_load.Overlay.of_startup`): while site's startup runs, or later on a thread other than
  the one that ran startup whose stack, outside the import system and Pivot's own lookup, shows only
  startup code besides those systems, however that thread started (`threading`,
  `_thread.start_new_thread`, C code calling back), since the start a child models takes startup's
  imports as they are. The modules whose code is startup's are those the child holds once it has
  imported `io`, `os` and `site`, before its program imports anything else
  (`restored_load.start_imports`), and those that site's startup first loads
  (`restored_load.Overlay.run_startup`). A note made on the thread that ran startup always counts. A
  frame of a module imported after startup (a package's task on a startup thread's executor) makes
  the note count. A module a startup thread first imports after startup is not startup's, so a note
  made in its body counts; a thread running only C code shows no frame of startup's code, so its
  note counts; a task of standard-library code alone is judged startup's only where each of its
  modules is. A thread whose target is `importlib.import_module` makes a note that counts where
  startup did not first load `importlib`, and always in the confirming interpreter, whose program
  loads `importlib` before startup. A package a startup thread starts importing near the end of
  startup is startup's where its import began before startup ended and not where it began after, so
  whether a later note of that import counts depends on that timing. A module the confirming
  interpreter's program loaded before startup that startup also imports is startup's in a probe
  child, whose program loads none, but not in the confirming interpreter, which then counts a note
  the probe child drops: it refuses more, never less. A class-read note is made at lookup, so an
  `importlib.util.find_spec` for an optional module can refuse without loading that module. A
  conflicting answer invalidates the attempt; a cached fingerprint is checked again when any
  recorded answer changes, and a run confirms again after each of its writes. Files the package's
  own code reads at import other than through its loader (an `__init__` that opens a data file) are
  not recorded: through a prediction's view, the confirming interpreter reads them from the disk,
  not as the run's earlier writes leave them.
- A worker of a warm pool keeps the `sys.path` it started with, while the check reads the current
  one; the two differ only when the program changes `sys.path` between runs and loky reuses the
  pool. In the same way, a pipeline object's fingerprints are kept (`ensure_fingerprint`), so
  running the same pipeline object again after the program changes `sys.path` checks nothing
  again unless the run wrote since a stage's check took a confirmation; a new discovery does.
- The parent's `PathFinder` keeps a finder per `sys.path` entry (`sys.path_importer_cache`), made
  for a relative entry in the working directory of its first use, and dropped after each write of
  the run. The prediction asks a relative entry through a finder made in the current working
  directory, as a new worker makes it, so a `chdir` between two stages of one session is
  predicted for the new working directory, while the program's own imports still search the old
  one.
- Through a prediction's view, setuptools' editable finder (the class `_EditableFinder` of the
  module `__editable___<distribution>_finder` an editable install generates, on `sys.meta_path`) is
  answered from its table (`MAPPING`), each path it tries read through the view, a mapped package's
  submodule in the mapped path too (`view_finder.find_spec`), in the user-module lookup and the
  worker's alike, so a file the run's start or an earlier stage restores, or a removal deletes,
  under a mapped path is found as the run finds it; a table of another form is asked as it is. The
  parent and probe use one recognition rule (`restored_load.editable_mapping`). Probe answers are
  keyed by finder module and name, in `sys.meta_path` order, so a finder that finds nothing falls
  through to the next, including another editable finder mapping that name. The parent and both
  children share the filesystem directory walk (`restored_load.Overlay`): each search entry is
  listed with the suffix table of the path hook that takes it, asked in `sys.path_hooks` order, and
  existence tests of its own. Any other finder of `sys.meta_path` but `PathFinder` is asked as it
  is: editables' finder and setuptools' namespace path hook read no file, and one Pivot does not
  know that reads the disk itself reads it as it stands before the run's writes. Of the path
  entries, one the run's writes remove has no finder. A zip archive a restore leaves is read as
  zipimport reads it, from the cache object the restore checks it out of. Its modules are named
  under the archive's path as the search entry spells it, relative for a relative entry. Its finder
  and loader is a zipimporter (`restored_archive.Loader`). Its namespace stays tied to the archive
  it was made for; its table, member reads and resource reader follow its current `archive`. A
  program's rebind before or after a read follows another restored archive or another spelling of
  the same archive in Pivot's own process as well as in a child. An untouched other archive uses
  zipimport's own disk reads.

  `restored_archive._DATA_PATH` contains `_io`, `_read_directory`, `_get_data`, `_get_module_code`,
  `_unmarshal_code`, `_get_pyc_source`, and `zipimporter`'s `__init__`, `_get_files`, `get_data`,
  `get_code`, `get_source`, `get_filename`, `load_module` and `get_resource_reader`. A name belongs
  here when its own code, called through a captured reference, opens the archive's file, itself or
  through `_get_data`, `_read_directory` or `_io`, or when its replacement can supply a table or
  bytes not from the restored archive. A replacement of the C `_io` module's `open_code` counts too,
  even where the module itself was not replaced. When the program replaces one of these names,
  including with a pass-through, the importer reads the archive as the disk stood before the run,
  table and bytes alike (`restored_archive.data_path_replaced`). Pivot asks the path hook and a held
  zipimport finder as they are; while such a replacement stands, every table Pivot made from
  restored bytes presents the disk's directory of its path; once the program puts the name back, it
  presents its restored entries again, so no reader pairs one file's table with the other file's
  bytes.

  Off the data path are `_unpack_uint16`/`32`/`64`, `_get_decompress_func`, `_compile_source`,
  `_normalize_line_endings`, `_get_mtime_and_size_of_source`, `find_spec`, `is_package`,
  `exec_module`, and every unlisted name, including the search order. Their replacements keep the
  run's answer where they leave archive reads with zipimport's modeled code. An off-path replacement
  that opens the archive file itself at offsets it was handed, as one of `exec_module` can through
  `self._get_files()`, reads the disk with the restored table. An in-place `__code__` change is not
  classified as a data-path identity replacement and can itself open a file at those offsets too.
  Those are the program's own file reads, the accepted file-read case.

  While a child's overlay is installed, zipimport's own directory reader and member reader are
  served over the bytes the run's writes leave. Its directory cache therefore holds the restored
  directory of an archive those writes touch. The loader follows a program's clear, deletion,
  replacement or in-place edit of that cache; a missing entry is re-read from the restored archive.
  Plain entries the program places there read restored bytes at the offsets it supplied, as
  zipimport reads the run's file at those offsets. A direct member-reader call with another
  archive's path keeps its given offsets; rebinding a loader instead gets the new archive's own
  table. An entry a program's own reader read off disk and did not put into that cache reads disk
  bytes. Served readers count as zipimport's own for the data-path check. In Pivot's own process no
  reader is served, so a direct call of `_get_data` or `_read_directory` reads the disk as it stood
  before the run. A missing file meets its open's error; a same-archive disk pairing whose table
  lacks the member meets that table lookup's `KeyError`.

  A child's lookup of an archive the run's writes leave untouched asks the finder zipimport's own
  path hook makes, which reads zipimport's cache in the child as the run's imports do: each child is
  a new interpreter, so that cache holds only what the child's own imports read of the disk, and a
  program's edit of it is followed as the run follows it.

  In Pivot's own process, every lookup of an archive through the path hooks, whether or not the
  run's writes touch it, unless the program replaced zipimport code on the data path, runs with a
  directory cache of its own (`restored_archive.LOOKUP`, which `archive_scope` sets), which
  zipimport's code over Pivot's namespaces reads, holding a copy of the archive's table, read
  through the view, made for that lookup (`restored_load.Overlay._archive`); so does a lookup
  through a held zipimporter no path hook makes of an archive the writes change. A zipimporter the
  process holds for an archive the writes leave untouched, where no path hook would make it, is
  asked as it stands: it reads zipimport's cache in Pivot's process as the program left it, an edit
  on another thread included (the case of a finder that is not Python's own). The finder handed to
  the program is a loader made for the lookup, so a rebinding of its `archive` or `prefix` reaches
  no later lookup; it (`importer._get_files()`, `invalidate_caches()`) reads and edits that copy, as
  the run's finder edits the cache its zipimport reads, whatever name of the import system reaches
  the program's code. No edit made through zipimport's methods of that loader, or the entries they
  give, a write to an entry's `__dict__` excepted (`restored_archive._Entry`; the run's entries,
  plain tuples, have none), during the lookup or after it, reaches another lookup, another stage's
  prediction or another thread: zipimport's code over it reads the lookup's copy while the lookup
  runs, and outside the lookup the loader reads a table of its own (`Loader._made_table`).
  zipimport, its cache object and `pkgutil` keep their objects. Each read of a table of restored
  bytes, one zipimport's code reads again after `invalidate_caches()` or after the finder is rebound
  to another restored archive included, gives the entries a reader reads then: the disk's while the
  program's replacement of zipimport code on the data path stands, so its reader never pairs the
  restored table with the disk's bytes. Both sides of such a table are read with the reader that
  decided them: the restored side from the restored bytes through Pivot's own `_io` of them,
  whatever `_io` zipimport holds as it is read, the disk's side by zipimport's own reader as it is.
  Program code inside the lookup that reads or edits `zipimport._zip_directory_cache`, or asks
  `pkgutil`, acts on Pivot's process as it stands (the case of a finder that is not Python's own):
  it sees the disk's tables or the error their absence gives, the prediction does not follow it, and
  its edits stay. Afterwards Pivot removes only the keys added while the lookup ran. In a child,
  `pkgutil.get_importer` gives the importer the run's writes leave, a directory only they make
  included, and caches it as `pkgutil` does. A `None` the program caches in
  `sys.path_importer_cache` for an entry is no finder there, as in the run: the child's imports,
  `pkgutil.get_importer` and `pkgutil.extend_path` skip the entry. A `None` the child's own import
  system cached, held when the overlay was first installed or cached by its lookups since the
  program last called `importlib.invalidate_caches()`, is not the program's: the child's imports and
  `pkgutil` then ask the finder the run's path hooks make, since that system caches one for a
  directory only the writes make. A `None` the program caches over such a `None` of the same entry,
  or after dropping it from `sys.path_importer_cache` by hand rather than through
  `importlib.invalidate_caches()`, is taken for the child's own, the limit of this rule. Each `None`
  is read under the key its reader uses: `PathFinder` keys the entry `''` by the working directory,
  `pkgutil` keys it as spelled. `pkgutil`'s listing of a plain directory reads the disk as it stood
  before the run: it lists a `FileFinder`'s directory with `os.listdir`, the accepted file-read
  case. A table a program builds from its own read of the archive file is the accepted
  direct-file-read case.

  At the `_warnings` lookup, the namespace receives zipimport's current warning registry and returns
  the exact `_warnings` value zipimport holds. There is no stand-in warning frame or altered
  argument list. A program's warning hook runs with zipimport's caller and arguments, a replacement
  of the whole `_warnings` value shares the registry too, and warnings from modules run by
  `load_module` at a higher stack level use that registry. Quiet directory parsing creates none.
  None of these supported reads is noted or refused. A prediction keeps an archive's digest and
  directory for its view and reads only the members a lookup selects. Where only a download of the
  run publishes that object, its bytes are read from the remote and looked up in memory by
  zipimport's own reading code run over those bytes (`restored_archive.spec`), not `zipfile`'s, and
  no file is written, so each check and error is zipimport's own: no member's CRC is checked, and a
  member of any other compression method than stored is inflated as deflate (so bzip2 and lzma
  raise `zlib.error`). Of the path entry finders, only one whose `find_spec` is
  Python's `FileFinder.find_spec`, whichever hook made it, reads a directory through the view, with
  its own suffixes in its order (the default suffixes read when used, so one a program adds counts);
  zipimport's reads an archive the run's writes change through the view as above and answers as it
  is for one they leave alone; any other (a subclass with a `find_spec` of its own, a third-party
  hook's) is asked as the disk stands.

A worker imports some user modules itself, from their files: a stage's module discovery does not
send by value (outside the root, or under it in a `src` layout), a module outside the root that
one sent by value refers to, which cloudpickle imports as the worker unpickles the stage, a
submodule the stage reads through a library package that cloudpickle pickles by reference, whose
name the coordinator sends with the stage for the worker to import before the stage runs (above),
each module such a module imports (the project's part of a library's package that a helper in a
`PYTHONPATH` entry imports itself, above), and any module a stage body imports. Such a module
holds the file as the worker read it, which may be before or after an edit. Each worker gets the
coordinator's
records (`loaded_source.digests()`: each module's name, resolved path and digest) once, in its
initializer arguments (`core._init_worker`). `digests_for_workers` returns the records from one
immutable snapshot and records their token as `sent_token`. After fingerprinting a stage,
`core.prepare_worker_info` calls `loaded_source.stage_records` with the stage's manifest and
selected source witnesses for its token (`WorkerStageInfo.loaded_sources_token`) and, when the
projected records differ from `sent_token`, the records themselves. `check_stage` reads one
immutable snapshot, then parses the manifest and warns outside publication. Forked children
inherit complete immutable payloads with no lock, mark parent-thread executions abandoned and
preserve `_forked` verification policy. The tests
`test_source_publication_cannot_cache_an_obsolete_token`,
`test_worker_snapshots_describe_one_publication`,
`test_stage_snapshots_describe_one_publication` and
`test_a_forked_child_reads_and_records_source` cover these boundaries.
Loky replaces a pool whose initializer arguments differ, and `WorkerPool.start` replaces
workers that started with another token.

After the stage function returns, the worker judges the user modules no recorder saw compile
(above), then checks the modules this stage used (`loaded_source.check_stage`): the modules whose
code or values its manifest hashes (`func:`, `class:`, `const:`, `default:`, `schema:`,
`partial:`, `loader:` and `owner:` entries, not an `ext:` by-name entry or a `module:` coverage
entry; an entry's kind is its first segment once its loader prefixes are stripped, as above, so
no
dependency, output, field or stage named like a kind is read as one), the module that defines
the stage, and the modules it imported while it ran. For a `@no_fingerprint` stage, the modules
recorded from its declared code files count instead of its imports: the worker reads the original
absolute spellings in the transient `WorkerStageInfo.declared_code_files`, symlinks and `..` kept,
not paths rebuilt from its portable `file:` keys. Its loaders' code and `owner:` entries are still
checked. A module another stage on the worker used is not this stage's concern. Records compare
by module name, path and digest, so a new package that shadows a module mid-run differs too. A
stage sent with a token other than the one its worker started with, and without the records,
cannot be compared, so every module it used that the worker loaded counts.
A pipeline a program builds and passes to `executor.run(pipeline=...)` skips discovery.
Fingerprinting can still establish verified initial-source records or report native
unreadability. It carries its source evidence through the same stage projection and worker
transport. `check_stage` does not compare a module for which the coordinator supplied no record.
That missing-record exception does not bypass the fingerprint's current source-trust checks.
The `pivot` command, the engine's watch and server modes, and `executor.run` without `pipeline`
discover the pipeline and record its imports.
When an import session ends, the entries of the modules it removed are dropped, with the
`linecache` lines pinned for them, and so are those `record_unseen_modules` made
(`loaded_source.prune`).

A difference means the stage ran code its fingerprint does not describe: the stage succeeds, logs
one warning naming the modules, and its lock carries an `edited-source:<modules>` key no
fingerprint matches, so the next run reruns it ("Previous run imported modules edited after pivot
loaded them"). A used module that either side recorded as unreadable gives the warning "uses user
modules whose source pivot cannot read" and an `unreadable-source:<modules>` key: the stage
reruns on every run. Both marks behave as the `uncovered-import:` mark does: no run-cache entry is
filed or used, and `pivot commit` carries them (`skip.rerun_mark_reason`, `skip.carry_rerun_marks`).
A `changed-input:<files>` key is a mark of the same kind, for a run whose inputs changed while it
read them (see [caching](../concepts/caching.md#an-input-that-changes-while-its-stage-runs)).
A "trust me" commit (of outputs that no `--no-commit` record of now describes) after an edit to the
static code refuses the stage over an `unreadable-source:` or `changed-input:` mark, as over an
`uncovered-import:` one, but never over an `edited-source:` mark alone: it says
only that the run's modules changed after Pivot loaded them, and a run of the code on disk now in a
new pivot process records the same fingerprint without it. Under `--no-commit`
the run keeps the manifest its lock would have held, marks included, with the inputs it read and
the output hashes (`nocommit:<stage>` in StateDB);
`pivot commit` writes that manifest while the outputs on disk are still those and the inputs have
not changed (it refuses the stage when they have). A stale record (its inputs or static code are
not the ones on disk now) whose outputs the lock already records with the current inputs commits
with the lock's manifest plus the record's marks when the static code is the same
(`skip.carry_rerun_marks`). The input hash of the run-cache entry is computed from the manifest
written. Applying that record replaces only the run's keys and keeps every other key, as
the `*.pvt` members another feature writes into the same record during the run. A record without
them (one that holds only another feature's key) reads as present, with that key, so
`pivot commit` treats the stage as one with no record. A warm worker that
imported the module before the edit holds the version the coordinator loaded, so its stages are
not marked.

A watch reload imports the modules under the root again. A module outside the root stays loaded
in the watch or server process, so its edit is loaded when pivot starts again. Until then, a
worker that imports the module after the edit (a fresh worker, or one a reload started) runs the
edit: the stages that use the module are marked on every run, and rerun, until pivot restarts.

### Libraries Installed from Git or a Local Path

The walk records library code by name (`byname:`, `ext:`) and does not hash it, but for a
stage function a library defines (`self:`) and a loader's `load`, `save` and `empty`
(`loader:`). A library installed from git or from a local path can change with no new version,
so for such a distribution Pivot also hashes the files it installed.

The same rules apply to a package-index install whose distribution name the project
lists in [`core.keyed_index_distributions`](../cli/index.md#configuration-keys).
The names are validated as PEP 508 names and normalised as PEP 503 names when config
is read; the default list is empty. The setting changes no other install form.

**Where.** `registry.compute_fingerprint` calls `fingerprint.add_distribution_keys` once the
stage's manifest is whole (the walk or its manifest-cache hit, the call-site wiring and every
loader's entries) and the worker-import check has run; a `@no_fingerprint` stage gets keys too,
from its loaders' `byname:` entries. For each `byname:` module it takes the origin of the module
this process holds (`import_origin.of_module`), or else of the module a worker would import,
found without importing it, and beside it the file Pivot judges the module's file by: the
module's file as the import located it (`import_origin.file_of_module`), its directory resolved
and its last name kept, or, for a link outside every library path, the first file of its chain of
links that is a library path, as [Files Linked into site-packages](#files-linked-into-site-packages) says;
`loaded_source.worker_spec` predicts the origin and the file at once for a
module this process does not hold. It looks up neither when no distribution on the worker's
`sys.path` can give a key (including a listed package-index install) or has a
`direct_url.json` Pivot cannot classify (`installed_distributions.needs_origins`). The keys join the manifest
before the lock leaves out the `byname:` entries (`fingerprint.as_locked`), so the lock
records them.

**Which distributions.** `installed_distributions` lists the `*.dist-info` and `*.egg-info`
directories of each directory on the worker's `sys.path`, in order, as `importlib.metadata`
finds them, and maps each module to the distributions that own it by file, never by name: a
module's file belongs to every distribution whose RECORD lists it, compared as resolved paths; a
package's `__init__` file also to every distribution with a file under the package's directory,
which is the one the import searched (the directory of the file Pivot judged the `__init__` file
by; where an installer links each file into its cache, that is still the package's directory in
`site-packages`, see [Files Linked into site-packages](#files-linked-into-site-packages)); a
namespace package to
every distribution with a file under one of its directories; a built-in or frozen module, one
with no file and one nothing finds, to none. From each owner Pivot follows
its requirements transitively, through package-index distributions too: the `Requires-Dist`
headers of its metadata, or, for an `.egg-info` directory whose metadata has none, the
requirement lines of its `requires.txt`, as `importlib.metadata` reads them. Each name resolves
to the first installed distribution of that PEP 503 name on the path; a cycle ends. Each
distribution met gets the key `dist:<name>` when it has a RECORD and its `direct_url.json` (PEP
610) has `vcs_info` (any version control system), `dir_info` whose `editable` is not `true`, or
`archive_info` whose `url` has the scheme `file` (a local wheel or sdist). It also gets a key
when it has no `direct_url.json` (a package-index or `--find-links` install) and the project
lists its PEP 503 name in `core.keyed_index_distributions`. Other package-index installs,
`dir_info` with `editable: true` (`pip install -e`, `uv pip install -e`), and `archive_info`
with another URL scheme (a remote archive) get none. Nor does pivot's own distribution
(one with a RECORD file in
one of pivot's package directories, `fingerprint._PIVOT_PACKAGE_DIRS`), whose requirements are
not followed.

**Which files.** The key hashes the files the distribution's RECORD lists that stay, normalised,
inside the directory that holds its `.dist-info` directory, each read from disk, not taken from
RECORD's hashes, so a byte edited in place in `site-packages` changes it. It leaves out every
file of a `.dist-info` directory but the distribution's own `entry_points.txt`, which decides
which plugin code runs (others of them differ by installer or build backend, and `METADATA`
carries the version), and every path with a `__pycache__` part, which the installer compiles
(pip lists the bytecode it writes). A `.pyc` file outside `__pycache__` came from the wheel, so
it is hashed, and a change to a sourceless module is seen. A file listed twice is hashed once.
So the same files installed from another commit or path, by pip or by uv, into another virtual
environment, give the same value, and a reinstall that changes only the version changes
nothing. A listed file that is missing or cannot be read (deleted, a directory, a FIFO, no read
permission) is hashed as `null`: the value changes and nothing is refused. Two installs of one
name on the path that a stage both reaches give one key, whose value covers both.

Limits:

| Limit | What happens |
|-------|--------------|
| Files a distribution installs outside the directory that holds its `.dist-info` directory: console scripts, data files, headers, and a platlib directory apart from purelib | Not hashed: RECORD lists them with a path that leaves that directory, and a console script's first line names its own virtual environment. A change to them alone reruns nothing |
| Markers and extras of a requirement (`Requires-Dist`, or a `requires.txt` line, whose `[extra]` and `[:marker]` section headers are not evaluated either) | Not evaluated: only each requirement's leading name is read, so a requirement behind a false marker or an extra that names an installed git or local distribution still adds its key. That can rerun a stage when a library it never imports changes; it never hides a change |
| A package or namespace package that a stage reads by its name (`import company.vendor` binds `company`) | Every git or local distribution with a file under its directories gives its key, though the stage may use only one of them |
| A reinstall while a Pivot process runs | Pivot reads the installed distributions outside the project root, and each keyed distribution's files there, once per process, also across a change of the worker `sys.path` (an entry it has not listed before is listed when a worker path first holds it), so the running process keeps the values it read: `pivot repro --watch`, with or without `--serve`, sees a reinstall when Pivot starts again. The next process reads the new files, and a stage that reaches a changed one reruns once. Metadata, RECORD and files at or below the project root are read again once a run write reaches a path they read (a write at or above a path read; for a file whose bytes were read, a directory whose listing was read, or a path found missing, also a write below it; for a directory whose metadata directories were listed, a write below it only through the name of a metadata directory, `*.dist-info` or `*.egg-info`), and a prediction reads them as the run's earlier writes and its own restores and removals leave them |
| An editable install | No key. Its source is user code when it lies outside the interpreter's prefix and outside every `site-packages` or `dist-packages` directory, and the walk hashes it as it hashes the project's code. pip's checkout of a `pip install -e git+…` package, in `<venv>/src`, lies under the interpreter's prefix, so it is library code with no key, recorded by name and not walked: a change to its files is seen only where the walk hashes library code (a stage function it defines, a loader's `load`, `save` and `empty`). Where a `.pth` line puts that checkout itself on `sys.path` and its build left `<name>.egg-info` there, with no RECORD, which requires a library installed from git, a local path or a local archive, a stage that reaches a module of the checkout, or a namespace package by its top name with a part in the checkout, is refused: no RECORD lists that module's file, or a file of that part, beside that metadata (the refusal of a file that no RECORD lists, below). Reinstalling it editable, as the refusal's fix says, leaves that `<name>.egg-info` there, and the refusal stays: install the checkout non-editable instead, or set `core.unsafe_fingerprinting`. Where its build left no `<name>.egg-info` in an entry of `sys.path`, as a build backend that writes no metadata into the source tree leaves it (hatchling, flit-core, pdm, poetry-core, uv_build), and as setuptools leaves it for a flat-layout package (its editable install loads the checkout through a finder module, `__editable___<name>_<version>_finder.py`, and no `.pth` line puts the checkout on `sys.path`, so the `<name>.egg-info` it writes in the checkout lies in no entry of `sys.path`), nothing is refused, and a library installed from git, a local path or a local archive that the checkout requires gets no key through it: the checkout's editable `.dist-info` has a RECORD that lists its `.pth` file and no file of the checkout, so no distribution owns the checkout's modules and Pivot follows none of its requirements, where it follows the requirements of a package-index library that a stage reaches. A change to such a library then reruns no stage that reaches it only through the checkout. Install the checkout non-editable, or keep it outside the virtual environment: there its code is user code, which the walk hashes as it hashes the project's code, and the libraries it calls get their keys as the project's code's do |
| A distribution in a zip archive on `sys.path`, or behind any entry Pivot cannot list as a directory | Not read: it owns no module and gets no key. pip and uv install into a directory |
| A git or local library with compiled extensions | Its extension modules have platform-tagged names (`*.cpython-313-x86_64-linux-gnu.so`) and bytes that differ by platform, compiler and build, so its `dist:` value differs between machines, and can differ when the same commit is built again: a lock written on one machine reads stale on another |
| A version file that setuptools-scm or hatch-vcs writes into the installed package | It holds the commit (or a version made from it), so every new commit of the library changes the key, and every stage that reaches the library reruns, whatever else changed |
| One library installed from git on one machine and from a package index on another | Unless `core.keyed_index_distributions` lists its name, the first machine's lock has a `dist:` key for it and the second's has none, so each machine reads the other's lock as stale |

Refusals: when Pivot cannot tell which installed code a stage runs, it refuses the stage with an
error that names the stage once, first (`Stage '<name>': fingerprinting failed: `, then each
refusal, a blank line between two), and names the distribution, its `.dist-info` directory, the
reason and the fix (reinstall it); the warning that unsafe fingerprinting gives in its place
starts with the stage's name (`Stage '<name>': `), as every refusal it can downgrade starts. It
looks only when at least one distribution on the worker's `sys.path` is keyed (including
a listed package-index install) or has a `direct_url.json` Pivot cannot classify, and only at the
distributions a stage needs: each one it reaches and each one those require, directly or through
others. Pivot's own distribution refuses nothing. Each other is refused for the first of these
that holds:

1. Its `direct_url.json` cannot be read, is not JSON, is nested deeper than Python's JSON parser
   recurses, is not a JSON object, names none or more than one of `vcs_info`, `dir_info` and
   `archive_info`, has a `dir_info` that is not a JSON object, has `archive_info` and no `url`, or
   has a `url` that cannot be parsed: Pivot cannot classify it, so it cannot tell whether to hash
   its files. Such a file anywhere on the path refuses only the stages that need its
   distribution.
2. It is a keyed install (from git, a local path or archive, or a listed package-index
   distribution), and its RECORD is missing, cannot be read, is not UTF-8, or has a row
   Python's `csv` module cannot read (such as a field over
   its size limit): Pivot cannot tell its files. A distribution a stage reaches owns a module
   through its RECORD, so this refuses one that a reached distribution requires.
3. Its requirements cannot be read: its METADATA, or its PKG-INFO where it has no METADATA (an
   `.egg-info` directory), is missing, cannot be read, is not UTF-8, has a line in its headers
   (up to the first empty line, each line ended by CR LF, CR or LF) that is neither a header
   (`<name>:<value>`, as Python's `email` parser reads one) nor the continuation of one (a line
   that starts with a space or a tab, after a header), has no `Metadata-Version` header, or has a
   `Requires-Dist` header that names no distribution; or, for an `.egg-info` directory whose
   metadata has no `Requires-Dist` header, its `requires.txt` cannot be read, is not UTF-8, or
   has a line that is not blank, a comment or a section header and names no distribution. Pivot
   cannot tell what it depends on. This holds for a package-index distribution the stage needs
   too.

Pivot also refuses the stage, with a message naming, after the stage's name, the module, its
file and the distribution, when a module the stage reaches has a file that no RECORD in that
file's directories of the worker's `sys.path` lists, while a distribution in one of those
directories has no RECORD Pivot can read and is one Pivot looks at: a keyed install (including
a listed package-index distribution), one it cannot classify, one whose requirements it cannot
read, or one that requires such a distribution, directly or through others, of any install form (a
package-index `.egg-info` directory in a `site-packages` or `dist-packages` directory or under the
interpreter's prefix, which never has a RECORD, included). Such a distribution owns no file, so
Pivot cannot tell whether the module is that distribution's. A project's own metadata is not
one: a distribution with no RECORD and no `direct_url.json` in an entry of `sys.path` that is no
library location (`installed_distributions.in_library_location`: outside every `site-packages`
and `dist-packages` directory and the interpreter's prefix; the project root, a `src/`
directory, a `PYTHONPATH` entry, a checkout outside the interpreter's prefix), as the
`<name>.egg-info` that setuptools writes beside the project's code when it builds the project
(`uv build`, or `uv pip install -e` with build isolation), refuses nothing; one there with a
`direct_url.json` (a git or local install made with `--target` that has lost its RECORD) still
does, and so does the `<name>.egg-info` of a library's checkout under the interpreter's prefix
(pip's `pip install -e git+...` puts one in `<venv>/src`, and its develop build writes that
metadata there), whose files are library code, recorded by name and not walked, the checkout's
part of a namespace package included. Nor does a file or a directory of user code meet this
check: Pivot gives it only the library code of the modules the stage reaches by name
(`fingerprint.add_distribution_keys`), so a module whose file is user code
(`fingerprint.is_library_file`), which the walk hashes or the user names by name
(`@pivot.fingerprint_by_name`), is not checked, and of a namespace package only its directories
that are library paths (`fingerprint.is_library_path`, each directory resolved: the rule by which
the files in it are library code) are: a directory in a `site-packages` or `dist-packages`
directory, under the interpreter's prefix, or in one of pivot's own packages. So a project's
`@pivot.fingerprint_by_name` helper whose file is user code, and the project's part of a
namespace package shared with a library (in the project root, a `src/` directory, a `PYTHONPATH`
entry, a checkout outside the interpreter's prefix), give no `dist:` key and no refusal, as in
pivot 0.10.4, whatever metadata lies beside them. A namespace package's directory under the
interpreter's prefix but outside `site-packages` (a git install made with `--target` into
`<venv>/vendor`, which a `.pth` file puts on `sys.path`; pip's checkout in `<venv>/src`) is keyed
and refused as the same install in `site-packages` is, whether a stage reaches the namespace
package by its top name (`company`) or a module in it by name (`company.v`). The walk decides
apart, as in pivot 0.10.4, whether it takes the namespace package itself as library code: when
one of its directories is in a `site-packages` or `dist-packages` directory or in one of pivot's
own packages (`fingerprint.is_user_code`). A file's
directories are the deepest entries of the worker's `sys.path` that hold its places, and the
deepest entry that holds its resolved path, where a link points; a RECORD in any of them lists
the file when one of its paths resolves to the file's resolved path. A module's own file lies
where Pivot judged it (as the import located it, its directory
resolved, or, for a link outside every library path, the first file of its chain of links that
is a library path) and in every later file of that chain, library path or not; a file under a
package lies where the walk lists it in the package's directory and, for a symbolic link, in
every later file of its chain (`installed_distribution_io.Reads.links`, which follows at most 40
links). So a module's own file linked from one entry into another that holds such a distribution
is refused, naming the file in that entry, also where that file is itself a link into uv's cache
or the entry is no library path (a `--target` directory), and a module or package file linked
into an entry whose RECORD lists the file is not refused; a walked package file is checked only in
the entries the walk covers (below), so a link from it into another entry that holds such a
distribution is not refused there. Where an installer links each file into its cache, where that
cache lies outside every entry of the path, no entry holds the resolved path, and the file is
judged where it lies; where the cache lies inside an entry (`UV_CACHE_DIR` under the project
root), that entry holds the resolved path too, and a project's own metadata there refuses
nothing for it (another distribution there with no RECORD that Pivot looks at does; see the
Limits of [Files Linked into site-packages](#files-linked-into-site-packages)). The files checked
are the module's own and, for a package's `__init__` file or a namespace package, the files under
its directories but those under a `__pycache__`
directory, which the key leaves out too (a `.pyc` file outside one is checked). Pivot walks such
a directory only when the deepest entry of `sys.path` above it, or an entry at or under it,
holds such a distribution, and stops once it has found, in each of those entries, a file that no
RECORD lists. The walk enters no subdirectory that is a symbolic link, so a file under one is
not checked, and a file under the directory that is a symbolic link into an entry other than
those, which holds such a distribution, is not checked there. Each process runs the check once
for each module. Only this check reads every RECORD of a directory.

`core.unsafe_fingerprinting` (or `PIVOT_UNSAFE_FINGERPRINTING=1`) turns each of these refusals
into a warning with the same message, so the warning names the stage it lets run, and the
stage's result is kept out of the run cache, as for the other refusals it downgrades; they are
reported with the stage's other refusals. A distribution no stage needs refuses nothing.

### Files Linked into site-packages

Pivot takes a module's file as library code, recorded by name and not walked, when its resolved
path lies under the interpreter's prefix, in a `site-packages` or `dist-packages` directory, or in
one of pivot's own packages (`fingerprint.is_library_path`). A virtual environment that uv builds
with `UV_LINK_MODE=symlink` (`uv pip install --link-mode symlink`) holds each installed file as a
symbolic link into uv's cache, inside real directories, so every resolved path there lies in the
cache and every library would be user code: the walk would hash pydantic's source and refuse a
class whose metaclass is pydantic's `ModelMetaclass`, whose `__getattribute__` it would take as
user code. So `fingerprint.is_library_file` decides a file in this order:

1. Its resolved path is a library path: library code. A copied environment's files are decided
   here.
2. Else Pivot follows the file's chain of symbolic links one link at a time, from the file as the
   import found it (its path with its directory resolved, whatever links its directory was
   reached through, and its last name kept) to the file each link names (the link's target,
   joined to the link's directory when relative, its directory resolved and its last name kept),
   and judges the file by the first file of the chain that is a library path:
   library code, as the same file copied there would be, unless the
   RECORD of an editable distribution (`direct_url.json`, PEP 610, with `dir_info` and
   `editable: true`) in that file's site directory lists it. Its site directory is the deepest
   entry of the worker's `sys.path` that holds it, and the RECORD lists it when one of its paths,
   compared as the RECORD writes it, normalised, never resolved, is the file's path relative to
   that entry (`installed_distributions.editable_record_lists`). A file that such an editable
   distribution's RECORD lists keeps the decision of its resolved path, as in pivot 0.10.4: user
   code.
3. Else user code: a file of the chain that is no library path and no symbolic link comes before
   one that is a library path, or the chain reaches no library path within 40 links, the most
   that a Linux path lookup follows (a loop of links among them).

The keys and the refusals of
[Libraries Installed from Git or a Local Path](#libraries-installed-from-git-or-a-local-path)
use the places of a module's file, found by the chain of rule 2 for every file, also one that
rule 1 decides: `fingerprint.reached_module_of` gives `installed_distributions`, beside the
module's origin, the file Pivot judges it by and every later file of
its chain of links, library path or not, so the site directory and the package directory they
name are those where the chain reaches a library path, in a copied environment as in a linked
one. A file whose own path, its directory resolved, is a library path already, as every file of
a virtual environment is, is its own judged file. The check of a file that no RECORD lists sees
the entry of each place, and a package file it walks that is a link lies in each file of its
chain too, so `A/site-packages/m.py`, a link made by hand to `B/site-packages/m.py` or to
`P/libs/m.py` (a `--target` directory on the path), lies in both, whether that file is a copy or
a link into uv's cache (`test_installed_distributions_snapshot.py`,
`test_installed_distributions_unlisted.py`). A virtual environment that uv builds with
`UV_LINK_MODE=symlink` so fingerprints as one whose files uv copied, and gives the same `dist:`
keys and the same refusals. A distribution owns each
directory above each path its RECORD lists inside its site directory, named as the RECORD names
it, besides each directory above the file that path resolves to, so a namespace package, whose
directories stay in `site-packages`, keeps its owner there, and so does a regular package, whose
directory Pivot takes from its judged `__init__` file, not from that file's resolved path in the
cache. A second distribution that puts a file
inside another's package (`pkg/contrib/extra.py`, where an index library holds
`pkg/__init__.py`) is so reached through `pkg` as in a copied environment, and refuses the stage
as there once it has lost its RECORD. A linked file that no RECORD lists, a link of an editable
install whose RECORD is lost or that Pivot cannot read, and a link that only a distribution Pivot
cannot classify, or one that is not editable, lists, are library code by rule 2, so the checks
of [Libraries Installed from Git or a Local Path](#libraries-installed-from-git-or-a-local-path)
judge such a file as they judge the copied file (`test_installed_distributions_link_mode.py`): a
reached distribution that has lost its RECORD refuses the stage with the message that names the
module's file where it lies in `site-packages`, one whose `direct_url.json` Pivot cannot classify
refuses it naming the distribution, as does a dependency of either kind, and under
`core.unsafe_fingerprinting` each refusal is the copied environment's warning. By rule 2 a
library package linked into the project root (`mylib -> .venv/lib/python3.13/site-packages/mylib`),
an entry of `sys.path` that is a link to `site-packages`, and a module file linked by hand into
the project root to a file of `site-packages` (`mod.py -> .venv/lib/python3.13/site-packages/mod.py`)
are judged in `site-packages` too, as their resolved paths are where the files are copies, and
their keys and refusals name `site-packages` in both environments
(`test_installed_distributions_snapshot.py`: a git library that has lost its RECORD refuses the
stage once, naming the module's file in `site-packages`, also beside a project's own `.egg-info`
with no RECORD; a project file linked to a module file there, which an index library's RECORD
lists or which no RECORD lists, is not refused beside that `.egg-info` and a local install with no
RECORD in the project root; a project package whose files are linked to the
files of a git library's package gives the key of each git library with a file in that package
in `site-packages`). A project file linked
to a file outside every library path, and a loop of links, are user code by rule 3
(`test_is_library_file.py`). flit's `install --symlink` (flit 4.2.0) links a checkout's module
file, or its package's directory, into `site-packages`, with a `direct_url.json` that says
editable and a RECORD that lists the link; its code stays user code, walked as the project's own,
as in pivot 0.10.4, so an edit to the checkout reruns the stage: the module file by rule 2, since
an editable install's RECORD lists it, also through a project file linked to it, and a file
under the linked package directory by rule 3, since that directory resolves into the checkout,
where the file is no link. `uv pip install -e --link-mode symlink` of a setuptools project links
the `.pth` file and the finder module that setuptools writes into uv's cache, and the editable
install's RECORD lists both: the finder module is user code by rule 2, where its copy in a copied
environment is library code by rule 1, and the checkout it imports is user code by its resolved
path in both; a stage that imports the editable package does not reach the finder module, so the
two environments give one lock (`test_installed_distributions_link_mode.py`). A directory (a
namespace package's, an entry of `sys.path`) is judged by its resolved path alone: uv keeps
directories real. The decision is made once per file name per process: each file of the chain
costs one `os.readlink`, and for a file whose chain reaches a library path Pivot reads, once, the
RECORD of each editable distribution of that path's site directory and no other, so a virtual
environment whose files are copies or hard links reads nothing more, and one with no editable
distribution reads no RECORD for it; a worker, whose import recorder asks only this question,
reads no requirement and builds no index of the distributions that can give a key.

Limits:

| Limit | What happens |
|-------|--------------|
| A file linked into `site-packages` that no editable distribution's RECORD lists: a link made by hand to a user's file (a new name, or in place of a library's file), a link of an editable install whose RECORD is lost or that Pivot cannot read, a link that only a distribution Pivot cannot classify, or one that is not editable, lists, and a module file that flit before 3.0 linked with `install --symlink` (flit wrote no `direct_url.json`, PEP 610, before 3.0, so its distribution reads as a package-index install, which is not editable); also when the stage reaches it through a link to it | The linked file is library code, recorded by name and refused as a copied file would be (rule 2), so an edit to the file it points to reruns nothing: an edit to the checkout of an editable install whose RECORD is lost reruns nothing either. Pivot 0.10.4 resolved the link and walked its target as user code, so that edit reran the stage. Pivot reads no second sign of an editable install. A package directory that flit links is not affected: its files resolve into the checkout (rule 3). Fix: reinstall with a tool that writes `direct_url.json` (flit 3.0 or later, `pip install -e`, `uv pip install -e`), reinstall an editable install whose RECORD is lost, or install a user's code editable in place of a link made by hand |
| One entry of uv's cache linked from two entries of `sys.path`: the same wheel installed with `--link-mode symlink` into a virtual environment and into the environment it sees through `--system-site-packages`, or into a `--target` directory | The RECORDs of both installs resolve to the same files, so both own a module the stage reaches in either (a file is owned by its resolved path, a package's directory by where the import searched). For a git or local library the key's value then covers both installs, where copied files give the value of the one the stage imports, and a second install Pivot cannot read (a `direct_url.json` it cannot classify, requirements it cannot read) refuses the stage. That adds reruns and refusals only: no change is hidden |
| uv's cache inside an entry of `sys.path`: `UV_CACHE_DIR` under the project root, which is on `sys.path`, for a virtual environment that uv builds with `--link-mode symlink` | A linked file's resolved path, in the cache, then lies in that entry too, so the check above judges the file there as well as where Pivot judged it. Where that entry holds a distribution with no RECORD that Pivot looks at and that is no project's own metadata (one installed into the project root from a local directory, `dir_info`, or from git, that has lost its RECORD), a file the check covers that no RECORD lists (one of a distribution that has lost its RECORD) refuses the stage, named as it lies in the cache; with the files copied, or the cache outside every entry, that distribution refuses nothing for it. A project's own `.egg-info` there refuses nothing in either layout. That fails closed: it adds a refusal only, for installs that are already broken, and hides no change |

### Module-Level Instances

```python
processor = DataProcessor()

def process():
    return processor.transform(data)  # State held by a module-level instance
```

A user class instance held at module level is refused: its attributes are state no code hash
records. An instance the stage creates (`DataProcessor().transform(data)`) is tracked through
the class's methods. So is an instance a stage-level `functools.partial`, a loader's config, a
dataclass field default or a `StageParams` default holds (`functools.partial(run,
DataProcessor())`): its fields are recorded by value, and its class is walked as if the stage
named it (see "User class instances held in bound values" above).

**Workaround:** Create the instance in the stage, with its settings from `StageParams`.

### Lambda Functions

```python
process = eval("lambda x: x + 1")  # No source: hashed by its code object
```

A lambda without accessible source is hashed by its code object: `marshal` of `__code__` with the source path removed, so bytecode and constants (`x + 1` against `x + 100`) count. The hash is the same in every interpreter session. Only a callable with neither source nor `__code__` is hashed by its `id()`, which differs between sessions; Pivot logs a warning for a user callable hashed that way.

**Workaround:** Prefer named functions, whose AST hash ignores formatting and comments.

### Dynamic Patterns

```python
func_name = "process"
func = getattr(module, func_name)  # Dynamic lookup
result = eval("process(data)")     # String execution
```

**Workaround:** Not supported; restructure code.

### Module-Level Values

A stage may read a module-level `bool`, `int`, `float`, `str`, `bytes` or `None`; its current value is recorded with `repr()`, so editing it re-runs the stage. A `tuple` or `frozenset` whose members are all such scalars, and a compiled regular expression, are recorded by value too: the tuple keeps member order, the frozenset sorts members by canonical JSON text (independent of `PYTHONHASHSEED`), and the regex records its full pattern and flags. Members are checked one level deep only. Reading any other module-level value (list, dict, set, a tuple or frozenset holding a tuple, list, dict or object, enum member, class instance, or a method bound to an instance such as `np.random.default_rng(SEED).normal`), directly or as `module.NAME`, is a `StageDefinitionError` that names the variable and points to `StageParams`. A default argument such as `cols=COLUMNS` or `factor=settings.FACTOR` on the stage or on a helper it calls follows the same rule, because a default is evaluated once when the module loads and its value never appears in the AST:

```python
THRESHOLD = 0.5            # allowed: tracked by value
COLUMNS = ("a", "b")       # allowed: tracked by value
STMT = re.compile(r"\s+")  # allowed: tracked by pattern and flags
PAIRS = (("a", 1),)        # error when a stage reads it
CONFIG = load_config()     # error when a stage reads it (a dict)
```

Configuration belongs in the stage's `StageParams`:

```python
class ProcessParams(StageParams):
    threshold: float = 0.5
    columns: list[str] = ["a", "b"]


@stage
def process(data: pd.DataFrame, params: ProcessParams) -> pd.DataFrame:
    return data.loc[data["value"] > params.threshold, params.columns]
```

For an explicitly unsafe migration path, `core.unsafe_fingerprinting=true` or
`PIVOT_UNSAFE_FINGERPRINTING=1` downgrades the error to a warning. A stage whose
fingerprint needed that downgrade is marked (`RegistryStageInfo.unsafe_fingerprint`),
and neither `pivot repro` nor `pivot commit` files its result in the run cache or
restores one from it.

A default the `def` writes as a literal, such as `keys=("a", "b")` or `cols=["a", "b"]`, is skipped only while its live value equals that literal with the same types at every level (a dict's items in the same order, a float's sign included; `(1.0, 2)` does not equal the literal `(1, 2)`): the AST hash covers it, so an unchanged literal default records nothing and no manifest changes. Once the live value differs, as for a `__defaults__` assigned after load or a literal list or dict the function mutates, the default is recorded by value under `default:<function>.<parameter>`: by its text when it is a value a module-level read records by value (a tuple or frozenset of scalars, a compiled regex), else by the hash of its form. Its stage then reruns instead of reusing an output made with the old default, and such a list, dict or set is not refused as a module-level one is. A form does not record the order of a dict's keys, so once a default that is or holds a dict differs from its literal, a change in only the order of that dict's items changes no manifest. Content its form cannot read is still refused, as in any bound value (`fingerprint._admit`): a lock, a numpy `Generator` or a library proxy held in a memo dict refuses the stage. A manifest-cache hit reads each default again and names it as the walk records it, a literal default that differs from its literal by its text or the hash of its form, so a hit recorded while the default equaled its literal, or after another change, misses. It also lists the names of the function's defaults again, so a hit recorded before a default was added or removed misses too. A pipeline object that keeps a stage's fingerprint checks the defaults the fingerprint read, and the names of all of them, before it returns it again ([Code Edited After Discovery](#code-edited-after-discovery)).

## Why AST + getclosurevars?

Other approaches were tested and rejected:

| Approach | Problem |
|----------|---------|
| **Bytecode** | `co_code` doesn't include constants |
| **cloudpickle** | Pickles functions by reference, not content |
| **Comprehensive hashing** | Too slow, over-sensitive |

The AST + getclosurevars combination provides:

- **Accuracy** - Detects real code changes
- **Performance** - Fast hashing with xxhash64
- **Transitive tracking** - Follows dependency chains
- **Stability** - Ignores formatting changes

## Performance: Caching

Fingerprinting uses several `WeakKeyDictionary` caches to avoid repeated expensive operations:

| Cache | What it stores | Why it matters |
|-------|---------------|----------------|
| `_hash_function_ast_cache` | AST hash per function, with the workspace reads it rests on | Avoids re-parsing the same function |
| `_getclosurevars_cache` | Closure vars per function | `getclosurevars()` costs ~0.5ms per call |
| `_is_user_code_cache` | Boolean per object, with the workspace reads it rests on | Called 10K+ times, mostly repeats |
| `_get_type_hints_cache` | Type hints per function | `get_type_hints()` is expensive |
| `_module_attr_cache` | Module attribute usage per function | Avoids re-parsing AST for `module.attr` patterns |

These caches use weak references, so entries are automatically cleaned up when functions are garbage collected. They have no lock. Stages are fingerprinted in the `pivot` process, never in a worker (each worker process has its own memory), on the thread that asks: `pivot status` and `pivot commit` on their main thread, a run's start on the engine's event loop (`engine.start.plan`), a run's settle on its settle thread (`stage_code.prepare`), the watched startup snapshot in anyio worker threads, a watch reload in a daemon thread. An engine that serves RPC (`pivot repro --tui`, `pivot repro --watch --serve`, `pivot run --tui`) also fingerprints for an `explain` request and for a `commit` request in worker threads, waiting only for the startup snapshot and a reload (`Engine.wait_for_fingerprints`). The settles, the startup snapshot and those requests, which share registry entries, take turns on the engine's lock (`Engine.fingerprinting`). A reload fingerprints the new pipeline's own entries without it, so a request that began before the reload can fingerprint on another thread meanwhile, and both use these caches at once.

The AST-hash and user-code caches are kept and read on the disk only: a hash or verdict computed
through a prediction's view (whether a file stands at a code object's file name decides both) is
kept nowhere, and each entry holds the workspace reads its computation made, which a hit asks as
the fingerprint asks its own reads (once per fingerprint pass, and again after a write of the
run), so neither carries a value across a view, a restore or a user's edit.

The persistent AST-hash cache (`fp:`) keys each function's or class's hash by its file, the digest
of the file's content, its qualified name with its definition's first line (`_ast_cache_name`),
the Python version and `_CACHE_SCHEMA_VERSION`. Two definitions of one qualified name in one file
keep their own hashes; the objects one definition makes share its hash, as they share its code.

The instances of a mapped stage share one function, so their stored manifests are the same. Within
one `fingerprint_pass()` the first of them that is asked for is checked in full, and the next takes
the answer with its evidence, until the run writes to the workspace or a fingerprint meets a
change there (`fingerprint._try_manifest_cache_hit`).

Persistent `fp:` and `sm:` cache writes queue immutable rows per producing state directory.
Rows stay visible until a write commits, so exit can persist a batch an abandonable reload
has not written. A lazy iterable snapshots row references only inside StateDB writer exclusion;
a delayed flusher therefore cannot replay an older pre-I/O snapshot over a newer commit.
The short `_pending_writes_lock` protects directory counts, row snapshots, admissions,
pending invalidation, acknowledgments and terminal clear, never database I/O, filesystem work,
logging or source walks.
Acknowledgment counts saved admission references, not equal bytes: a fresh, byte-equal row
can follow an intervening different commit. Snapshots keep their row references alive through
acknowledgment, and filtering preserves surviving row objects. A late acknowledgment cannot
recreate a cleared queue. The fork-child callback replaces the metadata lock because its
parent owner may no longer exist in the child.

The `dist:` keys are not in the manifest cache (`sm:`): `registry.compute_fingerprint` adds them after `fingerprint.get_stage_fingerprint_cached` returns, on a hit and a miss alike, because a reinstall to the same path changes no source file, read or by-name origin that a hit re-checks. `installed_distributions` reads what they need once per process outside the project root, and at or below it until a run write reaches what was read (the reinstall row of [Libraries Installed from Git or a Local Path](#libraries-installed-from-git-or-a-local-path)); what depends on the worker `sys.path` or on pivot's package directories (each path's candidates and their index, the classification of a file) is worked out again from those reads when either changes. They need the metadata directories on the path and each `direct_url.json`; when a stage's keys are first asked for, and only when one of those distributions is installed from git, a local path or a local archive, or cannot be classified, every distribution's requirements (its `Requires-Dist` headers, and an `.egg-info` directory's `requires.txt` when its metadata has none) and RECORD for the distributions that can give a key or a refusal (those, each one whose requirements cannot be read, and each one that requires one of them, directly or through others); every RECORD of a directory, and the files under a reached package's or namespace package's directory, only for the refusal check of [Libraries Installed from Git or a Local Path](#libraries-installed-from-git-or-a-local-path), when that section says; the RECORD of each editable distribution of a directory, its paths not resolved, and no other RECORD, once, when `fingerprint.is_library_file` first asks about a file linked there ([Files Linked into site-packages](#files-linked-into-site-packages)); and a keyed distribution's files only when a stage first reaches it. Each RECORD is read once, whichever of these needs it first. A process that asks only about linked files, as a worker does while it imports, reads no requirement and builds no index of those distributions. Each path a RECORD lists for a key or a refusal, and each file under such a directory, is resolved to the path `os.path.realpath` gives, a name at a time from the nearest directory above it already resolved (an entry of the path, or one resolved for an earlier path): each new name, of a directory or of the file, costs one `os.path.islink`, and only a name that is a symbolic link, or is empty, `.` or `..`, is given to `realpath`, with the path up to it. The exception is a RECORD path of PATH_MAX bytes or more in its directory: it is given to `realpath` whole, which keeps nothing from one path to the next; the index still keeps every directory above each listed file, so one RECORD row costs memory of the order of its names times its length, bounded only by installed metadata, which Pivot trusts. Such a path can still name a file, a long name in a shorter directory (as a venv moved into a deep directory leaves it), which the walk lists and which can be a module's origin: it owns that file, and that file is not refused as one that no RECORD lists; its digest, where it is hashed, is `null` when `os.open` refuses the path as that long, so a change to its bytes changes no key. A RECORD path that can name no file (one with a NUL character or a name the filesystem encoding cannot encode) is not resolved: it owns no file, and its digest, where it is hashed, is `null`, as a missing file's is. A manifest with no `byname:` entry reads nothing, and on a path with no distribution installed from git, a local path or a local archive, and none Pivot cannot classify, `fingerprint.add_distribution_keys` looks up no module's origin.

## Manifest Key Prefixes

The fingerprint manifest uses prefixed keys to distinguish different types of tracked items:

| Prefix | Purpose | Example |
|--------|---------|---------|
| `self:` | The stage function itself | `self:train` |
| `func:` | Helper functions (user code callables) | `func:myproject.helpers.process_data` |
| `class:` | Class definitions | `class:myproject.params.TrainParams` |
| `const:` | Immutable values read as globals or as `module.NAME` | `const:myproject.settings.THRESHOLD` |
| `default:` | Default argument values that the AST does not record | `default:myproject.stages.scale.factor` |
| `wire:` | Call-site artifact wiring: parameter bindings, collection kind/order, input paths | `wire:left` → `raw-a`, `wire:items` → `{"kind":"list","identities":["a","b"]}`, `wire:file:path` → `old.txt` |
| `partial:` | `functools.partial` bound arguments | `partial:myproject.stage.bound.args` |
| `ext:` | A library function or class a stage reads, named by its definition (the walk does not hash its code) | `ext:myproject.stages.agg` → `numpy.mean` |
| `submodule:` | `submodule:<name>`, with an empty value: submodule `<name>`, which a stage reads through the library package that holds it (`company.local` in `company.local.f()`). A loader's `submodule:` keys join the stage's own without the `dep:`/`out:` prefix. A lock leaves them out (`fingerprint.as_locked`). What they decide: [Imports a Stage Makes While It Runs](#imports-a-stage-makes-while-it-runs) | `submodule:company.local` |
| `byname:` | A module a stage's worker imports by name to run code the walk does not hash: a library module read as a global or imported in a function body, the module that defines each `ext:` callable, and the module of the library code a stage reaches through a base class, a type hint or class-body annotation, a value, a pivot loader class, its own stage function, or a callable whose `__module__` is not a string (see [What Gets Tracked](#what-gets-tracked)). Compared with the module the worker would import (`loaded_source.check_worker_imports`), and re-resolved on a manifest cache hit. A loader's `byname:` entries join the stage's own without the `dep:`/`out:` prefix (`fingerprint.merge_loader_fingerprint`), so only a key that starts with `byname:` is one, and a dependency or output named `byname` keeps its entries. Its modules are the ones `dist:` keys come from. Recorded by the walk and the manifest cache only: a lock leaves it out (`fingerprint.as_locked`) | `byname:numpy` |
| `dist:` | `dist:<name>`: the installed files of a distribution installed from git, a local path or a local archive, not editable, that owns the module of a `byname:` entry, or that such a distribution requires, directly or through others. `<name>` is the PEP 503 name (lower case, each run of `-`, `_` and `.` made one `-`) read from its `.dist-info` directory's name. The value is the xxh64 hex of the compact JSON array, sorted, of the content digest of each install of that name that gives the stage this key; a content digest is the xxh64 hex of the compact JSON array, in path order, of `[path, digest]` for each hashed file, `digest` being the xxh64 hex of the file's bytes read from disk, or `null` for a file that is missing or cannot be read, and the distribution's own `entry_points.txt` being named `.dist-info/entry_points.txt` (`installed_distributions.content_digest`, `key_value`). Added after the manifest cache and recorded in the lock: see [Libraries Installed from Git or a Local Path](#libraries-installed-from-git-or-a-local-path) | `dist:fix-lib` |
| `loader:` | Loader class methods and config | `loader:pivot.loaders.CSV:load` |
| `owner:` | `owner:[<module or null>,<ordinary key>]`: lossless code-hash coverage when a reached callable's source module differs from its ordinary key label or multiple distinct code hashes collide on one ordinary key. `null` records a source-free callable's code hash without claiming module ownership. `api.manifest_value` raises `ValueError` for `owner:` keys. | `owner:["helpers","dep:data:func:loaders.read.<wrapper>"]` |
| `schema:` | Pydantic model JSON schema | `schema:myproject.params.TrainParams` |
| `builtin:` | Built-in types (for deterministic hashing) | `builtin:list` |

## Objects That Share a Manifest Key

A node's key names its object by module and qualified name, or by the binding a stage reaches it
through, so distinct objects can take one key: a name defined twice in one module, the classes one
factory makes and their methods, classes made without a class statement, the functions that objects
under one key hold, a wrapper made without `functools.wraps` that shares its function's key, a
function compiled from other text under a preloaded module's file name beside the file's own, and
two modules loaded from two files under one name. A manifest keeps one value per entry, so a stage
whose objects under one key hold different values is refused, a rule of [Design
Decisions](../design/decisions.md).

Each value entry is written through `_write_value`, which records an observation beside it: the
object that holds the value (the node's object, or the class or the module whose attribute a
function reads, `_value_holder`; a bound method's writes are its function's), the key its producer
built the entry from (that class's or module's, the module's for a function's globals,
`_globals_module`, else the node's), the walk path of the write, and the text written. An item an
object holds but writes no entry for goes through `_write_absence` as an `_Absence`: a default
equal to the literal its `def` writes, which carries that literal; a default of artifact handles,
whose paths the registry records; a `logging.Logger`; a user function or class, which its own
code key records; a library module, which a worker imports by the name the absence carries, and a
user module; and a library callable or a
`functools.partial`, which `ext:` or `partial:` entries record. Each is written under the
binding's own key, `default:` where its producer writes the binding's values there (a default
argument, a dataclass field's default factory, a wrapper's `__wrapped__`), else `const:`, so it
meets what another object holds there, except a scalar that a dataclass field's default factory or
a wrapper's `__wrapped__` holds, which is written under `const:`. Objects meet under one key in
two places: inside one node, where a key comes from the caller's binding (`const:`, `ext:`,
`partial:`) and a function reads one attribute of two classes or two modules, and at the join,
where `_project` unions the nodes it reaches. `_project` gathers the observations of every reached
node by key and compares those of distinct objects (`_same_observation`): written texts by
equality, absences by kind and by the name a library module's carries,
and the literals of two literal absences as `equals_literal`
compares them, so `{1, 9}` equals `{9, 1}` and `(1,)` differs from `(True,)`. A written value
never equals an absence. The walk reaches only the final definition of an `@overload` function,
so its stubs never meet it. The check reads only what the walk records and traverses no value.

A difference is a downgradable refusal (`_shared_key_message`), reported with the stage's other
refusals. It is built only from what the join recorded (`_Held`). It names the key the writes were
built from, or each one where they differ, never the key of a node that only reads the value; the
entry; and each object, sorted by file and line, with its definition (file and first line; a module
is named by its file, a class made without a class statement has none, and a wrapper with no code of
its own, such as an `lru_cache` wrapper, takes its function's, or none once it wraps none) and the
path the stage reached it through. Its fix follows what made the objects share the key. A fix is
given only where its condition holds on what the join recorded, for two objects whose values differ,
and the first rule that holds decides. Writes all built from module keys come from modules loaded
under one name, as a module holds one value of each global and attribute, so each module takes a
name of its own. Where the key lies under the key of a class or a function that distinct objects
share, and two or more of them each hold an object whose write differs (reach it through edges
whose keys extend their own) while none holds two whose writes differ, as for closures that a class
defined twice holds, those owners are named and decide by the rules that follow, the outermost such
key first (keys of different names nest, an entry being a name and an item, so their owners lie at
or above the shortest name); an outer definition that made none of the objects, or that made two
of them, does not decide. A function whose writes are built from its own `func:` key wraps another
object whose value differs: reached through a method, also where it is reached another way too, it
keeps the key of the function it wraps whether or not it applies `functools.wraps`, so where it
applies it (its node a bound method whose `wr` edge reaches the other) it is to be reached through a
module-level name; reached only otherwise, where its node holds the other through the closure cells
and defaults of its node and of each node they reach, there itself, as a partial's function or
through an `lru_cache` wrapper, it takes `functools.wraps` (an object reached through a global is
not held, and a module in a cell, which makes no node, wraps nothing). Classes made without a class
statement take a class statement each; objects of one kind at one real source line take a
definition of their own; two objects whose values differ take a rename where their writes are
built from different keys, which meet only in the entry's text, or where they are definitions of
one name at different places, each a real source line or a class made without a class statement
(a wrapper that wraps no function has a place Pivot cannot see). Where no rule holds, Pivot cannot
tell which object to change, and the error says so and gives only the StageParams fix. Where two
causes meet in one entry, the error gives the fix of one, and the error that follows that fix gives
the other's.
Building the error indexes the reached nodes once per projection, so each owner's objects are found
once. Under `core.unsafe_fingerprinting` the refusal is a warning and the manifest keeps the last
write inside one node, the first reached at the join. Manifests cached under a
`_CACHE_SCHEMA_VERSION` below 50 hold no such check and are not read.

## Comparison with Other Tools

| Tool | Code Change Detection |
|------|----------------------|
| **DVC** | Hashes shell command string only |
| **Kedro** | No incremental execution based on code |
| **Hamilton** | No persistent caching between runs |
| **Prefect** | Caches by inputs, not code changes |
| **Dagster** | Hashes op config, not code |
| **Pivot** | AST + getclosurevars with transitive tracking |

## Debugging Fingerprints

Use explain mode to see what changed:

```bash
$ pivot status --explain

Stage: demo/train
  Status: WILL RUN
  Reason: Code changed

  Code Changes:
    func:helper_a
      Old: 5995c853
      New: a1b2c3d4
```

## Manual Invalidation

If automatic detection fails, manually invalidate:

```bash
# Force re-run of specific stage
pivot repro demo/train --force
```

## Further Reading

- [Test Suite](https://github.com/sjawhar/pivot/tree/main/tests/fingerprint) - Comprehensive behavior tests
- [Architecture Overview](overview.md) - System design and other components
