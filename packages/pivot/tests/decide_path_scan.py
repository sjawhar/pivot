"""The scans behind the decide-path guard (``tests/test_decide_path_reads.py``): each read and
each write a module of pivot makes, found in its source, by the function that makes it. Both walk
a module the one way ``decide_path_resolution.walk`` does, and find the function a call calls,
and whether an expression is a view, as that module's docstring says.

A read is a call of one of the guard's ``NAMES``, a method of a path, a directory entry or a
module, or the builtin ``open`` (``os.path.realpath(path)``, ``path.is_fifo()``, ``open(path)``), with
``forms``, ``forms_trie`` and ``resolved``, which take a path's resolved form
(``path_forms.forms``). A plain name that the function around it, or a function around that
one, takes as a parameter is the callable passed there, not a read (``resolved`` in
``expansion.source_keys``), and so is a function of ``ast`` (``ast.walk`` walks a syntax tree).
So the scan sees no read where a loader's own read is passed in as a callable and called there:
``restored_load.Overlay._data``'s ``held(loader, path)``, ``FileLoader.get_data`` of a file the
run's earlier writes leave alone, which ``tests/test_restored_load.py`` holds instead
(``test_a_restored_module_runs_under_the_loader_its_finder_makes``,
``test_a_restored_packages_own_resource_read_reads_the_file_as_the_run_does``). A lambda's
parameter is, in its body, a parameter as a function's is: it holds nothing the code around
binds its name to (a read, a view, the disk, a foresight).
``group`` and ``owner``, which pathlib takes no positional argument for, are no read where given
one, or called on a regex match: a name annotated ``re.Match``, or bound to a ``match``,
``fullmatch`` or ``search`` result, to the result of a function of pivot that returns a match,
or to the target of a loop over ``finditer`` (``remote/config.py``'s ``match.group(1)``); nor
on an instance of a class of pivot the scan can tell, which no path is (``held.owner()``, the
weak reference ``fingerprint._ExpectedDefaults`` holds). A read is also:

- each use of the disk where the disk is not the view, at its line, whatever takes it: ``DISK``,
  or a ``Disk()`` made, under any module prefix or imported alias (``d = disk.DISK``,
  ``view=disk.Disk()``, ``view if view is not None else disk.DISK``, a parameter's
  default, which counts in the function that takes it), and a name a module binds at its top to
  an expression that holds the disk, where it is used (``explain.UNTRACKED``); keyed by where it
  stands: the call that takes it (``disk.DISK in listing.read(path, view=disk.DISK)``),
  else its statement, or the expression of a compound one (``disk.DISK in view is
  disk.DISK``), or a default with its parameter (``view=disk.DISK``);
- an empty or absent walk state made in place, except in the view's own modules or a named
  factory (``STATE_FACTORIES``) that delegates its initial state to its callers: a foresight's
  ``empty`` or ``with_bits``, called through its class, an instance of it, its ``type()`` or
  ``__class__`` (``lock.ForeseenStores.empty(cache_dir)``, ``self.empty(cache_dir)``,
  ``type(self).empty(cache_dir)``, ``workspace.Foreseen.with_bits(bits)``), or through a view or
  its ``type()`` (``self.view.empty()``: only the prediction's view has one), or named as a value
  (``functools.partial(ForeseenStores.empty, cache_dir)``); and what the run's downloads publish
  made anew (``cache.Published(cache_dir)``). Other state methods, including ``copy`` and
  ``lock_stores``, retain their callers' state and get no exemption. Each fresh state is keyed
  where it stands, as a use of the disk is: the guard's outside list names each allowed place;
- a call that gives None, or a name each binding of which can be None, for a foresight parameter
  (below), or one of what the run's downloads publish (``decide_path_resolution.STATE_TYPES``),
  of the function it calls, with a default or without, which then takes the run's branch and
  reads the disk (``lock.StageLock(name, stages_dir).read(foresee=None)``,
  ``settle.StepWrites(run=None, published=published, foresight=None)``); where the scan cannot
  tell the receiver's class, a method call that gives None by keyword for a parameter that a
  method of pivot by that name takes as a foresight (``locks[name].read(foresee=None)``). A value
  can be None where it is the constant, a conditional either branch of which can be (but the
  run's branch of a write switch, ``None if foresee is None else foresee.published``), an ``and``
  any of whose values can be, or an ``or`` whose last value can be; a binding can be, where it
  assigns such a value, is a match's capture of one (``match None: case foresee:``), or is the
  target of a loop or a comprehension over a literal tuple, list or set an element of which can be
  (``for stores in (foresee, None)``). A foresight parameter passes on only what its callers give
  it, each None counted where it is given, so the scan follows a None through parameters; and a
  foresight field of a record with no ``__init__`` of its own (a ``NamedTuple``, a dataclass, a
  ``TypedDict``) is a parameter of its making, so a None the record holds, given or left to the
  field's default, is counted where it is made (``status._WalkInputs(..., foresight=None)``);
- a call of a function of the standard library that reads files by a name the guard's ``NAMES``
  cannot hold on any receiver (``MODULE_READS``: ``inspect.getsourcefile``,
  ``importlib.metadata.distribution``), and any call of ``subprocess``, or of another function
  that starts a process (``os.posix_spawn``, ``posix.fork``, ``os.execv``, ``pty.fork``,
  ``multiprocessing.Process``, ``managers.SyncManager``, ``loky.get_reusable_executor``, a
  resource tracker's ``register``), whose process reads the disk itself
  (``loaded_source._confirm``'s interpreter, a copy of it); its module named as ``_module_of``
  follows it: as written; through a name the module, a function or one around it, or a class
  body binds to it by an import (``import os as o``, ``from os import fork``) or by an
  assignment, an annotated one or ``:=``, at the module's top too, in any expression there
  (``runner = subprocess``, ``o = sys.modules['os']``, ``(o := os)``, ``m = mp`` in a function
  of a module that imports ``multiprocessing as mp``, the import system's own ``os`` that
  ``restored_records`` binds as ``_os``), or takes from a namespace (``globals()['os']``),
  each module a name may be bound to where branches bind it to different ones (``import os as
  m`` in an ``if``, ``import json as m`` in its ``else``), a later binding in the same run of
  statements replacing an earlier one, and each use judged by what the name may be bound to
  where it is evaluated: what its statement runs from, with what each ``:=`` in the statement's
  own parts binds, a ``case`` guard, an ``except`` clause's type and a definition's decorators,
  defaults and bases among them (``sp.run()`` before ``sp = None`` starts ``subprocess``'s
  process); an ``except`` clause's type by every binding its ``try`` body may hold too, a
  ``while`` test by what the loop's body binds too, and a class body's statement by the
  bindings at the ``class`` statement with what the body binds before it, a nested class's body
  starting from the bindings at the outermost ``class`` statement; a function's body, a lambda's
  and the parts of a generator expression its iteration runs by every binding the body around
  holds from their statement on, in a class body the body of the function or the module's top
  around the class; in a class body, the parts of a list, set or dict comprehension but its
  first iterable by the bindings at the outermost ``class`` statement, since Python gives such
  code none of the class's names; a handler, a ``finally``, the code after a ``with`` and a
  loop's next pass by every binding the block before may hold where it is left
  (``decide_path_resolution.flow_bound``); taken by its name as a literal
  (``__import__('os')``, ``importlib.__import__('os')``, ``importlib.import_module('os')``,
  ``sys.modules['os']``, ``sys.modules.get('os')``); or as an object whose methods are its
  starters (``multiprocessing.get_context('spawn').Process``,
  ``asyncio.get_running_loop().subprocess_exec``, ``resource_tracker._resource_tracker.getfd``,
  ``forkserver._forkserver``, ``context.SpawnContext()``). A module held in any other way (a
  parameter, but one the guard names, ``ReadContext.module_parameters``; an attribute or an
  item that holds it; ``importlib`` or ``sys`` under another name; a name computed at run time)
  is not followed;
- a read taken by its name as text, called or held as a value: an item of a namespace's mapping,
  by subscript or ``get`` (``vars(os)['lstat']``, ``vars(finder).get('find_spec')``,
  ``os.__dict__['lstat']``, ``vars()['lstat']``, ``globals().get('lstat')``,
  ``locals()['lstat']``), an item of a mapping its module builds at its top, read by its key's
  last dotted part (``_OWN['zipimporter._get_files']``), an attribute taken by its name
  (``getattr(os, 'lstat')``,
  ``os.__getattribute__('lstat')``, ``object.__getattribute__(os, 'lstat')``,
  ``operator.attrgetter('lstat')(os)``), a function of
  ``MODULE_READS`` so taken from its module (``getattr(os, 'fork')``,
  ``vars(inspect)['getsource']``), and a caller of a method made of its name
  (``operator.methodcaller('is_file')``, or one applied to such a module,
  ``operator.methodcaller('fork')(os)``), but one bound to a name, each call of which is the read
  (below), or compared, which calls nothing;
- a name a function, one around it, a class body or the module's top binds to a read taken by
  its name (``getattr(finder, "find_spec")``, by a binding statement, ``bound_to``), called or
  held as a value, a read of that name, and a path hook, a name one of them binds to one hook of
  ``sys.path_hooks``, also taken by that name as text (``_path_hooks``: by a loop over them,
  over a name bound to them, over a slice of them, over a call of one of their methods, or over
  a call given them as any argument that may give them back, ``copy.copy(...)``,
  ``tuple(...)`` or ``zip(...)`` but not ``len(...)``, each name of a loop's tuple, nested ones
  included, but ``enumerate``'s count, an unpacking, or an assignment of one taken out of them),
  called or held (``hook(entry)``, ``map(hook, entries)``, ``lambda hook=hook: hook(entry)``),
  or one taken out of them in place (``sys.path_hooks[0]``, ``next(iter(sys.path_hooks))``,
  ``random.choice(...)``, ``.pop()``: ``_takes_path_hook``), which makes a search path entry's
  finder as the disk stands, but compared; a function keeps each such name of the function or
  the module's top around it, a path hook's and a name bound to the path hooks included, unless
  a parameter or a binding of its own hides it (``restored_archive._served_reader``'s ``own``),
  which a comprehension's loop variable is not, and a class body each of the function or the
  module's top around it, which a lambda's body, a later part of a generator expression or a
  comprehension's part but its first iterable there sees in place of the class's own; but in a
  lambda's body a name its parameters take, and in a comprehension's part but its first
  iterable a name its loops bind, is their own, called or held as a value: a path hook where
  one of the comprehension's loops binds it to one hook of ``sys.path_hooks`` (``[hook(entry)
  for hook in sys.path_hooks]``), and there alone, and otherwise no read, whatever the code
  around binds it to;
- a read held as a value, at the expression that names it (``filter(os.path.isfile, paths)``,
  ``sorted(paths, key=os.path.getmtime)``), but a view's own method and a method or field of a
  class of pivot the scan can tell, a raw read a module binds at its top to a name, in any block
  there or none, included as a function's alias holds it (``x = lstat``: only a function of
  pivot so bound is followed through its alias instead, whose every binding at the module's top
  counts, ``decide_path_resolution.aliases``), and a read a class body binds to a name, taken by
  its name as text too (``held = getattr(os, 'lstat')``) or by an import from a module outside
  pivot, keyed by the name it imports as written (``from os import lstat as stat_of``: ``lstat
  as stat_of``), since a call through the class's attribute is not followed; and a call of a
  name a function, a class body or its module at its top binds to a read, by a binding statement
  (``stat_of = os.lstat``) or by an import from a module outside pivot under any name (``from
  os import lstat as stat_of``);
- a function's or a lambda's parameter default that names a read
  (``realpath=os.path.realpath``, ``path_finder=PathFinder.find_spec``), or a name the code
  around binds to one (``reader=stat_of`` after ``from os import lstat as stat_of``), at the
  default, in the function that takes it, a lambda's in the function it stands in: a call that
  leaves the parameter out reads by it; and the None default of a foresight, or of what the
  run's downloads publish (``STATE_TYPES``: ``foresee: ForeseenStores | None = None``,
  ``published: Published | None = None``), keyed ``foresee=None``: a call that leaves it out
  gives its holder no foresight, and the holder takes the run's branch, the disk
  (``lock.view_of(None)``, ``StepWrites.view``), or an empty state, the disk as it stands before
  the run; the guard holds that no such parameter has a default (``foresight_defaults``), nor a
  record's such field (``foresight_fields``), so each caller gives the state itself;
- a None that a function whose return annotation is a foresight returns outside the run's branch
  (the constant, a bare ``return``, a name each binding of which can be None, either branch of a
  conditional, an ``and``'s values, an ``or``'s last), keyed by the ``return`` as written: a
  caller that gives it on, or reads through it, reads the disk (``fingerprint.scope_foresee``
  outside every stage scope);
- a call of a reader that gives it no view: the guard gives the readers
  (``ReadContext.readers``), so each new caller that gives none answers for the reader's reason.
  A call that gives a reader the view reads through it; where the reader's reason rests on a
  check its callers make, that call is a check of its caller (``ReadContext.checkers``), which
  the guard pins, so a new caller answers for that check. A reader whose reason is where it runs
  (``ReadContext.unanswered``: no prediction calls it, it runs at the start or the record's end,
  or it starts a process only in the interpreter that confirms a worker's imports) is the
  caller's read whatever it is given, the view included, called or given to
  ``functools.partial``, as is a read by its name of such a reader (``listing.read_bytes``).

A read goes through the view when it is a call on a view (``view.lstat(path)``), or a call that
gives the view as any argument (``state_dir.is_dir_lenient(view, path)``,
``cache.hash_file_through(path, state_db, view=view)``), a callable made around it among
them (``functools.partial(path_spec, view=view)``, ``lambda path: view.resolve(path)``), a
parameter that holds a foresight its holder reads through (``CARRIER_TYPES``), but one its
function, or a function in it by ``nonlocal``, binds anew (an assignment or a target, a match's
capture, an ``except`` clause's name, an import), an attribute its receiver's class
declares with such a foresight alone (``self.foresight`` of ``status._Walk``), or such a
foresight made in place (``lock.ForeseenStores(published, view)``; one made empty, or with
nothing published, is also a read where it is made, as above), and gives no None for a required
foresight parameter. ``DISK``, or a ``Disk()`` made, is the view only in the view's own modules,
which the guard names (``decide_path_resolution.VIEW_MODULES``: ``storage/disk.py``,
``storage/workspace.py``), not every module that defines a class with the view's methods.

A read in the run's branch of a write switch (below), or in a function no prediction calls
(``ReadContext.run_alone``), is the run's, which reads the disk itself: the scan holds none
there.

An annotation Python evaluates or stores is scanned as any other expression: one at a module's
or a class's top, and those of a function's parameters and return, keyed in that function as
its defaults are (``decide_path_resolution.signature_annotations``), a part that only names a
type holding no read (``queue: mp.Queue``). Under ``from __future__ import annotations``, which
nearly every guarded module has, Python evaluates none of them itself but stores each as text in
``__annotations__``, where code that reads it evaluates it (``typing.get_type_hints``, a
pydantic model's validators), so the scan reads them all the same. A local variable's
annotation, which Python neither evaluates nor stores anywhere, is not scanned.

Each read and each write is keyed by its module and the qualified name of the function around it
(``StageLock._load``, ``outer.<locals>.inner``; ``<module>`` outside every function); a lambda or
a comprehension counts as the function it is in. In its function a read is keyed as written
(``Call.key``), each making of it counted (``keyed``).

A write is a call that changes a path or takes a lock on one, or drops the import system's caches:

- a call of one of ``WRITE_NAMES``, on any receiver (``os.chmod``, ``path.unlink()``,
  ``fcntl.flock``, ``importlib.invalidate_caches``); ``os.link``, ``os.remove``, ``os.replace``,
  ``os.truncate`` and a ``replace`` with one argument (``Path.replace``); ``shutil.copy`` and
  ``shutil.move``;
- an ``open`` for writing: the builtin or ``io.open`` with a mode that holds ``w``, ``a``, ``x``
  or ``+``, a path's ``open`` with such a mode, or ``os.open`` with ``O_WRONLY``, ``O_RDWR``,
  ``O_CREAT``, ``O_TRUNC`` or ``O_APPEND``, where a name its module binds at its top stands for
  the flags it binds (``regular_file._READ_FLAGS``); a mode not written out counts as writing, and
  so do flags whose bits the scan cannot read (``open_flags``: a call's, ``choose()``, a name it
  cannot follow, a number other than 0). Flags a function takes whole from its caller, beside
  flags that do not write (``parameters._open_no_follow``'s ``flags | os.O_NOFOLLOW``,
  ``caller_flags``; so ``os.O_RDONLY | extra``, ``extra`` a parameter), are its caller's: a call
  of that function, made directly, through a name its module binds to it or through a
  ``functools.partial`` made of it, is such an open, by the flags it gives there, or a write
  where it gives none the scan can tell; the function held any other way (a callback passed on)
  is not followed;
- a call of a write helper: a function of pivot whose body makes a call of any of these kinds
  outside a foreseen write point (``cache.atomic_write_file``, ``removal.clear_path``, and each
  function that calls one of them there), called as ``WRITE_SCAN`` says, or a name its module
  binds to such a function; so a write moved into a function of its own still counts where that
  function is called;
- a call that makes the run's writes (``RUN_TYPES``: ``settle.RunWrites(...)``,
  ``RunWrites._make(...)``, ``run._replace(...)``), whose holder makes each write in a run's
  branch (``settle.StepWrites``).

A write through a file or a descriptor already open (``write`` on a file the function opens, a
standard stream, or a descriptor through the ``write`` of a name its module or the function
binds to ``os``, ``os_names``; ``os.fdopen``) is the open's. A call on a view, or with a view as
its first argument, is the view's (``view.remove(paths)``).

A write is a foreseen write point where it is in the run's branch of a write switch in its own
function. A write switch is an ``if``, or a conditional expression, that tests whether a
prediction's foresight or the run's writes is None: a parameter with no default, or an attribute
its receiver's class, or a base of it, in a guarded module sets itself and never to None (a
``self`` attribute annotated in a method, a property; ``decide_path_resolution
.switch_attributes``), annotated with a foresight (``FORESIGHT_TYPES``) or ``RunWrites`` (the
run's writes). Its run's branch is the one taken where the foresight is None
(``if foresee is None:``) or the run's writes are given (``if self.run is not None:``), and,
where the other branch ends in ``return`` or ``raise``, the rest of the block after the ``if``.
A caller that gives a foresight foresees the writes and makes none (a prediction, or a plan made
before the run writes). That a prediction gives one and no ``RunWrites`` the scans find where
each is made (``settle.StepWrites``, ``orphans.RemovalWrites``, ``cache._ensure_tree_complete``):
a None given for a required foresight, or left to a foresight's None default, is a read outside
the view in the function that makes the holder; an empty state given in place of the walk's is
a read where that state is made (above); and a ``RunWrites`` made is a write, which the guard
holds to the functions no prediction calls."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING, NamedTuple, TypeIs

from tests import decide_path_resolution

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence

    from tests.decide_path_resolution import (
        Call,
        Callee,
        Definition,
        Function,
        Imports,
        Key,
        Resolution,
        Scope,
        Switch,
    )

    type Bindings = Mapping[str, frozenset[str]]
    """The names bound to a module outside pivot under another name than its own, each with every
    module it may be bound to (``_module_names``)."""

    type Comprehension = ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
    """A comprehension, whose loop variables are its own (``_in_own_scope``)."""

_OS_WRITES = frozenset({"link", "remove", "replace", "truncate"})
"""Names that write as functions of ``os``, where other receivers' (``list.remove``,
``str.replace``) do not; a ``replace`` with one argument is ``Path.replace``."""

_SHUTIL_WRITES = frozenset({"copy", "move"})

_OPEN_WRITE_FLAGS = frozenset({"O_APPEND", "O_CREAT", "O_RDWR", "O_TRUNC", "O_WRONLY"})

WRITE_SCAN = (
    "The write scan finds a call of a write helper as the read scan finds a call of a reader: by "
    + "the function's name in its own module, by an imported module or name (imported at the "
    + "module's top or in the function), through `self` or `cls`, and as a method of an instance "
    + "whose class it can tell (made in place, returned by a function or a method annotated with "
    + "the class, bound to a name annotated with it, an element of a literal container or a "
    + "comprehension of instances of the class, or the target of a loop over one), a class's "
    + "`__init__` included; a method call on a receiver of no class it can tell is a write where "
    + "a method listed `RUN_ONLY`, `TURNED_OFF` or `DATABASE_WRITE` has its name (`write` "
    + "included), but on a file already open. A function listed with a write reason that holds "
    + "wherever it is called (`FLOCK_PROBE`, `CONTROL_WRITES`, `TEMPORARY_FILES`, "
    + "`CHILD_CACHES`, `HANDLE_RELEASE`) makes its callers no write helpers; one listed "
    + "`RUN_ONLY`, `TURNED_OFF` or `DATABASE_WRITE` does, so each caller answers for it. A call "
    + "that makes the run's writes (`settle.RunWrites(...)`) is a write, which only a function "
    + "listed `RUN_ONLY` makes."
)
"""What the write scan follows a call of a write helper through, as the guard comment on the
pull request says it."""

_KEYWORD_ONLY_READS = frozenset({"group", "owner"})
"""The reads pathlib takes no positional argument for, whose names other types' methods share
(``re.Match.group``)."""

_MATCH_TYPES = frozenset({"Match"})

_MATCHING = frozenset({"match", "fullmatch", "search"})
"""The functions and methods of ``re`` that give a match."""

_SYNTAX_MODULES = frozenset({"ast"})
"""The modules whose functions named as a read read no path (``ast.walk``)."""

_POSIX_STARTS = frozenset(
    {"execv", "execve", "fork", "forkpty", "posix_spawn", "posix_spawnp", "system"}
)
"""The functions of ``posix``, the module ``os`` re-exports on POSIX, that start a process, or
make this one another program's: a copy of this process (``fork``), a new one (``posix_spawn``,
``system``), or this one replaced (``execv``). A program it starts reads the disk itself, as one
``subprocess`` starts does."""

_PROCESS_STARTS = _POSIX_STARTS | frozenset(
    {
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execvp",
        "execvpe",
        "popen",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
    }
)
"""The functions of ``os`` that start a process: those of ``posix`` (``_POSIX_STARTS``), and
those ``os`` builds on them (``spawnv``, ``execvp``, ``popen``)."""

_IMPORT_SYSTEMS = (
    "_frozen_importlib_external",
    "importlib._bootstrap_external",
    "importlib.machinery",
)
"""The modules that hold Python's ``PathFinder``, by the names a module takes them by (the import
system's own, ``sys.modules["_frozen_importlib_external"]``, and ``importlib``'s), whose
``_path_importer_cache`` and ``_path_hooks`` ask ``sys.path_hooks`` for an entry's finder as a
path hook called does (``_path_hooks``)."""

MODULE_READS: Mapping[str, frozenset[str] | None] = {
    "_posixsubprocess": frozenset({"fork_exec"}),
    "asyncio": frozenset(
        {"create_subprocess_exec", "create_subprocess_shell", "subprocess_exec", "subprocess_shell"}
    ),
    "asyncio.subprocess": frozenset({"create_subprocess_exec", "create_subprocess_shell"}),
    "concurrent.futures": frozenset({"ProcessPoolExecutor"}),
    "concurrent.futures.process": frozenset({"ProcessPoolExecutor"}),
    "importlib.metadata": frozenset(
        {
            "distribution",
            "distributions",
            "entry_points",
            "files",
            "metadata",
            "packages_distributions",
            "requires",
            "version",
        }
    ),
    "inspect": frozenset({"findsource", "getsource", "getsourcefile", "getsourcelines"}),
    "linecache": frozenset({"checkcache", "getline", "getlines", "updatecache"}),
    "loky": frozenset({"ProcessPoolExecutor", "get_reusable_executor"}),
    "loky.backend.fork_exec": frozenset({"fork_exec"}),
    "loky.backend.resource_tracker": frozenset(
        {"ensure_running", "getfd", "maybe_unlink", "register", "spawnv_passfds", "unregister"}
    ),
    "loky.process_executor": frozenset({"ProcessPoolExecutor"}),
    "loky.reusable_executor": frozenset({"get_reusable_executor"}),
    "multiprocessing": frozenset(
        {
            "Array",
            "Barrier",
            "BoundedSemaphore",
            "Condition",
            "Event",
            "JoinableQueue",
            "Lock",
            "Manager",
            "Pool",
            "Process",
            "Queue",
            "RLock",
            "Semaphore",
            "SimpleQueue",
            "Value",
        }
    ),
    "multiprocessing.context": frozenset(
        {"ForkProcess", "ForkServerProcess", "Process", "SpawnProcess"}
    ),
    "multiprocessing.forkserver": frozenset({"connect_to_new_process", "ensure_running"}),
    "multiprocessing.managers": frozenset({"BaseManager", "SharedMemoryManager", "SyncManager"}),
    "multiprocessing.pool": frozenset({"Pool"}),
    "multiprocessing.popen_fork": frozenset({"Popen"}),
    "multiprocessing.popen_forkserver": frozenset({"Popen"}),
    "multiprocessing.popen_spawn_posix": frozenset({"Popen"}),
    "multiprocessing.resource_tracker": frozenset(
        {"ensure_running", "getfd", "register", "unregister"}
    ),
    "multiprocessing.shared_memory": frozenset({"ShareableList", "SharedMemory"}),
    "multiprocessing.util": frozenset({"spawnv_passfds"}),
    "os": _PROCESS_STARTS,
    "pkgutil": frozenset(
        {
            "extend_path",
            "find_loader",
            "get_data",
            "get_importer",
            "get_loader",
            "iter_importers",
            "iter_modules",
            "walk_packages",
        }
    ),
    "posix": _POSIX_STARTS,
    "pty": frozenset({"fork", "spawn"}),
    "subprocess": None,
    "tokenize": frozenset({"open"}),
    "zipimport": frozenset({"zipimporter"}),
    **dict.fromkeys(_IMPORT_SYSTEMS, frozenset[str]()),
    **dict.fromkeys(
        (f"{module}.PathFinder" for module in _IMPORT_SYSTEMS),
        frozenset({"_path_hooks", "_path_importer_cache"}),
    ),
}
"""Each module of the standard library, or of loky (the pool pivot's workers run on), by its own
name, with its functions that read files under a name the guard's ``NAMES`` cannot hold on any
receiver (``inspect.getsource``, where ``loaded_source.getsource`` reads a record; zipimport's
path hook ``zipimporter``, whose call makes an archive's finder and reads its directory, from
zipimport's directory cache or the disk, as a call of a path hook makes a finder,
``_path_hooks``; ``pkgutil``'s functions that ask the path hooks for an entry's importer or read
a package's directories or data, and ``PathFinder``'s own askers of the path hooks,
``_IMPORT_SYSTEMS``), or start a process that reads the disk itself (``os``'s
``_PROCESS_STARTS``, ``pty.fork``, ``multiprocessing.Process``, a manager whose server process
``start`` begins, ``managers.SyncManager``, ``loky.get_reusable_executor``, a helper process
such as a resource tracker or the fork server, an event loop's ``subprocess_exec``); None for
every function (``subprocess``, each of whose processes reads the disk itself); an empty set
for a module listed only so that a name bound to it is followed (``_frozen_importlib_external``,
whose ``PathFinder`` holds reads). ``_module_of`` says which spellings of a module the scan
follows; an object whose methods are a module's starters (a ``multiprocessing`` context, a
resource tracker, an event loop) is read as that module (``_MADE_BY``, ``_HELD_BY``)."""


def _defined(tree: ast.Module, name: str) -> ast.ClassDef | ast.FunctionDef:
    """The class or function ``tree`` defines at its top under ``name``."""
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef | ast.FunctionDef) and node.name == name
    )


def downloads_class(settle: ast.Module | None = None) -> Key:
    """The class of what the run's downloads publish, as the walk's state names it: the field of
    ``settle.Foresight`` (in ``settle``, else ``executor/settle.py`` from pivot's source) whose
    class is no foresight (``decide_path_resolution.downloads_types``)."""
    module = "executor/settle.py"
    tree = decide_path_resolution.parse(module) if settle is None else settle
    names = decide_path_resolution.downloads_types(tree)
    imports = decide_path_resolution.imported(tree)
    found = [
        decide_path_resolution.named(statement.annotation, module, imports)
        for statement in _defined(tree, "Foresight").body
        if isinstance(statement, ast.AnnAssign)
        and decide_path_resolution.is_type(statement.annotation, names)
    ]
    assert len(found) == 1 and found[0] is not None, "the walk's state names one downloads class"
    return found[0]


def resolution_class(walk: ast.Module | None = None) -> Key:
    """The class of a path's resolution through the view: what the shared realpath walk returns
    (``path_walk.resolve_path`` in ``walk``, else ``path_walk.py`` from pivot's source)."""
    module = "path_walk.py"
    tree = decide_path_resolution.parse(module) if walk is None else walk
    resolve = _defined(tree, "resolve_path")
    assert isinstance(resolve, ast.FunctionDef) and resolve.returns is not None
    found = decide_path_resolution.named(
        resolve.returns, module, decide_path_resolution.imported(tree)
    )
    assert found is not None, "the realpath walk returns a class of its module"
    return found


DOWNLOADS: Key = downloads_class()
"""The walk's model of the cache (``cache.Published``), read from pivot's source
(``downloads_class``)."""
ANSWERS: frozenset[Key] = frozenset({DOWNLOADS, resolution_class()})
"""What a reason for a read outside the view relies on beside the view's own calls: what the
run's downloads publish (``DOWNLOADS``), and a path's resolution through the view
(``path_walk.PathResolution``: where it lands, whether it reached it, whether the run's earlier
writes touch its way there), each attribute of which a function uses is a check of it. Each is
read from pivot's source by the role it has, not listed: the class the walk's state names for the
run's downloads (``downloads_class``), and the class the realpath walk returns
(``resolution_class``). Another class a view gives or a foresight holds
(``cache.ForeseenRestores``) holds a view, whose own calls are the checks."""


class Reads(NamedTuple):
    """One module's reads, by the qualified name of the function around each."""

    raw: dict[str, list[Call]]
    """Each read not through the view."""
    viewed: dict[str, list[Call]]
    """Each read through the view."""
    functions: dict[str, Function]
    """Each function the module defines."""
    checks: dict[str, list[Call]]
    """Each call of a method of a view (``view.removed(path)``), and each attribute of one of
    ``ANSWERS`` (``published.holds``, ``self.listings``, ``found.touched``), outside the run's
    branch: what the function asks the view and the run's downloads."""


class ReadContext(NamedTuple):
    """What the reads of a module are found by beside its source."""

    resolution: Resolution
    readers: frozenset[Key] | None
    """Each reader; None for the scan that finds them, where each call of a function the scan
    can tell is kept."""
    disk: bool
    """Whether ``DISK`` is the view in every function: one of the view's own modules
    (``decide_path_resolution.VIEW_MODULES``)."""
    run_alone: frozenset[str]
    """The functions, by qualified name, that no prediction calls, whose reads are the run's."""
    names: frozenset[str]
    """The call names the guard counts as path reads."""
    foresights: Mapping[str, frozenset[str]]
    """Each method name of pivot, with the required foresight parameters methods of that name
    take (``foresight_methods``), for a call whose receiver's class the scan cannot tell."""
    disk_constants: frozenset[Key]
    """Each name a module of pivot binds at its top to an expression that holds the disk
    (``disk_constants``), by module."""
    checkers: frozenset[Key] = frozenset()
    """Each function of pivot that asks the view or the run's downloads itself (its own
    ``Reads.checks``), and each reader whose reason rests on a check its callers make
    (``read_contexts``' ``checked``): a call of one that gives it the view is a check of its
    caller."""
    guarded: frozenset[str] = frozenset()
    """The modules the guard holds (``MODULES``): a function of one named like a read
    (``state_dir.effective_access``, ``path_forms.forms``) is a read by its name at each call,
    where a function of any other module of pivot is its code (``_is_pivot_function``)."""
    unanswered: frozenset[Key] = frozenset()
    """Each reader whose claim holds only where it is called but rests on no check its caller
    makes through the view (no prediction calls it, it runs at the start or the record's end, or
    it starts a process only in the interpreter that confirms a worker's imports): a call that
    gives it the view is a read in the caller still, which answers for it."""
    module_parameters: Mapping[Key, Mapping[str, str]] | None = None
    """Each parameter the guard names as holding a module of pivot that every caller gives
    (``import_origin.report_worker_origins``' ``processes``, ``origin_processes.py``), by
    function: a call on it calls that module's function, as on a name an import binds."""


class Writes(NamedTuple):
    """One module's writes, by the qualified name of the function around each."""

    raw: dict[str, list[Call]]
    """Each write that is not a foreseen write point."""
    foreseen: dict[str, list[Call]]
    """Each write at a foreseen write point."""
    switches: dict[str, list[Switch]]
    """Each write switch."""
    functions: dict[str, Function]
    """Each function the module defines."""


class WriteContext(NamedTuple):
    """What the writes of a module are found by beside its source."""

    resolution: Resolution
    helpers: frozenset[Key] | None
    """Each write helper; None for the scan that finds them, where each call of a function the
    scan can tell is kept (``_write``)."""
    constants: Mapping[str, ast.expr]
    """Each name the module binds at its top, with the expression it binds (the flags of an
    ``os.open``)."""
    os_names: frozenset[str]
    """The names the module binds at its top to ``os`` (``os_names``), whose ``write`` takes a
    descriptor already open."""
    names: frozenset[str]
    """The call names the guard counts as writes on any receiver."""
    openers: Mapping[Key, tuple[tuple[int | None, str], ...]]
    """Each function of pivot with an ``os.open`` whose flags its caller gives (``openers``): a
    call of one writes by the flags it gives there, and that open is no write in it."""
    fallback: frozenset[str] = frozenset()
    """The method names a call on a receiver whose class the scan cannot tell is a write of: the
    methods the guard lists as writing where they are called (``RUN_ONLY``, ``TURNED_OFF``,
    ``DATABASE_WRITE``)."""


def _disk_names(tree: ast.Module, imports: Imports) -> frozenset[str]:
    """Each name ``tree`` binds at its top to an expression that holds ``DISK`` or a ``Disk()``
    made (``TrackedFiles(..., start=disk.DISK)``)."""
    return frozenset(
        name
        for name, value in decide_path_resolution.constants(tree).items()
        if any(decide_path_resolution.is_disk(part, imports) for part in ast.walk(value))
    )


def disk_constants(sources: Mapping[str, ast.Module]) -> frozenset[Key]:
    """Each name a module of ``sources`` binds at its top to an expression that holds the disk,
    by module, but in the view's own modules (``decide_path_resolution.VIEW_MODULES``)."""
    return frozenset(
        (module, name)
        for module, tree in sources.items()
        if module not in decide_path_resolution.VIEW_MODULES
        for name in _disk_names(tree, decide_path_resolution.imported(tree))
    )


def _is_disk_constant(node: ast.expr, scope: Scope, context: ReadContext) -> bool:
    """Whether ``node`` loads a name bound at a module's top to an expression that holds the
    disk: one of its own module (``Scope.disk_names``), one imported by its name, or one of an
    imported module (``explain.UNTRACKED``)."""
    match node:
        case ast.Name(id=name, ctx=ast.Load()):
            return name in scope.disk_names or scope.imports.names.get(name) in (
                context.disk_constants
            )
        case ast.Attribute(value=ast.Name(id=alias), attr=name, ctx=ast.Load()):
            module = scope.imports.modules.get(alias)
            return module is not None and (module, name) in context.disk_constants
        case _:
            return False


def _gives_match(
    call: ast.expr, module: str, imports: Imports, definitions: Mapping[Key, Definition]
) -> bool:
    """Whether ``call`` gives a regex match: a call of ``match``, ``fullmatch`` or ``search``, or
    of a function of pivot whose return annotation is ``re.Match``."""
    if not isinstance(call, ast.Call):
        return False
    if isinstance(call.func, ast.Attribute) and call.func.attr in _MATCHING:
        return True
    key = decide_path_resolution.named(call.func, module, imports)
    function = None if key is None else definitions.get(key)
    return isinstance(
        function, ast.FunctionDef | ast.AsyncFunctionDef
    ) and decide_path_resolution.is_type(function.returns, _MATCH_TYPES)


def _is_matches(call: ast.expr) -> bool:
    """Whether ``call`` gives regex matches to loop over (``pattern.finditer(text)``)."""
    return isinstance(call, ast.Call) and decide_path_resolution.decorator_name(call.func) == (
        "finditer"
    )


def _bound_matches(
    function: Function, scope: Scope, resolution: Resolution, nodes: Sequence[ast.AST]
) -> frozenset[str]:
    """The names bound to a regex match inside ``function``, in whose body ``scope`` holds those
    around it: each parameter or variable annotated ``re.Match``, each variable assigned a match
    (``_gives_match``), each target of a loop over ``finditer`` (one of ``zip``'s included), and
    those around it it does not take as a parameter."""
    module, imports, known = resolution.module, scope.imports, resolution.definitions
    taken = decide_path_resolution.parameters(function)
    names = set(scope.matches - {parameter.arg for parameter in taken})
    names.update(
        parameter.arg
        for parameter in taken
        if decide_path_resolution.is_type(parameter.annotation, _MATCH_TYPES)
    )
    for node in nodes:
        match node:
            case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation):
                if decide_path_resolution.is_type(annotation, _MATCH_TYPES):
                    names.add(name)
            case (
                ast.Assign(targets=[ast.Name(id=name)], value=value)
                | ast.NamedExpr(target=ast.Name(id=name), value=value)
            ):
                if _gives_match(value, module, imports, known):
                    names.add(name)
            case ast.For(target=ast.Name(id=name), iter=iterable):
                if _is_matches(iterable):
                    names.add(name)
            case ast.For(
                target=ast.Tuple(elts=targets), iter=ast.Call(func=ast.Name(id="zip"), args=zipped)
            ):
                names.update(
                    target.id
                    for target, iterable in zip(targets, zipped, strict=False)
                    if isinstance(target, ast.Name) and _is_matches(iterable)
                )
            case _:
                pass
    return frozenset(names)


def _is_other_types_method(name: str, call: ast.Call, scope: Scope, resolution: Resolution) -> bool:
    """Whether ``call``, of ``name``, one of the reads pathlib takes no positional argument for,
    is another type's method: it has a positional argument, or its receiver is a name bound to a
    match, a match made in place, or an instance of a class of pivot the scan can tell."""
    if name not in _KEYWORD_ONLY_READS:
        return False
    receiver = call.func.value if isinstance(call.func, ast.Attribute) else None
    return (
        bool(call.args)
        or (isinstance(receiver, ast.Name) and receiver.id in scope.matches)
        or (
            receiver is not None
            and (
                _gives_match(receiver, resolution.module, scope.imports, resolution.definitions)
                or decide_path_resolution.class_of(receiver, scope, resolution) is not None
            )
        )
    )


def _is_pivot_method(
    receiver: ast.expr | None, found: Callee | None, scope: Scope, resolution: Resolution
) -> bool:
    """Whether a call on ``receiver`` resolves to ``found``, a method of a class of pivot whose
    reads are its own, held where it is defined (a reader the scan finds there), not a read by its
    name: one of the class's own methods through ``self`` or ``cls`` (``self.read_bytes(path)`` in
    ``restored_load.Overlay``), or a method an instance's class defines, where the scan can tell
    the class and it is no view type (a parameter annotated ``installed_distribution_io.Reads``,
    an overlay a factory returns). A call on a view is the view's read; a method the class does
    not define stays a read by its name."""
    if found is None or not isinstance(
        resolution.definitions.get(found.key), ast.FunctionDef | ast.AsyncFunctionDef
    ):
        return False
    if isinstance(receiver, ast.Name) and receiver.id in {"self", "cls"}:
        return scope.owner is not None
    held = (
        None if receiver is None else decide_path_resolution.class_of(receiver, scope, resolution)
    )
    return held is not None and held not in resolution.classes.view_classes


def _is_pivot_function(
    receiver: ast.expr | None, found: Callee | None, scope: Scope, context: ReadContext
) -> bool:
    """Whether a call on ``receiver``, a module of pivot the module imports, resolves to
    ``found``, a function of that module named like a read, where the guard does not hold the
    module (``resources.resolve``): code of pivot, whose reads are its own, held where it is
    defined (a reader the scan finds there), not a read by its name. A function of a module the
    guard holds named like a read (``state_dir.effective_access``) is a read by its name."""
    return (
        isinstance(receiver, ast.Name)
        and receiver.id in scope.imports.modules
        and found is not None
        and found.key[0] not in context.guarded
        and isinstance(
            context.resolution.definitions.get(found.key), ast.FunctionDef | ast.AsyncFunctionDef
        )
    )


def _module_names(
    block: Sequence[ast.stmt],
    outer: Bindings | None = None,
    points: dict[int, dict[str, frozenset[str]]] | None = None,
) -> dict[str, frozenset[str]]:
    """The names bound to a module outside pivot under another name than its own, each with every
    module it may be bound to as ``block`` (a module's top, or a function's body) ends, which
    stands inside ``outer``'s bindings (those of the scope around): by an import (``import os as
    o``, ``import subprocess as sp``, ``from concurrent import futures``), or by an assignment,
    an annotated one or ``:=`` of a module of ``MODULE_READS`` as ``_module_of`` reads it
    (``runner = subprocess``, ``o = sys.modules['os']``, ``restored_records._os``, ``ctx =
    multiprocessing.get_context('spawn')``) or of a function or class whose call makes an object
    read as such a module (``_MADE_BY``: ``start = multiprocessing.get_context``), one name
    assigned another so bound included, ``outer``'s too (``m = mp``), merged along the code's
    flow (``decide_path_resolution.flow_bound``): a later binding of a name in the same run of
    statements replaces an earlier one (``import os as o`` then ``import json as o`` leaves
    ``json``); the branches of an ``if``, a ``try``, a ``match`` or a loop each add theirs
    (``import os as m`` in one branch and ``import json as m`` in the other leave both).
    ``points`` gets the bindings each statement runs from (``flow_bound``), which a use there
    is judged by."""
    return decide_path_resolution.flow_bound(
        block, dict({} if outer is None else outer), _module_binding, points
    )


def bound_to(node: ast.AST) -> list[tuple[ast.expr, ast.expr]]:
    """Each target ``node`` binds by a binding statement, with the value it binds there: each
    target of an assignment, an annotated assignment's that gives a value, a ``:=``'s; none for
    any other node. The scans' readers of names bound to a module, a read or the path hooks all
    take their bindings here."""
    match node:
        case ast.Assign(targets=targets, value=value):
            return [(target, value) for target in targets]
        case (
            ast.AnnAssign(target=target, value=ast.expr() as value)
            | ast.NamedExpr(target=target, value=value)
        ):
            return [(target, value)]
        case _:
            return []


def _module_binding(node: ast.AST, state: Bindings) -> dict[str, frozenset[str]]:
    """The module bindings (``_module_names``) after ``node``, a statement that holds no block
    or a ``:=``, runs from ``state``: an import binds a name to the module outside pivot it names
    (a name imported under its own name, or from pivot, to none); an assignment binds each name
    it assigns to the modules of ``MODULE_READS`` and of ``_MADE_BY`` its value names
    (``_module_of``), else to none."""
    match node:
        case ast.Import(names=aliases):
            found = dict(state)
            for alias in aliases:
                if alias.asname is None:
                    _ = found.pop(alias.name.partition(".")[0], None)
                elif alias.name.partition(".")[0] == "pivot":
                    _ = found.pop(alias.asname, None)
                else:
                    found[alias.asname] = frozenset({alias.name})
            return found
        case ast.ImportFrom(module=module, names=aliases, level=level):
            found = dict(state)
            for alias in aliases:
                name = alias.asname or alias.name
                if module is None or level or module.partition(".")[0] == "pivot":
                    _ = found.pop(name, None)
                else:
                    found[name] = frozenset({f"{module}.{alias.name}"})
            return found
        case _ if bound := bound_to(node):
            names = [target.id for target, _ in bound if isinstance(target, ast.Name)]
            return decide_path_resolution.rebound(
                state,
                names,
                frozenset(
                    module
                    for module in _module_of(bound[0][1], state)
                    if module in MODULE_READS or module in _MADE_BY
                ),
            )
        case _:
            return dict(state)


_MADE_BY: Mapping[str, str] = {
    "asyncio.get_event_loop": "asyncio",
    "asyncio.get_running_loop": "asyncio",
    "asyncio.new_event_loop": "asyncio",
    "loky.backend.context.get_context": "multiprocessing",
    "loky.backend.get_context": "multiprocessing",
    "loky.backend.resource_tracker.ResourceTracker": "loky.backend.resource_tracker",
    "multiprocessing.context.DefaultContext": "multiprocessing",
    "multiprocessing.context.ForkContext": "multiprocessing",
    "multiprocessing.context.ForkServerContext": "multiprocessing",
    "multiprocessing.context.SpawnContext": "multiprocessing",
    "multiprocessing.forkserver.ForkServer": "multiprocessing.forkserver",
    "multiprocessing.get_context": "multiprocessing",
    "multiprocessing.resource_tracker.ResourceTracker": "multiprocessing.resource_tracker",
}
"""Each function or class, by its module and name, whose call gives an object whose methods are
the starters of the module it is read as: a ``multiprocessing`` context (``Process``, ``Pool``,
``Manager``, and ``Lock`` and the queues, which register a semaphore with the resource tracker
under the spawn and fork server start methods), a resource tracker (``ensure_running``,
``register``), the fork server (``connect_to_new_process``), an event loop
(``subprocess_exec``)."""

_HELD_BY: Mapping[str, str] = {
    "loky.backend.resource_tracker._resource_tracker": "loky.backend.resource_tracker",
    "multiprocessing.context._default_context": "multiprocessing",
    "multiprocessing.forkserver._forkserver": "multiprocessing.forkserver",
    "multiprocessing.resource_tracker._resource_tracker": "multiprocessing.resource_tracker",
}
"""Each name a module binds to such an object (``_MADE_BY``), with the module it is read as."""


def _module_of(receiver: ast.expr, modules: Bindings) -> frozenset[str]:
    """The modules outside pivot ``receiver`` may name, where it names one: as written
    (``subprocess``, ``importlib.metadata``) or through a name bound to one or more
    (``modules``: ``_module_names``), also taken from a namespace of the scope
    (``globals()['os']``, ``vars()['os']``, ``locals()['os']``) or bound in place
    (``(o := os)``); the import system's own ``os`` (``sys.modules[...]._os``); a module taken by
    its name (``__import__('os')``, ``importlib.__import__('os')``, ``builtins.__import__('os')``,
    ``importlib.import_module('os')``, ``sys.modules['os']``, ``sys.modules.get('os')``); or an
    object whose methods are a module's starters, read as that module (``_MADE_BY``:
    ``multiprocessing.get_context('spawn')``, ``get_context('spawn')`` imported from
    ``multiprocessing``; ``_HELD_BY``: ``resource_tracker._resource_tracker``)."""
    match receiver:
        case ast.Attribute(attr="_os"):
            return frozenset({"os"})
        case ast.NamedExpr(value=value):
            return _module_of(value, modules)
        case ast.Name(id=name):
            named = modules.get(name, frozenset({name}))
        case _ if (item := _namespace_item(receiver, modules)) is not None and item[0] is None:
            named = modules.get(item[1], frozenset({item[1]}))
        case ast.Attribute(value=held, attr=name):
            named = frozenset(f"{module}.{name}" for module in _module_of(held, modules))
        case ast.Call(
            func=ast.Name(id="__import__")
            | ast.Attribute(value=ast.Name(id="importlib" | "builtins"), attr="__import__"),
            args=[ast.Constant(value=str(name))],
            keywords=[],
        ):
            return frozenset({name.partition(".")[0]})
        case (
            ast.Call(
                func=ast.Name(id="__import__")
                | ast.Attribute(value=ast.Name(id="importlib" | "builtins"), attr="__import__"),
                args=[ast.Constant(value=str(name)), *_],
            )
            | ast.Call(
                func=ast.Attribute(value=ast.Name(id="importlib"), attr="import_module")
                | ast.Name(id="import_module"),
                args=[ast.Constant(value=str(name)), *_],
            )
            | ast.Subscript(
                value=ast.Attribute(value=ast.Name(id="sys"), attr="modules"),
                slice=ast.Constant(value=str(name)),
            )
            | ast.Call(
                func=ast.Attribute(
                    value=ast.Attribute(value=ast.Name(id="sys"), attr="modules"), attr="get"
                ),
                args=[ast.Constant(value=str(name)), *_],
            )
        ):
            return frozenset({name})
        case ast.Call(func=ast.Name() | ast.Attribute() as func):
            return frozenset(
                _MADE_BY[made] for made in _module_of(func, modules) if made in _MADE_BY
            )
        case _:
            return frozenset()
    return frozenset(_HELD_BY.get(module, module) for module in named)


def _is_module_read(receiver: ast.expr | None, name: str, modules: Bindings) -> bool:
    """Whether a call of ``name`` on ``receiver`` is a function of ``MODULE_READS``, of a module
    ``receiver`` may name (``_module_of``)."""
    return receiver is not None and any(
        _is_module_function(module, name) for module in _module_of(receiver, modules)
    )


def _is_module_function(module: str, name: str) -> bool:
    """Whether ``name`` is a function of ``module`` that ``MODULE_READS`` holds."""
    if module not in MODULE_READS:
        return False
    functions = MODULE_READS[module]
    return functions is None or name in functions


_HELD_CLASSES: Mapping[str, frozenset[str]] = {"subprocess": frozenset({"Popen"})}
"""The classes of a module ``MODULE_READS`` holds whole (``subprocess``) whose making starts a
process, among its classes and constants that start none (``subprocess.PIPE``)."""


def _held_starter(module: str, name: str) -> bool:
    """Whether ``name``, a function of ``module`` that ``MODULE_READS`` holds, held as a value
    is the read: a function's name (lower case), one its module lists by name, a starter class
    included (``multiprocessing.Process``), or one of ``_HELD_CLASSES``."""
    return (
        name[:1].islower()
        or MODULE_READS.get(module) is not None
        or name in _HELD_CLASSES.get(module, frozenset())
    )


def _default_pairs(arguments: ast.arguments) -> list[tuple[ast.arg, ast.expr]]:
    """Each parameter of ``arguments`` that has a default, with that default."""
    positional = [*arguments.posonlyargs, *arguments.args]
    return [
        *zip(
            positional[len(positional) - len(arguments.defaults) :], arguments.defaults, strict=True
        ),
        *(
            (parameter, default)
            for parameter, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)
            if default is not None
        ),
    ]


def foresight_defaults(function: Function) -> list[tuple[str, ast.expr]]:
    """Each parameter of ``function`` that holds a foresight, or what the run's downloads publish
    (``STATE_TYPES``), with a None default, with that default: a call that leaves it out gives the
    holder no such state, which then takes the run's branch, the disk (``lock.view_of(None)``,
    ``settle.StepWrites.view``) or an empty state, as one that leaves out a ``view=DISK`` reads
    the disk."""
    return [
        (parameter.arg, default)
        for parameter, default in _default_pairs(function.args)
        if decide_path_resolution.is_none(default)
        and decide_path_resolution.is_type(parameter.annotation, decide_path_resolution.STATE_TYPES)
    ]


def foresight_fields(record: ast.ClassDef) -> list[tuple[str, ast.expr]]:
    """Each field ``record``'s body declares with a foresight, or what the run's downloads
    publish, as its annotation and a default that can be None, with that default: a making of the
    record that leaves the field out holds that None, as a call that leaves out a parameter's
    None default does (``foresight_defaults``)."""
    return [
        (statement.target.id, statement.value)
        for statement in record.body
        if isinstance(statement, ast.AnnAssign)
        and isinstance(statement.target, ast.Name)
        and statement.value is not None
        and decide_path_resolution.is_type(statement.annotation, decide_path_resolution.STATE_TYPES)
        and decide_path_resolution.can_be_none(statement.value, frozenset())
    ]


def _makes_carrier(node: ast.expr) -> bool:
    """Whether ``node`` makes in place a foresight its holder reads through (``CARRIER_TYPES``:
    ``lock.ForeseenStores(published, view)``, ``lock.ForeseenStores.empty(cache_dir)``,
    ``settle.Foresight(published, restores)``), whose view is the one it is made with, or an empty
    one: never None."""
    match node:
        case ast.Call(func=ast.Name(id=name) | ast.Attribute(attr=name)) if (
            name in decide_path_resolution.CARRIER_TYPES
        ):
            return True
        case ast.Call(func=ast.Attribute(value=ast.Name(id=name) | ast.Attribute(attr=name))) if (
            name in decide_path_resolution.CARRIER_TYPES
        ):
            return True
        case _:
            return False


STATE_FACTORIES = frozenset({"empty", "with_bits"})
"""The class methods of a walk's state that make one from nothing but their arguments
(``lock.ForeseenStores.empty``, ``workspace.Foreseen.empty``, ``workspace.Foreseen.with_bits``):
each returns its own class, read from the disk as it stands before the run, beside at most the
write bits it is given. Pinned against pivot's source
(``test_the_state_factories_are_the_class_methods_that_make_a_state``)."""


def _makes_empty_state(node: ast.AST, scope: Scope, resolution: Resolution) -> bool:
    """Whether ``node`` makes in place an empty or absent walk state, the cache and the workspace
    as they stand before the run: a foresight's factory (``STATE_FACTORIES``:
    ``lock.ForeseenStores.empty(cache_dir)``, ``workspace.Foreseen.with_bits(bits)``) of a state
    ``_names_state`` tells, called, or named as a value where no call calls it
    (``functools.partial(ForeseenStores.empty, cache_dir)``), or what the run's downloads publish
    made anew (``cache.Published(cache_dir)``)."""
    match node:
        case (
            ast.Call(func=ast.Attribute(value=receiver, attr=factory))
            | ast.Attribute(value=receiver, attr=factory, ctx=ast.Load())
        ) if factory in STATE_FACTORIES:
            return _names_state(receiver, scope, resolution)
        case ast.Call(func=ast.Name(id=name) | ast.Attribute(attr=name)):
            return name in decide_path_resolution.DOWNLOADS_TYPES
        case _:
            return False


def _names_state(receiver: ast.expr, scope: Scope, resolution: Resolution) -> bool:
    """Whether ``receiver`` names a foresight's class (``lock.ForeseenStores``), or is an
    instance of one or a view (``self.view``: only the prediction's view has a factory), or the
    ``type()`` or ``__class__`` of either (``type(self)``, ``self.__class__``,
    ``type(self.view)``), where the scan can tell (``decide_path_resolution.class_of``,
    ``is_view``)."""
    match receiver:
        case ast.Name(id=name) | ast.Attribute(attr=name) if (
            name in decide_path_resolution.FORESIGHT_TYPES
        ):
            return True
        case (
            ast.Call(func=ast.Name(id="type"), args=[held])
            | ast.Attribute(value=held, attr="__class__")
        ):
            pass
        case _:
            held = receiver
    found = decide_path_resolution.class_of(held, scope, resolution)
    return (
        found is not None and found[1].rpartition(".")[2] in decide_path_resolution.FORESIGHT_TYPES
    ) or decide_path_resolution.is_view(held, scope, resolution, disk=False)


def _in_state_code(scope: Scope) -> bool:
    """Whether ``scope`` is a factory of a class of a walk's state (``STATE_FACTORIES`` of one of
    ``STATE_TYPES``: ``lock.ForeseenStores.empty``), which makes an empty state for its callers.
    Any other method of such a class (``ForeseenStores.copy``, ``settle.Foresight.lock_stores``)
    that makes one makes a read of the disk as it stands, as any other function does."""
    owner, _, method = scope.qualname.rpartition(".")
    return (
        owner.rpartition(".")[2] in decide_path_resolution.STATE_TYPES and method in STATE_FACTORIES
    )


def _returned_nones(function: Function, nodes: Sequence[ast.AST]) -> dict[int, ast.Return]:
    """Each place ``function``, where its return annotation is a foresight, returns None from,
    by node identity, with its ``return``: a bare ``return``, and in a returned value the
    constant and each name, either branch of a conditional, each value of an ``and`` and the
    last of an ``or`` included (``None if s is None else s.foresee``). A caller that gives the
    value on, or reads through it (``lock.view_of``), takes the run's branch and reads the disk,
    as where it gives None itself."""
    if not decide_path_resolution.is_type(function.returns, decide_path_resolution.FORESIGHT_TYPES):
        return {}
    found = dict[int, ast.Return]()
    for node in nodes:
        if not isinstance(node, ast.Return):
            continue
        pending: list[ast.AST] = [node if node.value is None else node.value]
        while pending:
            match part := pending.pop():
                case ast.IfExp(body=body, orelse=orelse):
                    pending.extend((body, orelse))
                case ast.BoolOp(op=ast.And(), values=values):
                    pending.extend(values)
                case ast.BoolOp(op=ast.Or(), values=[*_, last]):
                    pending.append(last)
                case ast.Return() | ast.Name() | ast.Constant(value=None):
                    found[id(part)] = node
                case _:
                    pass
    return found


def _namespace(node: ast.expr) -> tuple[bool, ast.expr | None]:
    """Whether ``node`` is a namespace's mapping, with the object whose it is: ``vars(os)`` or
    ``os.__dict__``, of ``os``; ``vars()``, ``globals()`` or ``locals()``, of the scope it stands
    in (None)."""
    match node:
        case ast.Call(func=ast.Name(id="vars" | "globals" | "locals"), args=[], keywords=[]):
            return True, None
        case (
            ast.Call(func=ast.Name(id="vars"), args=[held], keywords=[])
            | ast.Attribute(value=held, attr="__dict__")
        ):
            return True, held
        case _:
            return False, None


_ITEM_METHODS = frozenset({"get", "__getitem__", "setdefault"})
"""The methods of a mapping that give an item by its key."""


def _names(func: ast.expr, dotted: str, modules: Bindings | None) -> bool:
    """Whether ``func`` names the function ``dotted`` (``operator.methodcaller``): as written,
    by its own name as an import binds it (``methodcaller``), or under another name an import
    binds to it (``modules``: ``from operator import methodcaller as call``)."""
    module, _, name = dotted.rpartition(".")
    bound: Bindings = {} if modules is None else modules
    match func:
        case ast.Attribute(value=ast.Name(id=head), attr=attr):
            return attr == name and module in bound.get(head, frozenset({head}))
        case ast.Name(id=held):
            return held == name or dotted in bound.get(held, frozenset())
        case _:
            return False


def _item(node: ast.expr, modules: Bindings | None = None) -> tuple[ast.expr, str] | None:
    """The mapping ``node`` takes an item of by a key as text, and that key, however the item is
    taken: by subscript (``vars(os)['lstat']``), by a method that gives an item
    (``_ITEM_METHODS``: ``vars(finder).get('find_spec')``, ``vars(os).__getitem__('lstat')``,
    ``vars(os).setdefault('lstat')``), such a method taken by ``getattr``
    (``getattr(vars(os), 'get', None)('lstat')``) or of ``dict`` (``dict.get(vars(os),
    'lstat')``), ``operator.getitem(vars(os), 'lstat')``, ``operator.itemgetter('lstat')(
    vars(os))`` or ``operator.methodcaller('get', 'lstat')(vars(os))``, each of ``operator``'s
    also under another name an import binds to it (``modules``)."""
    match node:
        case ast.Subscript(value=mapping, slice=ast.Constant(value=str(name)), ctx=ast.Load()):
            pass
        case ast.Call(
            func=ast.Attribute(value=mapping, attr=method), args=[ast.Constant(value=str(name)), *_]
        ) if method in _ITEM_METHODS:
            pass
        case ast.Call(
            func=ast.Call(func=getter, args=[mapping, ast.Constant(value=str(method)), *_]),
            args=[ast.Constant(value=str(name)), *_],
        ) if method in _ITEM_METHODS and _names(getter, "builtins.getattr", modules):
            pass
        case ast.Call(func=func, args=[mapping, ast.Constant(value=str(name)), *_]) if _names(
            func, "operator.getitem", modules
        ) or (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "dict"
            and func.attr in _ITEM_METHODS
        ):
            pass
        case ast.Call(
            func=ast.Call(
                func=maker,
                args=[ast.Constant(value=str(method)), ast.Constant(value=str(name)), *_],
            ),
            args=[mapping],
        ) if method in _ITEM_METHODS and _names(maker, "operator.methodcaller", modules):
            pass
        case ast.Call(
            func=ast.Call(func=maker, args=[ast.Constant(value=str(name))]), args=[mapping]
        ) if _names(maker, "operator.itemgetter", modules):
            pass
        case _:
            return None
    return mapping, name


def _namespace_item(
    node: ast.expr, modules: Bindings | None = None
) -> tuple[ast.expr | None, str] | None:
    """The object whose namespace's mapping (``_namespace``) ``node`` takes an item of by its
    name as text (``_item``), and that name."""
    item = _item(node, modules)
    if item is None:
        return None
    found, held = _namespace(item[0])
    return (held, item[1]) if found else None


def _tables(tree: ast.Module) -> frozenset[str]:
    """The names ``tree`` binds at its top (``decide_path_resolution.top_nodes``) to a mapping
    it builds there, a dict display or comprehension (``restored_archive._OWN``), whose item
    taken by a key as text (``_item``) is what that key's last dotted part names
    (``_OWN['zipimporter._get_files']``, zipimport's own ``_get_files``)."""
    found = set[str]()
    for node in decide_path_resolution.top_nodes(tree.body):
        match node:
            case ast.Assign(targets=targets, value=ast.Dict() | ast.DictComp()):
                found.update(target.id for target in targets if isinstance(target, ast.Name))
            case ast.AnnAssign(target=ast.Name(id=name), value=ast.Dict() | ast.DictComp()):
                found.add(name)
            case _:
                pass
    return frozenset(found)


def _taken(
    node: ast.expr, modules: Bindings | None, tables: frozenset[str]
) -> tuple[ast.expr | None, str] | None:
    """What ``node`` takes an attribute of by its name as text, and that name, where it takes
    one: an item of a namespace's mapping (``_namespace_item``: ``vars(os)['lstat']``,
    ``os.__dict__.get('lstat')``, or, from no object, a namespace of the scope it stands in,
    ``globals().get('lstat')``), from no object an item of a mapping its module builds at its
    top (``tables``, ``_tables``: ``_OWN['zipimporter._get_files']``), or an attribute taken by
    its name (``getattr(os, 'lstat')``, a default given too, ``getattr(path, 'is_file')``,
    ``os.__getattribute__('lstat')``, ``object.__getattribute__(os, 'lstat')``,
    ``operator.attrgetter('lstat')(os)``, a dotted name as given:
    ``operator.attrgetter('path.isfile')(os)``, ``functools.reduce(getattr, ['path',
    'isfile'], os)``), each of ``operator``'s and ``functools``' also under another name an
    import binds to it (``modules``)."""
    item = _item(node, modules)
    if item is not None:
        mapping, name = item
        found, held = _namespace(mapping)
        if found:
            return held, name
        if isinstance(mapping, ast.Name) and mapping.id in tables:
            return None, name
    match node:
        case ast.Call(func=func, args=[held, ast.Constant(value=str(name)), *_]) if _names(
            func, "builtins.getattr", modules
        ):
            return held, name
        case (
            ast.Call(
                func=ast.Attribute(value=held, attr="__getattribute__"),
                args=[ast.Constant(value=str(name))],
            )
            | ast.Call(
                func=ast.Attribute(attr="__getattribute__"),
                args=[held, ast.Constant(value=str(name))],
            )
        ):
            return held, name
        case ast.Call(
            func=ast.Call(func=maker, args=[ast.Constant(value=str(name))]), args=[held]
        ) if _names(maker, "operator.attrgetter", modules):
            return held, name
        case ast.Call(
            func=func,
            args=[getter, ast.List(elts=parts) | ast.Tuple(elts=parts), held],
        ) if (
            _names(func, "functools.reduce", modules)
            and _names(getter, "builtins.getattr", modules)
            and parts
            and all(
                isinstance(part, ast.Constant) and isinstance(part.value, str) for part in parts
            )
        ):
            return held, ".".join(
                part.value
                for part in parts
                if isinstance(part, ast.Constant) and isinstance(part.value, str)
            )
        case _:
            return None


def _takes_read(
    node: ast.expr,
    names: frozenset[str],
    modules: Bindings | None,
    tables: frozenset[str],
) -> bool:
    """Whether ``node`` takes by its name as text (``_taken``, with ``tables``) a read or write
    of ``names``, on any receiver, or, where ``modules`` gives the names bound to modules
    (``_module_names``), a function of ``MODULE_READS`` of a module it may take it from
    (``getattr(os, 'fork')``, ``getattr(inspect, 'getsource')``,
    ``getattr(__import__('subprocess'), 'run')``)."""
    taken = _taken(node, modules, tables)
    if taken is None:
        return False
    held, dotted = taken
    prefix, dot, name = dotted.rpartition(".")
    if name in names:
        return True
    found = frozenset[str]() if modules is None or held is None else _module_of(held, modules)
    return any(_is_module_function(module + dot + prefix, name) for module in found)


def _read_by_text(
    node: ast.Call, names: frozenset[str], modules: Bindings, tables: frozenset[str]
) -> bool:
    """Whether ``node`` calls a read taken by its name as text (``_takes_read``, with
    ``tables``: ``getattr(os, 'lstat')(path)``, ``vars(os)['fork']()``,
    ``_OWN['zipimporter._get_files'](archive)``), or makes a caller of a method of its name
    (``operator.methodcaller('is_file')``, whose call on a path is that read), or applies one to
    a module of whose functions ``MODULE_READS`` holds it (``operator.methodcaller('fork')(os)``),
    ``methodcaller`` also under another name an import binds to it (``modules``)."""
    match node:
        case ast.Call(func=maker, args=[ast.Constant(value=str(name)), *_]) if _names(
            maker, "operator.methodcaller", modules
        ):
            return name in names
        case ast.Call(
            func=ast.Call(func=maker, args=[ast.Constant(value=str(name)), *_]), args=[held]
        ) if _names(maker, "operator.methodcaller", modules):
            return _is_module_read(held, name, modules)
        case _:
            return _takes_read(node.func, names, modules, tables)


def _names_a_read(node: ast.expr, names: frozenset[str], modules: Bindings) -> bool:
    """Whether ``node`` names a read without calling it (``os.path.realpath``,
    ``PathFinder.find_spec``, ``inspect.getsourcefile``)."""
    match node:
        case ast.Name(id=name):
            return name in names
        case ast.Attribute(value=receiver, attr=name):
            return name in names or _is_module_read(receiver, name, modules)
        case _:
            return False


def _read_aliases(
    nodes: Iterable[ast.AST],
    names: frozenset[str],
    modules: Callable[[ast.AST], Bindings] | None,
    tables: frozenset[str],
) -> frozenset[str]:
    """The names ``nodes`` (a function's own nodes, or a module's top) bind (``bound_to``) to a
    read or write taken by its name as text (``_takes_read``, with the module bindings
    ``modules`` gives where each is made, and ``tables``: ``find = getattr(finder, "find_spec",
    None)``), each call of which is that read or write."""
    found = set[str]()
    for node in nodes:
        for target, value in bound_to(node):
            if isinstance(target, ast.Name) and _takes_read(
                value, names, None if modules is None else modules(node), tables
            ):
                found.add(target.id)
    return frozenset(found)


def _named_aliases(
    statements: Iterable[ast.AST], names: frozenset[str], modules: Callable[[ast.AST], Bindings]
) -> dict[str, ast.Attribute | None]:
    """The names ``statements`` (a function's own nodes, or a module's top) bind to a read held
    as a value, each call of which is that read, with the attribute each is bound to: by a
    binding statement (``bound_to``) to an attribute that names one (``stat_of = os.lstat``,
    ``start = o.fork`` where the module bindings ``modules`` gives there bind ``o`` to ``os``),
    or, with None, by an import from a module outside pivot, under its own name or another
    (``from os import lstat as stat_of``)."""
    found = dict[str, ast.Attribute | None]()
    for node in statements:
        for target, value in bound_to(node):
            if (
                isinstance(target, ast.Name)
                and isinstance(value, ast.Attribute)
                and _names_a_read(value, names, modules(node))
            ):
                found[target.id] = value
        match node:
            case ast.ImportFrom(module=str(module), names=aliases, level=0) if (
                module.partition(".")[0] != "pivot"
            ):
                found.update(
                    (alias.asname or alias.name, None)
                    for alias in aliases
                    if alias.name in names or _is_module_function(module, alias.name)
                )
            case _:
                pass
    return found


def _bound_names(nodes: Iterable[ast.AST]) -> dict[str, int]:
    """How often a function whose own nodes are ``nodes`` binds each name: as an assignment's or
    a loop's target, a match's capture, an ``except`` clause's name, an import, or a function or
    class it defines."""
    found = dict[str, int]()
    for node in nodes:
        match node:
            case (
                ast.Name(id=name, ctx=ast.Store())
                | ast.MatchAs(name=str(name))
                | ast.MatchStar(name=str(name))
                | ast.MatchMapping(rest=str(name))
                | ast.ExceptHandler(name=str(name))
                | ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ClassDef(name=name)
            ):
                found[name] = found.get(name, 0) + 1
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                for alias in aliases:
                    bound = alias.asname or alias.name.partition(".")[0]
                    found[bound] = found.get(bound, 0) + 1
            case _:
                pass
    return found


def _scope_names(nodes: Sequence[ast.AST]) -> frozenset[str]:
    """The names a function or a class body whose own nodes are ``nodes`` binds in its own scope
    (``_bound_names``): each but one a comprehension binds only as its loop's target, which is
    the comprehension's own (a ``:=`` in a comprehension binds in the scope around it)."""
    bound = _bound_names(nodes)
    targets = _bound_names(
        part
        for node in nodes
        if isinstance(node, ast.comprehension)
        for part in ast.walk(node.target)
    )
    return frozenset(name for name, count in bound.items() if count > targets.get(name, 0))


_NO_HOOKS = frozenset(
    {"all", "any", "bool", "callable", "hash", "id", "isinstance", "len", "repr", "str", "type"}
)
"""The builtins whose call on the path hooks gives no hook of them (``len(sys.path_hooks)``)."""


def _holds_path_hooks(node: ast.expr, lists: frozenset[str]) -> bool:
    """Whether ``node`` may hold the path hooks: ``sys.path_hooks`` (an attribute of that name,
    or taken by that name as text: ``getattr(sys, 'path_hooks')``, ``vars(sys)['path_hooks']``),
    a name of ``lists`` (bound to them, ``_hook_lists``), a slice of them
    (``sys.path_hooks[1:]``), a display that unpacks them (``[*sys.path_hooks]``), a call of one
    of their methods (``sys.path_hooks.copy()``, ``.__iter__()``), or a call given them as any
    argument, by place or by keyword, which may give them back (``tuple(...)``,
    ``filter(None, ...)``, ``copy.copy(...)``, ``zip(range(9), ...)``, a helper of the
    module's); a call of one of ``_NO_HOOKS`` holds none (``len(sys.path_hooks)``)."""
    match node:
        case (
            ast.Attribute(attr="path_hooks")
            | ast.Call(func=ast.Name(id="getattr"), args=[_, ast.Constant(value="path_hooks"), *_])
            | ast.Subscript(slice=ast.Constant(value="path_hooks"))
        ):
            return True
        case ast.Name(id=name):
            return name in lists
        case ast.Call(func=ast.Name(id=name)) if name in _NO_HOOKS:
            return False
        case ast.Call(func=ast.Attribute(value=held)) if _holds_path_hooks(held, lists):
            return True
        case ast.Call(args=args, keywords=keywords):
            return any(
                _holds_path_hooks(part.value if isinstance(part, ast.Starred) else part, lists)
                for part in [*args, *(keyword.value for keyword in keywords)]
            )
        case ast.Subscript(value=held, slice=ast.Slice()):
            return _holds_path_hooks(held, lists)
        case ast.List(elts=parts) | ast.Tuple(elts=parts) | ast.Set(elts=parts):
            return any(
                isinstance(part, ast.Starred) and _holds_path_hooks(part.value, lists)
                for part in parts
            )
        case _:
            return False


_ONE_HOOK = frozenset({"choice", "max", "min", "next"})
"""The functions whose call on the path hooks gives one of them (``random.choice(...)``,
``next(iter(...))``), called by that name, however its module is reached."""


def _takes_path_hook(node: ast.expr, lists: frozenset[str]) -> bool:
    """Whether ``node`` takes one path hook out of them (``_holds_path_hooks``): by its place
    (``sys.path_hooks[0]``, ``sys.path_hooks.__getitem__(0)``, ``operator.itemgetter(0)(...)``),
    by their ``pop`` (``sys.path_hooks.pop()``), or by a call of one of ``_ONE_HOOK``
    given them first (``next(iter(sys.path_hooks))``, ``random.choice(sys.path_hooks)``)."""
    match node:
        case ast.Subscript(value=held, slice=place) if not isinstance(place, ast.Slice):
            return _holds_path_hooks(held, lists)
        case ast.Call(func=ast.Name(id=name) | ast.Attribute(attr=name), args=[held, *_]) if (
            name in _ONE_HOOK
        ):
            return _holds_path_hooks(held, lists)
        case (
            ast.Call(func=ast.Attribute(value=held, attr="pop" | "__getitem__"))
            | ast.Call(
                func=ast.Call(func=ast.Name(id="itemgetter") | ast.Attribute(attr="itemgetter")),
                args=[held],
            )
        ):
            return _holds_path_hooks(held, lists)
        case _:
            return False


def _hook_lists(nodes: Sequence[ast.AST], outer: frozenset[str]) -> frozenset[str]:
    """The names ``nodes`` (a function's own nodes, a class body's or the module's top) bind
    (``bound_to``) to the path hooks (``_holds_path_hooks``: ``hooks = sys.path_hooks``), and
    the starred part of an unpacking of them (``first, *rest = sys.path_hooks``), with
    ``outer``'s, each followed through the names bound before it."""
    found = frozenset(outer)
    while True:
        more = set(found)
        for node in nodes:
            for target, value in bound_to(node):
                if not _holds_path_hooks(value, found):
                    continue
                match target:
                    case ast.Name(id=name):
                        more.add(name)
                    case ast.Tuple(elts=parts) | ast.List(elts=parts):
                        more.update(
                            part.value.id
                            for part in parts
                            if isinstance(part, ast.Starred) and isinstance(part.value, ast.Name)
                        )
                    case _:
                        pass
        grown = frozenset(more)
        if grown == found:
            return found
        found = grown


def _path_hooks(nodes: Iterable[ast.AST], lists: frozenset[str]) -> frozenset[str]:
    """The names ``nodes`` bind to one path hook: a loop's (a ``for``, or a comprehension's)
    over them (``_holds_path_hooks``, with the names ``lists`` holds: ``for hook in
    sys.path_hooks``), each name a loop's tuple binds over them, nested tuples included, but the
    count of ``enumerate`` (``for i, hook in enumerate(sys.path_hooks)``, both names of ``for i,
    hook in zip(range(9), sys.path_hooks)``), a binding statement's (``bound_to``) of one taken
    out of them (``_takes_path_hook``: ``hook = sys.path_hooks[0]``), or the unstarred names of
    an unpacking of them (``first, *rest = sys.path_hooks``). Each call of a path hook makes a
    search path entry's finder as the disk stands (``zipimporter`` reads the archive's directory
    as it is made): a read, called or held as a value, which its taker may call (``map(hook,
    entries)``)."""
    found = set[str]()
    for node in nodes:
        for target, value in bound_to(node):
            match target:
                case ast.Name(id=name) if _takes_path_hook(value, lists):
                    found.add(name)
                case ast.Tuple(elts=parts) | ast.List(elts=parts) if _holds_path_hooks(
                    value, lists
                ):
                    found.update(part.id for part in parts if isinstance(part, ast.Name))
                case _:
                    pass
        match node:
            case (
                ast.For(target=ast.Name(id=name), iter=held)
                | ast.AsyncFor(target=ast.Name(id=name), iter=held)
                | ast.comprehension(target=ast.Name(id=name), iter=held)
            ) if _holds_path_hooks(held, lists):
                found.add(name)
            case (
                ast.For(target=ast.Tuple(elts=parts), iter=held)
                | ast.AsyncFor(target=ast.Tuple(elts=parts), iter=held)
                | ast.comprehension(target=ast.Tuple(elts=parts), iter=held)
            ) if _holds_path_hooks(held, lists):
                match held:
                    case ast.Call(func=ast.Name(id="enumerate")):
                        bound = parts[1:]
                    case _:
                        bound = parts
                found.update(
                    name.id
                    for part in bound
                    for name in ast.walk(part)
                    if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)
                )
            case _:
                pass
    return frozenset(found)


def _own_path_hooks(nodes: Iterable[ast.AST], lists: frozenset[str]) -> frozenset[str]:
    """The path hooks (``_path_hooks``) a function, a class body or the module's top whose own
    nodes are ``nodes`` binds in its own scope: by its ``for`` loops and assignments, and by no
    comprehension's, whose loop variable is the comprehension's own (``_bound_read``)."""
    return _path_hooks((node for node in nodes if not isinstance(node, ast.comprehension)), lists)


def _foresight_parameters(function: Function) -> frozenset[str]:
    """The parameters of ``function`` annotated with a foresight, or with what the run's downloads
    publish (``STATE_TYPES``), with a default or without."""
    arguments = function.args
    return frozenset(
        parameter.arg
        for parameter in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
        if decide_path_resolution.is_type(parameter.annotation, decide_path_resolution.STATE_TYPES)
    )


def _field_parameters(
    record: ast.ClassDef,
) -> tuple[list[str], frozenset[str], dict[str, ast.expr]]:
    """The fields of ``record``, a class with no ``__init__`` of its own (a ``NamedTuple``, a
    dataclass, a ``TypedDict``), as the parameters of its constructor: each field the class's
    body annotates, in order, but a ``ClassVar``; those annotated with a foresight, or with what
    the run's downloads publish; and each field's default."""
    fields = [
        statement
        for statement in record.body
        if isinstance(statement, ast.AnnAssign)
        and isinstance(statement.target, ast.Name)
        and not decide_path_resolution.is_type(statement.annotation, frozenset({"ClassVar"}))
    ]
    named = [(field.target, field) for field in fields if isinstance(field.target, ast.Name)]
    return (
        [target.id for target, _ in named],
        frozenset(
            target.id
            for target, field in named
            if decide_path_resolution.is_type(field.annotation, decide_path_resolution.STATE_TYPES)
        ),
        {target.id: field.value for target, field in named if field.value is not None},
    )


def _given_none(value: ast.expr | None, scope: Scope, resolution: Resolution) -> bool:
    """Whether ``value``, given for a foresight, can be None outside the run's branch: as
    ``decide_path_resolution.can_be_none`` says, with ``scope``'s names, but a conditional that
    is a write switch counts only its branch the run does not take (``None if foresee is None
    else foresee.published``, whose None the run alone gives)."""
    match value:
        case ast.IfExp(test=test, body=body, orelse=orelse):
            branch = decide_path_resolution.run_branch(test, scope, resolution)
            return (branch is not True and _given_none(body, scope, resolution)) or (
                branch is not False and _given_none(orelse, scope, resolution)
            )
        case ast.BoolOp(op=ast.And(), values=values):
            return any(_given_none(part, scope, resolution) for part in values)
        case ast.BoolOp(op=ast.Or(), values=[*_, last]):
            return _given_none(last, scope, resolution)
        case _:
            return decide_path_resolution.can_be_none(value, scope.nones)


def _gives_no_foresight(
    call: ast.Call, callee: Callee, scope: Scope, resolution: Resolution
) -> bool:
    """Whether ``call``, of ``callee``, gives None for a foresight parameter of it, or one of
    what the run's downloads publish, outside the run's branch (``_given_none``), which the
    callee then reads as the run's. A record's field (``_field_parameters``) is a parameter of
    its making (``status._WalkInputs(..., foresight=None)``), so a None its field holds is
    counted where the record is made, one its field's default gives included where the making
    leaves the field out."""
    definitions = resolution.definitions
    module, qualname = callee.key
    function = definitions.get(callee.key)
    record = definitions.get((module, qualname.removesuffix(".__init__")))
    defaults = dict[str, ast.expr]()
    if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
        foresights = _foresight_parameters(function)
        arguments = [*function.args.posonlyargs, *function.args.args][1 if callee.bound else 0 :]
        positional = [parameter.arg for parameter in arguments]
    elif qualname.endswith(".__init__") and isinstance(record, ast.ClassDef):
        positional, foresights, defaults = _field_parameters(record)
    else:
        return False
    if not foresights:
        return False
    given = {keyword.arg: keyword.value for keyword in call.keywords if keyword.arg is not None}
    unpacked = any(keyword.arg is None for keyword in call.keywords)
    for parameter, value in zip(positional, call.args, strict=False):
        if isinstance(value, ast.Starred):
            unpacked = True
            break
        given.setdefault(parameter, value)
    return any(
        _given_none(given[name], scope, resolution)
        if name in given
        else not unpacked and decide_path_resolution.can_be_none(defaults.get(name), frozenset())
        for name in foresights
    )


def _gives_no_foresight_by_name(
    call: ast.Call, foresights: frozenset[str], scope: Scope, resolution: Resolution
) -> bool:
    """Whether ``call``, a method call on a receiver whose class the scan cannot tell, gives None
    by keyword, outside the run's branch, for a parameter that is a foresight of a pivot method
    of its name."""
    return any(
        keyword.arg in foresights and _given_none(keyword.value, scope, resolution)
        for keyword in call.keywords
    )


def foresight_methods(known: Mapping[Key, Definition]) -> dict[str, frozenset[str]]:
    """Each method name among ``known``, with the foresight parameters of the methods of that
    name."""
    found = dict[str, frozenset[str]]()
    for (_, qualname), function in known.items():
        if "." not in qualname or not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        names = _foresight_parameters(function)
        if names:
            method = qualname.rpartition(".")[2]
            found[method] = found.get(method, frozenset()) | names
    return found


def _none_bindings(
    nodes: Sequence[ast.AST], nones: frozenset[str], scope: Scope, resolution: Resolution
) -> dict[str, int]:
    """How often a function whose own nodes are ``nodes``, in ``scope``, binds each name to a
    value that can be None outside the run's branch (``_given_none`` with ``nones``): an
    assignment of one, a match's capture of a subject that can be (``match None: case
    foresee:``), or the target of a loop or a comprehension over a literal tuple, list or set an
    element of which can be. A binding of a write switch's run branch alone (``published = None
    if foresee is None else foresee.published``) holds the run's None, counted where it is
    given."""
    known = scope._replace(nones=nones)
    found = dict[str, int]()
    for node in nodes:
        match node:
            case (
                ast.Assign(targets=[ast.Name(id=name)], value=value)
                | ast.AnnAssign(target=ast.Name(id=name), value=value)
                | ast.NamedExpr(target=ast.Name(id=name), value=value)
            ) if _given_none(value, known, resolution):
                found[name] = found.get(name, 0) + 1
            case (
                ast.For(
                    target=ast.Name(id=name),
                    iter=ast.List(elts=elements)
                    | ast.Tuple(elts=elements)
                    | ast.Set(elts=elements),
                )
                | ast.AsyncFor(
                    target=ast.Name(id=name),
                    iter=ast.List(elts=elements)
                    | ast.Tuple(elts=elements)
                    | ast.Set(elts=elements),
                )
                | ast.comprehension(
                    target=ast.Name(id=name),
                    iter=ast.List(elts=elements)
                    | ast.Tuple(elts=elements)
                    | ast.Set(elts=elements),
                )
            ) if any(decide_path_resolution.can_be_none(element, nones) for element in elements):
                found[name] = found.get(name, 0) + 1
            case ast.Match(subject=subject, cases=cases) if decide_path_resolution.can_be_none(
                subject, nones
            ):
                for case in cases:
                    if isinstance(case.pattern, ast.MatchAs) and case.pattern.pattern is None:
                        captured = case.pattern.name
                        if captured is not None:
                            found[captured] = found.get(captured, 0) + 1
            case _:
                pass
    return found


def _bound_nones(
    function: Function,
    outer: frozenset[str],
    nodes: Sequence[ast.AST],
    scope: Scope,
    resolution: Resolution,
) -> frozenset[str]:
    """The names each binding of which inside ``function``, whose body's scope is ``scope``, can
    be None outside the run's branch (``_none_bindings``, a name such a binding gives included:
    ``nothing = None``, ``held = nothing``), and each of ``outer`` it neither takes as a
    parameter nor binds (``_bound_names``)."""
    taken = {parameter.arg for parameter in decide_path_resolution.parameters(function)}
    stores = _bound_names(nodes)
    known = frozenset(name for name in outer if name not in taken | stores.keys())
    while True:
        found = known | {
            name
            for name, count in _none_bindings(nodes, known, scope, resolution).items()
            if stores.get(name) == count
        }
        if found == known:
            return known
        known = found


class _ReadScan:
    """The read scan of one module: what ``decide_path_resolution.walk`` does there for it."""

    context: ReadContext
    reads: Reads
    resolution: Resolution
    named: dict[str, frozenset[str]]
    """The names each function, with those it keeps of the function or the module's top around
    it, each class body, with those of the function or the module's top around the class, and
    the module's top (under ``""``) bind to a read held as a value (``raw_aliases``), taken by
    its name (``_read_aliases``) or to a path hook (``_own_path_hooks``), by qualified name, each
    of which, called or named as a value itself, is that read, but where a lambda's parameter or
    a comprehension's loop variable around it has the name (``_bound_read``)."""
    lists: dict[str, frozenset[str]]
    """The names each function, with those it keeps of the function or the module's top around
    it, each class body, with those around the class, and the module's top (under ``""``) bind
    to the path hooks (``_hook_lists``), by qualified name."""
    parents: dict[int, ast.AST]
    """Each node of the module, by identity, with the node around it: where a use of the disk
    stands (``_stands_in``)."""
    callees: set[int]
    """The nodes, by identity, that name a function without giving it as a value: the callee of a
    call."""
    aliased: frozenset[int]
    """The names, by identity, the module binds at its top to another name, in any block there
    (``decide_path_resolution.top_alias_values``): a function of pivot so named is followed
    through its alias (``decide_path_resolution.aliases``), not held where it is named, but a
    raw read so named is held there, as a function's alias holds it (``stat_of = os.lstat``)."""
    given: set[int]
    """The nodes, by identity, a ``functools.partial`` that gives the view takes as its function."""
    returned: dict[int, ast.Return]
    """The places a function whose return annotation is a foresight returns None from
    (``_returned_nones``), by node identity, with the ``return`` around each."""
    modules: dict[str, Bindings]
    """The names each function, with those around it, or its module at its top (under ``""``),
    binds to a module outside pivot under another name as its body or the top ends, with every
    module each may be bound to (``_module_names``), by qualified name."""
    points: dict[int, Bindings]
    """The same bindings as a use in each statement of a function's body or of the module's top
    may see, by the statement's identity (``modules_at``)."""
    positions: dict[str, list[tuple[tuple[int, int], Bindings]]]
    """Each statement's bindings (``points``) by its place in the source, by the qualified name
    of the function whose body it is in (``""`` for the module's top)."""
    flows: dict[int, str]
    """The qualified name of the function whose body holds each statement of ``points``, by the
    statement's identity (``""`` for the module's top), a class body's statement included."""
    seeds: dict[int, Bindings]
    """For each statement of a class body, by its identity, the bindings at the outermost
    ``class`` statement around it: what code there that Python gives none of the class's names
    sees as it runs (a comprehension's parts but its first iterable, a nested class's body)."""
    tables: frozenset[str]
    """The names the module binds at its top to a mapping it builds there (``_tables``)."""

    def __init__(self, context: ReadContext, reads: Reads, tree: ast.Module) -> None:
        self.context = context
        self.reads = reads
        self.resolution = context.resolution
        self.named = {}
        self.lists = {}
        self.parents = {
            id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
        }
        self.callees = set[int]()
        self.aliased = frozenset(
            id(value) for _, value in decide_path_resolution.top_alias_values(tree)
        )
        self.given = set()
        self.returned = {}
        self.modules = {}
        self.points = {}
        self.positions = {}
        self.flows = {}
        self.seeds = {}
        self.tables = _tables(tree)
        self.annotations: set[int] = {
            id(part)
            for node in ast.walk(tree)
            for annotation in (
                (node.annotation,)
                if isinstance(node, ast.AnnAssign | ast.arg)
                else (node.returns,)
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
                else ()
            )
            if annotation is not None
            for part in _type_names(annotation)
        }

    def enter(self, function: Function, qualname: str, scope: Scope) -> Scope:
        """The scope of ``function``'s body: the run's where the scope around is, or where no
        prediction calls it (``ReadContext.run_alone``); each default of a parameter that names
        a read, and each None default of a foresight, which gives its holder none
        (``foresight_defaults``), is a read of the function outside the run's; and a parameter
        that holds a foresight its holder reads through gives the view only where neither the
        function nor a function in it (by ``nonlocal``) binds it anew."""
        self.reads.functions[qualname] = function
        nodes = tuple(decide_path_resolution.own_nodes(function))
        inner = decide_path_resolution.function_scope(
            function,
            qualname,
            scope,
            self.resolution,
            disk=self.context.disk,
            run=scope.run or qualname in self.context.run_alone,
            nodes=nodes,
        )
        held = (self.context.module_parameters or {}).get((self.resolution.module, qualname))
        if held:
            inner = inner._replace(
                imports=decide_path_resolution.Imports(
                    {**inner.imports.modules, **held}, inner.imports.names
                )
            )
        taken = frozenset(
            parameter.arg for parameter in decide_path_resolution.parameters(function)
        )
        bound = _bound_names(nodes)
        hidden = _scope_names(nodes)
        self.record(qualname, function.body, self._outer(function, scope))
        self.lists[qualname] = _hook_lists(
            nodes, self.lists.get(self._around(scope.qualname), frozenset()) - taken - hidden
        )
        self.named[qualname] = (
            self.raw_aliases(nodes, inner)
            | _read_aliases(
                nodes,
                self.context.names,
                lambda node: self.modules_at(node, inner),
                self.tables,
            )
            | _own_path_hooks(nodes, self.lists[qualname])
            | (self.named.get(self._around(scope.qualname), frozenset()) - taken - hidden)
        )
        self.returned.update(_returned_nones(function, nodes))
        named = [
            decide_path_resolution.Call(default.lineno, ast.unparse(default))
            for default in decide_path_resolution.defaults(function)
            if _names_a_read(default, self.context.names, self.modules_at(default, scope))
            or (isinstance(default, ast.Name) and self._named_read(default, scope))
        ] + [
            decide_path_resolution.Call(default.lineno, f"{name}=None", disk=True)
            for name, default in foresight_defaults(function)
        ]
        if named and not inner.run:
            self.reads.raw.setdefault(qualname, []).extend(named)
        return inner._replace(
            parameters=scope.parameters | taken,
            matches=_bound_matches(function, inner, self.resolution, nodes),
            nones=_bound_nones(function, scope.nones, nodes, inner, self.resolution),
            disk_names=scope.disk_names - taken,
            carriers=(
                (scope.carriers - taken)
                | {
                    parameter.arg
                    for parameter in decide_path_resolution.parameters(function)
                    if decide_path_resolution.is_type(
                        parameter.annotation, decide_path_resolution.CARRIER_TYPES
                    )
                }
            )
            - bound.keys()
            - {
                name
                for node in ast.walk(function)
                if isinstance(node, ast.Nonlocal)
                for name in node.names
            },
        )

    def enter_class(self, node: ast.ClassDef, scope: Scope) -> Scope:
        """The scope of the class ``node``'s body, ``scope`` but for the names the body binds,
        none of which is a parameter of a function around there: Python reads such a name from
        the class, else from the module. The body runs where the ``class`` statement stands, in
        a namespace of its own: a use there is judged by the bindings at the statement with what
        the body binds before it, the statement of the outermost class for a nested class's body
        (``seeds``); and a name the body binds to a read holds that read there (``named``), as
        do those of the function or the module's top around the class, which a lambda's body, a
        later part of a generator expression or a comprehension's part but its first iterable
        there sees in place of the class's own (``_sees``)."""
        nodes = tuple(decide_path_resolution.top_nodes(node.body))
        around = self._around(scope.qualname)
        seed = self.seeds.get(id(node), self.points[id(node)])
        points = dict[int, dict[str, frozenset[str]]]()
        _ = _module_names(node.body, seed, points)
        self.points.update(points)
        self.flows.update(dict.fromkeys(points, around))
        self.seeds.update(dict.fromkeys(points, seed))
        inner = scope._replace(parameters=scope.parameters - _scope_names(nodes))
        self.lists[scope.qualname] = _hook_lists(nodes, self.lists.get(around, frozenset()))
        self.named[scope.qualname] = (
            self.raw_aliases(nodes, inner)
            | _read_aliases(
                nodes,
                self.context.names,
                lambda part: self.modules_at(part, inner),
                self.tables,
            )
            | _own_path_hooks(nodes, self.lists[scope.qualname])
            | self.named.get(around, frozenset())
        )
        return inner

    def module_names(self, scope: Scope) -> Bindings:
        """The names bound to a module outside pivot under another name where ``scope`` is, as
        its body ends: its function's (``modules``), else its module's top's, a class body's
        included."""
        return self.modules.get(scope.qualname, self.modules[""])

    def modules_at(self, node: ast.AST, scope: Scope) -> Bindings:
        """The names bound to a module outside pivot under another name where ``node`` is
        evaluated in ``scope``: those a use in the statement around it may see (``points``: a
        use before a rebinding of the name sees what it was bound to before, one after a ``:=``
        in the same statement what that binds), but in a lambda's body or the parts of a
        generator expression its iteration runs (``_judged_at``) every binding the body around
        holds from that statement on, since it runs where it is called, and in a class body the
        parts of a comprehension but its first iterable the bindings at the outermost ``class``
        statement (``seeds``); else ``scope``'s (``module_names``)."""
        statement, later, apart = self._judged_at(node)
        if statement is None:
            return self.module_names(scope)
        if later:
            return self._from(self.flows[id(statement)], statement)
        if apart:
            return self.seeds.get(id(statement), self.points[id(statement)])
        return self.points[id(statement)]

    def _judged_at(self, node: ast.AST) -> tuple[ast.stmt | None, bool, bool]:
        """The statement around ``node`` whose bindings (``points``) a use there is judged by,
        whether ``node`` runs only where a value made there is called or iterated
        (``_runs_later``), and whether it runs in a scope of its own a comprehension makes there
        (``_runs_apart``)."""
        later = apart = False
        below: tuple[ast.AST, ...] = ()
        current: ast.AST | None = node
        while current is not None:
            if isinstance(current, ast.stmt) and id(current) in self.points:
                return current, later, apart
            later = later or _runs_later(current, below)
            apart = apart or _runs_apart(current, below)
            below = (current, *below[:1])
            current = self.parents.get(id(current))
        return None, later, apart

    def _sees(self, node: ast.AST, scope: Scope) -> str:
        """The qualified name whose names bound to a read (``named``, ``aliases``) a use at
        ``node`` in ``scope`` sees: ``scope``'s own, a class body's included, but where it runs
        later or in a comprehension's own scope (``_judged_at``: a lambda's body, a
        comprehension's element), that of the function or the module's top around a class
        (``_around``), since Python gives such code none of the class's names."""
        _, later, apart = self._judged_at(node)
        return self._around(scope.qualname) if later or apart else scope.qualname

    def record(self, qualname: str, block: Sequence[ast.stmt], outer: Bindings | None) -> None:
        """Find the module bindings of ``block``, the body of the function ``qualname`` names
        (``""``: the module's top), from ``outer``: as it ends, and as each statement runs."""
        points = dict[int, dict[str, frozenset[str]]]()
        self.modules[qualname] = _module_names(block, outer, points)
        self.points.update(points)
        self.flows.update(dict.fromkeys(points, qualname))
        self.positions[qualname] = [
            ((node.lineno, node.col_offset), points[id(node)])
            for node in decide_path_resolution.top_nodes(block)
            if isinstance(node, ast.stmt) and id(node) in points
        ]

    def _around(self, qualname: str) -> str:
        """The function whose body holds the code of ``qualname``: itself, or for a class body
        the nearest function around it (``""``: the module's top), whose names it sees."""
        around = qualname
        while around and around not in self.positions:
            around = around.rpartition(".")[0].removesuffix(".<locals>")
        return around

    def _from(self, around: str, statement: ast.stmt) -> Bindings:
        """Every module binding the body of ``around`` (``_around``) may hold from
        ``statement`` on, its end included: what code defined there and run later may see."""
        start = (statement.lineno, statement.col_offset)
        return decide_path_resolution.merged(
            *(bound for place, bound in self.positions.get(around, []) if place >= start),
            self.modules.get(around, {}),
        )

    def _outer(self, function: Function, scope: Scope) -> Bindings:
        """The module bindings ``function``'s body runs from: every binding the body around it
        holds from the ``def`` on (``_from``), since a call can come at any point from there
        (``import os as o`` before the ``def`` and ``o = None`` after it leave ``o`` bound to
        ``os``)."""
        return self._from(self._around(scope.qualname), function)

    def raw_aliases(self, statements: Iterable[ast.AST], scope: Scope) -> frozenset[str]:
        """The names ``statements``, in ``scope``, bind to a read held as a value that is no
        view's and no code of pivot's (``_named_aliases``, ``_raw_attribute``)."""
        found = _named_aliases(
            statements, self.context.names, lambda node: self.modules_at(node, scope)
        )
        return frozenset(
            name
            for name, value in found.items()
            if value is None or self._raw_attribute(value, scope)
        )

    def visit(self, node: ast.AST, scope: Scope) -> bool:
        """Note each read at ``node`` outside the run's branch: a use of the disk, which the walk
        leaves there, an empty walk state made, a call, a reader named as a value (given to
        another function, held in a tuple, wrapped in a ``functools.partial``), a read named
        as one (``filter(os.path.isfile, paths)``), or a path hook taken out of the path hooks,
        called or held (``sys.path_hooks[0]``, ``next(iter(sys.path_hooks))``), but compared."""
        context = self.context
        if (
            isinstance(node, ast.expr)
            and not context.disk
            and (
                decide_path_resolution.is_disk(node, scope.imports)
                or _is_disk_constant(node, scope, context)
            )
        ):
            if not scope.run:
                self.reads.raw.setdefault(scope.qualname or "<module>", []).append(
                    decide_path_resolution.Call(
                        node.lineno, ast.unparse(node), disk=True, written=self._stands_in(node)
                    )
                )
            return True
        if (
            not scope.run
            and not context.disk
            and (
                isinstance(node, ast.Call)
                or (isinstance(node, ast.Attribute) and id(node) not in self.callees)
            )
            and _makes_empty_state(node, scope, self.resolution)
            and not _in_state_code(scope)
        ):
            self.reads.raw.setdefault(scope.qualname or "<module>", []).append(
                decide_path_resolution.Call(
                    node.lineno, ast.unparse(node), disk=True, written=self._stands_in(node)
                )
            )
        if (
            isinstance(node, ast.Call)
            and not scope.run
            and _read_by_text(node, context.names, self.modules_at(node, scope), self.tables)
        ):
            self.reads.raw.setdefault(scope.qualname or "<module>", []).append(
                decide_path_resolution.Call(
                    node.lineno, ast.unparse(node.func), written=ast.unparse(node)
                )
            )
        if isinstance(node, ast.expr) and not scope.run and self._taken_as_value(node, scope):
            self.reads.raw.setdefault(scope.qualname or "<module>", []).append(
                decide_path_resolution.Call(node.lineno, ast.unparse(node))
            )
        if (
            not scope.run
            and isinstance(node, ast.Call | ast.Subscript)
            and not (isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load))
            and not isinstance(self.parents.get(id(node)), ast.Compare)
            and _takes_path_hook(node, self.lists.get(self._sees(node, scope), frozenset()))
        ):
            self.reads.raw.setdefault(scope.qualname or "<module>", []).append(
                decide_path_resolution.Call(node.lineno, ast.unparse(node))
            )
        if not scope.run:
            self._check(node, scope)
            self._returned_none(node, scope)
        match node:
            case ast.Call(
                func=ast.Name(id=name) | ast.Attribute(attr=name) as func,
                args=args,
                keywords=keywords,
            ):
                if scope.run:
                    return True
                self.callees.add(id(func))
                if decide_path_resolution.decorator_name(func) == "partial" and self._gives_view(
                    node, scope
                ):
                    self.given.update(id(value) for value in args)
                call = self._read(node, name, func, scope)
                if call is not None:
                    receiver = func.value if isinstance(func, ast.Attribute) else None
                    given = [
                        *([] if receiver is None else [receiver]),
                        *args,
                        *(keyword.value for keyword in keywords),
                    ]
                    # DISK supplies a view's answer, but its use still reads pre-run disk.
                    on_disk = receiver is not None and (
                        decide_path_resolution.is_disk(receiver, scope.imports)
                        or _is_disk_constant(receiver, scope, context)
                    )
                    through_view = (
                        not call.disk
                        and self._callee_key(call, receiver, name, scope) not in context.unanswered
                        and (
                            on_disk
                            or any(
                                self._gives_view(value, scope) or self._opened_by_view(value, scope)
                                for value in given
                            )
                        )
                    )
                    found = self.reads.viewed if through_view else self.reads.raw
                    found.setdefault(scope.qualname or "<module>", []).append(
                        call._replace(written=ast.unparse(node))
                    )
                return False
            case ast.Name(ctx=ast.Load()) | ast.Attribute(ctx=ast.Load()) if (
                id(node) not in self.callees
            ):
                if scope.run:
                    return True
                helper = None if id(node) in self.aliased else self._reference(node, scope)
                if helper is not None:
                    found = (
                        self.reads.viewed
                        if id(node) in self.given and helper not in context.unanswered
                        else self.reads.raw
                    )
                    found.setdefault(scope.qualname or "<module>", []).append(
                        decide_path_resolution.Call(node.lineno, ast.unparse(node), helper)
                    )
                elif self._names_raw_read(node, scope):
                    self.reads.raw.setdefault(scope.qualname or "<module>", []).append(
                        decide_path_resolution.Call(node.lineno, ast.unparse(node))
                    )
                return False
            case ast.ImportFrom() if self._around(scope.qualname) != scope.qualname:
                taken = _named_aliases(
                    [node], self.context.names, lambda part: self.modules_at(part, scope)
                )
                for alias in node.names:
                    if (alias.asname or alias.name) in taken:
                        self.reads.raw.setdefault(scope.qualname, []).append(
                            decide_path_resolution.Call(alias.lineno, ast.unparse(alias))
                        )
                return False
            case _:
                return False

    def _callee_key(
        self, call: Call, receiver: ast.expr | None, name: str, scope: Scope
    ) -> Key | None:
        """The function of pivot ``call`` calls: its reader, else the function the scan can tell
        where the call is a read by its name (``listing.read_bytes``), which a reader whose reason
        is where it runs (``ReadContext.unanswered``) answers for as its reader would."""
        if call.helper is not None:
            return call.helper
        found = decide_path_resolution.callee(receiver, name, scope, self.resolution)
        return None if found is None else found.key

    def _names_raw_read(self, node: ast.Name | ast.Attribute, scope: Scope) -> bool:
        """Whether ``node``, held as a value, names a read that is no view's and no code of
        pivot's (``_raw_attribute``), or is a name the function binds to one held as a value
        (``named``); but a receiver of an attribute, an operand of a comparison, which calls
        nothing (``find is None``, ``os.access in os.supports_effective_ids``), a function's
        parameter default, which ``enter`` holds (a lambda's, which nothing enters, is held
        here), and a part of an annotation that only names a type (``q: Queue`` after ``from
        multiprocessing import Queue``, ``_type_names``)."""
        parent = self.parents.get(id(node))
        if (
            id(node) in self.annotations
            or isinstance(parent, ast.Compare)
            or (
                isinstance(parent, ast.arguments)
                and not isinstance(self.parents.get(id(parent)), ast.Lambda)
            )
            or (isinstance(parent, ast.Attribute) and parent.value is node)
        ):
            return False
        if isinstance(node, ast.Attribute):
            return self._raw_attribute(node, scope)
        return self._named_read(node, scope)

    def _named_read(self, node: ast.Name, scope: Scope) -> bool:
        """Whether ``node``, held as a value, is a name bound to a read there (``_bound_read``),
        and no parameter there, which no such read is bound to."""
        return node.id not in scope.parameters and self._bound_read(node, node.id, scope)

    def _bound_read(self, node: ast.AST, name: str, scope: Scope) -> bool:
        """Whether the plain name ``name``, called or held as a value at ``node`` in ``scope``, is
        bound to a read: where a lambda's parameter or a comprehension's loop variable around it
        (``_binder``), only a path hook that comprehension's loop binds it to; elsewhere, a read
        the code it stands in binds it to (``named``, as ``_sees`` gives it there)."""
        binder = self._binder(node, name)
        if binder is None:
            return name in self.named.get(self._sees(node, scope), frozenset())
        lists = self.lists.get(self._sees(node, scope), frozenset())
        return not isinstance(binder, ast.Lambda) and name in _path_hooks(binder.generators, lists)

    def _binder(self, node: ast.AST, name: str) -> ast.Lambda | Comprehension | None:
        """The innermost lambda or comprehension around ``node``, in its statement, that binds
        ``name`` in a scope of its own ``node`` runs in: a lambda by a parameter, in its body,
        and a comprehension by a loop, in each part but its first iterable (``_in_own_scope``).
        There the name is that one's own, whatever the code around binds it to; None where
        neither stands around ``node``."""
        below: tuple[ast.AST, ...] = ()
        current: ast.AST | None = node
        while current is not None and not isinstance(current, ast.stmt):
            match current:
                case ast.Lambda(body=body) if (
                    below
                    and below[0] is body
                    and name
                    in {parameter.arg for parameter in decide_path_resolution.parameters(current)}
                ):
                    return current
                case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp() if (
                    _in_own_scope(current, below)
                    and any(
                        name in _bound_names(ast.walk(loop.target)) for loop in current.generators
                    )
                ):
                    return current
                case _:
                    pass
            below = (current, *below[:1])
            current = self.parents.get(id(current))
        return None

    def _taken_as_value(self, node: ast.expr, scope: Scope) -> bool:
        """Whether ``node`` takes a read by its name as text (``_takes_read``) and holds it as a
        value (``map(getattr(os, 'lstat'), paths)``): neither the callee of a call, which
        ``_read_by_text`` holds, nor bound to a name in a function's body or at the module's top,
        each call of which is the read (``_read_aliases``), nor an operand of a comparison,
        which calls nothing. One bound to a name in a class body is held there: a call through
        the class's attribute is not followed."""
        if not _takes_read(node, self.context.names, self.modules_at(node, scope), self.tables):
            return False
        in_class = self._around(scope.qualname) != scope.qualname
        match self.parents.get(id(node)):
            case ast.Call(func=func) if func is node:
                return False
            case ast.Compare():
                return False
            case parent if parent is not None and (bound := bound_to(parent)):
                return in_class or not all(isinstance(target, ast.Name) for target, _ in bound)
            case _:
                return True

    def _raw_attribute(self, node: ast.Attribute, scope: Scope) -> bool:
        """Whether ``node`` names a read on a receiver that is no module of ``ast``, no view, no
        instance of a class of pivot the scan can tell, and through which the name is no function
        of pivot (``self.walk`` of a class that defines ``walk``): a name of ``NAMES`` but those
        other types' fields share (``_KEYWORD_ONLY_READS``: ``run.owner``), or a function of
        ``MODULE_READS``: one whose name begins in lower case, as a function's does, where a class
        or a constant's does not (``subprocess.PIPE``), or one its module lists by name, a starter
        class included (``multiprocessing.Process``, ``_HELD_CLASSES``: ``subprocess.Popen``). Its
        callers leave out a part of an annotation that only names a type (``_names_raw_read``),
        and ``raw_aliases`` gives only the value of a binding statement, which is none."""
        receiver, name = node.value, node.attr
        modules = self.modules_at(node, scope)
        if name in _KEYWORD_ONLY_READS or not (
            name in self.context.names
            or (
                any(
                    _is_module_function(module, name) and _held_starter(module, name)
                    for module in _module_of(receiver, modules)
                )
            )
        ):
            return False
        if isinstance(receiver, ast.Name) and receiver.id in _SYNTAX_MODULES:
            return False
        if decide_path_resolution.is_view(
            receiver, scope, self.resolution, disk=self.context.disk
        ) or (decide_path_resolution.class_of(receiver, scope, self.resolution) is not None):
            return False
        found = decide_path_resolution.callee(receiver, name, scope, self.resolution)
        return found is None or not isinstance(
            self.resolution.definitions.get(found.key), ast.FunctionDef | ast.AsyncFunctionDef
        )

    def _reference(self, node: ast.Name | ast.Attribute, scope: Scope) -> Key | None:
        """The function of pivot ``node`` names as a value, not called (a reader given to a call
        as its argument, such as ``import_origin.find_spec``'s ``path_finder``), where it is a
        reader, or, in the scan that finds the readers, any function the scan can tell; else None."""
        match node:
            case ast.Name(id=name) if name not in scope.parameters:
                found = decide_path_resolution.callee(None, name, scope, self.resolution)
            case ast.Attribute(value=receiver, attr=name):
                found = decide_path_resolution.callee(receiver, name, scope, self.resolution)
            case _:
                return None
        if found is None or found.key[1].endswith(".__init__"):
            return None
        if not isinstance(
            self.resolution.definitions.get(found.key), ast.FunctionDef | ast.AsyncFunctionDef
        ):
            return None
        readers = self.context.readers
        return found.key if readers is None or found.key in readers else None

    def _stands_in(self, node: ast.expr) -> str:
        """What a use of the disk, ``node``, is keyed by: ``<use> in <where>``, ``<where>`` the
        innermost call that takes it, else its statement, or, in a compound one (or an ``except``
        or ``case`` clause), the expression it is in (an ``if``'s test); or, for a parameter's
        default, the parameter with it."""
        child: ast.AST = node
        parent = self.parents.get(id(node))
        while parent is not None:
            match parent:
                case ast.Call():
                    return f"{ast.unparse(node)} in {ast.unparse(parent)}"
                case ast.arguments():
                    for parameter, default in _default_pairs(parent):
                        if default is child:
                            return f"{parameter.arg}={ast.unparse(child)}"
                    return ast.unparse(node)
                case ast.excepthandler() | ast.match_case():
                    return f"{ast.unparse(node)} in {ast.unparse(child)}"
                case ast.stmt():
                    where = child if hasattr(parent, "body") else parent
                    return f"{ast.unparse(node)} in {ast.unparse(where)}"
                case _:
                    child, parent = parent, self.parents.get(id(parent))
        return ast.unparse(node)

    def _gives_view(self, value: ast.expr, scope: Scope) -> bool:
        """Whether ``value``, given to a read, gives it the view: a view, a foresight its holder
        reads through (``Scope.carriers``; a None in it comes from a caller's None or a None
        default, each a read of the disk where it is given), an attribute a class declares with
        one alone (``decide_path_resolution.holds_carrier``), one made in place
        (``_makes_carrier``), or a callable made around one (``functools.partial`` given it, a
        ``lambda`` whose body uses it)."""
        match value:
            case ast.Call(func=func, args=args, keywords=keywords) if (
                decide_path_resolution.decorator_name(func) == "partial"
            ):
                return any(
                    self._gives_view(part, scope)
                    for part in (*args, *(keyword.value for keyword in keywords))
                )
            case ast.Lambda(body=body):
                given = [node for node in ast.walk(body) if isinstance(node, ast.expr)]
            case _:
                given = [value]
        return any(
            (isinstance(node, ast.Name) and node.id in scope.carriers)
            or _makes_carrier(node)
            or decide_path_resolution.holds_carrier(node, scope, self.resolution)
            or decide_path_resolution.is_view(node, scope, self.resolution, disk=self.context.disk)
            for node in given
        )

    def _opened_by_view(self, value: ast.expr, scope: Scope) -> bool:
        """Whether ``value`` is a descriptor the view opened (``view.open_regular(path)``), whose
        bytes a read of it (``open(view.open_regular(path), "rb")``) takes as the view answers."""
        match value:
            case ast.Call(func=ast.Attribute(value=receiver, attr="open_regular")):
                return decide_path_resolution.is_view(
                    receiver, scope, self.resolution, disk=self.context.disk
                )
            case _:
                return False

    def _check(self, node: ast.AST, scope: Scope) -> None:
        """Note ``node`` where it asks the view (a call of a method of a view, or one that gives
        the view to a function of pivot that asks it itself, ``ReadContext.checkers``) or what a
        read outside it relies on (an attribute of one of ``ANSWERS``)."""
        match node:
            case ast.Call(func=ast.Attribute(value=receiver) as func) if (
                decide_path_resolution.is_view(
                    receiver, scope, self.resolution, disk=self.context.disk
                )
            ):
                found = decide_path_resolution.Call(node.lineno, ast.unparse(func))
            case ast.Call(func=ast.Name(id=name) | ast.Attribute(attr=name) as func) if (
                self._asks_through(node, func, name, scope)
            ):
                found = decide_path_resolution.Call(node.lineno, ast.unparse(func))
            case ast.Attribute(value=receiver, ctx=ast.Load()) if (
                decide_path_resolution.class_of(receiver, scope, self.resolution) in ANSWERS
            ):
                found = decide_path_resolution.Call(node.lineno, ast.unparse(node))
            case _:
                return
        self.reads.checks.setdefault(scope.qualname or "<module>", []).append(found)

    def _returned_none(self, node: ast.AST, scope: Scope) -> None:
        """Note ``node`` where a function whose return annotation is a foresight returns None
        there (``_returned_nones``; a name only where it is bound to None alone), keyed by the
        ``return`` as written."""
        returned = self.returned.get(id(node))
        if returned is None or (isinstance(node, ast.Name) and node.id not in scope.nones):
            return
        self.reads.raw.setdefault(scope.qualname or "<module>", []).append(
            decide_path_resolution.Call(returned.lineno, ast.unparse(returned), disk=True)
        )

    def _asks_through(
        self, call: ast.Call, func: ast.Name | ast.Attribute, name: str, scope: Scope
    ) -> bool:
        """Whether ``call`` gives the view to a function of pivot that asks the view itself
        (``ReadContext.checkers``: ``fingerprint._view_digest``)."""
        if not self.context.checkers:
            return False
        receiver = func.value if isinstance(func, ast.Attribute) else None
        if receiver is None and name in scope.parameters:
            return False
        found = decide_path_resolution.callee(receiver, name, scope, self.resolution)
        return (
            found is not None
            and found.key in self.context.checkers
            and any(
                self._gives_view(value, scope)
                for value in (*call.args, *(keyword.value for keyword in call.keywords))
            )
        )

    def _read(
        self, node: ast.Call, name: str, func: ast.Name | ast.Attribute, scope: Scope
    ) -> Call | None:
        """``node``, a call of ``name`` through ``func``, where it is a read, else None."""
        context = self.context
        receiver = func.value if isinstance(func, ast.Attribute) else None
        passed = receiver is None and name in scope.parameters
        syntax = isinstance(receiver, ast.Name) and receiver.id in _SYNTAX_MODULES
        aliased = receiver is None and self._bound_read(node, name, scope)
        found = (
            None
            if passed
            else decide_path_resolution.callee(receiver, name, scope, self.resolution)
        )
        line, written = node.lineno, ast.unparse(func)
        if found is not None and _gives_no_foresight(node, found, scope, self.resolution):
            return decide_path_resolution.Call(line, written, found.key, disk=True)
        if (
            found is None
            and receiver is not None
            and _gives_no_foresight_by_name(
                node, context.foresights.get(name, frozenset()), scope, self.resolution
            )
        ):
            return decide_path_resolution.Call(line, written, disk=True)
        if aliased or _is_module_read(receiver, name, self.modules_at(node, scope)):
            return decide_path_resolution.Call(line, written)
        if (
            name in context.names
            and not passed
            and not syntax
            and not _is_other_types_method(name, node, scope, self.resolution)
            and not _is_pivot_method(receiver, found, scope, self.resolution)
            and not _is_pivot_function(receiver, found, scope, context)
        ):
            return decide_path_resolution.Call(line, written)
        if found is not None and (context.readers is None or found.key in context.readers):
            return decide_path_resolution.Call(line, written, found.key)
        return None

    def switched(self, switch: Switch, scope: Scope) -> None:
        """A write switch decides only where the reads after it are the run's."""


def module_reads(context: ReadContext, tree: ast.Module) -> Reads:
    """The reads of ``tree``, the module of ``context``."""
    reads = Reads(
        dict[str, list[decide_path_resolution.Call]](),
        dict[str, list[decide_path_resolution.Call]](),
        dict[str, decide_path_resolution.Function](),
        dict[str, list[decide_path_resolution.Call]](),
    )
    imports = context.resolution.imports
    scope = decide_path_resolution.module_scope(imports)._replace(
        nones=frozenset(
            name
            for name, value in decide_path_resolution.constants(tree).items()
            if decide_path_resolution.is_none(value)
        ),
        disk_names=frozenset() if context.disk else _disk_names(tree, imports),
    )
    scan = _ReadScan(context, reads, tree)
    top = tuple(decide_path_resolution.top_nodes(tree.body))
    scan.record("", tree.body, None)
    scan.lists[""] = _hook_lists(top, frozenset())
    scan.named[""] = (
        scan.raw_aliases(top, scope)
        | _read_aliases(top, context.names, lambda node: scan.modules_at(node, scope), scan.tables)
        | _own_path_hooks(top, scan.lists[""])
    )
    decide_path_resolution.walk_block(tree.body, scope, scan)
    return reads


def keyed(calls: Iterable[Call]) -> list[tuple[str, Call]]:
    """Each of ``calls``, a function's reads, with the key the guard's outside list holds it by:
    its own (``Call.key``), and from its second making on ``key #n`` for the ``n``-th, so a read
    made once more than its entry lists is unlisted."""
    made = dict[str, int]()
    found = list[tuple[str, decide_path_resolution.Call]]()
    for call in calls:
        made[call.key] = made.get(call.key, 0) + 1
        count = made[call.key]
        found.append((call.key if count == 1 else f"{call.key} #{count}", call))
    return found


def _scanned(
    contexts: Mapping[str, ReadContext], sources: Mapping[str, ast.Module]
) -> tuple[dict[Key, list[Call]], frozenset[Key]]:
    """Each read outside the view of each function of ``sources``, each module scanned with its
    context of ``contexts``, which gives no readers, and each function that asks the view or the
    run's downloads itself (``Reads.checks``)."""
    calls: dict[Key, list[Call]] = {}
    checkers: set[Key] = set()
    for module, tree in sources.items():
        found = module_reads(contexts[module], tree)
        calls.update(((module, function), made) for function, made in found.raw.items())
        checkers.update((module, function) for function, made in found.checks.items() if made)
    return calls, frozenset(checkers)


def _reached_readers(
    calls: Mapping[Key, list[Call]],
    sources: Mapping[str, ast.Module],
    listed: Collection[Key],
    guarded: Collection[str],
) -> frozenset[Key]:
    """The readers ``calls`` give (``readers``)."""
    stops = frozenset(key for key in calls if key[0] in guarded and key not in listed)
    return decide_path_resolution.reaching(calls, decide_path_resolution.aliases(sources), stops)


def readers(
    contexts: Mapping[str, ReadContext],
    sources: Mapping[str, ast.Module],
    listed: Collection[Key],
    guarded: Collection[str],
) -> frozenset[Key]:
    """The readers of ``sources``, each module scanned with its context of ``contexts``, which
    gives no readers: in a module of ``guarded``, each function of ``listed`` (one whose reason
    holds only where it is called); in any other module, each function that makes a read outside
    the view, a call of a reader that passes it no view, or a reader named as a value, included;
    and each name a module binds at its top that may be bound to one
    (``decide_path_resolution.aliases``)."""
    return _reached_readers(_scanned(contexts, sources)[0], sources, listed, guarded)


def read_contexts(  # noqa: PLR0913 - the guard's lists beside the sources
    sources: Mapping[str, ast.Module],
    guarded: Collection[str],
    listed: Collection[Key],
    run_alone: Mapping[str, frozenset[str]],
    names: frozenset[str],
    checked: Collection[Key],
    unanswered: Collection[Key] = (),
    resolutions: Mapping[str, Resolution] | None = None,
    module_parameters: Mapping[Key, Mapping[str, str]] | None = None,
) -> dict[str, ReadContext]:
    """What the reads of each module of ``guarded`` are found by, where ``sources`` holds each of
    them and each module of pivot they import, the readers are those ``listed`` gives
    (``readers``), the functions that ask the view themselves are found by the same scan, with
    the readers of ``checked``, whose reason rests on a check each caller makes, beside them
    (``ReadContext.checkers``), the readers of ``unanswered`` are read by their callers even
    where given the view (``ReadContext.unanswered``), ``run_alone`` gives the functions of
    each module that no prediction calls, and ``module_parameters`` the parameters that hold a
    module of pivot (``ReadContext.module_parameters``)."""
    resolved = (
        decide_path_resolution.resolutions(sources, guarded) if resolutions is None else resolutions
    )
    foresights = foresight_methods(next(iter(resolved.values())).definitions)
    held = disk_constants(sources)
    contexts = {
        module: ReadContext(
            resolution,
            None,
            module in decide_path_resolution.VIEW_MODULES,
            run_alone.get(module, frozenset()),
            names,
            foresights,
            held,
            guarded=frozenset(guarded),
            module_parameters=module_parameters,
        )
        for module, resolution in resolved.items()
    }
    calls, checkers = _scanned(contexts, sources)
    found = _reached_readers(calls, sources, listed, guarded)
    return {
        module: contexts[module]._replace(
            readers=found,
            checkers=checkers | frozenset(checked),
            unanswered=frozenset(unanswered),
        )
        for module in guarded
    }


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    """The value ``call`` passes as the keyword argument ``name``, if any."""
    return next((keyword.value for keyword in call.keywords if keyword.arg == name), None)


class OpenFlags(NamedTuple):
    """What the flags of an ``os.open`` give (``open_flags``)."""

    named: frozenset[str]
    """Each ``O_`` flag they name as an attribute (``os.O_RDONLY``)."""
    unread: frozenset[str]
    """Each part that names no such flag, whose bits the scan cannot read: bits a caller chooses,
    alone or beside a known flag (``os.O_RDWR | extra``), a name it cannot follow, an attribute of
    no flag, a number other than 0."""
    whole: frozenset[str]
    """Each name of ``unread`` that is the flags, or an operand of the ``|`` they are, by itself,
    and nowhere else in them (``flags`` in ``flags | os.O_NOFOLLOW``, not in ``choose(flags)``
    nor in ``flags | ~flags``)."""


def open_flags(call: ast.Call, bound: Mapping[str, ast.expr]) -> OpenFlags:
    """What the flags ``call``, an ``os.open``, gives (its second argument, or ``flags=``) name
    and leave unread (``_flags``)."""
    return _flags(call.args[1] if len(call.args) > 1 else _keyword(call, "flags"), bound)


def _flags(flags: ast.expr | None, bound: Mapping[str, ast.expr]) -> OpenFlags:
    """What ``flags``, the flags of an ``os.open``, name and leave unread, in one walk, where
    each name ``bound`` holds stands for what it binds (a name its module binds at its top:
    ``regular_file._READ_FLAGS``); a conditional's test chooses between flags and is none."""
    named = set[str]()
    unread = set[str]()
    whole = set[str]()
    buried = set[str]()
    expanded = set[str]()
    pending = list[tuple[ast.expr, bool]]() if flags is None else [(flags, True)]
    while pending:
        node, alone = pending.pop()
        match node:
            case ast.BinOp(left=left, op=ast.BitOr(), right=right):
                pending.extend(((left, alone), (right, alone)))
            case ast.Attribute(attr=name):
                (named if name.startswith("O_") else unread).add(name)
            case ast.Name(id=name) if name in bound:
                if name not in expanded:
                    expanded.add(name)
                    pending.append((bound[name], alone))
            case ast.Name(id=name):
                unread.add(name)
                (whole if alone else buried).add(name)
            case ast.Constant(value=value):
                if value != 0:
                    unread.add(repr(value))
            case ast.IfExp(body=body, orelse=orelse):
                pending.extend(((body, False), (orelse, False)))
            case _:
                pending.extend(
                    (child, False)
                    for child in ast.iter_child_nodes(node)
                    if isinstance(child, ast.expr)
                )
    return OpenFlags(frozenset(named), frozenset(unread), frozenset(whole - buried))


def _is_os_open(node: ast.AST) -> TypeIs[ast.Call]:
    """Whether ``node`` is a call of ``os.open``, ``os`` named as written."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "open"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "os"
    )


def caller_flags(
    function: Function, call: ast.Call, constants: Mapping[str, ast.expr]
) -> str | None:
    """The parameter of ``function``, a function and no method, whose value the flags of
    ``call``, an ``os.open`` among its own nodes (not in a lambda or a function in it), take
    whole from its caller (``parameters._open_no_follow``'s ``flags | os.O_NOFOLLOW``): the
    flags, or an operand of the ``|`` they are, where they name no flag that writes, and that
    parameter, which neither ``function`` nor a function in it (by ``nonlocal``) binds anew, is
    their only part the scan cannot read. The open writes by the flags each caller gives there;
    None where it is ``function``'s own."""
    flags = open_flags(call, constants)
    given = [parameter.arg for parameter in decide_path_resolution.parameters(function)]
    if flags.named & _OPEN_WRITE_FLAGS or given[:1] in (["self"], ["cls"]):
        return None
    nodes = tuple(decide_path_resolution.own_nodes(function))
    match tuple(flags.unread):
        case (str(name),) if (
            name in flags.whole
            and name in given
            and any(node is call for node in nodes)
            and name not in _bound_names(nodes)
            and not any(
                isinstance(node, ast.Nonlocal) and name in node.names for node in ast.walk(function)
            )
        ):
            return name
        case _:
            return None


def openers(sources: Mapping[str, ast.Module]) -> dict[Key, tuple[tuple[int | None, str], ...]]:
    """Each function of ``sources`` with an ``os.open`` whose flags its caller gives
    (``caller_flags``), by key, with each such parameter: its position among the positional ones
    (None for a keyword-only one) and its name; and each name a module binds at its top that may
    be bound to one (``decide_path_resolution.aliases``: in any block there too, to one of two
    functions in two branches), with every such parameter of each function it may be bound to,
    so a call through it writes where the flags it gives at any of them write."""
    constants = {module: decide_path_resolution.constants(tree) for module, tree in sources.items()}
    found: dict[Key, tuple[tuple[int | None, str], ...]] = {}
    for key, node in decide_path_resolution.definitions(sources).items():
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        positional = [parameter.arg for parameter in (*node.args.posonlyargs, *node.args.args)]
        passed = {
            name
            for call in decide_path_resolution.own_nodes(node)
            if _is_os_open(call)
            and (name := caller_flags(node, call, constants[key[0]])) is not None
        }
        if passed:
            found[key] = tuple(
                (positional.index(name) if name in positional else None, name)
                for name in sorted(passed)
            )
    bound = decide_path_resolution.aliases(sources)
    for alias in bound:
        pending = [alias]
        visited: set[Key] = set()
        parameters = set[tuple[int | None, str]]()
        while pending:
            target = pending.pop()
            if target in visited:
                continue
            visited.add(target)
            parameters.update(found.get(target, ()))
            pending.extend(bound.get(target, ()))
        if parameters:
            found[alias] = _parameters_in_order(parameters)
    return found


def _parameters_in_order(
    parameters: Iterable[tuple[int | None, str]],
) -> tuple[tuple[int | None, str], ...]:
    """``parameters`` in one order: positional ones by place, then keyword-only ones, by name."""
    return tuple(
        sorted(
            set(parameters),
            key=lambda parameter: (parameter[0] is None, parameter[0] or 0, parameter[1]),
        )
    )


def _runs_later(node: ast.AST, below: tuple[ast.AST, ...]) -> bool:
    """Whether the code under ``node`` that ``below`` leads to (``node``'s child, then that
    child's child) runs only when ``node``'s value is called or iterated: a lambda's body, and
    each part of a generator expression but the iterable of its first loop, which runs as the
    expression is made."""
    if isinstance(node, ast.Lambda):
        return bool(below) and below[0] is node.body
    return isinstance(node, ast.GeneratorExp) and _in_own_scope(node, below)


def _runs_apart(node: ast.AST, below: tuple[ast.AST, ...]) -> bool:
    """Whether the code under ``node`` that ``below`` leads to (as ``_runs_later`` reads it)
    runs in a scope of its own that ``node`` makes where it stands: each part of a list, set or
    dict comprehension but the iterable of its first loop, which runs in the scope around."""
    return isinstance(node, ast.ListComp | ast.SetComp | ast.DictComp) and _in_own_scope(
        node, below
    )


def _in_own_scope(node: Comprehension, below: tuple[ast.AST, ...]) -> bool:
    """Whether the code under ``node`` that ``below`` leads to (as ``_runs_later`` reads it)
    runs in the comprehension's own scope: each part but the iterable of its first loop, which
    runs in the scope around."""
    first = node.generators[0]
    return not (len(below) == 2 and below[0] is first and below[1] is first.iter)


def _type_names(annotation: ast.expr) -> Iterator[ast.AST]:
    """Each node of ``annotation`` that names a type: a name, an attribute, a subscript, a
    union or a tuple of them, a literal (``mp.Queue[OutputMessage] | None``); a call or a
    ``:=`` in it runs, so neither it nor what it holds is one."""
    pending: list[ast.AST] = [annotation]
    while pending:
        node = pending.pop()
        if isinstance(
            node,
            ast.Name
            | ast.Attribute
            | ast.Subscript
            | ast.Tuple
            | ast.List
            | ast.BinOp
            | ast.Constant,
        ):
            yield node
            pending.extend(
                child for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr)
            )


def _argument(call: ast.Call, position: int | None, name: str) -> ast.expr | None:
    """The value ``call`` gives the parameter named ``name`` at ``position`` among the positional
    ones (None for a keyword-only one), where it gives one the scan can tell."""
    if position is not None and position < len(call.args):
        given = call.args[: position + 1]
        return None if any(isinstance(value, ast.Starred) for value in given) else given[-1]
    return _keyword(call, name)


def _writes_given(
    call: ast.Call, passed: Sequence[tuple[int | None, str]], constants: Mapping[str, ast.expr]
) -> bool:
    """Whether ``call`` of a function whose ``os.open`` takes the flags its caller gives at
    ``passed`` writes by them: where it gives none there the scan can tell, or gives flags that
    write (``_writes_by``)."""
    return any(
        (given := _argument(call, position, name)) is None or _writes_by(_flags(given, constants))
        for position, name in passed
    )


def _writes_by(flags: OpenFlags) -> bool:
    """Whether an ``os.open`` given ``flags`` writes: they name a flag that writes, or hold bits
    the scan cannot read."""
    return bool(flags.named & _OPEN_WRITE_FLAGS or flags.unread)


def _writes_path(
    call: ast.Call,
    name: str,
    receiver: ast.expr | None,
    constants: Mapping[str, ast.expr],
    names: frozenset[str],
) -> bool:
    """Whether ``call``, of ``name`` on ``receiver`` (None for a plain name), writes a path or
    takes a lock on one by itself, where ``constants`` are the names its module binds at its
    top."""
    module = receiver.id if isinstance(receiver, ast.Name) else None
    if name in names:
        return True
    if name in _OS_WRITES:
        return module == "os" or (name == "replace" and len(call.args) == 1 and not call.keywords)
    if name in _SHUTIL_WRITES:
        return module == "shutil"
    if name != "open":
        return False
    if module == "os":
        return _writes_by(open_flags(call, constants))
    position = 1 if receiver is None or module == "io" else 0
    mode = call.args[position] if len(call.args) > position else _keyword(call, "mode")
    match mode:
        case None:
            return False
        case ast.Constant(value=str(text)):
            return any(letter in text for letter in "wax+")
        case _:
            return True


_OPENERS = frozenset({"open", "fdopen", "TemporaryFile", "NamedTemporaryFile"})
"""The calls that give an open file (the builtin ``open``, ``io.open``, a path's ``open``,
``os.fdopen``, ``tempfile.TemporaryFile``), a write to which is the open's."""


def _opened_files(nodes: Sequence[ast.AST]) -> frozenset[str]:
    """The names a function whose own nodes are ``nodes`` binds to a file it opens
    (``_OPENERS``), by a binding statement (``bound_to``) or a ``with``."""
    found = set[str]()
    for node in nodes:
        for target, value in bound_to(node):
            match target, value:
                case ast.Name(id=name), ast.Call(func=func) if (
                    decide_path_resolution.decorator_name(func) in _OPENERS
                ):
                    found.add(name)
                case _:
                    pass
        match node:
            case ast.withitem(
                context_expr=ast.Call(func=func), optional_vars=ast.Name(id=name)
            ) if decide_path_resolution.decorator_name(func) in _OPENERS:
                found.add(name)
            case _:
                pass
    return frozenset(found)


def os_names(block: Sequence[ast.stmt]) -> frozenset[str]:
    """The names ``block`` (a module's top, or a function's body) binds to ``os``: by ``import
    os`` under its own name, or each name ``_module_names`` finds may be bound to it (``import os
    as o``, the import system's own ``os``, which a module a child loads before it imports any
    filesystem module binds, ``restored_records._os``)."""
    return frozenset(
        {
            alias.name
            for node in decide_path_resolution.top_nodes(block)
            if isinstance(node, ast.Import)
            for alias in node.names
            if alias.name == "os" and alias.asname is None
        }
        | {name for name, modules in _module_names(block).items() if "os" in modules}
    )


def _is_file(receiver: ast.expr, files: frozenset[str]) -> bool:
    """Whether ``receiver`` is a file or a descriptor already open, a write to which is the
    open's: a name its function binds to a file it opens, or its module or function binds to
    ``os``, whose ``write`` takes a descriptor (``files``), or a standard stream
    (``sys.stderr``)."""
    match receiver:
        case ast.Name(id=name):
            return name in files
        case ast.Attribute(value=ast.Name(id="sys"), attr="stdout" | "stderr"):
            return True
        case _:
            return False


_REMADE = frozenset({"_make", "_replace"})
"""The two ``NamedTuple`` APIs that construct another tuple, rather than return a field or a
mapping. Constructor and instance cases are held by ``test_a_making_of_the_runs_writes_is_a_write``;
their return annotations are not available to the source-only scan."""


def _made(call: ast.Call, scope: Scope, resolution: Resolution) -> Key | None:
    """The class of the instance ``call`` makes, where the scan can tell
    (``decide_path_resolution.class_of``), or that ``_REMADE`` makes again of its receiver's
    class: the class itself (``_make``) or an instance of it (``_replace``)."""
    made = decide_path_resolution.class_of(call, scope, resolution)
    if made is not None or not isinstance(call.func, ast.Attribute):
        return made
    receiver, name = call.func.value, call.func.attr
    if name not in _REMADE:
        return None
    named = decide_path_resolution.named(receiver, resolution.module, scope.imports)
    if named is not None and isinstance(resolution.definitions.get(named), ast.ClassDef):
        return named
    return decide_path_resolution.class_of(receiver, scope, resolution)


def _write(
    call: ast.Call,
    scope: Scope,
    context: WriteContext,
    aliases: frozenset[str],
    files: frozenset[str],
) -> Call | None:
    """``call``, where it is a write, else None: one of a name the function binds to a write by
    ``getattr`` (``aliases``) included, and a call that makes the run's writes (``RUN_TYPES``,
    ``_made``), held with ``Call.disk``; an ``os.open`` whose flags its caller gives
    (``caller_flags``) is none, and a call of its function, directly, through a name its module
    binds to it or through a ``functools.partial`` made of it, writes by the flags it gives
    (``WriteContext.openers``); where ``context`` gives no write helpers, a call of each
    function the scan can tell (``decide_path_resolution.callee``) counts as one of a write
    helper; where it gives them, a method call on a receiver whose class the scan cannot tell, of
    a name ``WriteContext.fallback`` holds, is a write, but on a file already open (``files`` the
    function opens or binds to ``os``, and the module's ``os``: ``_is_file``)."""
    match call.func:
        case ast.Name(id=name):
            receiver = None
        case ast.Attribute(value=value, attr=name):
            receiver = value
        case _:
            return None
    resolution = context.resolution
    if (
        receiver is not None
        and decide_path_resolution.is_view(receiver, scope, resolution, disk=True)
    ) or (
        bool(call.args)
        and decide_path_resolution.is_view(call.args[0], scope, resolution, disk=True)
    ):
        return None
    written = ast.unparse(call.func)
    made_of = _partial_opener(call, scope, resolution, context.openers)
    if made_of is not None and _writes_given(*made_of, context.constants):
        return decide_path_resolution.Call(call.lineno, written)
    if (
        _is_os_open(call)
        and isinstance(
            function := resolution.definitions.get((resolution.module, scope.qualname)),
            ast.FunctionDef | ast.AsyncFunctionDef,
        )
        and caller_flags(function, call, context.constants) is not None
    ):
        return None
    if (receiver is None and name in aliases) or _writes_path(
        call, name, receiver, context.constants, context.names
    ):
        return decide_path_resolution.Call(call.lineno, written)
    made = _made(call, scope, resolution)
    if made is not None and made[1] in decide_path_resolution.RUN_TYPES:
        return decide_path_resolution.Call(call.lineno, written, disk=True)
    found = decide_path_resolution.callee(receiver, name, scope, resolution)
    passed = None if found is None else context.openers.get(found.key)
    if passed is not None and _writes_given(call, passed, context.constants):
        return decide_path_resolution.Call(call.lineno, written)
    if found is not None and (context.helpers is None or found.key in context.helpers):
        return decide_path_resolution.Call(call.lineno, written, found.key)
    if (
        found is None
        and receiver is not None
        and context.helpers is not None
        and name in context.fallback
        and not _is_file(receiver, files | context.os_names)
    ):
        return decide_path_resolution.Call(call.lineno, written)
    return None


def _partial_opener(
    call: ast.Call,
    scope: Scope,
    resolution: Resolution,
    openers: Mapping[Key, tuple[tuple[int | None, str], ...]],
) -> tuple[ast.Call, tuple[tuple[int | None, str], ...]] | None:
    """Where ``call`` makes a ``functools.partial`` of a function whose ``os.open`` takes the
    flags its caller gives (``openers``): a call of that function with what the partial gives
    it, and the parameters it passes on; flags the partial leaves to a later call are none the
    scan can tell."""
    if decide_path_resolution.decorator_name(call.func) != "partial" or not call.args:
        return None
    match call.args[0]:
        case ast.Name(id=name):
            receiver = None
        case ast.Attribute(value=value, attr=name):
            receiver = value
        case _:
            return None
    found = decide_path_resolution.callee(receiver, name, scope, resolution)
    passed = None if found is None else openers.get(found.key)
    if passed is None:
        return None
    return ast.Call(func=call.args[0], args=call.args[1:], keywords=call.keywords), passed


class _WriteScan:
    """The write scan of one module: what ``decide_path_resolution.walk`` does there for it."""

    context: WriteContext
    writes: Writes
    resolution: Resolution
    aliases: dict[str, frozenset[str]]
    """The names each function binds to a write taken by its name (``_read_aliases``:
    ``getattr(os, 'unlink')``), by qualified name."""
    files: dict[str, frozenset[str]]
    """The names each function binds to a file it opens (``_opened_files``) or to ``os``
    (``os_names``), by qualified name."""
    held: set[int]
    """The nodes, by identity, that name a function where the scan judges it apart: a call's
    callee, a ``functools.partial``'s function, a name the module binds at its top to another
    (``decide_path_resolution.aliases`` follows those)."""

    def __init__(self, context: WriteContext, writes: Writes) -> None:
        self.context = context
        self.writes = writes
        self.resolution = context.resolution
        self.aliases = {}
        self.files = {}
        self.held = set[int]()

    def enter(self, function: Function, qualname: str, scope: Scope) -> Scope:
        """The scope of ``function``'s body, which no write switch around it reaches: a write is a
        foreseen write point only in its own function's switch."""
        self.writes.functions[qualname] = function
        nodes = tuple(decide_path_resolution.own_nodes(function))
        self.aliases[qualname] = _read_aliases(nodes, self.context.names, None, frozenset())
        self.files[qualname] = _opened_files(nodes) | os_names(function.body)
        return decide_path_resolution.function_scope(
            function, qualname, scope, self.resolution, disk=True, run=False, nodes=nodes
        )

    def enter_class(self, node: ast.ClassDef, scope: Scope) -> Scope:
        """``scope``, the one ``walk`` makes for the class ``node``'s body: the write scan
        follows no name a class body binds."""
        return scope

    def visit(self, node: ast.AST, scope: Scope) -> bool:
        """Note ``node`` where it is a write: a foreseen write point in the run's branch. A
        function whose ``os.open`` takes its caller's flags (``WriteContext.openers``) named as a
        value, not called, made a partial of or bound at the module's top to a name, is a write
        where it is named (a callback passed on, a local alias): its flags come from no call the
        scan can read."""
        call = None
        match node:
            case ast.Call(func=func, args=args):
                self.held.add(id(func))
                if decide_path_resolution.decorator_name(func) == "partial" and args:
                    self.held.add(id(args[0]))
                call = _write(
                    node,
                    scope,
                    self.context,
                    self.aliases.get(scope.qualname, frozenset()),
                    self.files.get(scope.qualname, frozenset()),
                )
            case ast.Name(id=name, ctx=ast.Load()) | ast.Attribute(attr=name, ctx=ast.Load()) if (
                id(node) not in self.held
            ):
                receiver = node.value if isinstance(node, ast.Attribute) else None
                found = decide_path_resolution.callee(receiver, name, scope, self.resolution)
                if found is not None and found.key in self.context.openers:
                    call = decide_path_resolution.Call(node.lineno, ast.unparse(node))
            case _:
                pass
        if call is not None:
            found_in = self.writes.foreseen if scope.run else self.writes.raw
            found_in.setdefault(scope.qualname or "<module>", []).append(call)
        return False

    def switched(self, switch: Switch, scope: Scope) -> None:
        """Note ``switch``, by the function it is in."""
        self.writes.switches.setdefault(scope.qualname or "<module>", []).append(switch)


def module_writes(context: WriteContext, tree: ast.Module) -> Writes:
    """The writes of ``tree``, the module of ``context``."""
    writes = Writes(
        dict[str, list[decide_path_resolution.Call]](),
        dict[str, list[decide_path_resolution.Call]](),
        dict[str, list[decide_path_resolution.Switch]](),
        dict[str, decide_path_resolution.Function](),
    )
    scope = decide_path_resolution.module_scope(context.resolution.imports)
    scan = _WriteScan(context, writes)
    scan.held.update(id(value) for _, value in decide_path_resolution.top_alias_values(tree))
    decide_path_resolution.walk_block(tree.body, scope, scan)
    return writes


def write_helpers(
    contexts: Mapping[str, WriteContext],
    sources: Mapping[str, ast.Module],
    stops: frozenset[Key],
) -> frozenset[Key]:
    """The write helpers of ``sources``, each module scanned with its context of ``contexts``,
    which gives no write helpers: each function whose body makes a write outside a foreseen
    write point, a call of a write helper included, but those of ``stops`` (listed with a write
    reason that holds wherever they are called), and each name a module binds at its top that may
    be bound to one (``open_cache_lock = _open_cache_lock``, ``decide_path_resolution.aliases``)."""
    calls = {
        (module, function): found
        for module, tree in sources.items()
        for function, found in module_writes(contexts[module], tree).raw.items()
    }
    return decide_path_resolution.reaching(calls, decide_path_resolution.aliases(sources), stops)


def write_contexts(
    sources: Mapping[str, ast.Module],
    guarded: Collection[str],
    names: frozenset[str],
    stops: frozenset[Key],
    fallback: frozenset[str],
    resolutions: Mapping[str, Resolution] | None = None,
) -> dict[str, WriteContext]:
    """What the writes of each module of ``guarded`` are found by, where ``sources`` holds each
    of them and each module of pivot they import, where the write helpers are
    (``write_helpers``, stopped at ``stops``) and the functions whose ``os.open`` takes its
    caller's flags (``openers``), and ``fallback`` names the methods a call on a receiver of no
    class the scan can tell is a write of."""
    resolved = (
        decide_path_resolution.resolutions(sources, guarded) if resolutions is None else resolutions
    )
    opening = openers(sources)
    contexts = {
        module: WriteContext(
            resolution,
            None,
            decide_path_resolution.constants(sources[module]),
            os_names(sources[module].body),
            names,
            opening,
            fallback,
        )
        for module, resolution in resolved.items()
    }
    helpers = write_helpers(contexts, sources, stops)
    return {module: contexts[module]._replace(helpers=helpers) for module in guarded}
