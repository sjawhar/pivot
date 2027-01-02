"""The guard on the reads and writes that decide a stage: in each module whose workspace reads
decide a stage in a prediction (``MODULES``), every read of a path goes through the view
(``state_dir.View``: ``disk.DISK`` in the run, the walk's ``workspace.Foreseen`` in a
prediction), or the function that makes it is on the outside list (``OUTSIDE``) with the one
reason (``REASONS``) that fits it. A raw call outside a view's own code needs a named exception
(``EXCEPTIONS``), with its reason and case. Every write is a foreseen write point, or its
function is on the outside list of writes (``WRITES_OUTSIDE``) with the one reason
(``WRITE_REASONS``) that fits it.

``tests/decide_path_scan.py`` finds the reads and the writes, and says what each is, what goes
through the view, and what a foreseen write point is, on the names, types and walk of
``tests/decide_path_resolution.py``. The lists here give it the read and write names, the
functions listed with a reason that holds only where they are called (``CALLER_REASONS``), so
each new caller that gives them no view answers for that reason, and those whose reason rests on
a check each caller makes (``CALLER_CHECKS``), so each caller that gives them the view is pinned
in ``CHECKS``; and the functions no prediction calls, listed ``RUN_ONLY`` on the writes' outside
list, whose reads are the run's.

``pr_body`` prints the module list and both outside lists as the guard comment on the pull
request gives them."""

from __future__ import annotations

import ast
import collections
import copy
import functools
import pathlib
import sys
import zipimport
from typing import TYPE_CHECKING, Literal, NamedTuple

import pytest

from tests import decide_path_resolution, decide_path_scan

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Collection, Iterable, Mapping

    from _typeshed import TraceFunction

    from tests.decide_path_resolution import Call, Function, Imports, Resolution
    from tests.decide_path_scan import ReadContext, Reads, WriteContext, Writes


MODULES = (
    "storage/stage_files.py",
    "storage/store.py",
    "explain.py",
    "storage/ownership.py",
    "orphans.py",
    "storage/cache.py",
    "storage/lock.py",
    "storage/artifact_lock.py",
    "storage/removal.py",
    "storage/bytecode.py",
    "incremental_checks.py",
    "decision_inputs.py",
    "executor/settle.py",
    "expansion.py",
    "executor/tracked_restore.py",
    "storage/listing.py",
    "storage/state.py",
    "state_dir.py",
    "remote/run_cache.py",
    "status.py",
    "storage/track.py",
    "storage/path_forms.py",
    "storage/workspace.py",
    "storage/disk.py",
    "storage/dir_entries.py",
    "storage/resolution.py",
    "storage/view_permissions.py",
    "storage/restore_record.py",
    "registry.py",
    "code_files.py",
    "stage_code.py",
    "engine/graph.py",
    "project.py",
    "read_warnings.py",
    "storage/mounts.py",
    "config_files.py",
    "engine/start.py",
    "engine/snapshot.py",
    "parameters.py",
    "ignore.py",
    "storage/member_skip.py",
    "fingerprint.py",
    "loaded_source.py",
    "import_origin.py",
    "origin_processes.py",
    "installed_distributions.py",
    "installed_distribution_io.py",
    "source_provenance.py",
    "view_finder.py",
    "object_answers.py",
    "storage/run_writes.py",
    "executor/admission.py",
    "engine/worker_pool.py",
    "cli/helpers.py",
    "restored_load.py",
    "restored_records.py",
    "path_walk.py",
    "restored_archive.py",
    "archive_scope.py",
    "executor/core.py",
    "remote/terminal.py",
)
"""Each module, by its path in the ``pivot`` package, whose workspace reads decide a stage in a
prediction, or how a prediction ends (the pool's start check, ``executor/admission.py``, which
``cli/helpers.py`` gives a prediction's foresight), or whose opens a prediction reaches though
they read no workspace path (``remote/terminal.py``: a remote read's credential prompt opens
the process's terminal), so each such open is named, with the path it opens, where that path
is given (``TERMINAL``, ``TERMINAL_PATH``)."""
NAMES = frozenset(
    {
        "_get_data",
        "_get_files",
        "_read_directory",
        "access",
        "create_dynamic",
        "create_module",
        "disk_usage",
        "effective_access",
        "exists",
        "forms",
        "forms_trie",
        "find_loader",
        "find_spec",
        "fwalk",
        "getatime",
        "getctime",
        "getmtime",
        "getsize",
        "get_resource_reader",
        "getxattr",
        "glob",
        "group",
        "iglob",
        "is_block_device",
        "is_char_device",
        "is_dir",
        "is_fifo",
        "is_file",
        "is_mount",
        "is_socket",
        "is_symlink",
        "isdir",
        "isfile",
        "islink",
        "ismount",
        "iterdir",
        "lexists",
        "listdir",
        "listxattr",
        "lstat",
        "open",
        "open_code",
        "open_regular",
        "owner",
        "path_stats",
        "pathconf",
        "read_bytes",
        "read_text",
        "readlink",
        "realpath",
        "resolve",
        "resolved",
        "restored",
        "rglob",
        "samefile",
        "scandir",
        "stat",
        "statvfs",
        "walk",
        "within",
        "writes_inside",
    }
)
"""The name of each call that reads a path, a finder's own reads among them (``_get_files``,
zipimport's directory of an archive; ``find_loader``, a finder with no ``find_spec``), a loader's
(``path_stats``, a source file's status; ``create_module`` and ``_imp.create_dynamic``, which
load an extension module's file), and each method of the view that answers what a path holds
(``restored``, ``writes_inside``, ``open_regular``, ``within``), a read through the view on a
view and a read of the disk on anything else."""


NOT_PREDICTED = (
    "No prediction makes these reads: only the run itself (its own writes, and a watch session's "
    + "filter of the changes that start a run), and commands that decide no stage, reach them."
)
CACHE_OBJECTS = (
    "It reads paths inside the cache: objects, whose presence once the run's downloads ran the "
    + "walk models on its own (``cache.Published``), the object a restore's hard link is (the "
    + "link is that object's inode, so its mode, access and times are the object's), or the real "
    + "path a restore's symlink names (the cache's whole tree of a directory, or a file's object) "
    + "and the entries in it, which the run reads through that link, never a workspace path."
)
CACHE_TREES = (
    "In a prediction it reads only inside the cache's directory of trees (a whole-directory "
    + "tree, which only a commit builds or repairs, the lock and marker beside it, and the "
    + "temporaries there), never a workspace path."
)
START = (
    "It runs at the start, before any write of the run: a pipeline's load, the start's steps "
    + "(among them the discovery and check of the tracked files); or it is that discovery or "
    + "check made again by a command that writes nothing before it (``pivot status``'s report "
    + "of the tracked files, ``pivot verify``'s checks), which finds the disk as the start does."
)
CONTROL_PATHS = (
    "It reads the project's control paths (its root, each readable state directory "
    + "(``state_dir.readable_state_dirs``) and its database, the cache root and its register "
    + "root) by where they resolve, which no write of the run "
    + "deletes or cuts off: each removal or replacement that overlaps them or where they "
    + "resolve, or that is or holds an entry on their way there (each directory and symlink "
    + "their resolution walks through on the disk), is refused "
    + "(``ownership.control_path_refusal``)."
)
PAST_VIEW = (
    "It reads only what a read through the view, in the function or in each caller, found "
    + "standing (``View.removed`` or ``View.stat`` before a read that follows a link, "
    + "``View.lexists`` or ``View.lstat`` before one of the entry itself, the view's entry of "
    + "each component an import's path resolves through before that file's bytes, "
    + "``Foreseen.import_entry``), and it leaves out of each listing it makes each entry the view "
    + "removes (``View.skipped``), or reads each entry through the view next: the view has no "
    + "call for a listing, a link's own text or a file's bytes."
)
FORESIGHT_GIVEN = (
    "It gives its callee, in place of a view, the walk's foreseen restores "
    + "(``cache.ForeseenRestores``, the step's ``StepWrites.foresight``), whose view (their "
    + "``workspace``, a prediction's) the callee reads the workspace through, never ``None``: "
    + "where the step's writes are the run's, it gives ``DISK`` in the run's branch."
)
ROWS_UNFORESEEN = (
    "It gives a walk's reads of the remote's rows (``_WalkRows``) no view only where the walk "
    + "foresees no download (``foresee_downloads`` False: the stage-only walk, "
    + "``walk_run_cache``), and a None there adds no read: the view serves only to foresee where "
    + "the run's read stages its downloads in the cache (``run_cache._read_row_listings``, "
    + "``_staged``)."
)
RECORD_END = (
    "It runs at the record's end, once every stage is decided, for a notice that decides none."
)
FLOCK_SUPPORT = (
    "It reads only whether a filesystem refuses ``flock()``, on a file that stands there, which "
    + "it neither writes nor makes, at a path the view resolves (``View.resolve``) and finds "
    + "standing (``View.standing``): a property of the filesystem that no write of the run "
    + "changes, never a workspace path's presence or bytes."
)
VIEW = (
    "It is the view (``state_dir.View``), or a rule only the view reads by: ``disk.Disk``, "
    + "the run's, reads the disk itself; ``workspace.Foreseen``, a prediction's, resolves a path "
    + "one entry at a time through its record of the run's earlier writes, in their order "
    + "(``path_walk.resolve_path``, given ``resolution.resolution_entry`` and "
    + "``resolution_searchable``): an entry the record removes is absent, an entry or directory "
    + "a restore writes is answered from the restore's record, never read on the disk, and a "
    + "write bit under a directory a read through the view found standing is the one kept "
    + "(``view_permissions.reached``). Only where that resolution meets nothing the record holds "
    + "does it make "
    + "the run's own call on the disk (``os.lstat`` and the like): the run's earlier writes "
    + "touched nothing on that path, so the disk answers as the run's read does. An interpreter "
    + "Pivot starts for a prediction reads by the same rule through the records of that view's "
    + "final entries it is given (``restored_records.RecordsBackend``, of "
    + "``view_finder.overlay_records``); where a restore's symlink names a cache path, the "
    + "cache's own entry there answers where it stands, as the run reads it through that link, "
    + "and an open of a file a restore leaves opens the cache object the restore checks it out "
    + "of (``RestoredAt.cache_object``), whose bytes the run's open of that file reads."
)
NAMED_READ = (
    "It is itself a read of ``NAMES`` (``state_dir.effective_access``, the one access read): the "
    + "guard holds each call of it, through the view or outside it, where the call is made."
)
KERNEL = (
    "It reads what the kernel says of the system, never a workspace path's presence or bytes: a "
    + "setting under ``/proc/sys`` (``fs/protected_hardlinks``), when this process started "
    + "(``/proc/self/stat``), the threads it runs (``/proc/self/task``: whether a check of a "
    + "worker's imports forks or starts a new interpreter, which reports the same), the longest "
    + "path the root's filesystem takes (``os.pathconf``), "
    + "the mount table (``/proc/self/mountinfo``), and the mount that holds a path its caller "
    + "gives (``storage.mounts``): a cache object, a control path, a path the view resolved, one "
    + "the start's discovery reached, or a file the hash cache asks of, where the answer only "
    + "decides whether a file's identity is trusted, which changes no hash."
)
SAME_FILE = (
    "It reads only whether another path still names the file a caller hashes (its device, inode "
    + "and change time), to take that path's cached hash (``StateDB.get_many``): the cached hash "
    + "is of that file's bytes whichever path names it, so no write of the run changes the hash "
    + "it gives."
)
VIEW_HELPER = (
    "It is a function of the view's own code that reads the disk where the view's record holds "
    + "nothing for a path (``dir_entries.scandir_entries``, ``resolution.disk_entry``, "
    + "``view_permissions.mount_read_only``, ``state_dir.writable``): the view's code calls it "
    + "(``test_each_view_helper_is_the_views_own_code``), and a call of it from any other "
    + "function that gives it no view is a raw call there, which needs a named exception "
    + "(``ownership._metadata_controls``' resolution of a control path)."
)
PVT_SIDECAR = (
    "It reads a ``.pvt`` sidecar only where the disk holds it as the start's step 4 finds it: in "
    + "the discovery of the tracked files (``START``), through the view a caller gives "
    + "``track.tracked_members`` after it found the sidecar standing there (``View.removed``: "
    + "the start's own view after step 4, ``start.Start.tracked_view``, the plan's restores' "
    + "view, ``tracked_restore._source``, or an empty ``Foreseen`` where the walk plans no "
    + "restore), or after a read through the view in each caller found the sidecar standing "
    + "(``ownership.read_sidecar``)."
)
NOTICE = (
    "It reads only what a warning it gives turns on: the change time of the file it warns about "
    + "(``read_warnings.mtime_ns``), to give that warning once while the file is unchanged, or "
    + "whether a stale listing file stands beside a ``.pvt`` that holds its listing inline, to "
    + "say which conversion the warning asks for (``track._parsed_pvt``): it decides no stage."
)
LOADED_SOURCE = (
    "It reads the file a module this process loaded came from (its real path, its bytes and its "
    + "bytecode with their change times) to record or verify the source the module was compiled "
    + "from (``loaded_source``), or to match a function's code to that record (by real path, or "
    + "by whether a file stands at the name the code holds), or reads a library's source "
    + "(``inspect.getsource``) for code no record holds: the fingerprint hashes a loaded "
    + "module's code from that record, the code a worker runs, sent by value. Discovery records "
    + "each user module when it loads it, at the start, before any write of the run "
    + "(``record_unseen_modules`` judges one no recorder saw compile); a read made later meets a "
    + "library's module, whose file lies under a site directory or the interpreter's prefix, "
    + "where no write of the run lands, or repeats a verification that failed at the start, "
    + "which a file made newer fails again."
)
LIBRARY_CODE = (
    "It judges whether a module, or a function's code, is a library's or the user's: by where "
    + "its file or directories resolve (a site directory, the interpreter's prefix, pivot's own "
    + "packages, read where pivot is installed), the links on its way there and whether a file "
    + "stands at the name a code object holds, and by what the installed distributions on the "
    + "worker's ``sys.path`` record (their ``RECORD`` and ``direct_url.json``, and the files of a "
    + "library module a stage reaches): no write of the run lands under those locations, and "
    + "none leads a user's path into one, since a restore writes a file, a hard link or a link "
    + "into the cache, and a removal leaves no file."
)
CODE_FILE_NAME = (
    "It takes the file a loaded function's or class's code names (``inspect.getsourcefile``), "
    + "which asks the disk whether a file stands there only for code whose module has no loader "
    + "and whose lines ``linecache`` does not hold: a module an import loaded has a loader, so "
    + "the answer is the name its code holds whatever the run's writes leave there; the file is "
    + "then read through the view (``View.resolve``, ``fingerprint._source_digest``)."
)
THIRD_PARTY_FINDER = (
    "It asks a finder Pivot does not model as that finder stands, running its code: a finder of "
    + "``sys.meta_path`` other than Python's own (``find_spec``), or a search path entry's hook "
    + "or finder other than Python's filesystem finder and zipimport's (the hook called on the "
    + "entry, its finder's ``find_spec``, or ``find_loader`` of a finder with no ``find_spec``), "
    + "and zipimport's own where the program replaced zipimport code on the data path "
    + "(``restored_archive.data_path_replaced``: the accepted file-read case), "
    + "which the shared import overlay (``restored_load.Overlay.finder_spec``, ``extend_path``, "
    + "and ``_route``, the router of ``entry_spec`` and of ``get_importer``, ``pkgutil``'s "
    + "importer of an entry, over a prediction's view or the records an interpreter "
    + "Pivot starts is given) asks only after it notes the ask (``Overlay._as_it_is``), for a "
    + "finder Pivot does not resolve through it: setuptools' editable finder is resolved through "
    + "the overlay where Pivot reads its table (``restored_load.editable_mapping``); "
    + "``editables``' finder answers from its in-memory table and checks no file; the overlay's "
    + "own reads go through its backend. For an entry the backend shows as a directory, "
    + "``get_importer`` gives the finder Python's filesystem hook makes for it, made without the "
    + "hook's own check of the disk (``restored_load.path_hook_finder``), so for a directory only "
    + "the run's writes make too; that finder reads nothing as it is made, and ``pkgutil``'s "
    + "listing of that directory reads the disk as it stood before the run (``os.listdir``), the "
    + "accepted file-read case. Any other "
    + "finder or hook (one that wraps Python's own finder ahead of it included, and setuptools' "
    + "finder with a table Pivot does not recognise) runs user code, which reads the disk as it "
    + "stands before the run: a listed difference (``docs/concepts/caching.md``)."
)
NATIVE_ARCHIVE = (
    "It delegates an unchanged archive to Python's native zipimporter so its loader remains "
    + "observable to package-resource code: only on the native routes the overlay gives, for a "
    + "zipimport finder the process holds (``Overlay._route``) and, in a child alone, for the "
    + "finder zipimport's own path hook makes (``Overlay._archive``), whose making reads the "
    + "archive's directory from zipimport's directory cache, else the disk: a child is a new "
    + "interpreter, whose cache holds what its own imports read and which its lookups share as "
    + "the run's imports do. Each is taken only under the whole test that the overlay resolved "
    + "the archive through its backend, reached it through no path the run's earlier writes "
    + "touch, and finds no digest the backend holds for it (``Overlay._untouched``, "
    + "``_NATIVE_TEST``); the hook's finder only where, too, the lookup is given no ``lookups`` "
    + "(``_NATIVE_ROUTES``), which only a child's overlay is (``_OVERLAYS``). A changed archive, "
    + "and every archive on the parent's hook route, reads through the backend, unless the "
    + "program replaced zipimport code on the data path (``Archives.data_path_replaced``): then "
    + "zipimport's finder, held or made by its own hook, is asked as it is and reads the disk as "
    + "it stood before the run (the accepted file-read case). "
    + "``test_the_native_archive_exceptions_are_the_calls_their_tests_guard`` holds "
    + "``_untouched``'s test and each route's test by their conditions, in any order or grouping "
    + "(``_helper_conditions``), and the two calls the exception names (``DELEGATED_CONTENT``) "
    + "each on its route: the hook's making of the finder under ``_archive``'s test, and the "
    + "finder asked in the native route's arm of ``entry_spec``; "
    + "``test_each_overlay_is_given_the_lookups_and_finders_of_its_process`` holds each "
    + "overlay's ``lookups``."
)
MEMORY_FILE = (
    "It opens, by its descriptor, an anonymous memory file it made itself "
    + "(``os.memfd_create``), to write a copy into it: it names no path, so it reads none."
)
VIEW_CALLABLE = (
    "It gives its callee, in place of a default that reads the disk, a callable that reads "
    + "through the view, which the scan sees as such only where the call itself makes it around "
    + "the view (``functools.partial``, a ``lambda``): one a function given the view returns "
    + "(``state_dir.resolver(view)``: ``View.resolve`` as ``os.path.realpath``), bound to a name "
    + "before the call or given by its caller together with that view "
    + "(``admission._same_import_target``'s ``realpath``), or a bound method of the shared import "
    + "overlay over the foresight it is given (``view_finder.overlay(foresee)``: ``realpath``, "
    + "``path_spec``, ``finder_spec``), which resolves a path and looks a module up through the "
    + "view."
)
PROBE_DISK = (
    "It starts, or runs in, a child interpreter that imports through the shared overlay "
    + "(``restored_load.Overlay`` over ``RecordsBackend``) given every change the run's earlier "
    + "writes make, as those writes and the run's downloads leave each path "
    + "(``view_finder.overlay_records``): a probe of the pool's start check, or the interpreter "
    + "that confirms where a worker imports a module (``loaded_source._confirm``). Each import "
    + "lookup there reads a changed path as they leave it, and the disk where no record covers "
    + "the path, which is the view's answer there; so does the startup of ``site`` the child "
    + "runs itself (``restored_load.run_site``), each lookup of ``sys.meta_path`` startup makes "
    + "included: ``Overlay.patch_lookups`` patches each setuptools editable finder startup "
    + "installed, so that the overlay answers it, then hands the lookup to the import system's "
    + "own (``Overlay.patch_lookups.<locals>.finding``), which asks the overlay's path finder, "
    + "Python's built-in and frozen importers and each other finder in turn; and an entry's "
    + "finder no lookup there made yet comes from the child's own ``PathFinder`` "
    + "(``_path_importer_cache``, the ``importer`` an overlay takes where it is given none, as "
    + "only a child's is: ``_OVERLAYS``), whose path hooks make it there. A finder whose lookup "
    + "Pivot does not model, and a file that code a child runs reads itself, outside the import "
    + "system, read the disk as it stands before the run: a listed difference "
    + "(``docs/concepts/caching.md``)."
)
INTERPRETER = (
    "It asks the interpreter for a built-in or frozen module by name (``BuiltinImporter``, "
    + "``FrozenImporter``), which no file holds: it reads no path."
)
INTERPRETER_INSTALL = (
    "It makes the interpreter's own ``select`` and ``time`` apart from ``sys.modules`` in a child "
    + "Pivot starts (``restored_records._readable_by``, which ``RecordsBackend.bound_asks`` calls "
    + "before the child's program imports anything it measures), while the search path holds "
    + "only the interpreter's library entries: the child took its own entry off first "
    + "(``restored_load.start_path_off``) and starts with ``-S`` and without ``PYTHONPATH``, "
    + "whose entries ``restored_load.run_site`` adds later. A built-in module comes from the "
    + "interpreter and an extension module from its install, where no write of the run lands: "
    + "it reads only the interpreter's install."
)
PATCH_KEPT = (
    "It keeps an import callable without calling it: setuptools' editable finder's "
    + "``find_spec`` and ``pkgutil``'s ``get_importer`` and ``extend_path``, which the shared "
    + "import overlay answers while installed and sets back when it closes (``Overlay._patches``, "
    + "``Overlay._patch_pkgutil``, ``Overlay.close``); zipimport's member and directory "
    + "readers, whose names the readers ``restored_archive.serve_data`` serves in their place "
    + "take (``_named_as_own``), as a worker's are named; zipimport's member reader whose code "
    + "object ``restored_archive._GET_DATA_CODE`` holds to identify its frame "
    + "(``_Entry.__iter__``); ``_io.open_code`` captured as ``restored_archive._OPEN_CODE`` only "
    + "to detect a later replacement; a path hook, zipimport's ``zipimporter`` among them, whose "
    + "loader table the overlay reads from its closure (``restored_load.path_hook_loaders``), "
    + "which it notes as asked (``Overlay._as_it_is``), gives on in a directory's route whose "
    + "finder it makes of that table (``path_hook_finder``), or a lookup fact holds by identity "
    + "(``view_finder._Held``); or ``zipimporter`` held to take zipimport's own methods "
    + "(``restored_archive._OWN``) and compare what it holds with them (``_holds_own``, "
    + "``data_path_replaced``). Holding or comparing these callables, or reading their names, "
    + "reads no file."
)
RESTORED_TABLE = (
    "It reads an archive through zipimport's own code with matching table and bytes "
    + "(``restored_archive``). ``table``, ``_restored_directory`` and ``Loader._get_files`` "
    + "bind zipimport's directory reader, or ``zipimporter._get_files``, to a ``_Namespace`` "
    + "whose ``_io`` serves the bytes the view-backed callback supplies, which "
    + "``_Namespace.read_restored`` reads through that ``_io`` whatever ``_io`` zipimport holds; "
    + "zipimport's code over the namespace reads another path's directory through the reader "
    + "a child is served (``_served_directory``); the member readers bind zipimport's member "
    + "reader to that namespace for entries read from those bytes (``_reads_restored``), and "
    + "give any other entry to zipimport's own reader as it is. ``Loader`` is a zipimporter "
    + "(zipimport's path hook its base) whose ``__init__`` reads nothing and which defines its "
    + "own of each method of its base whose code reads (``_ZIPIMPORTER_READS``). A child's "
    + "served directory reader puts such a table (``_Table``) in zipimport's shared directory "
    + "cache for each archive the run's writes touch, so the program's reads and edits of that "
    + "cache are followed. A parent's lookup of an archive on the hook route, untouched or not, "
    + "or of a touched one a held finder names, where the program replaced no zipimport code on "
    + "the data path (``spec_from_table``; a held zipimport finder of an untouched archive is "
    + "asked as it stands, ``NATIVE_ARCHIVE``), gives zipimport's code a directory cache of the "
    + "lookup's own (``restored_archive.LOOKUP.cache``, which ``archive_scope`` sets while the "
    + "lookup runs) holding a copy of the archive's table made for that lookup, so the lookup "
    + "follows the program's edit as the run's does and no edit reaches the loader's own table, "
    + "another lookup or another thread; with no lookup running (a child, whose overlay alone "
    + "is given no ``lookups``: ``_OVERLAYS``), ``spec_from_table`` asks a loader of the "
    + "restored table, and outside a lookup Pivot's own process reads each loader's own table. "
    + "A rebound ``Loader.archive`` also asks the callback first; an untouched archive falls "
    + "back to zipimport's own disk table, member reader or resource reader. Resource readers "
    + "of restored archives read an in-memory ZipFile built from the callback's bytes. "
    + "Where the program replaces zipimport code on its data path (``data_path_replaced``: its "
    + "``_io``, the C ``open_code`` attribute, a module-level reader, or a loader method that "
    + "reads or hands out a table or bytes, which ``Loader._through`` then calls as it stands), "
    + "the importer reads the disk as it stood before the run, table and bytes alike: each "
    + "``_Table`` then gives the disk's directory of its path, read once by zipimport's own "
    + "reader (``_Table.disk``), and its restored entries again once the program puts the name "
    + "back, so no reader pairs one file's table with the other file's bytes; ``_disk_files`` "
    + "reads the disk's table a same-archive disk read of an ``_Entry`` needs. These disk reads "
    + "are a listed difference (``docs/concepts/caching.md``). A read through "
    + "``_RestoredIo.open_code`` of another path asks the callback first and otherwise opens "
    + "that path on disk. ``_Entry`` keeps supplied offsets when zipimport opens another archive "
    + "or restored bytes; for a same-archive disk read it supplies that disk file's own table "
    + "entry, raising the open's error when no archive stands and the lookup's ``KeyError`` when "
    + "the member is absent."
)
MANIFEST_ROW = (
    "It resolves each loaded project module's file for the row the manifest cache keeps of a "
    + "fingerprint computed on the disk (``fingerprint._cached_stage_manifest`` queues none "
    + "through a prediction's view), which every later hit checks again where it reads the "
    + "workspace (``_read_manifest_cache``: each recorded file's digest, and where a worker "
    + "would import each module named by name, through the stage's view)."
)
FINGERPRINT_SCOPE = (
    "It gives where the stage being fingerprinted reads the workspace: the foresight its "
    + "fingerprint scope holds (``fingerprint.stage_fingerprint_scope``, which "
    + "``registry._compute_stage_fingerprint`` opens with the decision's foresight for each "
    + "fingerprint a decision takes), or None, which its holder reads as the disk "
    + "(``lock.view_of``), outside every scope, where only the pipeline's load (naming a stage's "
    + "function, ``compose``) and commands that decide no stage read."
)
DISK_FINGERPRINT = (
    "It reads the disk itself for the registry's fingerprint, the disk's "
    + "(``StageRegistry.ensure_fingerprint``: computed with no foresight, ``foresee=None``, and "
    + "reused while each workspace read it recorded answers on the disk as it did): a prediction "
    + "takes that fingerprint only where each code file's entry (``code_files.current``) and each "
    + "workspace read it recorded (``SourceEvidence.holds_through``: a code file's resolution, a "
    + "module located by name, a source file's bytes, where a worker would import a module) "
    + "answer through its view as they did; else it computes the fingerprint through its view "
    + "(``registry.fingerprint_through``)."
)
DISK_IDENTITY = (
    "It only compares a view with ``DISK`` (``view is disk.DISK``), to tell the disk's "
    + "computation from a prediction's (a manifest-cache row queued, a function's hash or a "
    + "user-code verdict kept in a cache): it reads nothing through ``DISK``, and each read "
    + "either branch makes is held where it is made."
)
DISK_DEFAULT = (
    "A parameter of it that reads the workspace defaults to a read of the disk "
    + "(``realpath=os.path.realpath``): a call that leaves that parameter out reads the disk, so "
    + "each such call answers for that where it is made."
)
WORKER_CONFIRM = (
    "It starts, picks the modules asked of, runs in, or keys the report of, the interpreter that "
    + "confirms where a worker would import a module (``loaded_source._confirm``), which imports "
    + "through the shared overlay given every change the run's earlier writes make, as they "
    + "leave each path (``view_finder.overlay_records``), and reads the disk where no record "
    + "covers a path. Its startup, which it runs itself (``restored_load.run_site``), finds each "
    + "module, checks each path, lists each site directory and reads each ``.pth`` file through "
    + "that overlay too, but the venv's ``pyvenv.cfg``, which only a write to Pivot's own venv "
    + "reaches; a module startup imported keeps that origin, as in a worker. A kept report is "
    + "reused only under the same changes and the place this process "
    + "finds the module through the same foresight (``find_worker_spec(name, foresee)``), while "
    + "every read that interpreter observed answers the same (``fingerprint.import_read``) and at "
    + "the same generation of the run's writes (``run_writes.disk_writes``). A file that code it "
    + "runs reads itself, outside the import system, is read as the disk stands before the run: a "
    + "listed difference (``docs/concepts/caching.md``)."
)
CONFIRM_PROCESS = (
    "It runs only in the interpreter that confirms where a worker imports a module "
    + "(``loaded_source._confirm``), once that interpreter's overlay of every change the run's "
    + "earlier writes make is installed, and starts there a process that imports one package "
    + "apart through it: a copy of that interpreter forked with the overlay "
    + "(``origin_processes.forked``), or a new interpreter started as it was and given the same "
    + "changes and search path on its standard input (``origin_processes.spawned``). Its claim is "
    + "where it runs: called in any other process, a view given included, it starts a process "
    + "that reads the disk as it stands, so each caller answers for that place."
)
START_REFUSAL = (
    "It gives no foresight (None, which its holder reads as the disk) only to the run's start, "
    + "whose steps read the disk itself (``_Planning.writes``), and to a decision plan that keeps "
    + "a refusal of the run's start (``_Planning.refusal``), which the walk gives every stage of "
    + "the order as its decision: a read through that None decides no stage."
)
SPELLED_OUTSIDE = (
    "It reads only the project root's resolution, and the resolution of each ancestor of a path "
    + "that lies outside the project by its spelling, to place such a path where it lands (a path "
    + "typed under a link to the project root): a path under the root by its spelling, as each "
    + "path the walk makes is (``project.normalize_path``), is placed with no read."
)
WALK_START = (
    "It makes the state a walk, or the run's start, begins from before any write of the run, "
    + "which a prediction names explicitly as empty: the walk's model of the run's downloads "
    + "(``cache.Published``, given the walk's reads of the remote), its view where its inputs give "
    + "no foresight (``Foreseen.empty()``, the workspace as the run's start finds it), the start's "
    + "stores and the configured cache its tracked files' restore links from "
    + "(``_Planning.foreseen``, ``tracked_published``), or the stores and view of a walk not yet "
    + "run (``no_walk``, the first result a walk fills) or of a run whose start refuses, which "
    + "writes nothing (``find_orphaned_lock_files``); each reads the cache and the workspace as "
    + "the run finds them before its first write."
)
LOCK_PROBE = (
    "It reads only whether another process holds a lock, and makes nothing. "
    + "``artifact_lock.exclusive_try`` opens the inode its caller found where the open of the "
    + "lock reaches it on the disk through the view (``View.landing``, in "
    + "``cache._sweep_lock_free``), with ``os.O_RDWR | os.O_NONBLOCK``, or ``os.O_RDONLY | "
    + "os.O_NONBLOCK`` where this user cannot write it, never a flag that makes or changes a file "
    + "(``test_a_probe_of_a_lock_opens_it_with_no_flag_that_writes_or_makes``), and tries the "
    + "run's own exclusive lock without waiting, letting it go at once (``artifact_lock"
    + ".try_flock``): which process holds a lock is no content of a path. ``CHECKS`` pins the "
    + "caller's ``view.landing`` and ``view.untouched``."
)
NO_CACHE = (
    "It makes what the run's downloads publish for no cache (``cache.Published(None)``): "
    + "``ownership.stage_members`` makes it only where its caller gives no claims, and so no "
    + "cache directory, which it then takes as None (``test_the_model_of_no_cache_names_none``): "
    + "a model of no cache holds no object and names no path, so no read through it reaches a "
    + "cache."
)
REMOTE_STATE = (
    "It reads, for a report ``pivot status`` gives beside its prediction, what the command it "
    + "reports on reads, as it stands now: the commit an import's source ref names on its remote "
    + "(``import_artifact.check_for_update``, as ``pivot update`` asks the repository), or the "
    + "objects the local cache holds, which ``pivot push`` and ``pivot pull`` set against the "
    + "remote's (``transfer.get_local_cache_hashes``). No stage's decision reads it, and no write "
    + "of a run comes before the update, push or pull it reports."
)
TERMINAL = (
    "It opens the process's terminal to read a credential prompt's code (``remote.terminal``), "
    + "giving the opener the terminal's path, as written in the opener's call (``_open``, "
    + "``TERMINAL_PATH``): ``/dev/tty``, as ``getpass`` opens it, or, where that does not open "
    + "and stdin is a terminal, that terminal by the name the kernel gives it (``os.ttyname``), "
    + "or no path where the kernel gives it none, which opens nothing; never a workspace or "
    + "cache path, and no write of a run lands on a terminal device. A prediction and its run "
    + "read the code the same way, so the same keys give each the same answer for a remote row."
)
TERMINAL_PATH = (
    "It opens the path its caller gives for reading and writing, as ``getpass`` opens "
    + "``/dev/tty`` (``remote.terminal._open``). It reads no workspace or cache path only where "
    + "its caller gives it a terminal's, so each call is a read in its caller, listed there by "
    + "its text, the path as written included (``TERMINAL``)."
)

UNDECLARED = (
    "It asks what stands now of what a stage's result used and no stage declares as an output "
    + "(``undeclared.Asker``), where a prediction foresees no write of the run. Where the run "
    + "writes there all the same (a tracked file it restores, an output no stage makes any more, "
    + "a stage's write beside its outputs), the run asks after that write and a prediction "
    + "before it, an accepted difference (``docs/design/decisions.md``)."
)
USED_RECORDS = (
    "It reads what the runs that made a stage's result used without declaring it "
    + "(``used_records.read``, under the cache's ``used/``), of the result its lock names, whose "
    + "key holds the stage's outputs (``used_records.result_key``), so no other stage's run makes "
    + "it. A write of the run lands there only where a stage's run keeps the record of the result "
    + "it made, after that stage's decision, and where the run's read of a remote row adds the "
    + "records the row brings (``run_cache._keep_uses``), which a prediction takes from the "
    + "row itself (``Observer.brought``): no earlier write of the run changes what a decision "
    + "reads there."
)

REASONS: tuple[str, ...] = (
    NOT_PREDICTED,
    CACHE_OBJECTS,
    CACHE_TREES,
    START,
    CONTROL_PATHS,
    PAST_VIEW,
    WALK_START,
    LOCK_PROBE,
    NO_CACHE,
    VIEW_HELPER,
    FORESIGHT_GIVEN,
    ROWS_UNFORESEEN,
    RECORD_END,
    FLOCK_SUPPORT,
    VIEW,
    NAMED_READ,
    KERNEL,
    SAME_FILE,
    PVT_SIDECAR,
    NOTICE,
    SPELLED_OUTSIDE,
    LOADED_SOURCE,
    LIBRARY_CODE,
    CODE_FILE_NAME,
    THIRD_PARTY_FINDER,
    NATIVE_ARCHIVE,
    MEMORY_FILE,
    VIEW_CALLABLE,
    PROBE_DISK,
    INTERPRETER,
    INTERPRETER_INSTALL,
    PATCH_KEPT,
    RESTORED_TABLE,
    MANIFEST_ROW,
    FINGERPRINT_SCOPE,
    DISK_FINGERPRINT,
    DISK_IDENTITY,
    DISK_DEFAULT,
    WORKER_CONFIRM,
    CONFIRM_PROCESS,
    START_REFUSAL,
    REMOTE_STATE,
    TERMINAL,
    TERMINAL_PATH,
    UNDECLARED,
    USED_RECORDS,
)
"""Each reason a function may make reads outside the view for. A reason answers for the reads
a prediction makes in the function: those of a workspace path, or, where it reads none, the
paths it reads."""

CALLER_REASONS = frozenset(
    {
        NOT_PREDICTED,
        START,
        PAST_VIEW,
        VIEW_HELPER,
        RECORD_END,
        PVT_SIDECAR,
        DISK_DEFAULT,
        WORKER_CONFIRM,
        CONFIRM_PROCESS,
        LOCK_PROBE,
        TERMINAL_PATH,
    }
)
"""The reasons whose claim holds only where the function is called: no prediction calls it, it
runs at the start, the record's end or in the interpreter that confirms a worker's imports, a
read through the view in its caller came first, its caller gives what it reads by in place of
the disk, its caller gives that interpreter the changes its view records, or its caller gives
the terminal's path it opens. A call of a function listed with one, or of a function of a
module outside ``MODULES`` that reads, that passes it no view, is a read outside the view in
the caller too (``decide_path_scan.readers``). A reason is prose, so a reader classes it here
and in the sets below; the caller reason test keeps them one partition."""

CHECKED_REASONS = frozenset(
    {
        PAST_VIEW,
        PVT_SIDECAR,
        CACHE_OBJECTS,
        VIEW,
        FLOCK_SUPPORT,
        LOCK_PROBE,
        VIEW_HELPER,
        NATIVE_ARCHIVE,
    }
)
"""The reasons whose claim rests on what the view or the run's downloads answer: a read through
the view found an entry standing (``PAST_VIEW``, ``PVT_SIDECAR``) or resolved a path to the
disk, what the run's downloads publish (``cache.Published``) holds a cache object, the view
itself reads the disk only where its record of those writes holds nothing for the path (the
overlay's backend asking its records first), or the view resolved the path a probe of
``flock()`` opens and found it standing, or found where an open of a lock lands on the disk
(``LOCK_PROBE``). Classed by hand as ``CALLER_REASONS`` is; ``CHECKS`` holds what each asks."""

CALLER_CHECKS = CHECKED_REASONS & CALLER_REASONS
"""The reasons of ``CALLER_REASONS`` whose claim rests on a check each caller makes, read from
the two lists above (those whose claim also rests on what the view answers): a read through the
view in the caller found the entry standing (``PAST_VIEW``, ``PVT_SIDECAR``), the caller gives a
path the view resolved to the disk (``VIEW_HELPER``), or the inode the view found an open of the
lock lands on (``LOCK_PROBE``). A call that gives such a reader the view passes as a read
through the view, so the guard pins each such caller outside a view's own code in ``CHECKS``,
the call among what it asks (``decide_path_scan.read_contexts``' ``checked``): a new caller, or
a new call in one, fails until its checks are read again."""

PLACE_REASONS = frozenset({NOT_PREDICTED, START, RECORD_END, CONFIRM_PROCESS})
"""The reasons of ``CALLER_REASONS`` whose claim is where the function runs: no prediction calls
it, it runs at the start, at the record's end, or in the interpreter that confirms a worker's
imports. A view its caller gives it answers for none of them, so such a call is a read in the
caller still (``decide_path_scan.ReadContext.unanswered``), which answers for it. With
``CALLER_CHECKS`` and the reasons a caller answers for by what it gives (``DISK_DEFAULT``'s
parameter, ``WORKER_CONFIRM``'s changes, ``TERMINAL_PATH``'s path), they are every caller reason
(``test_each_caller_reason_rests_on_a_check_a_place_or_what_the_caller_gives``)."""

OUTSIDE: dict[str, dict[str, dict[str, str]]] = {
    "storage/stage_files.py": {
        "lock_output_paths": {"project_root.resolve()": CONTROL_PATHS},
        "restore_outputs_to_hashes": {
            "store.restore_problem(ref, expected_hash, members=members, claims=claims, foreseen=foreseen, published=published)": PAST_VIEW
        },
    },
    "storage/store.py": {
        "WorkspaceStore.__init__": {
            "cache_dir.resolve()": CONTROL_PATHS,
            "project_root.resolve()": CONTROL_PATHS,
        },
        "WorkspaceStore._write_target": {
            "cache.Published(self._cache_dir) in self._output_target(self._resolve_output_path(ref), ref.identity.producer, claims, returned, cache.Published(self._cache_dir), disk.DISK)": NOT_PREDICTED,
            "disk.DISK in self._output_target(self._resolve_output_path(ref), ref.identity.producer, claims, returned, cache.Published(self._cache_dir), disk.DISK)": NOT_PREDICTED,
        },
        "WorkspaceStore.exists": {"path.exists()": NOT_PREDICTED},
        "WorkspaceStore.restore_problem": {
            "cache.restore_problem(checked.path, output_hash, self._cache_dir, foreseen, published=published, members=checked.members, checkout_modes=self._checkout_modes, before_swap=functools.partial(ownership.refuse_swap, self._project_root, checked.target), stale_cleanup=stale_cleanup)": PAST_VIEW
        },
        "WorkspaceStore.refuse_output_replacement_at_write": {
            "self._write_target(ref, claims, returned)": NOT_PREDICTED
        },
        "WorkspaceStore.refuse_output_replacements": {
            "cache.Published(self._cache_dir) in ownership.refuse_output_replacements(self._project_root, replacements, lambda path: ownership.stage_members(path, claims, returned=written.get(path)), published=cache.Published(self._cache_dir), view=disk.DISK)": NOT_PREDICTED,
            "disk.DISK in ownership.refuse_output_replacements(self._project_root, replacements, lambda path: ownership.stage_members(path, claims, returned=written.get(path)), published=cache.Published(self._cache_dir), view=disk.DISK)": NOT_PREDICTED,
        },
        "WorkspaceStore.input_member_filter": {
            "self._ignore_filter.member_filter(os.path.normpath(self._input_binding(identity)))": NOT_PREDICTED
        },
    },
    "explain.py": {
        "<module>": {
            "disk.DISK in TrackedFiles(allow_missing=False, files=None, trie=None, start=disk.DISK)": NOT_PREDICTED
        },
        "read_locks": {
            "stage_lock.read(cache_dir=cache_dir, foresee=None)": NOT_PREDICTED,
            "stage_lock.read(cache_dir=cache_dir, foresee=None) #2": NOT_PREDICTED,
        },
    },
    "storage/ownership.py": {
        "_cached_listing": {
            "disk.DISK in listing.read(None, output_hash, files_dir, view=disk.DISK, published=published)": CACHE_OBJECTS
        },
        "_metadata_controls": {
            "(root / '.pivot').resolve()": CONTROL_PATHS,
            "control.resolve()": CONTROL_PATHS,
            "state_root.resolve()": CONTROL_PATHS,
            "resolution.resolution(control, None, whole=True, walked=met)": CONTROL_PATHS,
        },
        "_same_location": {
            "path_a.exists()": NOT_PREDICTED,
            "path_a.samefile(path_b)": NOT_PREDICTED,
            "path_b.exists()": NOT_PREDICTED,
        },
        "control_path_refusal": {"naming.store_layout(cache_root)": CONTROL_PATHS},
        "find_declared_overlap": {
            "_same_location(resolved, out_resolved)": NOT_PREDICTED,
            "path.resolve()": NOT_PREDICTED,
            "paths_overlap(resolved, out_resolved)": NOT_PREDICTED,
        },
        "paths_overlap": {"_same_location(path_a, path_b)": NOT_PREDICTED},
        "stage_members": {
            "cache.Published(cache_dir) in published = claims['published'] if claims is not None else cache.Published(cache_dir)": NO_CACHE
        },
        "read_stage_claims": {
            "cache.Published(cache_dir) in stage_claims(project_root, locked, _no_commit_record(stage_name, state_dir), cache_dir=cache_dir, recorder=recorder, listing_readers=listing_readers, published=cache.Published(cache_dir), view=disk.DISK)": NOT_PREDICTED,
            "disk.DISK in stage_claims(project_root, locked, _no_commit_record(stage_name, state_dir), cache_dir=cache_dir, recorder=recorder, listing_readers=listing_readers, published=cache.Published(cache_dir), view=disk.DISK)": NOT_PREDICTED,
        },
        "record_restored": {
            "cache.Published(cache_dir) in member_hashes(output_path, restored, members=members, cache_dir=cache_dir, published=cache.Published(cache_dir))": NOT_PREDICTED
        },
    },
    "orphans.py": {
        "current_keys": {
            "cache.Published(cache_dir) in expansion.read_keys(source, producer, expansion.stage_lock(producer, default_state_dir).read(cache_dir=cache_dir, foresee=None), default_state_dir=default_state_dir, cache_dir=cache_dir, published=cache.Published(cache_dir), view=disk.DISK)": NOT_PREDICTED,
            "expansion.stage_lock(producer, default_state_dir).read(cache_dir=cache_dir, foresee=None)": NOT_PREDICTED,
            "disk.DISK in expansion.read_keys(source, producer, expansion.stage_lock(producer, default_state_dir).read(cache_dir=cache_dir, foresee=None), default_state_dir=default_state_dir, cache_dir=cache_dir, published=cache.Published(cache_dir), view=disk.DISK)": NOT_PREDICTED,
        },
    },
    "storage/cache.py": {
        "Published.file_bytes": {
            "workspace_mod.read_bytes(disk.DISK, path, None)": CACHE_OBJECTS,
            "disk.DISK in workspace_mod.read_bytes(disk.DISK, path, None)": CACHE_OBJECTS,
        },
        "Published.file_size": {"disk.DISK in disk.DISK.stat(path)": CACHE_OBJECTS},
        "_cache_object_isexec": {"cache_path.stat()": NOT_PREDICTED},
        "_cleanup_problem": {"restore_staging_path(path, token)": PAST_VIEW},
        "_checkout_problem": {
            "disk.DISK in disk.DISK.open_regular(checkout.target)": CACHE_OBJECTS,
            "disk.DISK in disk.DISK.stat(checkout.target)": CACHE_OBJECTS,
        },
        "_checkouts_problem": {
            "disk.DISK in disk.DISK.realpath(checkout.target)": CACHE_OBJECTS,
            "disk.DISK in disk.DISK.realpath(complete)": CACHE_OBJECTS,
        },
        "_directory_restore_mismatch": {
            "entry.is_dir(follow_symlinks=False)": NOT_PREDICTED,
            "hash_file(member)": NOT_PREDICTED,
            "member.stat()": NOT_PREDICTED,
            "os.scandir(pending.pop())": NOT_PREDICTED,
        },
        "_empty_dir_path": {"root.resolve()": NOT_PREDICTED, "target.resolve()": NOT_PREDICTED},
        "_ensure_tree_complete": {
            "hash_directory(cache_dir_path, view=disk.DISK, cache_dir=cache_dir, published=None)": CACHE_TREES,
            "disk.DISK in hash_directory(cache_dir_path, view=disk.DISK, cache_dir=cache_dir, published=None)": CACHE_TREES,
        },
        "_fstat_staged": {"os.open(path, os.O_RDONLY)": NOT_PREDICTED},
        "_get_lock_path": {"_restore_target_token(target_path)": NOT_PREDICTED},
        "_get_symlink_cache_hash": {
            "path.is_symlink()": NOT_PREDICTED,
            "disk.DISK in _symlink_cache_key(path, cache_root, disk.DISK)": NOT_PREDICTED,
            "disk.DISK in _symlink_cache_key(path, other_root, disk.DISK)": NOT_PREDICTED,
        },
        "_hardlink_problem": {
            "disk.DISK in _nearest_existing(checkout.target, disk.DISK)": CACHE_OBJECTS,
            "disk.DISK in disk.DISK.access(checkout.target, os.R_OK | os.W_OK)": CACHE_OBJECTS,
            "disk.DISK in disk.DISK.stat(source)": CACHE_OBJECTS,
        },
        "_hash_at": {"hash_file(pathlib.Path(path))": CACHE_OBJECTS},
        "_holds": {
            "hash_file(pathlib.Path(path))": CACHE_OBJECTS,
            "disk.DISK in disk.DISK.look(path)": CACHE_OBJECTS,
            "disk.DISK in disk.DISK.stat(pathlib.Path(path))": CACHE_OBJECTS,
        },
        "_is_stored": {
            "disk.DISK in disk.DISK.look(f'{os.fspath(cache_dir)}/{file_hash[:2]}/{file_hash[2:]}')": CACHE_OBJECTS
        },
        "_takes_a_download": {"disk.DISK in disk.DISK.lexists(cache_path)": CACHE_OBJECTS},
        "is_damaged_object": {"disk.DISK in disk.DISK.look(cache_path)": CACHE_OBJECTS},
        "_is_cache_object_path": {"disk.DISK in disk.DISK.lstat(path)": CACHE_OBJECTS},
        "_links_to_object": {
            "cache_path.resolve()": NOT_PREDICTED,
            "link.resolve()": NOT_PREDICTED,
            "os.readlink(link)": NOT_PREDICTED,
            "disk.DISK in _is_real_object_path(real, disk.DISK)": NOT_PREDICTED,
        },
        "_listed_tree_path": {"target.resolve()": CACHE_TREES},
        "_object_realpath": {
            "disk.DISK in _is_real_object_path(real, disk.DISK)": CACHE_OBJECTS,
            "disk.DISK in disk.DISK.realpath(cache_path)": CACHE_OBJECTS,
        },
        "_opens_object": {"disk.DISK in disk.DISK.stat(cache_path)": CACHE_OBJECTS},
        "_protected_hardlinks": {
            "pathlib.Path('/proc/sys/fs/protected_hardlinks').read_text()": KERNEL
        },
        "_read_tree_marker": {"_tree_layout_marker(cache_dir_path).read_bytes()": CACHE_TREES},
        "_refuse_unstored_special_files": {
            "entry.is_dir(follow_symlinks=False)": NOT_PREDICTED,
            "entry.is_file(follow_symlinks=False)": NOT_PREDICTED,
            "entry.is_symlink()": NOT_PREDICTED,
            "entry.stat(follow_symlinks=False)": NOT_PREDICTED,
            "os.scandir(pending.pop())": NOT_PREDICTED,
        },
        "_restore_target_token": {
            "disk.DISK in _target_token(target_path, disk.DISK)": NOT_PREDICTED
        },
        "_scan_entries.<locals>._walk": {
            "entry.is_dir()": CACHE_TREES,
            "entry.is_file()": CACHE_TREES,
            "entry.is_symlink()": CACHE_TREES,
            "os.scandir(directory)": CACHE_TREES,
        },
        "_sweep_lock_free": {"artifact_lock.exclusive_try(landing)": LOCK_PROBE},
        "_tree_file_holds": {"hash_file(path)": CACHE_TREES},
        "_tree_file_stats": {"(tree / entry['relpath']).stat()": CACHE_TREES},
        "_tree_matches": {
            "cache_dir_path.resolve()": CACHE_TREES,
            "os.lstat(tree_file)": CACHE_TREES,
        },
        "_tree_object_mode": {"os.lstat(cache_object)": NOT_PREDICTED},
        "allow_links_from": {"os.path.realpath(root)": NOT_PREDICTED},
        "cached_listing": {
            "disk.DISK in listing.read(None, record, cache_dir, view=disk.DISK, published=published, recorded_by=recorded_by)": CACHE_OBJECTS,
            "disk.DISK in listing.read(None, record, other_files_dir, view=disk.DISK, published=published, recorded_by=recorded_by)": CACHE_OBJECTS,
        },
        "hash_file": {
            "disk.DISK in hash_file_through(path, state_db, view=disk.DISK, pending=pending)": PAST_VIEW
        },
        "known_file_hashes": {
            "os.stat(file_path)": NOT_PREDICTED,
            "disk.DISK in _is_same_file(file_stat, f'{objects}/{file_hash[:2]}/{file_hash[2:]}', disk.DISK)": NOT_PREDICTED,
        },
        "link_refusal": {"disk.DISK in disk.DISK.realpath(target)": CACHE_OBJECTS},
        "links_refused": {"disk.DISK in disk.DISK.realpath(target)": CACHE_OBJECTS},
        "resolve_cache_root": {"os.path.realpath(cache_dir)": CONTROL_PATHS},
        "restore_problem": {
            "_cleanup_problem(path, output_hash, before_swap, foreseen)": PAST_VIEW
        },
        "restore_staging_path": {"_restore_target_token(path)": NOT_PREDICTED},
        "restore_preflight_problem": {
            "disk.DISK in disk.DISK.access(cache_path, os.R_OK)": CACHE_OBJECTS
        },
        "stat_in_place": {"path.stat()": NOT_PREDICTED},
        "unregistered_roots": {"os.path.realpath(root)": CONTROL_PATHS},
        "validate_restore_members": {
            "_empty_dir_path(path, relpath)": NOT_PREDICTED,
            "file_path.parent.resolve()": NOT_PREDICTED,
            "path.resolve()": NOT_PREDICTED,
        },
    },
    "storage/lock.py": {
        "RecordedDirectory.read_listing": {
            "listing.read(listing.output_listing_path(self.stages_dir, self.record.identity), self.record.output_hash, cache_dir, view=disk.DISK, on_stale=listing.OnStale.QUIET, published=None)": START,
            "disk.DISK in listing.read(listing.output_listing_path(self.stages_dir, self.record.identity), self.record.output_hash, cache_dir, view=disk.DISK, on_stale=listing.OnStale.QUIET, published=None)": START,
        },
        "StageLock._load": {
            "disk.DISK in keep = warn and published is None and (view is disk.DISK)": DISK_IDENTITY,
        },
        "_current_held": {"os.stat(data_file)": CONTROL_PATHS},
        "_directory_records": {
            "_LockFile(choice.stages_dir, stage_name, identity, disk.DISK, None)": START,
            "disk.DISK in _lock_identity(choice.path, disk.DISK)": START,
            "disk.DISK in _LockFile(choice.stages_dir, stage_name, identity, disk.DISK, None)": START,
        },
        "_find_stale_locks": {
            "os.walk(other_stages_dir)": RECORD_END,
            "disk.DISK in _lock_identity(primary_path, disk.DISK)": RECORD_END,
            "disk.DISK in _lock_identity(other_path, disk.DISK)": RECORD_END,
            "_LockFile(stages_dir, stage_name, primary_identity, disk.DISK, None)": RECORD_END,
            "_LockFile(other_stages_dir, stage_name, other_identity, disk.DISK, None)": RECORD_END,
            "disk.DISK in _LockFile(stages_dir, stage_name, primary_identity, disk.DISK, None)": RECORD_END,
            "disk.DISK in _LockFile(other_stages_dir, stage_name, other_identity, disk.DISK, None)": RECORD_END,
        },
        "_hashed_directory": {
            "listing.read_bytes(None, record, cache_dir, view=disk.DISK, recorded_by=recorded_by)": NOT_PREDICTED,
            "listing.read_bytes(target, record, cache_dir, view=disk.DISK, recorded_by=recorded_by)": NOT_PREDICTED,
            "disk.DISK in listing.read_bytes(None, record, cache_dir, view=disk.DISK, recorded_by=recorded_by)": NOT_PREDICTED,
            "disk.DISK in listing.read_bytes(target, record, cache_dir, view=disk.DISK, recorded_by=recorded_by)": NOT_PREDICTED,
            "listing.read_bytes_if_matching(path, record, cache_dir, view=disk.DISK, recorded_by=recorded_by)": NOT_PREDICTED,
            "disk.DISK in listing.read_bytes_if_matching(path, record, cache_dir, view=disk.DISK, recorded_by=recorded_by)": NOT_PREDICTED,
        },
        "_held_database": {
            "os.path.isdir(os.path.join(key, 'state.lmdb'))": CONTROL_PATHS,
            "os.stat(data_file)": CONTROL_PATHS,
        },
        "_order_with": {
            "os.path.realpath(other_state_dir)": CONTROL_PATHS,
            "os.path.realpath(primary_state_dir)": CONTROL_PATHS,
            "os.path.realpath(written)": CONTROL_PATHS,
        },
        "_ordering_databases": {"(state_dir / 'state.lmdb').is_dir()": CONTROL_PATHS},
        "recorded_directories": {
            "_choose_stage_lock(stages_dir, stage_name, other_dir, disk.DISK, None)": START,
            "_directory_records(stage_name, choice, kept)": START,
            "disk.DISK in _choose_stage_lock(stages_dir, stage_name, other_dir, disk.DISK, None)": START,
            "disk.DISK in stage_lock_files(other_dir, disk.DISK)": START,
            "disk.DISK in stage_lock_files(stages_dir, disk.DISK)": START,
        },
        "stages_rel_path": {
            "(state_dir / 'stages').resolve()": NOT_PREDICTED,
            "root.resolve()": NOT_PREDICTED,
        },
        "_end_lock_ordering": {"_find_stale_locks": RECORD_END},
        "<module>": {"_end_lock_ordering": RECORD_END},
    },
    "storage/artifact_lock.py": {
        "exclusive_try": {
            "os.open(landing, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)": LOCK_PROBE,
            "os.open(landing, os.O_RDWR | os.O_NONBLOCK | os.O_CLOEXEC)": LOCK_PROBE,
        },
        "flock_refused": {
            "entry.is_file(follow_symlinks=False)": FLOCK_SUPPORT,
            "os.open(candidate, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)": FLOCK_SUPPORT,
            "os.open(landing, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW)": FLOCK_SUPPORT,
            "os.scandir(directory)": FLOCK_SUPPORT,
        },
    },
    "storage/removal.py": {
        "is_real_dir": {"os.lstat(path)": NOT_PREDICTED},
    },
    "storage/run_writes.py": {
        "_entry": {"os.path.realpath(directory)": NOT_PREDICTED},
    },
    "executor/settle.py": {
        "StepWrites.restore": {
            "stage_files.restore_outputs_to_hashes(store, outs, output_hashes, state_db, listing_lock=listing_lock, restore=False, claims=claims, published=self.published, through=self.foresight.restores)": FORESIGHT_GIVEN
        },
        "_RemoteRows._fetch": {
            # the run's settle of a stage's rows; a prediction's walk reads them through _WalkRows
            "run_cache.fetch_row(storage, stage.name, run_key, stage.outs, self._objects_root, stop=self._stop)": NOT_PREDICTED
        },
    },
    "expansion.py": {
        "expand_current": {
            "cache.Published(cache_dir) in source_keys(source, pipeline.get_stage(producer), locks[producer], default_state_dir=default_state_dir, cache_dir=cache_dir, published=cache.Published(cache_dir), resolved=resolved, workspace=None, view=disk.DISK)": START,
            "disk.DISK in source_keys(source, pipeline.get_stage(producer), locks[producer], default_state_dir=default_state_dir, cache_dir=cache_dir, published=cache.Published(cache_dir), resolved=resolved, workspace=None, view=disk.DISK)": START,
        },
    },
    "executor/tracked_restore.py": {
        "check_tracked": {
            "foresee_restore(path, source.hash, source.members, cache_dir, checkout_modes, foreseen=foreseen, published=published, project_root=project_root)": START,
        },
        "foresee_restore": {
            "cache.restore_problem(path, record, cache_dir, trial, published=published, members=members, checkout_modes=checkout_modes, before_swap=functools.partial(ownership.refuse_swap, project_root, target), held_only=True)": START
        },
    },
    "executor/core.py": {
        "_cleanup_worker_pool": {"create_fresh_executor(1, idle_timeout_s=None)": NOT_PREDICTED},
        "create_manager": {"managers.SyncManager(ctx=mp.get_context('spawn'))": NOT_PREDICTED},
        "_ensure_cleanup_registered": {"_cleanup_worker_pool": NOT_PREDICTED},
        "create_executor": {
            "_get_executor(max_workers, idle_timeout_s=idle_timeout_s)": NOT_PREDICTED
        },
        "create_fresh_executor": {
            "_get_executor(max_workers, idle_timeout_s=idle_timeout_s, kill_workers=True)": NOT_PREDICTED
        },
        "restart_workers": {
            "create_fresh_executor(max_workers, idle_timeout_s=idle_timeout_s)": NOT_PREDICTED
        },
        "_get_executor": {
            "_ensure_cleanup_registered()": NOT_PREDICTED,
            "undeclared.watch()": NOT_PREDICTED,
            "loky.get_reusable_executor(max_workers=_reusable_worker_target(max_workers, kill_workers=kill_workers, requested_kwargs=requested_kwargs), timeout=idle_timeout_s, kill_workers=kill_workers, reuse=False if kill_workers else 'auto', job_reducers=_JOB_REDUCERS, context=_WORKER_CONTEXT, initializer=_init_worker, initargs=typing.cast('tuple[object, ...]', requested_kwargs['initargs']))": NOT_PREDICTED,
        },
        "_planned_restores": {
            "tracked_restore.check_tracked(pathlib.Path(path), tracked_files[path], cache_root, checkout_modes, foreseen=foreseen, published=published, project_root=project_root, tolerate_failed=tolerate_failed_restore)": START,
            "workspace.Foreseen.empty() in cache.ForeseenRestores(links_refused, workspace.Foreseen.empty(), state_dir)": WALK_START,
            "workspace.Foreseen.with_bits(foreseen.workspace.bits()) in view = workspace.Foreseen.with_bits(foreseen.workspace.bits())": WALK_START,
        },
        "verify_tracked_files": {
            "_planned_restores(tracked_files, missing, project_root=project_root, state_dir=state_dir, tolerate_failed_restore=tolerate, links_refused=links_refused, published=published)": START,
            "track.discover_pvt_files(project_root, skip=skip, view=view, published=published)": START,
            "disk.DISK in left: state_dir_mod.View = disk.DISK": NOT_PREDICTED,
            "workspace.Foreseen.empty() in left = workspace.Foreseen.empty()": WALK_START,
        },
        "start_resource_trackers": {
            "loky.backend.resource_tracker.ensure_running()": NOT_PREDICTED,
            "multiprocessing.resource_tracker.ensure_running()": NOT_PREDICTED,
        },
    },
    "storage/listing.py": {
        "_read_cached": {
            "disk.DISK in _unreadable_reason(cached, e, disk.DISK)": CACHE_OBJECTS,
            "workspace.read_bytes(disk.DISK, cached, None)": CACHE_OBJECTS,
            "disk.DISK in workspace.read_bytes(disk.DISK, cached, None)": CACHE_OBJECTS,
        },
        "_holds": {
            "workspace.read_bytes(disk.DISK, existing_path, None)": CACHE_OBJECTS,
            "disk.DISK in workspace.read_bytes(disk.DISK, existing_path, None)": CACHE_OBJECTS,
        },
        "read_bytes": {
            "_read_located(committed, record, cache_dir, view=view, on_stale=on_stale, recorded_by=recorded_by, published=None)": NOT_PREDICTED
        },
        "read_bytes_if_matching": {
            "_resolve(found, committed, record, cache_dir, on_stale=OnStale.WARN, recorded_by=recorded_by, published=None)": NOT_PREDICTED,
            "workspace.read_bytes(view, committed, None)": NOT_PREDICTED,
        },
        "read_found": {
            "_resolve(found, source, record, cache_dir, on_stale=OnStale.WARN, recorded_by=recorded_by, commit=commit, published=None)": NOT_PREDICTED
        },
    },
    "storage/state.py": {
        "StateDB._check_capacity_warning": {"self._env.stat()": CONTROL_PATHS},
        "StateDB._write_transaction": {"self._write_lock_path.open('a+b')": CONTROL_PATHS},
        "_env_identity": {
            "(lmdb_path / 'data.mdb').stat()": CONTROL_PATHS,
            "(lmdb_path / 'lock.mdb').stat()": CONTROL_PATHS,
        },
        "_lmdb_path": {"(state_dir / 'state.lmdb').resolve()": CONTROL_PATHS},
        "_names_inode": {"os.stat(path)": SAME_FILE},
        "_open_env": {
            "(lmdb_path / 'data.mdb').is_file()": CONTROL_PATHS,
            "lmdb.open(str(lmdb_path), map_size=_MAP_SIZE, max_spare_txns=0)": CONTROL_PATHS,
            "lmdb.open(str(lmdb_path), map_size=_MAP_SIZE, max_spare_txns=0, readonly=True)": CONTROL_PATHS,
            "disk.DISK in _write_refusal(lmdb_path, disk.DISK)": CONTROL_PATHS,
        },
        "has_database": {"os.path.exists(os.path.join(state_dir, 'state.lmdb'))": CONTROL_PATHS},
        "open_readonly": {
            "(state_dir / 'state.lmdb').exists()": CONTROL_PATHS,
            "os.statvfs(lmdb_path)": CONTROL_PATHS,
        },
        "database_refusal": {
            "disk.DISK in write_lock_refused(_lmdb_path(state_dir) / _WRITE_LOCK, disk.DISK, named=True)": CONTROL_PATHS
        },
    },
    "state_dir.py": {
        "_has_runtime_state": {"state_dir.iterdir()": NOT_PREDICTED},
        "_nearest_existing": {"os.path.lexists(entry)": CONTROL_PATHS},
        "_ran_in_052": {
            "effective_access(state_dir / entry, os.W_OK | os.X_OK)": CONTROL_PATHS,
            "os.path.isdir(state_dir / entry)": CONTROL_PATHS,
        },
        "_refuse_dangling_component": {
            "current.exists()": NOT_PREDICTED,
            "current.is_symlink()": NOT_PREDICTED,
            "os.path.realpath(current)": NOT_PREDICTED,
        },
        "create_gitignore_if_absent": {
            "os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 438)": CONTROL_PATHS
        },
        "database_creation_problem": {"os.path.lexists(data)": CONTROL_PATHS},
        "database_write_problem": {
            "effective_access(path, needs)": CONTROL_PATHS,
            "os.path.lexists(data)": CONTROL_PATHS,
            "os.path.lexists(lock_path)": CONTROL_PATHS,
        },
        "effective_access": {"os.access(path, mode, effective_ids=_EFFECTIVE_IDS)": NAMED_READ},
        "ensure_state_dir": {
            "(root / '.pivot').is_dir()": CONTROL_PATHS,
            "os.path.isdir(state_dir)": CONTROL_PATHS,
        },
        "nearest_entry_problem": {
            "effective_access(candidate, os.W_OK | os.X_OK)": CONTROL_PATHS,
            "os.path.isdir(candidate)": CONTROL_PATHS,
            "os.path.lexists(candidate)": CONTROL_PATHS,
        },
        "report_legacy_state_dir": {
            "os.path.isdir(source)": CONTROL_PATHS,
            "os.path.isdir(state_dir)": CONTROL_PATHS,
            "os.path.lexists(destination)": CONTROL_PATHS,
        },
        "resolve_state_dir_value": {"os.path.realpath(root / value)": CONTROL_PATHS},
        "transition_local_state_dir": {"_has_runtime_state(old_state_dir)": NOT_PREDICTED},
        "validate_state_dir_target": {"_refuse_dangling_component(root, value)": NOT_PREDICTED},
        "writable": {
            "effective_access(directory, os.W_OK | os.X_OK)": VIEW_HELPER,
            "effective_access(directory, os.X_OK)": VIEW_HELPER,
        },
    },
    "remote/terminal.py": {
        "_at_stdin": {"_open(os.ttyname(stdin))": TERMINAL, "_open(None)": TERMINAL},
        "_open": {"os.open(path, os.O_RDWR | os.O_NOCTTY)": TERMINAL_PATH},
        "_opened": {"_open('/dev/tty')": TERMINAL},
        "read_code_at_stdin": {"_open('/dev/tty')": TERMINAL},
    },
    "remote/run_cache.py": {
        "_fetch_row": {
            "cache.Published(cache_dir) in published = cache.Published(cache_dir)": NOT_PREDICTED,
            "_keep_uses(hit, cache_dir)": NOT_PREDICTED,
        },
        "fetch_hit": {"_keep_uses(hit, cache_dir)": NOT_PREDICTED},
        "_members": {
            "disk.DISK in listing.read(None, record, published.cache_dir, view=disk.DISK, recorded_by=listing.RUN_CACHE_ROW_RECORDS, published=published)": CACHE_OBJECTS
        },
        "_repair": {
            "cache.Published(cache_dir) in _members(record, cache.Published(cache_dir))": NOT_PREDICTED
        },
        "_unreadable_lock": {"open(path)": NOT_PREDICTED},
        # a download's, the run's or a pull's: what the runs that made the row's result used
        "_keep_uses": {"used_records.add": NOT_PREDICTED},
        "push_stage": {
            "used.push_kept(remote, stage_name, row.result, cache_dir)": NOT_PREDICTED,
            "push_row(remote, cache_dir, stage_name, row.run_key, row.entry, row.objects, jobs=jobs, unstored=row.unstored)": NOT_PREDICTED,
        },
        "_existing_row": {
            "_repair(remote, cache_dir, named, listings, jobs, confirmed, local=local)": NOT_PREDICTED
        },
        "fetch_row": {
            "_fetch_row(remote, stage_name, run_key, stage_outs, cache_dir)": NOT_PREDICTED
        },
        "preview_stage": {
            "_existing_row(remote, cache_dir, url, existing, run_history.serialize_to_bytes(row.entry), [output['path'] for output in row.entry['output_hashes']], set(row.objects), jobs, 0, local=row.unstored)": NOT_PREDICTED
        },
        "push_row": {
            "_existing_row(remote, cache_dir, url, row.body, body, declared, confirmed, jobs, len(sent), local=unstored)": NOT_PREDICTED
        },
    },
    "status.py": {
        "_row_listings": {
            "disk.DISK in listing.read(None, record, published.cache_dir, view=disk.DISK, recorded_by=listing.RUN_CACHE_ROW_RECORDS, published=published)": CACHE_OBJECTS
        },
        "_walk": {
            "cache.Published(store.cache_dir, read_sizes=None if remote_reads is None else functools.partial(_object_sizes, remote_reads), read_object=None if remote_reads is None else functools.partial(_object_bytes, remote_reads)) in published = cache.Published(store.cache_dir, read_sizes=None if remote_reads is None else functools.partial(_object_sizes, remote_reads), read_object=None if remote_reads is None else functools.partial(_object_bytes, remote_reads))": WALK_START,
            "lock.ForeseenStores.empty(None) in WalkResult(dict(known.explanations), dict(known.restored_locks), dict(known.listings), dict(known.misses), dict(known.hits), dict(known.locks), expansion.empty_expansion(), [], dict(known.errors), set(known.unprepared), dict(known.effects), remote_reads, dict(known.removed), lock.ForeseenStores.empty(None), set[str](), workspace_mod.Foreseen.empty(), None)": WALK_START,
            "workspace_mod.Foreseen.empty() in WalkResult(dict(known.explanations), dict(known.restored_locks), dict(known.listings), dict(known.misses), dict(known.hits), dict(known.locks), expansion.empty_expansion(), [], dict(known.errors), set(known.unprepared), dict(known.effects), remote_reads, dict(known.removed), lock.ForeseenStores.empty(None), set[str](), workspace_mod.Foreseen.empty(), None)": WALK_START,
            "workspace_mod.Foreseen.empty() in view = workspace_mod.Foreseen.empty()": WALK_START,
            "_WalkRows(remote_reads, store.cache_dir, jobs=jobs, listings=result.listings, effects=result.effects, published=published, prediction=view if foresee_downloads else None)": ROWS_UNFORESEEN,
            "naming.register_refuses_links(lambda: (default_state_dir, config.locate_cache_dir()), project.get_project_root(), config.get_checkout_mode_order())": CONTROL_PATHS,
        },
        "no_walk": {
            "lock.ForeseenStores.empty(None) in WalkResult({}, {}, {}, {}, {}, {}, expansion.empty_expansion(), [], {}, set[str](), {}, None, {}, lock.ForeseenStores.empty(None), set[str](), workspace_mod.Foreseen.empty(), None)": WALK_START,
            "workspace_mod.Foreseen.empty() in WalkResult({}, {}, {}, {}, {}, {}, expansion.empty_expansion(), [], {}, set[str](), {}, None, {}, lock.ForeseenStores.empty(None), set[str](), workspace_mod.Foreseen.empty(), None)": WALK_START,
        },
        "find_orphaned_lock_files": {
            "lock.ForeseenStores.empty(store.cache_dir) in stores = lock.ForeseenStores.empty(store.cache_dir)": WALK_START
        },
        "expand_current": {
            "expansion.expand_current(pipeline, locks, waiting, default_state_dir=config.locate_state_dir(), cache_dir=config.locate_cache_dir() / 'files', fetched={**{directory_hash: members for name in locks if name in walked.effects for directory_hash, members in walked.effects[name].listings.items()}, **(fetched or {})}, resolved=walked.resolved_listing, listing_errors=listing_errors, unfingerprinted=unfingerprinted)": START,
        },
        "get_tracked_files_status": {
            "track.discover_pvt_files(project_root, skip=skip, view=view, published=published)": START
        },
        "get_remote_status": {"transfer.get_local_cache_hashes(cache_dir)": REMOTE_STATE},
        "walk_run_cache": {
            "cache.Published(config.locate_cache_dir() / 'files') in lock.ForeseenStores(cache.Published(config.locate_cache_dir() / 'files'), view)": WALK_START,
            "workspace_mod.Foreseen.empty() in view = workspace_mod.Foreseen.empty()": WALK_START,
        },
        "_check_imports_batch": {
            "import_artifact.check_for_update(pvt_path, pvt_data)": REMOTE_STATE
        },
    },
    "storage/track.py": {
        "_list_directory": {
            "_special_entry(os.path.join(path, name))": START,
            "disk.DISK in disk.DISK.entries_unsorted(pathlib.Path(path))": START,
        },
        "_memo_root": {"root.resolve()": CONTROL_PATHS},
        "_open_memo": {
            "os.open(path, (os.O_RDWR if write else os.O_RDONLY) | _MEMO_OPEN)": CONTROL_PATHS
        },
        "_special_entry": {"disk.DISK in disk.DISK.lstat(path)": START},
        "_walk": {
            "_list_directory(path)": START,
            "disk.DISK in disk.DISK.lstat(child)": START,
            "disk.DISK in disk.DISK.realpath(root)": START,
            "disk.DISK in disk.DISK.stat(root)": START,
        },
        "discover_pvt_files": {
            "_walk(root, _trusted_listings(memo, root), mount_table, record=False)": START,
            "disk.DISK in view.within(root) is disk.DISK": DISK_IDENTITY,
        },
        "discover_import_pvt_files": {
            "discover_pvt_files(root, skip=other_or_skipped, view=view, published=published)": START
        },
        "read_pvt_file": {
            "_load_pvt(pvt_path, disk.DISK, None)": PVT_SIDECAR,
            "disk.DISK in _load_pvt(pvt_path, disk.DISK, None)": PVT_SIDECAR,
        },
    },
    "storage/disk.py": {
        "Disk.access": {"state_dir_mod.effective_access(path, mode)": VIEW},
        "Disk.entries": {"dir_entries.scandir_entries(directory)": VIEW_HELPER},
        "Disk.entries_strict": {"dir_entries.scandir_entries_strict(directory)": VIEW_HELPER},
        "Disk.entries_unsorted": {"dir_entries.scandir_listed(directory)": VIEW_HELPER},
        "Disk.lexists": {"os.path.lexists(path)": VIEW},
        "Disk.listdir": {"os.scandir(directory)": VIEW},
        "Disk.look": {"written_since.look(cache_object)": VIEW_HELPER},
        "Disk.lstat": {"os.lstat(path)": VIEW},
        "Disk.open_regular": {"regular_file.open_regular_file(path)": VIEW},
        "Disk.read_only": {"view_permissions.mount_read_only(path)": VIEW_HELPER},
        "Disk.readlink": {"os.readlink(path)": VIEW},
        "Disk.realpath": {"os.path.realpath(path)": VIEW},
        "Disk.resolve_problem": {"resolution.resolution(path, None, whole=False)": VIEW_HELPER},
        "Disk.stat": {"os.stat(path)": VIEW},
        "Disk.standing": {"os.path.lexists(path)": VIEW},
        "Disk.unrestored_bytes": {
            "open(path, 'rb', buffering=0)": VIEW,
            "path.read_bytes()": VIEW,
        },
        "Disk.writable": {"state_dir_mod.writable(directory, _no_bit)": VIEW_HELPER},
    },
    "storage/workspace.py": {
        "Foreseen.access": {
            "state_dir_mod.effective_access(linked, mode)": CACHE_OBJECTS,
            "self.bit_kept": VIEW_HELPER,
            "self.bit_kept #2": VIEW_HELPER,
            "self.bit_kept #3": VIEW_HELPER,
            "view_permissions.access_with_kept_bit(path, mode, self.bit_kept)": VIEW_HELPER,
            "view_permissions.access_with_kept_bit(path, mode, self.bit_kept) #2": VIEW_HELPER,
            "view_permissions.access_with_kept_bit(resolved.path, mode, self.bit_kept)": VIEW_HELPER,
        },
        "Foreseen._copied_after": {"os.stat(checkout.target)": CACHE_OBJECTS},
        "Foreseen.lexists": {"os.path.lexists(path)": VIEW, "os.path.lexists(path) #2": VIEW},
        "Foreseen.open_regular": {
            "regular_file.open_regular_file(path)": VIEW,
            "regular_file.open_regular_file(touched[1])": VIEW,
        },
        "Foreseen._lstat": {"os.lstat(path)": VIEW, "self.bit_kept": VIEW_HELPER},
        "Foreseen._stat": {
            "os.stat(path)": VIEW,
            "os.stat(path) #2": VIEW,
            "os.stat(resolved.path)": VIEW,
            "self.bit_kept": VIEW_HELPER,
            "self.bit_kept #2": VIEW_HELPER,
            "self.bit_kept #3": VIEW_HELPER,
        },
        "Foreseen.standing": {
            "os.path.lexists(at)": VIEW,
            "os.path.lexists(path)": VIEW,
            "os.path.lexists(path) #2": VIEW,
        },
        "Foreseen._recorded_lstat": {"os.lstat(at)": VIEW, "self.bit_kept": VIEW_HELPER},
        "Foreseen.readlink": {"os.readlink(path)": VIEW},
        "Foreseen._bit_at_or_below": {"view_permissions.reached(directory)": VIEW_HELPER},
        "Foreseen.bit_kept": {"view_permissions.reached(directory)": VIEW_HELPER},
        "Foreseen.entries": {"dir_entries.scandir_entries": VIEW_HELPER},
        "Foreseen.entries_strict": {"dir_entries.scandir_entries_strict": VIEW_HELPER},
        "Foreseen._walk": {
            "resolution.resolution(path, self._entries, whole=whole)": VIEW_HELPER,
            "resolution.restored_resolution(path, self._entries, self._restores, whole=whole)": VIEW_HELPER,
        },
        "Foreseen.import_entry": {
            "resolution.resolution_entry(path, self._entries, self._restores)": VIEW_HELPER
        },
        "Foreseen.import_searchable": {
            "resolution.resolution_searchable(path, self._entries, self._restores)": VIEW_HELPER
        },
        "Foreseen.keep_write_bit": {"view_permissions.reached(directory)": VIEW_HELPER},
        "Foreseen.read_only": {
            "view_permissions.mount_read_only(path)": VIEW_HELPER,
            "view_permissions.mount_read_only(resolved.path)": VIEW_HELPER,
        },
        "Foreseen.writable": {
            "self.bit_kept": VIEW_HELPER,
            "self.bit_kept #2": VIEW_HELPER,
            "self.bit_kept #3": VIEW_HELPER,
            "state_dir_mod.writable(directory, self.bit_kept)": VIEW_HELPER,
            "state_dir_mod.writable(directory, self.bit_kept) #2": VIEW_HELPER,
            "state_dir_mod.writable(resolved.path, self.bit_kept)": VIEW_HELPER,
        },
    },
    "storage/view_permissions.py": {
        "access_with_kept_bit": {
            "state_dir_mod.effective_access(path, mode & ~os.W_OK)": VIEW_HELPER,
            "state_dir_mod.effective_access(path, mode)": VIEW_HELPER,
        },
        "mount_read_only": {"os.statvfs(path)": VIEW_HELPER},
        "reached": {"os.path.realpath(directory)": VIEW_HELPER},
    },
    "storage/dir_entries.py": {
        "entry_kind": {
            "entry.is_dir(follow_symlinks=False)": VIEW_HELPER,
            "entry.is_file(follow_symlinks=False)": VIEW_HELPER,
            "entry.is_symlink()": VIEW_HELPER,
        },
        "entry_kind_strict": {
            "entry.is_dir(follow_symlinks=False)": VIEW_HELPER,
            "entry.is_file(follow_symlinks=False)": VIEW_HELPER,
            "entry.is_symlink()": VIEW_HELPER,
        },
        "scandir_entries": {"scandir_listed(directory)": VIEW_HELPER},
        "scandir_listed": {
            "entry_kind(entry)": VIEW_HELPER,
            "os.scandir(directory if isinstance(directory, int) else os.fspath(directory))": VIEW_HELPER,
        },
        "scandir_entries_strict": {
            "entry_kind_strict(entry)": VIEW_HELPER,
            "os.scandir(directory)": VIEW_HELPER,
        },
    },
    "storage/resolution.py": {
        "resolution": {
            "entry": VIEW_HELPER,
            "searchable": VIEW_HELPER,
        },
        "disk_entry": {"os.lstat(path)": VIEW_HELPER},
        "resolution.<locals>.entry": {
            "disk_entry(candidate)": VIEW_HELPER,
            "resolution_entry(pathlib.Path(candidate), entries, restores)": VIEW_HELPER,
        },
        "resolution.<locals>.link": {"os.readlink(at)": VIEW},
        "resolution.<locals>.searchable": {
            "resolution_searchable(pathlib.Path(candidate), entries, restores)": VIEW_HELPER
        },
        "resolution_entry": {"os.lstat(path)": VIEW_HELPER},
        "resolution_searchable": {"state_dir_mod.effective_access(path, os.X_OK)": VIEW_HELPER},
        "restored_resolution": {
            "resolution(path, entries, whole=whole, restores=restores)": VIEW_HELPER
        },
    },
    "storage/restore_record.py": {
        "Projected.status": {"disk.DISK in disk.DISK.stat(parent)": VIEW},
        "Restores._stands": {"disk.DISK in disk.DISK.lstat(path)": VIEW},
        "Restores.link_target": {"disk.DISK in disk.DISK.readlink(path)": VIEW},
        "Restores.mode": {
            "disk.DISK in disk.DISK.lexists(path)": VIEW,
            "disk.DISK in disk.DISK.stat(linked)": CACHE_OBJECTS,
        },
    },
    "registry.py": {
        "_fingerprint_and_hashed": {
            "_fingerprint_through_view(stage_name, info, use_manifest_cache=use_manifest_cache, foresee=None)": DISK_FINGERPRINT
        },
    },
    "code_files.py": {
        "code_file_errors": {
            "disk.DISK in _placed_code_files(func, code_deps, root, stage_name, disk.DISK)": START
        },
    },
    "stage_code.py": {
        "used_modules": {"inspect.getsourcefile(stage_func)": CODE_FILE_NAME},
    },
    "project.py": {
        "bound_root": {
            "(resolved / '.pivot').is_dir()": CONTROL_PATHS,
            "root.resolve()": CONTROL_PATHS,
        },
        "contains_symlink_in_path": {"current.is_symlink()": NOT_PREDICTED},
        "find_project_root": {
            "(parent / '.pivot').is_dir()": CONTROL_PATHS,
            "pathlib.Path.cwd().resolve()": CONTROL_PATHS,
        },
        "relative_within": {
            "ancestor.resolve()": SPELLED_OUTSIDE,
            "base.resolve()": SPELLED_OUTSIDE,
        },
        "resolve_path": {
            # discovery.declared_outputs' refusals for track and import, which decide no stage
            "(get_project_root() / p).resolve()": NOT_PREDICTED,
            "p.resolve()": NOT_PREDICTED,
        },
        "resolve_path_for_comparison": {"resolve_path(path)": NOT_PREDICTED},
    },
    "read_warnings.py": {
        "mtime_ns": {"os.stat(path)": NOTICE},
    },
    "storage/mounts.py": {
        "_read_mountinfo": {"_MOUNTINFO.read_bytes()": KERNEL},
        "_watch_mount_table": {
            "os.open(_MOUNTS_TABLE, os.O_RDONLY | os.O_CLOEXEC)": KERNEL,
            "os.stat(_PROC_SELF)": KERNEL,
        },
        "device_allowed": {"os.path.realpath(path)": KERNEL},
        "mount_point": {"os.path.realpath(path)": KERNEL},
        "read_mount_table": {"os.open(_MOUNTS_TABLE, os.O_RDONLY | os.O_CLOEXEC)": KERNEL},
    },
    "config_files.py": {
        "_opened": {"path.open(encoding='utf-8')": CONTROL_PATHS},
    },
    "engine/start.py": {
        "_Planning.tracked_links_refused": {
            "naming.register_refuses_links(lambda: (config.locate_state_dir(), configured), self.project_root, config.get_checkout_mode_order())": CONTROL_PATHS
        },
        "_Planning.foreseen": {
            "lock.ForeseenStores.empty(cache_dir / 'files') in self.foresight = lock.ForeseenStores.empty(cache_dir / 'files')": WALK_START,
            "return None": START_REFUSAL,
        },
        "_Planning.tracked_published": {
            "cache.Published(configured / 'files') in return cache.Published(configured / 'files')": WALK_START
        },
        "_loaded_state": {
            "disk.DISK in view = disk.DISK if planning.writes else workspace.Foreseen.empty()": START,
            "workspace.Foreseen.empty() in view = disk.DISK if planning.writes else workspace.Foreseen.empty()": WALK_START,
        },
        "_registration": {
            "naming.check_use(cache_dir, planning.project_root, state_dir)": CONTROL_PATHS,
            "naming.register_refuses_links(planning.located, planning.project_root, config.get_checkout_mode_order())": CONTROL_PATHS,
            "naming.register_use(cache_dir, planning.project_root, state_dir)": CONTROL_PATHS,
        },
        "_tracked_files": {
            "member_skip.own_member_skip(project_root, planning.all_stages, state_dir, cache_dir / 'files', foresee=foresee)": START,
            "member_skip.own_member_skip(project_root, planning.all_stages, state_dir, cache_dir / 'files', foresee=foresee) #2": START,
            "executor_core.verify_tracked_files(project_root, writes=planning.writes, checkout_missing=planning.checkout_missing, skip=member_skip.own_member_skip(project_root, planning.all_stages, state_dir, cache_dir / 'files', foresee=foresee), tolerate_missing=planning.tolerate_missing or not refuses, tolerate_failed_restore=planning.leave_out, outputs=planning.outputs if refuses else {}, warn=planning.warn, links_refused=planning.tracked_links_refused(), published=planning.tracked_published(), view=view)": START,
            "track.discover_pvt_files(project_root, skip=skip, view=view, published=None if foresee is None else foresee.published)": START_REFUSAL,
        },
        "_snapshot": {
            "lock.ForeseenStores.empty(planning.cache_dir / 'files') in foresee = None if planning.writes else lock.ForeseenStores.empty(planning.cache_dir / 'files')": WALK_START,
            "snapshot.snapshot_errors(planning.pipeline, planning.fingerprinting, foresee=foresee)": START_REFUSAL,
        },
        "<module>": {
            "_loaded_state": START,
            "_tracked_files": START,
        },
    },
    "parameters.py": {
        "_open_no_follow": {
            "os.open(path, flags | os.O_NOFOLLOW | os.O_CLOEXEC, 420)": CONTROL_PATHS
        },
    },
    "ignore.py": {
        "IgnoreFilter._detect_is_dir": {"path_obj.lstat()": NOT_PREDICTED},
        "IgnoreFilter.check_ignore": {
            "self._detect_is_dir(path)": NOT_PREDICTED,
            "self._snapshot(disk.DISK, None)": NOT_PREDICTED,
            "disk.DISK in self._snapshot(disk.DISK, None)": NOT_PREDICTED,
        },
        "IgnoreFilter.is_ignored": {
            "self._detect_is_dir(path)": NOT_PREDICTED,
            "self._snapshot(disk.DISK, None)": NOT_PREDICTED,
            "disk.DISK in self._snapshot(disk.DISK, None)": NOT_PREDICTED,
        },
        "IgnoreFilter.member_filter": {
            "self._snapshot(disk.DISK, None)": NOT_PREDICTED,
            "disk.DISK in self._snapshot(disk.DISK, None)": NOT_PREDICTED,
        },
    },
    "storage/member_skip.py": {
        "_recorded": {
            "lock.recorded_directories(stages_dir, declared)": START,
            "ownership.members_reader(project_root, locked, cache_dir, foresee=None, attribute_listing_errors=attribute_listing_errors)": START,
        },
        "orphaned_member.<locals>.claim": {
            "project_root.resolve()": NOT_PREDICTED,
            "pvt.parent.resolve()": NOT_PREDICTED,
        },
        "orphaned_member": {"_recorded": START, "claim": NOT_PREDICTED},
        "own_member_skip": {"_recorded": START},
    },
    "fingerprint.py": {
        "<module>": {"pathlib.Path(__file__).resolve()": LIBRARY_CODE},
        "SourceEvidence.reusable": {"self.holds_through(None)": DISK_FINGERPRINT},
        "_cached_stage_manifest": {
            "disk.DISK in state_dir = None if _unsafe_capture_warning.get() or refused or _active_evidence_invalid() or (scope_view() is not disk.DISK) else _producing_state_dir()": DISK_IDENTITY
        },
        "_get_func_source_info": {"inspect.getsourcefile(func)": CODE_FILE_NAME},
        "_held_module": {"import_origin.of_module(module)": LIBRARY_CODE},
        "_in_pivot_packages": {"pathlib.Path(file).resolve()": LIBRARY_CODE},
        "_is_library_spec": {"pathlib.Path(location).resolve()": LIBRARY_CODE},
        "_is_user_code_impl": {"pathlib.Path(entry).resolve()": LIBRARY_CODE},
        "_normalize_changed_paths": {"candidate.resolve()": NOT_PREDICTED},
        "_pivot_tui_dirs": {
            "(root / 'pivot_tui').is_dir()": LIBRARY_CODE,
            "(root / 'pivot_tui').resolve()": LIBRARY_CODE,
            "importlib.metadata.distribution('pivot-tui')": LIBRARY_CODE,
        },
        "_project_module_files": {"pathlib.Path(file).resolve()": MANIFEST_ROW},
        "scope_foresee": {"return None if scope is None else scope['foresee']": FINGERPRINT_SCOPE},
    },
    "loaded_source.py": {
        "_bytecode_reason": {
            "open(cached, 'rb')": LOADED_SOURCE,
            "os.stat(os.path.dirname(cached))": LOADED_SOURCE,
        },
        "_claim_object": {"os.path.realpath(filename)": LOADED_SOURCE},
        "_library_code": {
            "os.path.realpath(code.co_filename)": LOADED_SOURCE,
            "os.path.realpath(source_file)": LOADED_SOURCE,
        },
        "_process_start_ns": {"open('/proc/self/stat')": KERNEL},
        "_record_initial_source": {"os.path.realpath(filename)": LOADED_SOURCE},
        "_source_witness": {
            "os.path.realpath(filename)": LOADED_SOURCE,
            "os.path.realpath(source_file)": LOADED_SOURCE,
        },
        "_verified_file": {
            "open(filename, 'rb')": LOADED_SOURCE,
            "os.lstat(filename)": LOADED_SOURCE,
        },
        "find_worker_spec": {
            "import_origin.of_spec(spec, realpath=resolver.realpath)": VIEW_CALLABLE
        },
        "getsource": {"inspect.getsource(target)": LOADED_SOURCE},
        "prune": {"os.path.realpath(filename)": LOADED_SOURCE},
        "record": {"os.path.realpath(filename)": LOADED_SOURCE},
        "record_loaded_module": {"os.path.realpath(filename)": LOADED_SOURCE},
        "record_modules": {"os.path.realpath(filename)": LOADED_SOURCE},
        "record_unseen_modules": {"os.path.realpath(filename)": LOADED_SOURCE},
    },
    "import_origin.py": {
        "find_one": {
            "importlib.machinery.BuiltinImporter.find_spec(fullname)": INTERPRETER,
            "importlib.machinery.FrozenImporter.find_spec(fullname)": INTERPRETER,
        },
        "_namespace": {"os.path.realpath": DISK_DEFAULT},
        "of_module": {
            "_namespace(cast('Iterable[str]', path), realpath)": DISK_DEFAULT,
            "os.path.realpath": DISK_DEFAULT,
        },
        "of_spec": {
            "_namespace(spec.submodule_search_locations, realpath)": DISK_DEFAULT,
            "os.path.realpath": DISK_DEFAULT,
        },
        "report_worker_origins": {
            "_answered(changed, given.path, package, group)": WORKER_CONFIRM,
            "_apart(given, bounds, relay, facts, changed, report_fd, records, processes, package, group)": CONFIRM_PROCESS,
            "of_module(module, realpath=changed.realpath)": WORKER_CONFIRM,
            "changed.realpath": WORKER_CONFIRM,
        },
        "_answered": {"_origins_of(changed, path, package, group)": WORKER_CONFIRM},
        "_apart": {
            "_copied": WORKER_CONFIRM,
            "processes.forked(deadline, given.changes, relay, _copied, facts, given.changes, "
            + "changed, given.path, package, group)": CONFIRM_PROCESS,
            "processes.spawned(deadline, given.changes, relay, report_fd, environ, handed)": CONFIRM_PROCESS,
        },
        "_copied": {"_answered(changed, path, package, group)": WORKER_CONFIRM},
        "_origins_of": {
            "find_spec(name, path, path_finder=changed.path_spec, package_path=loaded_path)": WORKER_CONFIRM,
            "of_spec(spec, realpath=changed.realpath)": WORKER_CONFIRM,
        },
        "ask_finder": {"find(fullname, search)": THIRD_PARTY_FINDER},
    },
    "origin_processes.py": {
        "threads": {"os.listdir('/proc/self/task')": KERNEL},
        "forked": {"os.fork()": CONFIRM_PROCESS},
        "spawned": {
            "os.posix_spawn(sys.executable, command, environ, file_actions=[(os.POSIX_SPAWN_DUP2, inputs, 0), (os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0), (os.POSIX_SPAWN_DUP2, report, report_fd)], setpgroup=0)": CONFIRM_PROCESS
        },
    },
    "installed_distributions.py": {
        "<module>": {"pathlib.Path(prefix).resolve()": LIBRARY_CODE},
    },
    "installed_distribution_io.py": {
        "<module>": {"os.pathconf('/', 'PC_PATH_MAX')": KERNEL},
    },
    "source_provenance.py": {
        "code_witness": {"os.path.realpath(filename)": LOADED_SOURCE},
        "unknown": {"os.path.realpath(filename)": LOADED_SOURCE},
    },
    "view_finder.py": {
        "ViewBackend.flags": {"os.lstat(path)": VIEW, "os.lstat(held)": CACHE_OBJECTS},
        "ViewBackend.read_bytes": {"open(path, 'rb')": PAST_VIEW},
        "_Extensions.place": {"open(fd, 'wb', closefd=False)": MEMORY_FILE},
        "_hooks_make": {"hook": PATCH_KEPT},
        "_path_hooks_fact": {"hook": PATCH_KEPT, "hook #2": PATCH_KEPT},
        "overlay_child": {
            "subprocess.run([*command, str(report.fileno()), restored_load.__file__, restored_records.__file__, path_walk.__file__, restored_archive.__file__], input=os.fsencode('\\x00'.join(fields)), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, pass_fds=(report.fileno(), *changes.fds, *(ask or ()), *(relayed or ())), env=import_origin.started_environment(env), timeout=CHILD_TIMEOUT_S, check=False)": PROBE_DISK
        },
        "find_spec": {
            "import_origin.find_spec(name, path, path_finder=reads.path_spec, ask=reads.finder_spec, package_path=package_path, seen=None if facts is None else facts.meta_path)": VIEW_CALLABLE,
        },
        "held_origin": {
            "import_origin.of_module(module, realpath=reads.realpath)": VIEW_CALLABLE,
            "import_origin.of_spec(namespace_spec(spec.name, parent, foresee, observe=observe), realpath=reads.realpath)": VIEW_CALLABLE,
        },
    },
    "executor/admission.py": {
        "_native_environment": {
            "importlib.machinery.BuiltinImporter.find_spec('posix')": INTERPRETER
        },
        "_same_import_target": {
            "import_origin.of_spec(library, realpath=realpath)": VIEW_CALLABLE,
            "import_origin.of_spec(own, realpath=realpath)": VIEW_CALLABLE,
        },
        "refuse_hidden_dependencies": {
            "import_origin.of_spec(spec, realpath=realpath)": VIEW_CALLABLE,
        },
    },
    "engine/worker_pool.py": {
        "WorkerPool._has_stale_user_code": {"_file_stamp(path)": NOT_PREDICTED},
        "WorkerPool._restamp_user_code_files": {"_file_stamp(path)": NOT_PREDICTED},
        "WorkerPool._stamped_files": {"_stamped_file(path)": NOT_PREDICTED},
        "WorkerPool._stamp_coordinator_user_code": {
            "_file_stamp(stamped)": NOT_PREDICTED,
            "_stamped_file(path)": NOT_PREDICTED,
            "worker.user_code_files()": NOT_PREDICTED,
        },
        "WorkerPool._replace_executor": {
            "executor_core.create_executor(self._max_workers, idle_timeout_s=idle_timeout_s)": NOT_PREDICTED,
            "executor_core.create_fresh_executor(self._max_workers, idle_timeout_s=idle_timeout_s)": NOT_PREDICTED,
            "executor_core.restart_workers(self._max_workers, warm_workers=warm_workers, idle_timeout_s=idle_timeout_s)": NOT_PREDICTED,
        },
        "WorkerPool._new_output_queue": {"executor_core.create_manager()": NOT_PREDICTED},
        "WorkerPool.restart": {
            # The run's reload, before its next run starts any worker
            "refuse_hidden_dependencies(loader_modules, foresee=None)": NOT_PREDICTED,
            "self._restamp_user_code_files(self._stamped_files())": NOT_PREDICTED,
            "self._stamped_files()": NOT_PREDICTED,
            "self._replace_executor(self._idle_timeout_s, warm_workers=max_workers)": NOT_PREDICTED,
        },
        "WorkerPool.start": {
            "self._stamped_files()": NOT_PREDICTED,
            "self._has_stale_user_code(stamped_files)": NOT_PREDICTED,
            "self._restamp_user_code_files(stamped_files)": NOT_PREDICTED,
            "self._stamp_coordinator_user_code()": NOT_PREDICTED,
            "executor_core.create_executor(self._max_workers, idle_timeout_s=idle_timeout_s)": NOT_PREDICTED,
            "self._replace_executor(idle_timeout_s)": NOT_PREDICTED,
            "self._replace_executor(idle_timeout_s) #2": NOT_PREDICTED,
            "self._new_output_queue": NOT_PREDICTED,
        },
        "_file_stamp": {
            "os.stat(path)": NOT_PREDICTED,
            "pathlib.Path(path).read_bytes()": NOT_PREDICTED,
        },
        "_stamped_file": {"os.stat(reached)": NOT_PREDICTED},
    },
    "cli/helpers.py": {
        "own_member_skip": {
            "member_skip.own_member_skip(project.get_project_root(), get_all_stages() if pipeline is not None else {}, config.locate_state_dir(), cache_dir, attribute_listing_errors=attribute_listing_errors, refuse_unreadable_lock=refuse_unreadable_lock, foresee=foresee)": START
        },
        "expand_mapped_stages": {
            "status_mod.expand_current(get_pipeline(), remote, force=force, fetched=fetched, known=known, jobs=batch.DEFAULT_CONCURRENCY if jobs is None else jobs, pullable=pullable, restorable=restorable, listing_errors=listing_errors, writes=writes)": START
        },
        "refuse_as_the_tui_starts": {
            # repro and run call it before their start, and so before any write of the run
            "admission.refuse_hidden_dependencies(discovery.import_session_root(), (), executor_core.TRACKER_CHILDREN, foresee=None)": START
        },
        "resolve_run_targets": {"expand_mapped_stages(writes=False)": START},
        "restorable_tracked_files": {
            "naming.register_refuses_links(lambda: (state_dir(), cache_dir.parent), project_root, checkout_modes)": CONTROL_PATHS,
            "cache_mod.Published(cache_dir) in published = cache_mod.Published(cache_dir)": WALK_START,
            "workspace.Foreseen.empty() in cache_mod.ForeseenRestores(links_refused, workspace.Foreseen.empty(), state_dir())": WALK_START,
            "tracked_restore.foresee_restore(pathlib.Path(path), record, members, cache_dir, checkout_modes, foreseen=foreseen, published=published, project_root=project_root)": START,
        },
    },
    "restored_load.py": {
        "Overlay.__init__": {"_external.PathFinder._path_importer_cache": PROBE_DISK},
        "Overlay._archive": {"_zipimport.zipimporter(entry)": NATIVE_ARCHIVE},
        "Overlay._patch_pkgutil": {
            "vars(held)['extend_path']": PATCH_KEPT,
            "vars(held)['get_importer']": PATCH_KEPT,
        },
        "Overlay._route": {
            "hook": PATCH_KEPT,
            "hook #2": PATCH_KEPT,
            "hook #3": PATCH_KEPT,
            "hook(entry)": THIRD_PARTY_FINDER,
        },
        "Overlay.entry_spec": {
            "finder.find_spec(name, target)": NATIVE_ARCHIVE,
            "finder.find_spec(name, target) #2": THIRD_PARTY_FINDER,
        },
        "Overlay.extend_path": {"finder.find_loader(final)": THIRD_PARTY_FINDER},
        "Overlay.finder_spec": {"finder.find_spec(name, search)": THIRD_PARTY_FINDER},
        "Overlay.patch_finders": {"held": PATCH_KEPT, "held #2": PATCH_KEPT},
        "Overlay.patch_lookups.<locals>.finding": {"find_spec(name, path, target)": PROBE_DISK},
    },
    "restored_archive.py": {
        "<module>": {
            "_IO.open_code": PATCH_KEPT,
            "_OWN['_get_data']": PATCH_KEPT,
            "_ZIPIMPORTER": PATCH_KEPT,
            "_ZIPIMPORTER #2": RESTORED_TABLE,
            "_zipimport.zipimporter": PATCH_KEPT,
        },
        "_Entry.__iter__": {"frame.f_globals['_io'].open_code(archive)": RESTORED_TABLE},
        "Loader._get_files": {
            "_OWN['zipimporter._get_files'](self)": RESTORED_TABLE,
            "_OWN['zipimporter._get_files']": RESTORED_TABLE,
        },
        "Loader._through": {"_ZIPIMPORTER": RESTORED_TABLE},
        "Loader.get_resource_reader": {
            "_OWN['zipimporter.get_resource_reader'](self, fullname)": RESTORED_TABLE,
            "_OWN['zipimporter.get_resource_reader'](self, fullname) #2": RESTORED_TABLE,
        },
        "_Namespace.read_member": {
            "_OWN['_get_data']": RESTORED_TABLE,
            "_OWN['_get_data'](archive, toc_entry)": RESTORED_TABLE,
        },
        "_Namespace.read_restored": {"_OWN['_read_directory']": RESTORED_TABLE},
        "_RestoredIo.open_code": {"_IO.open_code(path)": RESTORED_TABLE},
        "_Table.disk": {"_OWN['_read_directory'](self._archive)": RESTORED_TABLE},
        "data_path_replaced": {"_ZIPIMPORTER": PATCH_KEPT},
        "_disk_files": {
            "_OWN['_read_directory'](archive)": RESTORED_TABLE,
            "_OWN['zipimporter._get_files'](_Archive(archive))": RESTORED_TABLE,
        },
        "_holds_own": {"_ZIPIMPORTER": PATCH_KEPT},
        "_served_directory": {"own": PATCH_KEPT},
        "_served_directory.<locals>._read_directory": {
            "own(archive)": RESTORED_TABLE,
            "own(archive) #2": RESTORED_TABLE,
        },
        "_served_reader": {"own": PATCH_KEPT},
        "_served_reader.<locals>._get_data": {
            "own": RESTORED_TABLE,
            "own #2": RESTORED_TABLE,
            "own(archive, toc_entry)": RESTORED_TABLE,
            "own(archive, toc_entry) #2": RESTORED_TABLE,
        },
        "spec_from_table": {
            "_loader(read, size, members, archive, inside, restored=restored).find_spec(name)": RESTORED_TABLE,
            "Loader(read, size, members, archive, inside, restored=restored).find_spec(name)": RESTORED_TABLE,
        },
    },
    "restored_records.py": {
        "RecordsBackend._projection": {"_os.lstat(path)": VIEW, "_os.lstat(path) #2": VIEW},
        "RecordsBackend.flags": {
            "_os.lstat(path)": VIEW,
            "_os.lstat(_payload_fields(payload)[1])": CACHE_OBJECTS,
        },
        "RecordsBackend.create_dynamic": {"_imp.create_dynamic(spec)": VIEW},
        "RecordsBackend.entry": {"_os.lstat(path)": VIEW},
        "RecordsBackend.link": {"_os.readlink(path)": VIEW},
        "RecordsBackend.listdir": {"_os.listdir(path)": VIEW},
        "RecordsBackend.path_stats": {"_os.stat(path)": VIEW},
        "RecordsBackend.read_bytes": {"open(held, 'rb')": VIEW, "open(path, 'rb')": VIEW},
        "RecordsBackend.searchable": {"_os.access(path, 1, effective_ids=True)": VIEW},
        "_apart": {
            "external.FileFinder(entry, loaders).find_spec(name)": INTERPRETER_INSTALL,
            "_imp.create_dynamic(spec)": INTERPRETER_INSTALL,
        },
    },
    "decision_inputs.py": {
        "Observer.undeclared_change": {
            "used_records.read(self.store.cache_dir, result)": USED_RECORDS,
            "self.asker.change(used_records.newest(uses), self.state_db, read)": UNDECLARED,
        },
    },
}
"""Each read outside the view, by module, the qualified name of the function that makes it, and
the read as written (``Call.key``: a call with its arguments, a use of the disk with the call or
statement it stands in), with its reason. Each making of a read counts: one its function makes
again is listed again, the ``n``-th as ``key #n`` (``decide_path_scan.keyed``). A read added to
a listed function, made once more, or whose arguments change, is unlisted until its own entry
is added.

A key holds call text, not the values its names and attributes have. Rebinding the terminal
module's ``os``, ``view_finder._overlay``'s ``facts`` or an overlay method's ``self`` can keep
that text while changing what the call receives. Assigning ``os.ttyname`` at the terminal
module's top also keeps the keyed text, without rebinding ``os``. The guard does not follow
those changes in value.

The terminal opener has a separate binding pin: ``remote.terminal._open`` binds ``path`` only
as its parameter (``_PINNED_PARAMETERS``), so its listed ``os.open(path, ...)`` keeps the path
its callers' keys give (``TERMINAL``). Other names a keyed call reads have no such parameter
pin."""

NOT_CONTENT = frozenset(
    {
        NOT_PREDICTED,
        RECORD_END,
        MANIFEST_ROW,
        CONTROL_PATHS,
        CACHE_TREES,
        LIBRARY_CODE,
        LOADED_SOURCE,
        KERNEL,
        MEMORY_FILE,
        INTERPRETER,
        INTERPRETER_INSTALL,
        PATCH_KEPT,
        RESTORED_TABLE,
        FLOCK_SUPPORT,
        LOCK_PROBE,
        SAME_FILE,
        NOTICE,
        SPELLED_OUTSIDE,
        CODE_FILE_NAME,
        NAMED_READ,
        VIEW_CALLABLE,
        DISK_DEFAULT,
        THIRD_PARTY_FINDER,
        WORKER_CONFIRM,
        CONFIRM_PROCESS,
        PROBE_DISK,
        REMOTE_STATE,
        TERMINAL,
        TERMINAL_PATH,
        UNDECLARED,
        USED_RECORDS,
    }
)
"""The reasons a named exception (``EXCEPTIONS``) may rest on: each a read of no workspace or cache
content that the run's earlier writes change on a prediction's way: a read on no such way
(``NOT_PREDICTED``, ``RECORD_END``; ``MANIFEST_ROW``, a row kept only of the disk's own
fingerprint), of a path no write of the run reaches (the control paths, the cache's trees, the
records of what made the result a decision asks about (``USED_RECORDS``), a library's or a loaded
module's files, the interpreter's install, the kernel's tables, an anonymous memory file, a module
no file holds, the process's terminal), of no path's content (whether a
filesystem refuses ``flock()`` or another process holds a lock, whether another path names a hashed
file, a file's change time for a warning, a path's resolution outside the project, the name a code
object holds, the one access read, held where it is called, an import callable kept or compared
without a call), a read through the view's callables (``VIEW_CALLABLE``) or a default that reads
only where a caller leaves it out, which that caller answers for (``DISK_DEFAULT``), a lookup over
the bytes the shared import overlay's backend gives, or over the disk's table of an archive where
the program replaced zipimport code on the data path (``RESTORED_TABLE``), and an interpreter's or a
third-party finder's lookup, which the run's earlier writes reach only as a listed difference
(``docs/concepts/caching.md``), as they do what no stage declares (``UNDECLARED``). A reason lets no call read by itself: each exception names its call.
Every other reason (a read of workspace or cache content, or a use of the disk whose callers answer
for it) rests no exception, nor does a reason the guard gains until this names it; only the native
archive delegation's calls ``DELEGATED_CONTENT`` names are excepted under one."""

DELEGATED_CONTENT = {
    ("restored_load.py", "Overlay._archive", "_zipimport.zipimporter(entry)"): NATIVE_ARCHIVE,
    ("restored_load.py", "Overlay.entry_spec", "finder.find_spec(name, target)"): NATIVE_ARCHIVE,
}
"""The content reads a named exception lets read, the two calls of one delegation: the finder
zipimport's own path hook makes for an unchanged archive in a child (a held one needs no making),
and Python's own zipimporter asked for such an archive, so package readers see its loader. Each
is held on its route, and each route's test by its conditions (``_helper_conditions``,
``test_the_native_archive_exceptions_are_the_calls_their_tests_guard``)."""

EXCEPTIONS: dict[str, dict[str, tuple[str, ...]]] = {
    "remote/terminal.py": {
        "_open": ("os.open(path, os.O_RDWR | os.O_NOCTTY)",),
    },
    "cli/helpers.py": {
        "restorable_tracked_files": (
            "naming.register_refuses_links(lambda: (state_dir(), cache_dir.parent), project_root, checkout_modes)",
        ),
    },
    "config_files.py": {"_opened": ("path.open(encoding='utf-8')",)},
    "engine/start.py": {
        "_Planning.tracked_links_refused": (
            "naming.register_refuses_links(lambda: (config.locate_state_dir(), configured), self.project_root, config.get_checkout_mode_order())",
        ),
        "_registration": (
            "naming.check_use(cache_dir, planning.project_root, state_dir)",
            "naming.register_refuses_links(planning.located, planning.project_root, config.get_checkout_mode_order())",
            "naming.register_use(cache_dir, planning.project_root, state_dir)",
        ),
    },
    "engine/worker_pool.py": {
        "WorkerPool._stamp_coordinator_user_code": ("worker.user_code_files()",),
        "_file_stamp": ("os.stat(path)", "pathlib.Path(path).read_bytes()"),
        "_stamped_file": ("os.stat(reached)",),
    },
    "executor/admission.py": {
        "_native_environment": ("importlib.machinery.BuiltinImporter.find_spec('posix')",),
    },
    "decision_inputs.py": {
        "Observer.undeclared_change": (
            "used_records.read(self.store.cache_dir, result)",
            "self.asker.change(used_records.newest(uses), self.state_db, read)",
        ),
    },
    "executor/core.py": {
        "_get_executor": (
            "loky.get_reusable_executor(max_workers=_reusable_worker_target(max_workers, kill_workers=kill_workers, requested_kwargs=requested_kwargs), timeout=idle_timeout_s, kill_workers=kill_workers, reuse=False if kill_workers else 'auto', job_reducers=_JOB_REDUCERS, context=_WORKER_CONTEXT, initializer=_init_worker, initargs=typing.cast('tuple[object, ...]', requested_kwargs['initargs']))",
            "undeclared.watch()",
        ),
        "create_manager": ("managers.SyncManager(ctx=mp.get_context('spawn'))",),
        "start_resource_trackers": (
            "multiprocessing.resource_tracker.ensure_running()",
            "loky.backend.resource_tracker.ensure_running()",
        ),
    },
    "fingerprint.py": {
        "<module>": ("pathlib.Path(__file__).resolve()",),
        "_get_func_source_info": ("inspect.getsourcefile(func)",),
        "_in_pivot_packages": ("pathlib.Path(file).resolve()",),
        "_is_library_spec": ("pathlib.Path(location).resolve()",),
        "_is_user_code_impl": ("pathlib.Path(entry).resolve()",),
        "_normalize_changed_paths": ("candidate.resolve()",),
        "_pivot_tui_dirs": (
            "importlib.metadata.distribution('pivot-tui')",
            "(root / 'pivot_tui').resolve()",
            "(root / 'pivot_tui').is_dir()",
        ),
        "_project_module_files": ("pathlib.Path(file).resolve()",),
    },
    "ignore.py": {"IgnoreFilter._detect_is_dir": ("path_obj.lstat()",)},
    "import_origin.py": {
        "_namespace": ("os.path.realpath",),
        "_origins_of": (
            "find_spec(name, path, path_finder=changed.path_spec, package_path=loaded_path)",
        ),
        "ask_finder": ("find(fullname, search)",),
        "find_one": (
            "importlib.machinery.BuiltinImporter.find_spec(fullname)",
            "importlib.machinery.FrozenImporter.find_spec(fullname)",
        ),
        "of_module": ("os.path.realpath",),
        "of_spec": ("os.path.realpath",),
        "report_worker_origins": ("changed.realpath",),
    },
    "origin_processes.py": {
        "forked": ("os.fork()",),
        "spawned": (
            "os.posix_spawn(sys.executable, command, environ, file_actions=[(os.POSIX_SPAWN_DUP2, inputs, 0), (os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0), (os.POSIX_SPAWN_DUP2, report, report_fd)], setpgroup=0)",
        ),
        "threads": ("os.listdir('/proc/self/task')",),
    },
    "installed_distributions.py": {
        "<module>": ("pathlib.Path(prefix).resolve()",),
    },
    "installed_distribution_io.py": {
        "<module>": ("os.pathconf('/', 'PC_PATH_MAX')",),
    },
    "loaded_source.py": {
        "_bytecode_reason": ("open(cached, 'rb')", "os.stat(os.path.dirname(cached))"),
        "_claim_object": ("os.path.realpath(filename)",),
        "_library_code": ("os.path.realpath(source_file)", "os.path.realpath(code.co_filename)"),
        "_process_start_ns": ("open('/proc/self/stat')",),
        "_record_initial_source": ("os.path.realpath(filename)",),
        "_source_witness": ("os.path.realpath(source_file)", "os.path.realpath(filename)"),
        "_verified_file": ("open(filename, 'rb')", "os.lstat(filename)"),
        "getsource": ("inspect.getsource(target)",),
        "prune": ("os.path.realpath(filename)",),
        "record": ("os.path.realpath(filename)",),
        "record_loaded_module": ("os.path.realpath(filename)",),
        "record_modules": ("os.path.realpath(filename)",),
        "record_unseen_modules": ("os.path.realpath(filename)",),
    },
    "parameters.py": {
        "_open_no_follow": ("os.open(path, flags | os.O_NOFOLLOW | os.O_CLOEXEC, 420)",),
    },
    "project.py": {
        "bound_root": ("root.resolve()", "(resolved / '.pivot').is_dir()"),
        "contains_symlink_in_path": ("current.is_symlink()",),
        "find_project_root": ("pathlib.Path.cwd().resolve()", "(parent / '.pivot').is_dir()"),
        "relative_within": ("base.resolve()", "ancestor.resolve()"),
        "resolve_path": ("p.resolve()", "(get_project_root() / p).resolve()"),
    },
    "read_warnings.py": {"mtime_ns": ("os.stat(path)",)},
    "remote/run_cache.py": {
        "_keep_uses": ("used_records.add",),
        "_unreadable_lock": ("open(path)",),
        "push_stage": ("used.push_kept(remote, stage_name, row.result, cache_dir)",),
    },
    "restored_archive.py": {
        "<module>": (
            "_IO.open_code",
            "_OWN['_get_data']",
            "_ZIPIMPORTER",
            "_ZIPIMPORTER #2",
            "_zipimport.zipimporter",
        ),
        "_Entry.__iter__": ("frame.f_globals['_io'].open_code(archive)",),
        "Loader._get_files": (
            "_OWN['zipimporter._get_files'](self)",
            "_OWN['zipimporter._get_files']",
        ),
        "Loader._through": ("_ZIPIMPORTER",),
        "Loader.get_resource_reader": (
            "_OWN['zipimporter.get_resource_reader'](self, fullname)",
            "_OWN['zipimporter.get_resource_reader'](self, fullname) #2",
        ),
        "_Namespace.read_member": ("_OWN['_get_data']", "_OWN['_get_data'](archive, toc_entry)"),
        "_Namespace.read_restored": ("_OWN['_read_directory']",),
        "_RestoredIo.open_code": ("_IO.open_code(path)",),
        "_Table.disk": ("_OWN['_read_directory'](self._archive)",),
        "data_path_replaced": ("_ZIPIMPORTER",),
        "_disk_files": (
            "_OWN['_read_directory'](archive)",
            "_OWN['zipimporter._get_files'](_Archive(archive))",
        ),
        "_holds_own": ("_ZIPIMPORTER",),
        "_served_directory": ("own",),
        "_served_directory.<locals>._read_directory": ("own(archive)", "own(archive) #2"),
        "_served_reader": ("own",),
        "_served_reader.<locals>._get_data": (
            "own",
            "own #2",
            "own(archive, toc_entry)",
            "own(archive, toc_entry) #2",
        ),
        "spec_from_table": (
            "_loader(read, size, members, archive, inside, restored=restored).find_spec(name)",
            "Loader(read, size, members, archive, inside, restored=restored).find_spec(name)",
        ),
    },
    "restored_load.py": {
        "Overlay.__init__": ("_external.PathFinder._path_importer_cache",),
        "Overlay._archive": ("_zipimport.zipimporter(entry)",),
        "Overlay._patch_pkgutil": ("vars(held)['extend_path']", "vars(held)['get_importer']"),
        "Overlay._route": ("hook", "hook #2", "hook #3", "hook(entry)"),
        "Overlay.entry_spec": (
            "finder.find_spec(name, target)",
            "finder.find_spec(name, target) #2",
        ),
        "Overlay.extend_path": ("finder.find_loader(final)",),
        "Overlay.finder_spec": ("finder.find_spec(name, search)",),
        "Overlay.patch_finders": ("held", "held #2"),
        "Overlay.patch_lookups.<locals>.finding": ("find_spec(name, path, target)",),
    },
    "restored_records.py": {
        "_apart": (
            "external.FileFinder(entry, loaders).find_spec(name)",
            "_imp.create_dynamic(spec)",
        ),
    },
    "source_provenance.py": {
        "code_witness": ("os.path.realpath(filename)",),
        "unknown": ("os.path.realpath(filename)",),
    },
    "stage_code.py": {"used_modules": ("inspect.getsourcefile(stage_func)",)},
    "state_dir.py": {
        "_has_runtime_state": ("state_dir.iterdir()",),
        "_nearest_existing": ("os.path.lexists(entry)",),
        "_ran_in_052": (
            "os.path.isdir(state_dir / entry)",
            "effective_access(state_dir / entry, os.W_OK | os.X_OK)",
        ),
        "_refuse_dangling_component": (
            "current.is_symlink()",
            "current.exists()",
            "os.path.realpath(current)",
        ),
        "create_gitignore_if_absent": ("os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 438)",),
        "database_creation_problem": ("os.path.lexists(data)",),
        "database_write_problem": (
            "os.path.lexists(data)",
            "os.path.lexists(lock_path)",
            "effective_access(path, needs)",
        ),
        "effective_access": ("os.access(path, mode, effective_ids=_EFFECTIVE_IDS)",),
        "ensure_state_dir": ("os.path.isdir(state_dir)", "(root / '.pivot').is_dir()"),
        "nearest_entry_problem": (
            "os.path.lexists(candidate)",
            "os.path.isdir(candidate)",
            "effective_access(candidate, os.W_OK | os.X_OK)",
        ),
        "report_legacy_state_dir": (
            "os.path.isdir(source)",
            "os.path.isdir(state_dir)",
            "os.path.lexists(destination)",
        ),
        "resolve_state_dir_value": ("os.path.realpath(root / value)",),
    },
    "storage/artifact_lock.py": {
        "exclusive_try": (
            "os.open(landing, os.O_RDWR | os.O_NONBLOCK | os.O_CLOEXEC)",
            "os.open(landing, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)",
        ),
        "flock_refused": (
            "os.open(landing, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW)",
            "os.scandir(directory)",
            "entry.is_file(follow_symlinks=False)",
            "os.open(candidate, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)",
        ),
    },
    "storage/cache.py": {
        "_cache_object_isexec": ("cache_path.stat()",),
        "_directory_restore_mismatch": (
            "os.scandir(pending.pop())",
            "entry.is_dir(follow_symlinks=False)",
            "member.stat()",
        ),
        "_empty_dir_path": ("target.resolve()", "root.resolve()"),
        "_fstat_staged": ("os.open(path, os.O_RDONLY)",),
        "_get_symlink_cache_hash": ("path.is_symlink()",),
        "_links_to_object": ("os.readlink(link)", "link.resolve()", "cache_path.resolve()"),
        "_listed_tree_path": ("target.resolve()",),
        "_protected_hardlinks": ("pathlib.Path('/proc/sys/fs/protected_hardlinks').read_text()",),
        "_read_tree_marker": ("_tree_layout_marker(cache_dir_path).read_bytes()",),
        "_refuse_unstored_special_files": (
            "os.scandir(pending.pop())",
            "entry.is_dir(follow_symlinks=False)",
            "entry.is_file(follow_symlinks=False)",
            "entry.is_symlink()",
            "entry.stat(follow_symlinks=False)",
        ),
        "_scan_entries.<locals>._walk": (
            "os.scandir(directory)",
            "entry.is_symlink()",
            "entry.is_file()",
            "entry.is_dir()",
        ),
        "_tree_file_stats": ("(tree / entry['relpath']).stat()",),
        "_tree_matches": ("cache_dir_path.resolve()", "os.lstat(tree_file)"),
        "_tree_object_mode": ("os.lstat(cache_object)",),
        "allow_links_from": ("os.path.realpath(root)",),
        "known_file_hashes": ("os.stat(file_path)",),
        "resolve_cache_root": ("os.path.realpath(cache_dir)",),
        "stat_in_place": ("path.stat()",),
        "unregistered_roots": ("os.path.realpath(root)",),
        "validate_restore_members": ("path.resolve()", "file_path.parent.resolve()"),
    },
    "storage/lock.py": {
        "_current_held": ("os.stat(data_file)",),
        "_find_stale_locks": ("os.walk(other_stages_dir)",),
        "_hashed_directory": (
            "listing.read_bytes(None, record, cache_dir, view=disk.DISK, recorded_by=recorded_by)",
            "listing.read_bytes(target, record, cache_dir, view=disk.DISK, recorded_by=recorded_by)",
        ),
        "_held_database": ("os.path.isdir(os.path.join(key, 'state.lmdb'))", "os.stat(data_file)"),
        "_order_with": (
            "os.path.realpath(written)",
            "os.path.realpath(other_state_dir)",
            "os.path.realpath(primary_state_dir)",
        ),
        "_ordering_databases": ("(state_dir / 'state.lmdb').is_dir()",),
        "stages_rel_path": ("(state_dir / 'stages').resolve()", "root.resolve()"),
    },
    "storage/member_skip.py": {
        "orphaned_member.<locals>.claim": ("pvt.parent.resolve()", "project_root.resolve()"),
    },
    "storage/mounts.py": {
        "_read_mountinfo": ("_MOUNTINFO.read_bytes()",),
        "_watch_mount_table": (
            "os.open(_MOUNTS_TABLE, os.O_RDONLY | os.O_CLOEXEC)",
            "os.stat(_PROC_SELF)",
        ),
        "device_allowed": ("os.path.realpath(path)",),
        "mount_point": ("os.path.realpath(path)",),
        "read_mount_table": ("os.open(_MOUNTS_TABLE, os.O_RDONLY | os.O_CLOEXEC)",),
    },
    "storage/ownership.py": {
        "_metadata_controls": (
            "state_root.resolve()",
            "(root / '.pivot').resolve()",
            "control.resolve()",
            "resolution.resolution(control, None, whole=True, walked=met)",
        ),
        "control_path_refusal": ("naming.store_layout(cache_root)",),
        "_same_location": ("path_a.exists()", "path_b.exists()", "path_a.samefile(path_b)"),
        "find_declared_overlap": ("path.resolve()",),
    },
    "storage/removal.py": {"is_real_dir": ("os.lstat(path)",)},
    "storage/run_writes.py": {"_entry": ("os.path.realpath(directory)",)},
    "storage/stage_files.py": {"lock_output_paths": ("project_root.resolve()",)},
    "storage/state.py": {
        "StateDB._check_capacity_warning": ("self._env.stat()",),
        "StateDB._write_transaction": ("self._write_lock_path.open('a+b')",),
        "_env_identity": ("(lmdb_path / 'data.mdb').stat()", "(lmdb_path / 'lock.mdb').stat()"),
        "_lmdb_path": ("(state_dir / 'state.lmdb').resolve()",),
        "_names_inode": ("os.stat(path)",),
        "_open_env": (
            "lmdb.open(str(lmdb_path), map_size=_MAP_SIZE, max_spare_txns=0)",
            "(lmdb_path / 'data.mdb').is_file()",
            "lmdb.open(str(lmdb_path), map_size=_MAP_SIZE, max_spare_txns=0, readonly=True)",
        ),
        "has_database": ("os.path.exists(os.path.join(state_dir, 'state.lmdb'))",),
        "open_readonly": ("(state_dir / 'state.lmdb').exists()", "os.statvfs(lmdb_path)"),
    },
    "status.py": {
        "_check_imports_batch": ("import_artifact.check_for_update(pvt_path, pvt_data)",),
        "_walk": (
            "naming.register_refuses_links(lambda: (default_state_dir, config.locate_cache_dir()), project.get_project_root(), config.get_checkout_mode_order())",
        ),
        "get_remote_status": ("transfer.get_local_cache_hashes(cache_dir)",),
    },
    "storage/store.py": {
        "WorkspaceStore.__init__": ("project_root.resolve()", "cache_dir.resolve()"),
        "WorkspaceStore.exists": ("path.exists()",),
    },
    "storage/track.py": {
        "_memo_root": ("root.resolve()",),
        "_open_memo": ("os.open(path, (os.O_RDWR if write else os.O_RDONLY) | _MEMO_OPEN)",),
    },
    "view_finder.py": {
        "_Extensions.place": ("open(fd, 'wb', closefd=False)",),
        "_hooks_make": ("hook",),
        "_path_hooks_fact": ("hook", "hook #2"),
        "find_spec": (
            "import_origin.find_spec(name, path, path_finder=reads.path_spec, ask=reads.finder_spec, package_path=package_path, seen=None if facts is None else facts.meta_path)",
        ),
        "overlay_child": (
            "subprocess.run([*command, str(report.fileno()), restored_load.__file__, restored_records.__file__, path_walk.__file__, restored_archive.__file__], input=os.fsencode('\\x00'.join(fields)), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, pass_fds=(report.fileno(), *changes.fds, *(ask or ()), *(relayed or ())), env=import_origin.started_environment(env), timeout=CHILD_TIMEOUT_S, check=False)",
        ),
    },
}
"""The named exceptions to the rule that a raw call (a read that is no call of a function of
pivot and no use of the disk) outside a view's own code and the cache model's
(``_helper_view_code``) needs a view method. Each entry names its module, function and exact
call as ``OUTSIDE`` lists it. Each has its own case
(``test_each_exception_lets_its_call_read_on_the_disk``). Reasons are non-content
(``NOT_CONTENT``), except the checked native archive calls in ``DELEGATED_CONTENT``. A raw call
not named here is reported, regardless of its reason."""


def _helper_view_called(
    trees: Mapping[str, ast.Module] | None = None,
) -> frozenset[tuple[str, str]]:
    """The functions outside the view's own modules (``VIEW_MODULES``) that their code
    calls, read from those modules (``trees``, else pivot's source), by module and qualified name:
    each top-level function of another module ``MODULES`` holds that a function or method there
    calls by name (``dir_entries.scandir_entries``, ``resolution.resolution``,
    ``state_dir.writable``); each method of the record a view holds (an attribute it sets,
    annotated with a class of another such module: ``Foreseen._restores``,
    ``restore_record.Restores``) that a method calls on it, or on what such a method returned
    (``Restores.mode``, then ``Projected.status``); and, in turn, each top-level function of the
    same module one of those functions calls by its bare name (``resolution.disk_entry``), and
    each method of the same class one of those methods calls on ``self``. A function the guard
    counts as a read by its name (``NAMES``: ``state_dir.effective_access``) is held at each call,
    never the view's own; and a function only another module calls is none of the view's."""
    given = dict(trees or {})
    sources = {
        place: given.get(place) or decide_path_resolution.parse(place) for place in VIEW_MODULES
    }
    tops = {
        place: {
            node.name: node
            for node in decide_path_resolution.parse(place).body
            if isinstance(node, ast.FunctionDef | ast.ClassDef)
        }
        for place in MODULES
        if place not in VIEW_MODULES
    }

    def methods(key: tuple[str, str]) -> dict[str, ast.FunctionDef]:
        record = tops[key[0]][key[1]]
        return {node.name: node for node in record.body if isinstance(node, ast.FunctionDef)}

    def returned(key: tuple[str, str], name: str) -> tuple[str, str] | None:
        method = methods(key).get(name)
        annotation = None if method is None else method.returns
        return (
            next(
                (
                    (key[0], node.id)
                    for node in ast.walk(annotation)
                    if isinstance(node, ast.Name)
                    and isinstance(tops[key[0]].get(node.id), ast.ClassDef)
                ),
                None,
            )
            if annotation is not None
            else None
        )

    found = set[tuple[str, str]]()
    for module, source in sources.items():
        imports = decide_path_resolution.imported(source)
        held = {
            ast.unparse(node.target): key
            for node in ast.walk(source)
            if isinstance(node, ast.AnnAssign)
            and ast.unparse(node.target).startswith("self.")
            and (key := decide_path_resolution.named(node.annotation, module, imports)) is not None
            and isinstance(tops.get(key[0], {}).get(key[1]), ast.ClassDef)
        }
        for root in ast.walk(source):
            if not isinstance(root, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            bound = dict[str, tuple[str, str]]()
            for node in ast.walk(root):
                match node:
                    case (
                        ast.Assign(
                            targets=[ast.Name(id=name)],
                            value=ast.Call(func=ast.Attribute() as func),
                        )
                        | ast.NamedExpr(
                            target=ast.Name(id=name), value=ast.Call(func=ast.Attribute() as func)
                        )
                    ) if ast.unparse(func.value) in held:
                        made = returned(held[ast.unparse(func.value)], func.attr)
                        if made is not None:
                            bound[name] = made
                    case _:
                        pass
            for node in ast.walk(root):
                if not isinstance(node, ast.Call):
                    continue
                key = decide_path_resolution.named(node.func, module, imports)
                if key is not None and isinstance(
                    tops.get(key[0], {}).get(key[1]), ast.FunctionDef
                ):
                    found.add(key)
                if isinstance(node.func, ast.Attribute):
                    receiver = ast.unparse(node.func.value)
                    owner = held.get(receiver) or bound.get(receiver)
                    if owner is not None and node.func.attr in methods(owner):
                        found.add((owner[0], f"{owner[1]}.{node.func.attr}"))
    pending = list(found)
    while pending:
        place, function = pending.pop()
        owner, _, name = function.rpartition(".")
        node = methods((place, owner))[name] if owner else tops[place][function]
        for call in ast.walk(node):
            match call:
                case ast.Call(func=ast.Name(id=callee)) if not owner and isinstance(
                    tops[place].get(callee), ast.FunctionDef
                ):
                    reached = (place, callee)
                case ast.Call(func=ast.Attribute(value=ast.Name(id="self"), attr=callee)) if (
                    owner and callee in methods((place, owner))
                ):
                    reached = (place, f"{owner}.{callee}")
                case _:
                    continue
            if reached not in found:
                found.add(reached)
                pending.append(reached)
    return frozenset(key for key in found if key[1].rpartition(".")[2] not in NAMES)


VIEW_MODULES = tuple(sorted(decide_path_resolution.VIEW_MODULES))
"""The view's own modules, named (``decide_path_resolution.VIEW_MODULES``): the run's view's and
the prediction's (``storage/disk.py``, ``storage/workspace.py``). Those of ``MODULES`` that
define a class with every method of the view's protocol are these
(``test_the_views_own_modules_are_the_named_ones``)."""

VIEW_CALLED = _helper_view_called()
"""The functions of a view's own code outside the view's modules and its classes' methods: those
its code calls, read from it (``_helper_view_called``): a directory's listing
(``dir_entries``) and a path's resolution one entry at a time (``resolution``) as the view reads
them, the record of the run's restores ``workspace.Foreseen`` answers from
(``restore_record.Restores``, which it holds as ``_restores``, and the ``Projected`` entry
``Restores.mode`` gives it) where the view asks it, and the one write-bit rule both views share
(``state_dir.writable``). A function of those modules the view does not call is a function as
any other, whose reads are listed and whose callers answer for them."""

CACHE_MODEL = decide_path_scan.DOWNLOADS
"""The walk's model of the cache (``cache.Published``): what the run's downloads publish beside
the objects the cache holds, whose own methods read a cache object on the disk where no download
publishes it, as a view's disk branch reads the workspace: code that makes the raw call for its
callers (``_helper_view_code``)."""

CHECKS: dict[str, dict[str, tuple[str, ...]]] = {
    "storage/store.py": {
        "WorkspaceStore.restore_problem": ("foreseen.workspace.restore",),
    },
    "storage/cache.py": {
        "Published._download_publishes": (
            "self.cache_dir",
            "self.objects",
        ),
        "Published.holds": (
            "self.cache_dir",
            "self.objects",
        ),
        "Published.object_bytes": (
            "self._download_publishes",
            "self.read_object",
            "self.read_object",
        ),
        "Published.sizes_of": (
            "self.listings",
            "self.listings",
            "self.listings",
            "self.read_sizes",
            "self.read_sizes",
        ),
        "Published.file_bytes": (
            "self.cache_dir",
            "self.listings",
            "self.listings",
            "self.object_bytes",
        ),
        "Published.file_size": (
            "self.cache_dir",
            "self.sizes_of",
        ),
        "_checkout_problem": (
            "_already_checked_out",
            "removal.swap_problem",
            "workspace.keep_write_bit",
        ),
        "_checkouts_problem": (
            "_checkout_problem",
            "_link_place",
            "_write_problem",
            "_write_problem",
            "foreseen.workspace.writable",
            "removal.swap_problem",
            "state_dir_mod.is_dir_lenient",
        ),
        "_cleanup_problem": (
            "_fresh_restore_orphans",
            "_target_token",
            "foreseen.workspace.remove",
            "foreseen.workspace.untouched",
            "removal.clear_problem",
            "state_dir_mod.is_dir_lenient",
        ),
        "_staging_in_problem": (
            "_cache_lock_found",
            "_sweep_lock_free",
            "_sweep_writable",
            "artifact_lock.flock_refused",
            "state_dir_mod.is_dir_lenient",
            "view.access",
            "view.access",
            "view.set_times",
            "view.time_set",
        ),
        "_sweep_lock_free": (
            "artifact_lock.flock_refused",
            "view.landing",
            "view.untouched",
        ),
        "restore_preflight_problem": (
            "_parent_dirs_problem",
            "_stale_cleanup_foreseen",
            "_write_problem",
            "foreseen.workspace.trial",
            "trial.bits",
            "trial.removal",
        ),
        "restore_problem": (
            "_parent_dirs_problem",
            "_stale_cleanup_foreseen",
            "bytecode.removal_problem",
            "published.file_size",
            "published.file_size",
            "removal.swap_problem",
            "state_dir_mod.is_dir_lenient",
            "view.access",
            "view.apply",
            "view.remove",
            "view.remove",
            "view.restore",
        ),
    },
    "storage/artifact_lock.py": {
        "flock_refused": (
            "view.resolve",
            "view.standing",
            "view.standing",
            "view.standing",
            "view.stat",
        ),
    },
    "remote/run_cache.py": {
        "_members": ("published.cache_dir",),
    },
    "status.py": {
        "_row_listings": ("published.cache_dir",),
    },
    "decision_inputs.py": {
        "Observer.outputs": ("stage_files.restore_outputs_to_hashes",),
        "try_skip_via_run_cache": ("stage_files.restore_outputs_to_hashes",),
    },
    "storage/resolution.py": {
        "resolution": (
            "found.looked",
            "found.looked",
            "found.made",
            "found.made",
            "found.path",
            "found.removed",
            "found.touched",
        ),
    },
    "storage/stage_files.py": {
        "restore_outputs_to_hashes": ("_checked_hash", "_record_changed"),
    },
    "storage/workspace.py": {
        "Foreseen.access": ("self._walk", "self.removed", "self.removed"),
        "Foreseen.entries": ("self._listed",),
        "Foreseen.entries_strict": ("self._listed",),
        "Foreseen._lstat": ("self._recorded_lstat",),
        "Foreseen._deletes_entry": ("self._walk",),
        "Foreseen._listed": ("self._restored_at", "self._walk", "self._writes_inside"),
        "Foreseen.removed": ("self._walk",),
        "Foreseen.resolve": ("disk.DISK.resolve", "disk.DISK.resolve", "self._walk"),
        "Foreseen.restored": ("_spelling_problem", "self._restored_at", "self._walk", "self._walk"),
        "Foreseen.untouched": ("self._walk",),
        "Foreseen._recorded_lstat": ("self._deletes_entry", "self._stat", "self._walk"),
        "Foreseen.keep_write_bit": ("self._add_bit",),
        "Foreseen.open_regular": ("self._touched_target",),
        "Foreseen._touched_target": (
            "_spelling_problem",
            "self._restored_at",
            "self._walk",
            "self.untouched",
        ),
        "Foreseen.unrestored_bytes": (
            "disk.DISK.unrestored_bytes",
            "disk.DISK.unrestored_bytes",
            "self._touched_target",
        ),
        "Foreseen.writes_inside": ("self._walk", "self._writes_inside"),
        "Foreseen.read_only": ("disk.DISK.read_only", "self._walk"),
        "Foreseen.writable": ("self._walk", "self.access", "self.removed"),
        "Foreseen._stat": ("self._walk",),
        "Foreseen.lexists": ("self._recorded_lstat",),
        "Foreseen.readlink": ("self._lstat", "self._walk"),
        "Foreseen.standing": (
            "self._walk",
            "self.removed",
        ),
        "read_bytes": ("published.file_bytes", "view.restored", "view.unrestored_bytes"),
    },
    "view_finder.py": {
        "ViewBackend._restored": ("_left_to_disk", "self.view.restored"),
        "ViewBackend.entry": ("self.foresee.view.import_entry",),
        "ViewBackend.flags": ("self._restored", "self.entry"),
        "ViewBackend.read_bytes": ("self._restored", "self.foresee.published.file_bytes"),
    },
    "restored_load.py": {
        "Overlay._route": ("found.path",),
        "Overlay._untouched": (
            "found.path",
            "found.reached",
            "found.touched",
            "self.backend.digest",
        ),
    },
    "restored_records.py": {
        "RecordsBackend.entry": ("self._projection",),
        "RecordsBackend.flags": ("self._projection",),
        "RecordsBackend.link": ("self._projection",),
        "RecordsBackend.listdir": ("self._projection",),
        "RecordsBackend.path_stats": ("self._projection",),
        "RecordsBackend.read_bytes": ("self._asked", "self._projection"),
        "RecordsBackend.searchable": ("self._projection",),
    },
}
"""Each function with a read ``OUTSIDE`` lists for one of ``CHECKED_REASONS``, and each function
outside a view's own code that gives the view to a reader listed for one of ``CALLER_CHECKS``, by
module and qualified name, with what it asks the view and the run's downloads (``Reads.checks``):
each call of a method of a view, each call that gives the view to a function of pivot that asks
it itself or to such a reader (``ReadContext.checkers``), and each attribute of one of
``decide_path_scan.ANSWERS`` it uses, as written, sorted. The guard holds each function to
exactly these, so a check dropped from it (or one added), and a new caller of such a reader, fails
until its reasons are read again. A check is pinned by its presence alone: neither its sense
(``found.touched`` where ``not found.touched`` was) nor its place before the read it guards. A
function that asks neither, as its callers ask for it, has none."""
WRITE_NAMES = frozenset(
    {
        "NamedTemporaryFile",
        "TemporaryDirectory",
        "TemporaryFile",
        "chmod",
        "chown",
        "copy2",
        "copyfile",
        "copymode",
        "copystat",
        "copytree",
        "fchmod",
        "fchown",
        "flock",
        "hardlink_to",
        "invalidate_caches",
        "lchmod",
        "lchown",
        "lockf",
        "makedirs",
        "mkdir",
        "mkdtemp",
        "mkfifo",
        "mknod",
        "mkstemp",
        "removedirs",
        "rename",
        "renames",
        "rmdir",
        "rmtree",
        "symlink",
        "symlink_to",
        "touch",
        "unlink",
        "utime",
        "write_bytes",
        "write_text",
    }
)
"""The name of each call that writes a path or takes a lock on one, on any receiver, or drops
the import system's caches of directories and path entries (``importlib.invalidate_caches``),
which a prediction's lookups leave as they found them."""

RUN_ONLY = (
    "No prediction makes these writes: only the run's own writes, and commands that decide no "
    + "stage, reach them."
)
TURNED_OFF = (
    "A prediction calls it, but none of its writes runs there: each needs what only the run "
    + "gives (no foresight, the run's writes ``StepWrites.run``, ``restore=True``, "
    + "``repair=True``, ``write=True``, a lock it took), which the function tests in another "
    + "form than a write switch, or leaves to the callee that tests it."
)
FLOCK_PROBE = (
    "It takes, itself or through the functions it calls (``artifact_lock.try_flock``), a lock "
    + "without waiting (the shared probe, or the run's own exclusive try on a prefix lock that "
    + "stands), on a file that stands, and lets it go at once, only to read whether the run's "
    + "lock would be refused or found held: it changes no file and waits for no process, though "
    + "a run's lock tried in that instant finds it taken."
)
CONTROL_WRITES = (
    "It writes only the project's control paths, which the run's removals and replacements never "
    + "reach (``ownership.control_path_refusal``): the state directory, with the state database, "
    + "secret-digest key and ignore files in it, the ``.pivot`` directory's ignore file and the "
    + "cache root's. Where a prediction reaches it, it makes the state directory or database where none "
    + "is, as the run makes them before any stage; opens the database (LMDB writes its own lock "
    + "file); saves the database's best-effort caches (file hashes, fingerprints, the forms of "
    + "lock files), each entry of "
    + "which its reader checks before it trusts one; or corrects the remote's index to the "
    + "remote's own listing (``status --remote``), as the next run reads it: never a workspace "
    + "path a stage reads or writes."
)
DATABASE_WRITE = (
    "It writes only the state database, a control path the run's removals and replacements never "
    + "reach, but whatever entries its caller hands it, a best-effort cache entry or a run record: "
    + "each caller answers for what it writes there."
)
HANDLE_RELEASE = (
    "It lets go of the locks its handle holds and closes their descriptors, and nothing else: "
    + "only the run's acquire (``LocalFlockLockService.acquire_many``, ``RUN_ONLY``) puts a lock "
    + "in a handle, and a prediction's (``StepWrites.lock``) holds none, so wherever it is called "
    + "it undoes only what the run's acquire did."
)

TEMPORARY_FILES = (
    "It writes only temporary files of an interpreter Pivot starts, in the system's temporary "
    + "directory or in memory: the directory in which the workers' watch keeps its notes "
    + "(``undeclared.watch``, removed at exit), the anonymous file the interpreter writes its report to "
    + "(``tempfile.TemporaryFile``, unlinked as it is made, in ``view_finder.overlay_child``, "
    + "which starts the one confirming where a worker would import a module and a probe of the "
    + "pool's start check), or a private copy of an extension module a restore of the "
    + "run's earlier writes changes, which that interpreter loads in place of the file "
    + "(``view_finder._Extensions.place``): an anonymous memory file (``os.memfd_create``), or, "
    + "where the system makes none, a file in a ``tempfile.TemporaryDirectory`` of its own, each "
    + "closed or removed once those interpreters end: never a workspace path a stage reads or "
    + "writes."
)
CHILD_CACHES = (
    "It drops an import finder's caches (``invalidate_caches``) only in an interpreter Pivot "
    + "starts (a probe of the pool's start check, the one confirming where a worker would import "
    + "a module): ``restored_load.Overlay.install``, which alone makes this finder, runs only "
    + "there, so this process's import caches stay as they were; it writes no file."
)
TERMINAL_OPEN = (
    "It opens the process's terminal for reading and writing, to show a credential prompt and "
    + "read its code (``remote.terminal``), giving the opener the terminal's path (``_open``, "
    + "``TERMINAL_PATH_OPEN``): ``/dev/tty``, as ``getpass`` opens it, or, where that does not "
    + "open and stdin is a terminal, that terminal by its name (``os.ttyname``). It writes to "
    + "that terminal only the prompt and its line's end, and sets the terminal's modes for the "
    + "read, which it puts back: echo off, as ``getpass`` sets it, and on stdin's own descriptor "
    + "non-canonical input too, as the reader edits the line itself there. It writes no "
    + "workspace or cache path."
)
TERMINAL_PATH_OPEN = (
    "It opens the path its caller gives for reading and writing (``remote.terminal._open``). It "
    + "writes no workspace or cache path only where its caller gives it a terminal's, so each "
    + "call is a write in its caller (``TERMINAL_OPEN``), whose read of it ``TERMINAL`` lists by "
    + "its text."
)

WRITE_REASONS: tuple[str, ...] = (
    RUN_ONLY,
    TURNED_OFF,
    FLOCK_PROBE,
    CONTROL_WRITES,
    TEMPORARY_FILES,
    CHILD_CACHES,
    DATABASE_WRITE,
    HANDLE_RELEASE,
    TERMINAL_OPEN,
    TERMINAL_PATH_OPEN,
)
"""Each reason a function may make writes outside a foreseen write point for."""

WRITE_CALLER_REASONS = frozenset({RUN_ONLY, TURNED_OFF, DATABASE_WRITE, TERMINAL_PATH_OPEN})
"""The write reasons whose claim holds only where the function is called: no prediction calls it,
each caller withholds what its writes need, or each caller decides what it writes (a terminal's
path included). A call of a function listed with one is a write in the caller too; a function
listed with any other write reason (``FLOCK_PROBE``, ``CONTROL_WRITES``, ``TEMPORARY_FILES``,
``CHILD_CACHES``, ``HANDLE_RELEASE``, ``TERMINAL_OPEN``) holds it wherever it is called, so its
callers answer for nothing (``decide_path_scan.write_helpers``)."""

WRITES_OUTSIDE: dict[str, dict[str, str]] = {
    "remote/terminal.py": {
        "_at_stdin": TERMINAL_OPEN,
        "_open": TERMINAL_PATH_OPEN,
        "_opened": TERMINAL_OPEN,
        "read_code_at_stdin": TERMINAL_OPEN,
    },
    "storage/store.py": {
        "WorkspaceStore._remove_checked": RUN_ONLY,
        "WorkspaceStore.finish_commit": RUN_ONLY,
        "WorkspaceStore.prepare_commit": RUN_ONLY,
        "WorkspaceStore.prepare_output": RUN_ONLY,
        "WorkspaceStore.remove_outputs": RUN_ONLY,
        "WorkspaceStore.restore_from_cache": RUN_ONLY,
        "WorkspaceStore.restore_problem": TURNED_OFF,
    },
    "storage/cache.py": {
        "_checkout_from_cache": RUN_ONLY,
        "_checkout_with_fallback": RUN_ONLY,
        "_checkouts_problem": TURNED_OFF,
        "_cleanup_fresh_restore_orphans": RUN_ONLY,
        "_cleanup_stale_restore_temps": RUN_ONLY,
        "_complete_tree": TURNED_OFF,
        "_copy_tree_member": RUN_ONLY,
        "_ensure_tree_complete": TURNED_OFF,
        "_make_writable": RUN_ONLY,
        "_mark_tree": RUN_ONLY,
        "_open_cache_lock": RUN_ONLY,
        "_place_from_object": RUN_ONLY,
        "_place_tree_member": RUN_ONLY,
        "_publish_tree": RUN_ONLY,
        "_put_back_checked": RUN_ONLY,
        "_remove_backup_left": RUN_ONLY,
        "_remove_checked": RUN_ONLY,
        "_rename_aside": RUN_ONLY,
        "_repair_tree_dir_files": RUN_ONLY,
        "_repair_tree_dir_isexec": RUN_ONLY,
        "_repair_tree_dir_layout": RUN_ONLY,
        "_replace_staged": RUN_ONLY,
        "_replace_tree_member": RUN_ONLY,
        "_restore_directory_from_cache": RUN_ONLY,
        "_restore_file_from_cache": RUN_ONLY,
        "_save_directory_to_cache": RUN_ONLY,
        "_save_file_to_cache": RUN_ONLY,
        "_stage_checkout": RUN_ONLY,
        "_staging_in": RUN_ONLY,
        "_store_directory": RUN_ONLY,
        "_store_file": RUN_ONLY,
        "_swap_in": RUN_ONLY,
        "_sweep_cache_temps": RUN_ONLY,
        "_writable_directories": RUN_ONLY,
        "atomic_write_file": RUN_ONLY,
        "copy_to_cache": RUN_ONLY,
        "linked_tree": RUN_ONLY,
        "missing_cache_objects": RUN_ONLY,
        "predate": RUN_ONLY,
        "protect": RUN_ONLY,
        "publish_cache_object": RUN_ONLY,
        "publish_hashed_output": RUN_ONLY,
        "remove_output": RUN_ONLY,
        "remove_output_checked": RUN_ONLY,
        "restore_from_cache": RUN_ONLY,
        "restore_lock": RUN_ONLY,
        "restore_missing_in_directory": RUN_ONLY,
        "restore_problem": TURNED_OFF,
        "save_to_cache": RUN_ONLY,
        "staged_cache_file": RUN_ONLY,
        "store_hashed_output": RUN_ONLY,
        "take_flock": RUN_ONLY,
        "unprotect": RUN_ONLY,
    },
    "storage/lock.py": {
        "StageLock._clear_other_instance_of": RUN_ONLY,
        "StageLock._write_instance_of": RUN_ONLY,
        "StageLock.record_instance_of": RUN_ONLY,
        "StageLock.write": RUN_ONLY,
        "_save_forms": CONTROL_WRITES,
        "_write_restart_proof": RUN_ONLY,
        "_write_serialized": RUN_ONLY,
        "remove_stage_files": RUN_ONLY,
    },
    "storage/artifact_lock.py": {
        "LocalFlockLockService._lock_one": RUN_ONLY,
        "LocalFlockLockService.acquire_many": RUN_ONLY,
        "LockHandle.release": HANDLE_RELEASE,
        "exclusive_try": FLOCK_PROBE,
        "try_flock": FLOCK_PROBE,
    },
    "storage/removal.py": {
        "_make_writable_and_retry": RUN_ONLY,
        "_rmtree": RUN_ONLY,
        "_rmtree_step": RUN_ONLY,
        "clear_path": RUN_ONLY,
        "make_parent_writable": RUN_ONLY,
        "unlink": RUN_ONLY,
    },
    "storage/bytecode.py": {"remove": RUN_ONLY},
    "executor/settle.py": {
        "StepWrites.restore": TURNED_OFF,
        "StepWrites.restore_row": TURNED_OFF,
        "_Settle._apply": TURNED_OFF,
        "_Settle._restore": TURNED_OFF,
        "_Settle._restore_row": TURNED_OFF,
        "_Settle.settle": TURNED_OFF,
        "foresee_stage": TURNED_OFF,
        "record_membership": RUN_ONLY,
        "settle_stage": RUN_ONLY,
    },
    "decision_inputs.py": {
        "Observer.local_row": TURNED_OFF,
        "Observer.outputs": TURNED_OFF,
        "try_skip_via_run_cache": TURNED_OFF,
    },
    "storage/stage_files.py": {
        "restore_outputs_to_hashes": TURNED_OFF,
    },
    "executor/tracked_restore.py": {
        "check_tracked": TURNED_OFF,
        "foresee_restore": TURNED_OFF,
        "restore_tracked": RUN_ONLY,
    },
    "storage/listing.py": {
        "store_object": RUN_ONLY,
        "write": RUN_ONLY,
    },
    "storage/state.py": {
        "StateDB._write_transaction": DATABASE_WRITE,
        "StateDB.add_no_commit_pvt_members": RUN_ONLY,
        "StateDB.apply_deferred_writes": RUN_ONLY,
        "StateDB.clear_fingerprint_caches": RUN_ONLY,
        "StateDB.delete_raw_many": DATABASE_WRITE,
        "StateDB.prune_run_cache": RUN_ONLY,
        "StateDB.prune_runs": RUN_ONLY,
        "StateDB.put_raw": RUN_ONLY,
        "StateDB.put_raw_many": DATABASE_WRITE,
        "StateDB.remote_hashes_add": CONTROL_WRITES,
        "StateDB.remote_hashes_remove": CONTROL_WRITES,
        "StateDB.remote_index_clear": CONTROL_WRITES,
        "StateDB.remote_set_url": CONTROL_WRITES,
        "StateDB.save_ast_hash_many": CONTROL_WRITES,
        "StateDB.save_file_hash_entries": CONTROL_WRITES,
        "StateDB.set_no_commit_instance_of": RUN_ONLY,
        "StateDB.write_run": RUN_ONLY,
        "_open_env": CONTROL_WRITES,
        "record_instance_of": RUN_ONLY,
    },
    "storage/ownership.py": {
        "record_members": RUN_ONLY,
    },
    "state_dir.py": {
        "create_gitignore_if_absent": CONTROL_WRITES,
        "make_state_dir": CONTROL_WRITES,
    },
    "remote/run_cache.py": {
        "stage_row": RUN_ONLY,
    },
    "storage/run_writes.py": {
        "disk_written": RUN_ONLY,
        "noting": RUN_ONLY,
    },
    "status.py": {
        "_Walk._decide": TURNED_OFF,
        "_walk": TURNED_OFF,
        "expand_current": TURNED_OFF,
        "get_import_status": TURNED_OFF,
        "get_tracked_files_status": TURNED_OFF,
        "stage_decisions": TURNED_OFF,
        "walk_decisions": TURNED_OFF,
        "walk_plan": TURNED_OFF,
        "walk_run_cache": TURNED_OFF,
    },
    "storage/track.py": {
        "_create_memo": RUN_ONLY,
        "_open_memo": TURNED_OFF,
        "_replace_memo": RUN_ONLY,
        "_unlink_memo": RUN_ONLY,
        "_write_memo": RUN_ONLY,
        "discover_import_pvt_files": TURNED_OFF,
        "discover_pvt_files": TURNED_OFF,
        "discover_pvt_files_and_update_memo": RUN_ONLY,
        "write_pvt_file": RUN_ONLY,
    },
    "engine/start.py": {
        "_Planning.tracked_links_refused": TURNED_OFF,
        "_registration": TURNED_OFF,
        "_tracked_files": TURNED_OFF,
    },
    "parameters.py": {
        "_create_secret_key": CONTROL_WRITES,
    },
    "fingerprint.py": {
        "_save_manifest_snapshot": CONTROL_WRITES,
        "invalidate_manifests_for_paths": RUN_ONLY,
    },
    "view_finder.py": {
        "_Extensions.place": TEMPORARY_FILES,
        "overlay_child": TEMPORARY_FILES,
    },
    "executor/core.py": {
        "StageCall.__call__": RUN_ONLY,
        "_WorkerPopen._launch": RUN_ONLY,
        "_get_executor": TEMPORARY_FILES,
        "_init_worker": RUN_ONLY,
        "_planned_restores": TURNED_OFF,
        "_restored": RUN_ONLY,
        "_run_inner": RUN_ONLY,
        "execute_stage_as_job": RUN_ONLY,
        "run": RUN_ONLY,
        "verify_tracked_files": TURNED_OFF,
    },
    "cli/helpers.py": {
        "expand_mapped_stages": TURNED_OFF,
        "resolve_run_targets": TURNED_OFF,
        "restorable_tracked_files": TURNED_OFF,
    },
    "restored_load.py": {
        "_EntryFinder.invalidate_caches": CHILD_CACHES,
    },
}
"""Each function, by module and qualified name, whose writes are not foreseen write points, with
its reason."""


def _helper_listed() -> frozenset[tuple[str, str]]:
    """Each function ``OUTSIDE`` lists with a read whose reason holds only where it is called
    (``CALLER_REASONS``): the readers of the guarded modules."""
    return frozenset(
        (module, function)
        for module, entries in OUTSIDE.items()
        for function, given in entries.items()
        if CALLER_REASONS & set(given.values())
    )


def _helper_checked(
    outside: Mapping[str, Mapping[str, Mapping[str, str]]],
    view_classes: frozenset[tuple[str, str]],
) -> frozenset[tuple[str, str]]:
    """Each function ``outside`` lists with a read whose claim can rest on a check each caller
    makes (``CALLER_CHECKS``), but a view's own code, whose call is the view: the readers a call
    that gives the view is a check of its caller for (``decide_path_scan.read_contexts``)."""
    return frozenset(
        (module, function)
        for module, entries in outside.items()
        for function, given in entries.items()
        if CALLER_CHECKS & set(given.values())
        and not _helper_view_code(module, function, view_classes)
    )


def _helper_unanswered(
    outside: Mapping[str, Mapping[str, Mapping[str, str]]],
    view_classes: frozenset[tuple[str, str]],
) -> frozenset[tuple[str, str]]:
    """The readers whose place in the run each caller must answer for (``PLACE_REASONS``), even
    where the caller gives them the view."""
    return frozenset(
        (module, function)
        for module, entries in outside.items()
        for function, given in entries.items()
        if PLACE_REASONS & set(given.values())
        and not _helper_view_code(module, function, view_classes)
    )


def _helper_run_alone(module: str) -> frozenset[str]:
    """The functions of ``module`` that no prediction calls: those ``WRITES_OUTSIDE`` lists
    ``RUN_ONLY``."""
    return frozenset(
        function
        for function, reason in WRITES_OUTSIDE.get(module, {}).items()
        if reason == RUN_ONLY
    )


def _helper_resolution(
    module: str = "m.py",
    *,
    sources: Mapping[str, ast.Module] | None = None,
    imports: Imports | None = None,
) -> Resolution:
    """What ``module`` is resolved by where the scan reads ``sources`` alone, the module's top
    imports ``imports`` (nothing where None), and no guarded module declares a write switch."""
    given = dict[str, ast.Module]() if sources is None else sources
    known = decide_path_resolution.definitions(given)
    factories = decide_path_resolution.factory_classes(given, known)
    return decide_path_resolution.Resolution(
        module,
        decide_path_resolution.Imports({}, {}) if imports is None else imports,
        known,
        factories,
        decide_path_resolution.classes(given, known, factories),
        {},
    )


def _helper_context(
    module: str = "m.py",
    *,
    readers: Iterable[tuple[str, str]] = (),
    disk: bool = False,
    run_alone: Iterable[str] = (),
    sources: Mapping[str, ast.Module] | None = None,
    imports: Imports | None = None,
) -> ReadContext:
    """The context of a module scanned with ``sources`` alone, which imports ``imports`` at its
    top (nothing where None) and declares no write switch."""
    resolution = _helper_resolution(module, sources=sources, imports=imports)
    return decide_path_scan.ReadContext(
        resolution,
        frozenset(readers),
        disk,
        frozenset(run_alone),
        NAMES,
        decide_path_scan.foresight_methods(resolution.definitions),
        frozenset(),
    )


def _helper_write_context(tree: ast.Module) -> WriteContext:
    """The context of the writes of ``tree``, the module ``m.py`` scanned alone, which imports
    nothing at its top, declares no write switch, and calls no write helper."""
    return decide_path_scan.WriteContext(
        _helper_resolution(sources={"m.py": tree}),
        frozenset(),
        decide_path_resolution.constants(tree),
        decide_path_scan.os_names(tree.body),
        WRITE_NAMES,
        decide_path_scan.openers({"m.py": tree}),
    )


def _helper_write_stops() -> frozenset[tuple[str, str]]:
    """Each function ``WRITES_OUTSIDE`` lists with a write reason that holds wherever it is
    called (not one of ``WRITE_CALLER_REASONS``)."""
    return frozenset(
        (module, function)
        for module, entries in WRITES_OUTSIDE.items()
        for function, reason in entries.items()
        if reason not in WRITE_CALLER_REASONS
    )


def _helper_write_fallback() -> frozenset[str]:
    """The method names a call on a receiver of no class the scan can tell is a write of
    (``WriteContext.fallback``): each method ``WRITES_OUTSIDE`` lists with a write reason whose
    callers answer for it (``WRITE_CALLER_REASONS``), ``write`` (``StageLock.write``) among
    them; the scan tells a file's own ``write`` apart, which is the open's."""
    return frozenset(
        function.rpartition(".")[2]
        for entries in WRITES_OUTSIDE.values()
        for function, reason in entries.items()
        if "." in function and reason in WRITE_CALLER_REASONS
    )


def _helper_unlisted(
    found: Mapping[str, Writes], outside: Mapping[str, Mapping[str, str]]
) -> dict[tuple[str, str], list[Call]]:
    """Each function's writes that are not foreseen write points, by module and function, where
    ``outside`` does not name it."""
    return {
        (module, function): calls
        for module, calls_of in found.items()
        for function, calls in calls_of.raw.items()
        if function not in outside.get(module, {})
    }


def _helper_unlisted_reads(
    found: Mapping[str, Reads], outside: Mapping[str, Mapping[str, Mapping[str, str]]]
) -> dict[tuple[str, str], list[tuple[str, Call]]]:
    """Each function's reads outside the view, by module and function, each with its key
    (``decide_path_scan.keyed``), whose key ``outside`` does not list for it: a read made more
    times than its entry lists keys is unlisted."""
    unlisted = {
        (module, function): [
            (key, call)
            for key, call in decide_path_scan.keyed(calls)
            if key not in outside.get(module, {}).get(function, {})
        ]
        for module, calls_of in found.items()
        for function, calls in calls_of.raw.items()
    }
    return {key: calls for key, calls in unlisted.items() if calls}


_NO_READ = "no read outside the view"
_NO_WRITE = "no write outside a foreseen write point"


def _helper_stale(
    found: Mapping[str, Writes], outside: Mapping[str, Mapping[str, str]]
) -> dict[tuple[str, str], str]:
    """What each entry of ``outside`` names that keeps it from fitting, by module and function:
    a module outside ``MODULES``, a function the module does not define, or one that makes no
    write outside a foreseen write point."""
    stale = dict[tuple[str, str], str]()
    for module, entries in outside.items():
        for function in entries:
            if module not in found:
                stale[module, function] = "not a module of MODULES"
            elif function != "<module>" and function not in found[module].functions:
                stale[module, function] = "no such function"
            elif function not in found[module].raw:
                stale[module, function] = _NO_WRITE
    return stale


def _helper_stale_reads(
    found: Mapping[str, Reads], outside: Mapping[str, Mapping[str, Mapping[str, str]]]
) -> dict[tuple[str, str], str]:
    """What each entry of ``outside`` names that keeps it from fitting, by module and function:
    a module outside ``MODULES``, a function the module does not define, one that makes no read
    outside the view, or each callee listed for it that it no longer reads outside the view."""
    stale = dict[tuple[str, str], str]()
    for module, entries in outside.items():
        for function, given in entries.items():
            if module not in found:
                stale[module, function] = "not a module of MODULES"
            elif function != "<module>" and function not in found[module].functions:
                stale[module, function] = "no such function"
            elif function not in found[module].raw:
                stale[module, function] = _NO_READ
            elif gone := sorted(
                set(given) - {key for key, _ in decide_path_scan.keyed(found[module].raw[function])}
            ):
                stale[module, function] = f"{_NO_READ} of {', '.join(gone)}"
    return stale


def _helper_checks(
    found: Mapping[str, Reads],
    outside: Mapping[str, Mapping[str, Mapping[str, str]]],
    view_classes: frozenset[tuple[str, str]],
) -> dict[tuple[str, str], tuple[str, ...]]:
    """What each function with a read ``outside`` lists for one of ``CHECKED_REASONS``, and each
    function outside a view's own code that gives the view to a reader ``outside`` lists for one
    of ``CALLER_CHECKS`` (``_helper_checked``), asks the view and the run's downloads
    (``Reads.checks``), sorted, by module and function, where it asks anything; and, in turn,
    each method of its class such a function asks through ``self``: a method that hands its read
    to one it calls (``Foreseen.entries``, which gives ``self._listed`` the listing it makes)
    leaves the checks that decide that read to the method."""
    checked = _helper_checked(outside, view_classes)
    held = {
        (module, function)
        for module in found
        for function, given in outside.get(module, {}).items()
        if CHECKED_REASONS & set(given.values())
    } | {
        (module, function)
        for module in found
        for function, calls in found[module].viewed.items()
        if not _helper_view_code(module, function, view_classes)
        and any(call.helper in checked for call in calls)
    }
    pending = list(held)
    while pending:
        module, function = pending.pop()
        owner = function.rpartition(".")[0]
        for call in found[module].checks.get(function, []):
            receiver, _, method = call.call.partition(".")
            asked = (module, f"{owner}.{method}")
            if (
                owner
                and receiver == "self"
                and asked not in held
                and asked[1] in found[module].functions
            ):
                held.add(asked)
                pending.append(asked)
    found_checks = {
        (module, function): tuple(
            sorted(call.call for call in found[module].checks.get(function, []))
        )
        for module, function in held
    }
    return {key: checks for key, checks in found_checks.items() if checks}


def _helper_unchecked(
    found: Mapping[str, Reads],
    outside: Mapping[str, Mapping[str, Mapping[str, str]]],
    checks: Mapping[str, Mapping[str, tuple[str, ...]]],
    view_classes: frozenset[tuple[str, str]],
) -> dict[tuple[str, str], str]:
    """Each function, by module and function, whose checks (``_helper_checks``) are not those
    ``checks`` gives it. A function ``checks`` pins is held to what it asks whether or not a
    reason still reaches it, so a caller that stops asking a pinned method is reported at the
    caller alone."""
    asked = _helper_checks(found, outside, view_classes)
    pinned = {
        (module, function): pin
        for module in found
        for function, pin in checks.get(module, {}).items()
    }
    for module, function in pinned.keys() - asked.keys():
        own = tuple(sorted(call.call for call in found[module].checks.get(function, [])))
        if own:
            asked[module, function] = own
    return {
        key: f"asks {asked.get(key, ())}, where CHECKS gives {pinned.get(key, ())}"
        for key in sorted(asked.keys() | pinned.keys())
        if asked.get(key, ()) != pinned.get(key, ())
    }


def _helper_read_findings(
    found: Mapping[str, Reads], view_classes: frozenset[tuple[str, str]]
) -> dict[tuple[str, str], list[str]]:
    """What the read guard holds against ``found``, by module and function: each read outside
    the view ``OUTSIDE`` does not list, each entry of it for these modules that no longer fits,
    each function whose checks are not those ``CHECKS`` gives, and each raw call no named
    exception lets read (``_helper_bypasses``) that is not already unlisted."""
    findings = collections.defaultdict[tuple[str, str], list[str]](list)
    unlisted = _helper_unlisted_reads(found, OUTSIDE)
    for key, calls in unlisted.items():
        findings[key].append("unlisted: " + ", ".join(read for read, _ in calls))
    entries = {module: OUTSIDE[module] for module in found if module in OUTSIDE}
    for key, why in _helper_stale_reads(found, entries).items():
        findings[key].append(why)
    for key, why in _helper_unchecked(found, OUTSIDE, CHECKS, view_classes).items():
        findings[key].append(why)
    for key, calls in _helper_bypasses(found, view_classes, EXCEPTIONS).items():
        unseen = {read for read, _ in unlisted.get(key, [])}
        listed = [call for call in calls if call not in unseen]
        if listed:
            findings[key].append("reads past the view: " + ", ".join(listed))
    return dict(findings)


def _helper_viewing_function(reads: Mapping[str, Reads]) -> tuple[str, str]:
    """The first function, in the order of ``MODULES`` and then by name, that reads through the
    view, makes no read outside it and is not outside: a decide-path read the guard holds."""
    return next(
        (module, function)
        for module in MODULES
        for function in sorted(reads[module].viewed)
        if function not in reads[module].raw and function not in OUTSIDE.get(module, {})
    )


def _helper_deciding_function(
    reads: Mapping[str, Reads],
    writes: Mapping[str, Writes],
    contexts: Mapping[str, WriteContext],
) -> tuple[str, str]:
    """The first function, in the order of ``MODULES`` and then by name, of a module that imports
    ``storage/cache.py`` as ``cache``, that reads through the view, makes no read outside it and
    no write, and is on neither outside list: a decide-path function the guard holds."""
    return next(
        (module, function)
        for module in MODULES
        if contexts[module].resolution.imports.modules.get("cache") == "storage/cache.py"
        for function in sorted(reads[module].viewed)
        if function not in reads[module].raw
        and function not in OUTSIDE.get(module, {})
        and function not in writes[module].raw
        and function not in writes[module].foreseen
        and function not in WRITES_OUTSIDE.get(module, {})
    )


def _helper_switch(writes: Mapping[str, Writes], *, returns: bool) -> tuple[str, str, int]:
    """The first write switch, in the order of ``MODULES`` and then by function, of a function not
    on ``WRITES_OUTSIDE``, whose other branch than the run's ends in ``return`` or ``raise`` where
    ``returns``: its module, its function, and its place among the function's switches."""
    return next(
        (module, function, index)
        for module in MODULES
        for function, switches in sorted(writes[module].switches.items())
        if function not in WRITES_OUTSIDE.get(module, {})
        for index, switch in enumerate(switches)
        if not returns
        or (switch.other_branch and isinstance(switch.other_branch[-1], ast.Return | ast.Raise))
    )


def _helper_with_switched_write(
    context: WriteContext,
    function: str,
    index: int,
    where: Literal["run", "other", "after"],
    write: str,
) -> Writes:
    """The writes of the module of ``context``, parsed from pivot's source, with ``write`` made
    first in the run's or the other branch of the ``index``-th write switch of ``function``, or
    right after it."""
    tree = decide_path_resolution.parse(context.resolution.module)
    switch = decide_path_scan.module_writes(context, tree).switches[function][index]
    statement = ast.parse(write).body[0]
    match where:
        case "run":
            switch.run_branch.insert(0, statement)
        case "other":
            switch.other_branch.insert(0, statement)
        case "after":
            switch.block.insert(switch.position + 1, statement)
    return decide_path_scan.module_writes(context, tree)


def _helper_added(before: Iterable[Call], after: Iterable[Call]) -> list[str]:
    """The callees of ``after`` beyond those of ``before``."""
    added = collections.Counter(found.call for found in after) - collections.Counter(
        found.call for found in before
    )
    return sorted(added.elements())


def _helper_definition(tree: ast.Module, qualname: str) -> ast.AST:
    """The function or class ``tree`` defines under the qualified name ``qualname``
    (``StageLock._load``, ``outer.<locals>.inner``), found by its parts, scanning nothing; the
    module itself for ``""``."""
    body: list[ast.stmt] = tree.body
    found: ast.AST = tree
    for part in qualname.replace(".<locals>.", ".").split(".") if qualname else []:
        found = next(
            statement
            for statement in body
            if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            and statement.name == part
        )
        body = found.body
    return found


def _helper_function(tree: ast.Module, qualname: str) -> Function:
    """The function ``tree`` defines under the qualified name ``qualname``
    (``_helper_definition``)."""
    found = _helper_definition(tree, qualname)
    assert isinstance(found, ast.FunctionDef | ast.AsyncFunctionDef), f"{qualname} is a function"
    return found


def _helper_with_call(module: str, function: str, call: str) -> ast.Module:
    """``module``, parsed from pivot's source, with ``function`` making the call ``call`` first."""
    tree = decide_path_resolution.parse(module)
    _helper_function(tree, function).body[:0] = ast.parse(call).body
    return tree


def _helper_lines(found: Mapping[tuple[str, str], object]) -> str:
    """``found``, one ``module: function: value`` line each."""
    return "".join(
        f"\n  {module}: {function}: {value}" for (module, function), value in sorted(found.items())
    )


def _helper_reason_keys() -> dict[str, str]:
    """The name each reason of ``REASONS`` and ``WRITE_REASONS`` is bound to in this module, by
    its text: the key the guard comment on the pull request names it by."""
    given = frozenset((*REASONS, *WRITE_REASONS))
    return {
        value: name
        for name, value in globals().items()
        if isinstance(value, str) and value in given
    }


def _helper_writes_by_reason(
    outside: Mapping[str, Mapping[str, str]], reasons: Iterable[str]
) -> list[str]:
    """For each of ``reasons``, its key, then one line for each module of ``MODULES`` with the
    functions ``outside`` gives it for."""
    keys = _helper_reason_keys()
    lines = list[str]()
    for reason in reasons:
        lines.append(keys[reason])
        lines.extend(
            f"  {module}: "
            + ", ".join(
                function
                for function, given in sorted(outside.get(module, {}).items())
                if given == reason
            )
            for module in MODULES
            if reason in outside.get(module, {}).values()
        )
    return lines


def _helper_reads_by_reason(
    outside: Mapping[str, Mapping[str, Mapping[str, str]]], reasons: Iterable[str]
) -> list[str]:
    """For each of ``reasons``, its key, then one line for each module of ``MODULES`` with the
    reads ``outside`` gives it for: each function with its callees."""
    keys = _helper_reason_keys()
    lines = list[str]()
    for reason in reasons:
        lines.append(keys[reason])
        for module in MODULES:
            functions = [
                function
                + "("
                + ", ".join(callee for callee, given in sorted(entry.items()) if given == reason)
                + ")"
                for function, entry in sorted(outside.get(module, {}).items())
                if reason in entry.values()
            ]
            if functions:
                lines.append(f"  {module}: " + "; ".join(functions))
    return lines


def pr_body(part: Literal["body", "lists", "all"] = "all") -> str:
    """What the guard comment on the pull request prints: the module list and each reason's text
    once under its key (``part`` ``"body"``), the two outside lists, each reason's key, then what
    it holds, by module (``"lists"``), or both (``"all"``)."""
    keys = _helper_reason_keys()
    body = [
        "The guard's modules (`tests/test_decide_path_reads.py`, `MODULES`): "
        + ", ".join(f"`{module}`" for module in MODULES)
        + ".",
        "",
        "Each reason, under the key the lists of reads and writes left outside name it by "
        + "(`REASONS` for reads, `WRITE_REASONS` for writes):",
        *(f"- `{keys[reason]}`: {reason}" for reason in (*REASONS, *WRITE_REASONS)),
    ]
    lists = [
        "Reads left outside the view (`OUTSIDE`), under each reason's key, by module: each "
        + "function with the callees it reads as written. Each raw call outside a view's own code "
        + "needs its own named exception (`EXCEPTIONS`), with its reason and case. "
        + "`NOT_CONTENT` classifies the non-content reasons; `DELEGATED_CONTENT` names the calls "
        + "of the one checked native-archive delegation. A reason alone exempts no call. "
        + "Each function with a read whose reason rests on the view or the run's downloads, and "
        + "each caller of a reader whose reason rests on callers' checks, makes exactly the "
        + "checks that `CHECKS` gives it.",
        "```text",
        *_helper_reads_by_reason(OUTSIDE, REASONS),
        "```",
        "",
        "Writes outside a foreseen write point (the branch of a test on a write switch that "
        + "the run alone takes: a foresight that is None, or `RunWrites` given), under each "
        + "reason's key, by module (`WRITES_OUTSIDE`). "
        + decide_path_scan.WRITE_SCAN,
        "```text",
        *_helper_writes_by_reason(WRITES_OUTSIDE, WRITE_REASONS),
        "```",
    ]
    match part:
        case "body":
            return "\n".join(body)
        case "lists":
            return "\n".join(lists)
        case "all":
            return "\n".join([*body, "", *lists])


@pytest.fixture(scope="module")
def sources() -> dict[str, ast.Module]:
    return decide_path_resolution.sources(
        {module: decide_path_resolution.parse(module) for module in MODULES}
    )


@pytest.fixture(scope="module")
def resolutions(sources: dict[str, ast.Module]) -> dict[str, Resolution]:
    return decide_path_resolution.resolutions(sources, MODULES)


@pytest.fixture(scope="module")
def view_classes(resolutions: dict[str, Resolution]) -> frozenset[tuple[str, str]]:
    return next(iter(resolutions.values())).classes.view_classes


MODULE_PARAMETERS: dict[tuple[str, str], dict[str, str]] = {
    ("import_origin.py", "report_worker_origins"): {"processes": "origin_processes.py"},
    ("import_origin.py", "_apart"): {"processes": "origin_processes.py"},
}
"""Each parameter that holds a module of pivot every caller gives, by function: the confirming
program is given ``origin_processes`` (``loaded_source._confirm``'s command, the child's
``_CONFIRM_PROGRAM``) and hands it on, so its process starts are that module's
(``decide_path_scan.ReadContext.module_parameters``)."""


@pytest.fixture(scope="module")
def read_contexts(
    sources: dict[str, ast.Module],
    view_classes: frozenset[tuple[str, str]],
    resolutions: dict[str, Resolution],
) -> dict[str, ReadContext]:
    return decide_path_scan.read_contexts(
        sources,
        MODULES,
        _helper_listed(),
        {module: _helper_run_alone(module) for module in MODULES},
        NAMES,
        _helper_checked(OUTSIDE, view_classes),
        _helper_unanswered(OUTSIDE, view_classes),
        resolutions,
        module_parameters=MODULE_PARAMETERS,
    )


@pytest.fixture(scope="module")
def reads(
    sources: dict[str, ast.Module], read_contexts: dict[str, ReadContext]
) -> dict[str, Reads]:
    return {
        module: decide_path_scan.module_reads(read_contexts[module], sources[module])
        for module in MODULES
    }


@pytest.fixture(scope="module")
def write_contexts(
    sources: dict[str, ast.Module], resolutions: dict[str, Resolution]
) -> dict[str, WriteContext]:
    return decide_path_scan.write_contexts(
        sources, MODULES, WRITE_NAMES, _helper_write_stops(), _helper_write_fallback(), resolutions
    )


@pytest.fixture(scope="module")
def writes(
    sources: dict[str, ast.Module], write_contexts: dict[str, WriteContext]
) -> dict[str, Writes]:
    return {
        module: decide_path_scan.module_writes(write_contexts[module], sources[module])
        for module in MODULES
    }


def test_decide_path_modules_are_pivot_sources() -> None:
    """``MODULES``, the module list the guard comment on the pull request prints (``pr_body``),
    names each module once, each a source file of pivot; each entry of either outside list is in
    one of them, and gives one of its reasons (``REASONS``, ``WRITE_REASONS``), each of which some
    entry gives and one name of this module holds, the key the guard comment names it by."""
    missing = [
        module for module in MODULES if not (decide_path_resolution.SOURCE / module).is_file()
    ]
    assert missing == [], (
        f"MODULES names a module pivot's source ({decide_path_resolution.SOURCE}) lacks"
    )
    assert len(set(MODULES)) == len(MODULES), f"MODULES names a module twice: {MODULES}"
    assert sorted(set(OUTSIDE) - set(MODULES)) == [], "OUTSIDE names a module outside MODULES"
    given = {
        reason
        for entries in OUTSIDE.values()
        for entry in entries.values()
        for reason in entry.values()
    }
    assert sorted(given - set(REASONS)) == [], "an OUTSIDE entry gives a reason outside REASONS"
    assert sorted(set(REASONS) - given) == [], "a reason of REASONS that no OUTSIDE entry gives"
    assert sorted(set(NOT_CONTENT) - set(REASONS)) == [], (
        "a named exception (NOT_CONTENT) that is no reason of REASONS"
    )
    assert sorted(set(WRITES_OUTSIDE) - set(MODULES)) == [], (
        "WRITES_OUTSIDE names a module outside MODULES"
    )
    written = {reason for entries in WRITES_OUTSIDE.values() for reason in entries.values()}
    assert sorted(written - set(WRITE_REASONS)) == [], (
        "a WRITES_OUTSIDE entry gives a reason outside WRITE_REASONS"
    )
    assert sorted(set(WRITE_REASONS) - written) == [], (
        "a reason of WRITE_REASONS that no WRITES_OUTSIDE entry gives"
    )
    reasons = (*REASONS, *WRITE_REASONS)
    bound = [
        name for name, value in globals().items() if isinstance(value, str) and value in reasons
    ]
    assert len(set(reasons)) == len(bound) == len(reasons), (
        "each reason has a text of its own, bound to one name: its key in the guard comment"
    )


def test_every_read_outside_the_view_is_on_the_outside_list(reads: dict[str, Reads]) -> None:
    """Each read, in a module of ``MODULES``, that is not through the view, by module and
    function, whose key, each making counted (``decide_path_scan.keyed``), ``OUTSIDE`` does not
    list for its function: none."""
    unlisted = {
        key: ", ".join(f"line {found.line}: {read}" for read, found in calls)
        for key, calls in _helper_unlisted_reads(reads, OUTSIDE).items()
    }

    assert unlisted == {}, (
        "read through the view (state_dir.View) in these functions, or put each read on OUTSIDE "
        + f"under its function and callee with the reason that fits it: {_helper_lines(unlisted)}"
    )


def test_every_outside_entry_still_reads_outside_the_view(reads: dict[str, Reads]) -> None:
    """Each entry of ``OUTSIDE`` that names a function that does not exist, or a callee its
    function no longer reads outside the view: none."""
    stale = _helper_stale_reads(reads, OUTSIDE)

    assert stale == {}, f"remove these entries from OUTSIDE: {_helper_lines(stale)}"


def test_each_listed_function_makes_the_checks_its_reasons_rest_on(
    reads: dict[str, Reads], view_classes: frozenset[tuple[str, str]]
) -> None:
    """Each function with a read ``OUTSIDE`` lists for one of ``CHECKED_REASONS``, and each
    caller that gives the view to a reader listed for one of ``CALLER_CHECKS``, asks the view and
    the run's downloads exactly what ``CHECKS`` gives it (``Reads.checks``): a check dropped from
    it, or one added, and a new such caller, fails until its reasons are read again."""
    unchecked = _helper_unchecked(reads, OUTSIDE, CHECKS, view_classes)

    assert unchecked == {}, (
        "read these functions' listed reasons again, then give CHECKS what each asks the view "
        + f"and the run's downloads: {_helper_lines(unchecked)}"
    )


@pytest.mark.parametrize(
    "dropped",
    [
        pytest.param(None, id="control-every-pin-kept"),
        pytest.param("Foreseen.untouched", id="the-pin-of-a-check-open-regular-asks-through-self"),
        pytest.param(
            "Foreseen._listed", id="the-pin-of-the-listing-the-entries-hand-their-read-to"
        ),
    ],
)
def test_a_method_a_listed_method_asks_through_self_is_pinned(
    reads: dict[str, Reads], view_classes: frozenset[tuple[str, str]], dropped: str | None
) -> None:
    """``Foreseen.untouched`` and ``Foreseen._listed`` make no read outside the view, so no
    reason reaches them; a method listed for one of ``CHECKED_REASONS`` asks each through
    ``self`` (``Foreseen.open_regular``, ``Foreseen.entries``), so the checks each makes decide
    that method's read, and ``CHECKS`` pins them too (``_helper_checks``): a pin of one dropped
    is reported there."""
    module = "storage/workspace.py"
    checks = {
        **CHECKS,
        module: {function: pin for function, pin in CHECKS[module].items() if function != dropped},
    }
    findings = (
        {}
        if dropped is None
        else {(module, dropped): f"asks {CHECKS[module][dropped]}, where CHECKS gives ()"}
    )

    assert _helper_unchecked(reads, OUTSIDE, checks, view_classes) == findings, (
        "a method a listed method asks through self is held to its pin"
    )


def _helper_view_code(module: str, function: str, view_classes: frozenset[tuple[str, str]]) -> bool:
    """Whether ``function`` of ``module`` is a view's own code, or the cache model's: in the
    view's own modules (``VIEW_MODULES``), a method of a view type
    (``decide_path_resolution.view_classes``: ``view_finder.ViewBackend``, a child's
    ``restored_records.RecordsBackend``), a function the view's code calls (``VIEW_CALLED``) or
    one defined inside such a function, or a method of the walk's model of the cache
    (``CACHE_MODEL``)."""
    owner = (module, function.partition(".")[0])
    return (
        module in VIEW_MODULES
        or owner in view_classes
        or owner == CACHE_MODEL
        or (module, function.partition(".<locals>.")[0]) in VIEW_CALLED
    )


def _helper_bypasses(
    found: Mapping[str, Reads],
    view_classes: frozenset[tuple[str, str]],
    exceptions: Mapping[str, Mapping[str, Collection[str]]],
) -> dict[tuple[str, str], list[str]]:
    """Each raw call outside a view's own code (``_helper_view_code``), by module and function,
    but one ``exceptions`` names by its call, whatever reason ``OUTSIDE`` lists it for: a read
    that is neither a call of a function of pivot nor a use of the disk, and a call that gives no
    view to a reader whose own raw reads the guard does not hold (``_helper_unheld``)."""
    bypasses = {
        (module, function): [
            key
            for key, call in decide_path_scan.keyed(calls)
            if not call.disk
            and (call.helper is None or _helper_unheld(call.helper, view_classes))
            and key not in exceptions.get(module, {}).get(function, ())
        ]
        for module, reads_of in found.items()
        for function, calls in reads_of.raw.items()
        if not _helper_view_code(module, function, view_classes)
    }
    return {key: calls for key, calls in bypasses.items() if calls}


def _helper_unheld(helper: tuple[str, str], view_classes: frozenset[tuple[str, str]]) -> bool:
    """Whether the function ``helper`` makes raw reads the guard lets pass where it makes them:
    a view's own code (``dir_entries``, ``resolution`` and ``view_permissions`` helpers, whose
    reads answer for the view's caller), or a function of a module outside ``MODULES`` (a reader
    the scan finds there, whose reads no exception names). A call of one that gives it no view is
    a raw call in its caller."""
    return helper[0] not in MODULES or _helper_view_code(*helper, view_classes)


def test_only_a_views_own_code_reads_workspace_or_cache_content_on_the_disk(
    reads: dict[str, Reads], view_classes: frozenset[tuple[str, str]]
) -> None:
    """Each raw call outside a view's own code needs a named exception (``EXCEPTIONS``), whatever
    reason ``OUTSIDE`` gives it. The view's own code is its module, a view type's methods, the
    functions its code calls (``VIEW_CALLED``), and the cache model's methods. Exceptions read
    no content the run's earlier writes change, except the checked native archive delegation
    that ``DELEGATED_CONTENT`` names."""
    bypasses = _helper_bypasses(reads, view_classes, EXCEPTIONS)

    assert bypasses == {}, (
        "read these paths through a View method, not on the disk past the view: "
        + _helper_lines(bypasses)
    )


@pytest.mark.parametrize(
    ("module", "function", "key"),
    [
        pytest.param(module, function, key, id=f"{module}:{function}:{key}"[:120])
        for module, functions in EXCEPTIONS.items()
        for function, keys in functions.items()
        for key in keys
    ],
)
def test_each_exception_lets_its_call_read_on_the_disk(
    reads: dict[str, Reads],
    view_classes: frozenset[tuple[str, str]],
    module: str,
    function: str,
    key: str,
) -> None:
    """Each named exception is its own case: a raw call outside a view's own code, listed for a
    non-content reason or a call of the single checked native archive delegation. With the same
    entry and reason, removing only its exception reports the call. A rule that exempts by reason
    alone would pass that call too, and fails here."""
    found = {module: reads[module]}
    others = {
        **EXCEPTIONS,
        module: {
            **EXCEPTIONS[module],
            function: tuple(other for other in EXCEPTIONS[module][function] if other != key),
        },
    }

    assert (
        [
            (made.helper is None or _helper_unheld(made.helper, view_classes), made.disk)
            for written, made in decide_path_scan.keyed(reads[module].raw.get(function, []))
            if written == key
        ],
        _helper_view_code(module, function, view_classes),
        (
            OUTSIDE.get(module, {}).get(function, {}).get(key) in NOT_CONTENT
            or DELEGATED_CONTENT.get((module, function, key))
            == OUTSIDE.get(module, {}).get(function, {}).get(key)
        ),
        key in _helper_bypasses(found, view_classes, EXCEPTIONS).get((module, function), []),
        key in _helper_bypasses(found, view_classes, others).get((module, function), []),
    ) == ([(True, False)], False, True, False, True), (
        f"{module}: {function}: {key} is a raw call outside a view's own code, listed for a "
        + "reason of no content, which only its exception lets read on the disk"
    )


def test_each_named_exception_rests_on_a_reason_of_no_content() -> None:
    """Each call a named exception lets read is listed for a reason of ``NOT_CONTENT``, but the
    calls ``DELEGATED_CONTENT`` names with their reason; each reason of ``NOT_CONTENT`` is one
    the guard gives."""
    content_exceptions = [
        (module, function, key)
        for module, functions in EXCEPTIONS.items()
        for function, listed in functions.items()
        for key in listed
        if OUTSIDE.get(module, {}).get(function, {}).get(key) not in NOT_CONTENT
        and DELEGATED_CONTENT.get((module, function, key))
        != OUTSIDE.get(module, {}).get(function, {}).get(key)
    ]

    assert (sorted(content_exceptions), NOT_CONTENT - set(REASONS)) == ([], set[str]()), (
        "rest each named exception on a reason of no content"
    )


@pytest.mark.parametrize(
    "reason",
    sorted([*NOT_CONTENT, NATIVE_ARCHIVE], key=_helper_reason_keys().__getitem__),
    ids=lambda reason: _helper_reason_keys()[reason],
)
@pytest.mark.parametrize(
    ("call", "bypassed"),
    [
        pytest.param("os.scandir(directory)", ["os.scandir(directory)"], id="a-raw-listing"),
        pytest.param("view.listdir(directory)", [], id="a-listing-through-the-view"),
    ],
)
def test_a_reason_does_not_exempt_another_call(
    monkeypatch: pytest.MonkeyPatch, reason: str, call: str, bypassed: list[str]
) -> None:
    """A new content read in a function with exceptions stays a read under every allow-reason.
    Reading the same directory through the view (``listdir``, a read the guard holds by its name
    on anything but a view) needs no exception."""
    module, function = "storage/cache.py", "walk_artifact_members"
    tree = ast.parse(f"def {function}(directory, view: View):\n    return {call}\n")
    context = _helper_context(module, sources={module: tree})
    found = {module: decide_path_scan.module_reads(context, tree)}
    monkeypatch.setitem(OUTSIDE, module, {function: {call: reason}})

    assert (
        _helper_bypasses(found, context.resolution.classes.view_classes, EXCEPTIONS).get(
            (module, function), []
        )
        == bypassed
    ), "a reason alone permits no new raw call"


def test_each_caller_reason_rests_on_a_check_a_place_or_what_the_caller_gives() -> None:
    """Each reason whose claim holds only where the function is called (``CALLER_REASONS``) rests
    on a check its caller makes through the view (``CALLER_CHECKS``), on where it runs
    (``PLACE_REASONS``, which a view given answers for none of), or on what its caller gives in
    place of the disk (a parameter's own value, ``DISK_DEFAULT``; the changes its view records,
    ``WORKER_CONFIRM``; the terminal's path, ``TERMINAL_PATH``), one alone: a caller reason the
    guard gains is read as one of them."""
    given = frozenset({DISK_DEFAULT, WORKER_CONFIRM, TERMINAL_PATH})
    keys = _helper_reason_keys()

    assert (
        sorted(keys[reason] for reason in CALLER_REASONS - CALLER_CHECKS - PLACE_REASONS - given),
        sorted(
            keys[reason]
            for reason in (CALLER_CHECKS & PLACE_REASONS)
            | (CALLER_CHECKS & given)
            | (PLACE_REASONS & given)
        ),
        sorted(keys[reason] for reason in (CALLER_CHECKS | PLACE_REASONS | given) - CALLER_REASONS),
    ) == ([], [], []), "read each caller reason as a check, a place, or what the caller gives"


_VIEW_SOURCES = {place: decide_path_resolution.parse(place) for place in VIEW_MODULES}
"""The view's modules, from pivot's source, which the derivation tests change in place."""


@pytest.mark.parametrize(
    ("added", "removed", "gained", "lost"),
    [
        pytest.param(
            "def control(self, path):\n    return state_dir_mod.control_paths(path)\n",
            None,
            [("state_dir.py", "control_paths")],
            [],
            id="a-helper-the-view-comes-to-call-is-its-own",
        ),
        pytest.param(
            None,
            "writable",
            [],
            [("state_dir.py", "writable")],
            id="a-rule-the-view-stops-calling-is-not-its-own",
        ),
        pytest.param(None, None, [], [], id="the-views-modules-as-they-are"),
    ],
)
def test_the_views_own_code_is_what_its_modules_call(
    added: str | None,
    removed: str | None,
    gained: list[tuple[str, str]],
    lost: list[tuple[str, str]],
) -> None:
    """``VIEW_CALLED`` is read from the view's modules, so it follows their calls: a call the
    run's view comes to make (``state_dir.control_paths``, which no view calls now) makes the
    callee the view's own, and a method both views drop (``writable``, which calls
    ``state_dir.writable``) makes its callee no longer the view's; the modules as they stand give
    ``VIEW_CALLED`` itself, which holds the record's methods the view calls (``Restores.mode``,
    ``Projected.status``) and no method of the record no view calls."""
    trees = copy.deepcopy(_VIEW_SOURCES)
    for tree in trees.values():
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name in {"Disk", "Foreseen"}:
                if added is not None and node.name == "Disk":
                    node.body.extend(ast.parse(added).body)
                if removed is not None:
                    node.body = [
                        method
                        for method in node.body
                        if not (isinstance(method, ast.FunctionDef) and method.name == removed)
                    ]
    derived = _helper_view_called(trees)

    assert (sorted(derived - VIEW_CALLED), sorted(VIEW_CALLED - derived)) == (gained, lost), (
        "the view's own code follows what the view's modules call"
    )


def test_each_view_helper_is_the_views_own_code(view_classes: frozenset[tuple[str, str]]) -> None:
    """``VIEW_HELPER`` says the view's code calls the function, and that any other caller that
    gives it no view answers for it: each function ``OUTSIDE`` lists for it is a view's own code
    (``_helper_view_code``), so a call of it from any other function that gives it no view is a
    raw call there, which needs a named exception (``_helper_unheld``), as
    ``ownership._metadata_controls``' call of ``resolution.resolution`` has."""
    listed = sorted(
        (module, function)
        for module, entries in OUTSIDE.items()
        for function, given in entries.items()
        if VIEW_HELPER in given.values() and not _helper_view_code(module, function, view_classes)
    )

    assert listed == [], "list each of these for its own reason, or make it the view's own code"


_VIEW_METHODS = "".join(
    f"    def {method.name}(self, *args):\n        return args\n\n"
    for node in decide_path_resolution.parse("state_dir.py").body
    if isinstance(node, ast.ClassDef) and node.name == "View"
    for method in node.body
    if isinstance(method, ast.FunctionDef | ast.AsyncFunctionDef)
)
"""A class body that defines every method the view's protocol (``state_dir.View``) declares."""


def test_the_views_own_modules_are_the_named_ones() -> None:
    """The modules of ``MODULES`` that define a class with every method of the view's protocol
    are the view's own modules the guard names (``VIEW_MODULES``): a class that comes to define
    them in another module fails here, where the scans still hold that module's uses of the disk
    (``test_a_class_with_every_view_method_makes_no_module_the_views``)."""
    derived = decide_path_resolution.view_modules(
        {place: decide_path_resolution.parse(place) for place in MODULES}
    )

    assert sorted(derived) == list(VIEW_MODULES), (
        "name a new view's module in decide_path_resolution.VIEW_MODULES, or give its class "
        + "another protocol than the view's"
    )


@pytest.mark.parametrize(
    ("module", "raw"),
    [
        pytest.param(
            "storage/ownership.py",
            ["disk.DISK"],
            id="a-class-with-every-view-method-in-another-module",
        ),
        pytest.param("storage/disk.py", [], id="control-the-same-class-in-a-named-view-module"),
    ],
)
def test_a_class_with_every_view_method_makes_no_module_the_views(
    module: str, raw: list[str]
) -> None:
    """A module that defines a class with every method of the view's protocol is the view's for
    the scans only where the guard names it (``VIEW_MODULES``): elsewhere its use of the disk is
    a read, and ``test_the_views_own_modules_are_the_named_ones`` reports the module."""
    tree = ast.parse(
        "from pivot.storage import disk\n\n\nclass Mirror:\n"
        + _VIEW_METHODS
        + "\n\ndef f(path):\n    return disk.DISK.lstat(path)\n"
    )
    sources = {module: tree}
    context = decide_path_scan.read_contexts(sources, [module], (), {}, NAMES, ())[module]
    found = decide_path_scan.module_reads(context, tree)

    assert (
        sorted(decide_path_resolution.view_modules(sources)),
        [read.call for read in found.raw.get("f", [])],
    ) == ([module], raw), "only a module the guard names is the view's"


@pytest.mark.parametrize(
    ("call", "reason", "reported"),
    [
        pytest.param(
            "resolution.disk_entry(str(output_path))",
            NOT_PREDICTED,
            True,
            id="a-view-helper-called-with-no-view-listed-for-no-prediction",
        ),
        pytest.param(
            "resolution.resolution(output_path, None, whole=True)",
            CONTROL_PATHS,
            True,
            id="the-views-walk-made-with-no-view-listed-for-control-paths",
        ),
        pytest.param(
            "os.lstat(output_path)", CONTROL_PATHS, True, id="a-raw-read-listed-for-control-paths"
        ),
        pytest.param(
            "track.discover_pvt_files(pathlib.Path(root), view=view, published=published)",
            START,
            False,
            id="control-a-reader-whose-reads-the-guard-holds",
        ),
    ],
)
def test_a_call_of_a_reader_whose_reads_pass_where_it_makes_them_needs_a_named_exception(
    read_contexts: dict[str, ReadContext],
    view_classes: frozenset[tuple[str, str]],
    call: str,
    reason: str,
    reported: bool,
) -> None:
    """A call outside a view's own code that gives no view to a function whose raw reads the
    guard lets pass where it makes them (a view's own helper: ``resolution.disk_entry``,
    ``resolution.resolution``) is a raw call, which a reason on ``OUTSIDE`` lets read only with
    a named exception, as a raw read is; a reader whose own reads the guard holds where it makes
    them (``track.discover_pvt_files``) answers for its caller through its reason alone."""
    module, function = "storage/ownership.py", "_find_sidecars"
    found = decide_path_scan.module_reads(
        read_contexts[module],
        _helper_mutated(module, function, [(_SIDECARS, _SIDECARS + f"    {call}\n")]),
    )
    given = OUTSIDE[module]
    outside = {**OUTSIDE, module: {**given, function: {**given.get(function, {}), call: reason}}}
    findings = {
        **_helper_unlisted_reads({module: found}, outside),
        **_helper_bypasses({module: found}, view_classes, EXCEPTIONS),
    }

    assert ((module, function) in findings) == reported, (
        f"{call} listed for a reason fails the guard unless a named exception lets it read"
    )


_NATIVE_TEST = frozenset(
    {"found.reached", "not found.touched", "self.backend.digest(found.path) is None"}
)
"""The conditions under which ``restored_load.Overlay._untouched`` holds, and only then the
overlay's routes give an archive to Python's native zipimporter (``_NATIVE_ROUTES``), each as
``_helper_conditions`` writes it: the archive reached, through no path the run's earlier writes
touch, with no digest the backend holds for it."""

_NATIVE_ROUTES = {
    "Overlay._route": frozenset({"self._untouched(found)"}),
    "Overlay._archive": frozenset({"self._lookups is None", "self._untouched(found)"}),
}
"""Each function of ``restored_load`` that makes the native route, with the test under which it
makes it: of a zipimport finder the process holds (``Overlay._route``) where the archive is
untouched, and of the finder zipimport's own hook makes (``Overlay._archive``) where, too, the
lookup is given no ``lookups``, which only a child's overlay is (``_OVERLAYS``): a new
interpreter, whose zipimport cache holds what its own imports read and which its lookups share
as the run's imports do. The parent's lookup, given ``archive_scope``, reads every archive on
the hook route through the backend, unless the program replaced zipimport code on the data path,
where zipimport's own hook makes the finder, asked as it is."""


def _helper_conditions(test: ast.expr) -> frozenset[str]:
    """The conditions ``test`` holds where it is true, each as ``ast.unparse`` writes it: each
    part of an ``and``, however grouped, and a test of identity with None written with None on
    the right (``None is x`` as ``x is None``)."""
    match test:
        case ast.BoolOp(op=ast.And(), values=values):
            return frozenset[str]().union(*(_helper_conditions(value) for value in values))
        case ast.Compare(
            left=ast.Constant(value=None) as none,
            ops=[ast.Is() | ast.IsNot() as op],
            comparators=[held],
        ):
            return frozenset({ast.unparse(ast.Compare(held, [op], [none]))})
        case _:
            return frozenset({ast.unparse(test)})


def _helper_lines_run_there(statement: ast.stmt) -> set[int]:
    """The lines of ``statement`` that run where it stands: each but a line of the body of a
    function or a lambda defined in it, which runs later (a line it shares with such a body
    included); a class's body runs where it is defined, but for its methods' bodies."""
    later = {
        inner.lineno
        for node in ast.walk(statement)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda)
        for part in ([node.body] if isinstance(node, ast.Lambda) else node.body)
        for inner in ast.walk(part)
        if isinstance(inner, ast.expr | ast.stmt)
    }
    return {
        inner.lineno for inner in ast.walk(statement) if isinstance(inner, ast.expr | ast.stmt)
    } - later


def _helper_guarded_lines(
    block: list[ast.stmt], held: frozenset[str], required: frozenset[str]
) -> set[int]:
    """The lines of the statements of ``block``, and of the blocks in them, where the ``if``
    tests whose body holds them hold every condition of ``required`` (``_helper_conditions``),
    ``held`` those of the tests around ``block``; a function or a lambda defined there runs
    later, so its body holds none of them (``_helper_lines_run_there``)."""
    found = set[int]()
    for statement in block:
        if required <= held:
            found |= _helper_lines_run_there(statement)
            continue
        match statement:
            case ast.If(test=test, body=body, orelse=orelse):
                found |= _helper_guarded_lines(body, held | _helper_conditions(test), required)
                found |= _helper_guarded_lines(orelse, held, required)
            case (
                ast.For(body=body, orelse=orelse)
                | ast.AsyncFor(body=body, orelse=orelse)
                | ast.While(body=body, orelse=orelse)
            ):
                found |= _helper_guarded_lines([*body, *orelse], held, required)
            case ast.With(body=body) | ast.AsyncWith(body=body):
                found |= _helper_guarded_lines(body, held, required)
            case (
                ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=finally_)
                | ast.TryStar(body=body, handlers=handlers, orelse=orelse, finalbody=finally_)
            ):
                inner = [*body, *orelse, *finally_]
                inner.extend(part for handler in handlers for part in handler.body)
                found |= _helper_guarded_lines(inner, held, required)
            case ast.Match(cases=cases):
                inner = [part for case in cases for part in case.body]
                found |= _helper_guarded_lines(inner, held, required)
            case ast.ClassDef(body=body):
                found |= _helper_guarded_lines(body, held, required)
            case _:
                pass
    return found


def _helper_native_arm_lines(function: Function) -> set[int]:
    """The lines that run in the arms of ``function``'s ``match`` statements over the route
    ``Overlay._route`` gives (``self._route(...)``) whose pattern is the native route's
    (``('native', finder)``)."""
    found = set[int]()
    for node in ast.walk(function):
        if not (
            isinstance(node, ast.Match)
            and isinstance(node.subject, ast.Call)
            and ast.unparse(node.subject.func) == "self._route"
        ):
            continue
        for case in node.cases:
            match case.pattern:
                case ast.MatchSequence(
                    patterns=[ast.MatchValue(value=ast.Constant(value="native")), *_]
                ):
                    found.update(
                        line
                        for statement in case.body
                        for line in _helper_lines_run_there(statement)
                    )
                case _:
                    pass
    return found


def _helper_places(
    node: ast.AST,
    qualname: str,
    function: bool,
    wanted: Callable[[ast.AST], bool],
    found: dict[str, list[ast.AST]],
) -> None:
    """Note in ``found``, by the qualified name of the function or class body whose code holds it
    (``qualname``, a function's where ``function``; ``""`` outside both), each node under
    ``node`` that ``wanted`` takes, but in a ``match`` pattern, which only tests a value, and in
    an annotation or a type alias, which only names a type. A decorator, a base and a default run
    where their definition stands (``decide_path_resolution.evaluated_outside``)."""
    if wanted(node):
        found.setdefault(qualname, []).append(node)
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
            outer = decide_path_resolution.evaluated_outside(node)
            if not isinstance(node, ast.ClassDef):
                outer.extend(decide_path_resolution.defaults(node))
            for part in outer:
                _helper_places(part, qualname, function, wanted, found)
            inner = decide_path_resolution.inner_qualname(qualname, function, node.name)
            for statement in node.body:
                _helper_places(statement, inner, not isinstance(node, ast.ClassDef), wanted, found)
        case ast.match_case(guard=guard, body=body):
            for part in [*([] if guard is None else [guard]), *body]:
                _helper_places(part, qualname, function, wanted, found)
        case ast.AnnAssign(target=target, value=value):
            for part in [target, *([] if value is None else [value])]:
                _helper_places(part, qualname, function, wanted, found)
        case ast.TypeAlias():
            pass
        case _:
            for child in ast.iter_child_nodes(node):
                _helper_places(child, qualname, function, wanted, found)


def _helper_names_native(node: ast.AST) -> bool:
    """Whether ``node`` is the constant ``'native'``, which names the native route wherever it
    stands: in a tuple, a list or a name bound to it."""
    return isinstance(node, ast.Constant) and node.value == "native"


def _helper_native_routes_guarded(tree: ast.Module) -> bool:
    """Whether the functions of ``tree`` (``restored_load``) that name the native route
    (``_helper_names_native``, where ``_helper_places`` finds it) are those ``_NATIVE_ROUTES``
    names, and each names it only where its tests hold its own test there
    (``_helper_guarded_lines``): a native route the code names elsewhere, in a function nested in
    one of those too, fails."""
    found = dict[str, list[ast.AST]]()
    _helper_places(tree, "", False, _helper_names_native, found)
    return found.keys() == _NATIVE_ROUTES.keys() and all(
        {node.lineno for node in nodes if isinstance(node, ast.Constant)}
        <= _helper_guarded_lines(
            _helper_function(tree, name).body, frozenset(), _NATIVE_ROUTES[name]
        )
        for name, nodes in found.items()
    )


def _helper_on_the_native_route(tree: ast.Module, found: Reads, qualname: str, key: str) -> bool:
    """Whether the function ``qualname`` of ``tree`` makes the read ``key`` (as ``found`` keys it)
    once, where it stands on the native route: in an arm of that route
    (``_helper_native_arm_lines``), or under the test under which the function makes it
    (``_NATIVE_ROUTES``)."""
    function = _helper_function(tree, qualname)
    test = _NATIVE_ROUTES.get(qualname)
    route = _helper_native_arm_lines(function) | (
        set[int]() if test is None else _helper_guarded_lines(function.body, frozenset(), test)
    )
    lines = [
        call.line
        for written, call in decide_path_scan.keyed(found.raw.get(qualname, []))
        if written == key
    ]
    return len(lines) == 1 and lines[0] in route


def _helper_holds_native_test(function: Function) -> bool:
    """Whether ``function`` (``Overlay._untouched``) returns a value, and each value it returns
    holds every condition of ``_NATIVE_TEST`` (``_helper_conditions``)."""
    returned = [node.value for node in ast.walk(function) if isinstance(node, ast.Return)]
    return bool(returned) and all(
        value is not None and _helper_conditions(value) >= _NATIVE_TEST for value in returned
    )


_UNTOUCHED = "found.reached and (not found.touched) and (self.backend.digest(found.path) is None)"
"""``Overlay._untouched``'s test, as ``ast.unparse`` writes it."""

_HOOKS_FINDER = "self._lookups is None and self._untouched(found)"
"""``Overlay._archive``'s test of the native route, as ``ast.unparse`` writes it."""

_CACHED = "self._cached_as_it_stands(spelled, mode, found.path)"
"""A test that zipimport's directory cache holds the directory the backend reads: a condition
that does not make a lookup a child's, so a native route under it still lets the parent's
lookup through."""


@pytest.mark.parametrize(
    ("function", "changes", "guarded"),
    [
        pytest.param("Overlay.entry_spec", [], True, id="the-native-call-under-its-test"),
        pytest.param(
            "Overlay._untouched",
            [
                (
                    _UNTOUCHED,
                    "(None is self.backend.digest(found.path)) and (not found.touched) and "
                    + "found.reached",
                )
            ],
            True,
            id="the-test-in-another-order-and-spelling",
        ),
        pytest.param(
            "Overlay._untouched",
            [
                (
                    _UNTOUCHED,
                    "found.reached and ((not found.touched) and "
                    + "(self.backend.digest(found.path) is None))",
                )
            ],
            True,
            id="the-test-with-its-parts-grouped",
        ),
        pytest.param(
            "Overlay._untouched",
            [("(not found.touched)", "found.touched")],
            False,
            id="the-test-without-its-not",
        ),
        pytest.param(
            "Overlay._untouched",
            [("found.reached and ", "")],
            False,
            id="the-test-without-reached",
        ),
        pytest.param(
            "Overlay._untouched",
            [("digest(found.path) is None", "digest(found.path) is not None")],
            False,
            id="the-test-of-a-digest-the-backend-holds",
        ),
        pytest.param(
            "Overlay._route",
            [
                (
                    "    if is_zipimporter(finder):\n",
                    "    if filesystem_loaders(finder) is None:\n"
                    + "        return ('native', finder)\n"
                    + "    if is_zipimporter(finder):\n",
                )
            ],
            False,
            id="another-finder-given-the-native-route-first",
        ),
        pytest.param(
            "Overlay._route",
            [("if self._untouched(found):", "if not self._untouched(found):")],
            False,
            id="the-native-route-given-where-the-archive-is-touched",
        ),
        pytest.param(
            "Overlay.entry_spec",
            [("case ['native', finder]:", "case ['archive', finder]:")],
            False,
            id="the-native-call-in-another-routes-arm",
        ),
        pytest.param(
            "Overlay._route",
            [
                (
                    "    if is_zipimporter(finder):\n",
                    "    if filesystem_loaders(finder) is None:\n"
                    + "        return ['native', finder]\n"
                    + "    if is_zipimporter(finder):\n",
                )
            ],
            False,
            id="a-native-route-spelled-as-a-list",
        ),
        pytest.param(
            "Overlay._route",
            [
                (
                    "    if is_zipimporter(finder):\n",
                    "    kind = 'native'\n    if is_zipimporter(finder):\n",
                )
            ],
            False,
            id="a-native-route-named-by-a-constant-bound-outside-its-test",
        ),
        pytest.param(
            "Overlay._route",
            [
                (
                    "if self._untouched(found):\n",
                    "if self._untouched(found):\n"
                    + "            def later():\n"
                    + "                return ('native', finder)\n",
                )
            ],
            False,
            id="a-native-route-made-by-a-function-defined-under-its-test",
        ),
        pytest.param(
            "Overlay._archive",
            [(_HOOKS_FINDER, "self._untouched(found) and self._lookups is None")],
            True,
            id="the-hooks-finders-test-in-another-order",
        ),
        pytest.param(
            "Overlay._archive",
            [(_HOOKS_FINDER, "True")],
            False,
            id="the-hooks-finder-made-in-every-lookup",
        ),
        pytest.param(
            "Overlay._archive",
            [(_HOOKS_FINDER, "self._lookups is None and (not self._untouched(found))")],
            False,
            id="the-hooks-finder-made-where-the-archive-is-touched",
        ),
        pytest.param(
            "Overlay._archive",
            [(_HOOKS_FINDER, "self._untouched(found)")],
            False,
            id="the-hooks-finder-made-under-the-untouched-test-alone",
        ),
        pytest.param(
            "Overlay._archive",
            [(_HOOKS_FINDER, "self._untouched(found) and " + _CACHED)],
            False,
            id="the-hooks-finder-made-under-the-untouched-and-cache-tests",
        ),
        pytest.param(
            "Overlay._archive",
            [
                (
                    "    if " + _HOOKS_FINDER,
                    "    own = self._archives.runs_own_code()\n"
                    + "    if self._untouched(found) and (own or self._lookups is None) and "
                    + _CACHED,
                )
            ],
            False,
            id="the-hooks-finder-made-where-a-flag-set-before-the-test-lets-the-parent-through",
        ),
        pytest.param(
            "Overlay._archive",
            [
                (
                    _HOOKS_FINDER,
                    "self._untouched(found) and (self._lookups is None or "
                    + "self._lookups.runs_own_code()) and "
                    + _CACHED,
                )
            ],
            False,
            id="the-hooks-finder-made-where-the-parents-lookups-say-no-program-code-runs",
        ),
        pytest.param(
            "Overlay._archive",
            [
                (
                    "    if " + _HOOKS_FINDER,
                    "    made = _zipimport.zipimporter(entry)\n    if " + _HOOKS_FINDER,
                )
            ],
            False,
            id="the-hooks-finder-made-before-its-test",
        ),
        pytest.param(
            "Overlay._held_archive_table",
            [("return self._zip_table(mode, reached)", "return ('native', None)")],
            False,
            id="another-function-makes-the-native-route",
        ),
    ],
)
def test_the_native_archive_exceptions_are_the_calls_their_tests_guard(
    read_contexts: dict[str, ReadContext],
    function: str,
    changes: list[tuple[str, str]],
    guarded: bool,
) -> None:
    """The content reads exceptions name (``DELEGATED_CONTENT``) are the native archive
    delegation's two calls, each made once and on the native route: the finder zipimport's own
    hook makes, under the test under which ``Overlay._archive`` makes that route, and the native
    zipimporter asked in ``Overlay.entry_spec``'s arm of it. The constant ``'native'`` stands only
    in the functions ``_NATIVE_ROUTES`` names, and in each only where the tests around it hold,
    as parts of an ``and``, every condition of that function's test: ``Overlay._untouched``, and
    for the hook's finder also a lookup given no ``lookups`` (``self._lookups is None``), which
    only a child's overlay is (``_OVERLAYS``), so the parent's ``_archive`` makes no native route.
    ``_untouched``'s own test holds every condition of ``_NATIVE_TEST`` (``_helper_conditions``):
    in any order or grouping of its ``and``, with ``None`` on either side of an ``is`` or an ``is
    not``. A condition dropped, negated or replaced, the route named elsewhere (in a function
    nested in a route's too), or a call made off the route fails here. A condition is read by its
    text, not by what a function it calls answers, which the behaviour rows hold, and ``CHECKS``
    sees the same attributes either way."""
    module = "restored_load.py"
    tree = _helper_mutated(module, function, changes)
    found = decide_path_scan.module_reads(read_contexts[module], tree)
    held = (
        all(
            _helper_on_the_native_route(tree, found, named, key)
            for place, named, key in DELEGATED_CONTENT
            if place == module
        )
        and _helper_native_routes_guarded(tree)
        and _helper_holds_native_test(_helper_function(tree, "Overlay._untouched"))
    )

    assert held == guarded, "the native archive's exceptions name the calls their tests guard"


_OVERLAYS = {
    ("import_origin.py", "report_worker_origins"): [{}],
    ("restored_load.py", "Overlay.fact"): [
        {"importer": "self._importer", "lookups": "self._lookups"}
    ],
    ("view_finder.py", "_overlay"): [
        {"importer": "_held_finder", "lookups": "archive_scope"},
        {"importer": "facts.entry_finder", "lookups": "archive_scope"},
    ],
}
"""Each construction of ``restored_load.Overlay`` on the decide path, by module and the qualified
name of the function whose code makes it (``""`` for the module's top), with the finders and
the lookups it is given (``importer``, ``lookups``) as ``ast.unparse`` writes them. The parent's
(``view_finder._overlay``) gives both: its lookups of an archive go through Pivot's loader in a
scope of their own (``archive_scope``), so its ``_archive`` makes no native route, and its
finders are those this process holds (``_held_finder``: what ``sys.path_importer_cache`` holds
for an absolute entry, and None for a relative one, where it holds nothing, or where the path
hooks make that same finder, so the overlay asks the one a new worker's hooks make), where
``Overlay.__init__``'s default (``PathFinder._path_importer_cache``, which ``PROBE_DISK`` names
for a child) runs the path hooks and caches the finder they make where none is held. A fact
asked again (``Overlay.fact``) gives its overlay's own. The confirming interpreter's gives
neither: it is a new interpreter, whose lookups through zipimport's own hook read as its
imports do. The probe's gives neither as well, in the text of the program that child runs
(``admission._CHILD_PROBE_PROGRAM``), which no scan parses."""

_OVERLAY_NAMES = {
    ("restored_load.py", "", "_external"): ["bound"],
    ("restored_load.py", "Overlay.__init__", "_external"): [],
    ("restored_load.py", "Overlay.__init__", "importer"): ["parameter"],
    ("restored_load.py", "Overlay.__init__", "lookups"): ["parameter"],
    ("view_finder.py", "", "_held_finder"): ["def"],
    ("view_finder.py", "", "archive_scope"): ["import"],
}
"""How each name the finders and the lookups of an overlay come from is bound
(``_helper_name_bindings``), by module, scope and name: each plain name a construction of
``_OVERLAYS`` gives through its whole module (scope ``""``), by its import or its definition
alone, so the parent's construction gives what those name; and each name a value
``_OVERLAY_STATE`` binds reads, through the function that binds it, where ``importer`` and
``lookups`` are its parameters alone, so the overlay keeps what its construction gives, and a
name that function does not bind through its whole module, where ``_external`` is bound once
(to the import system's own module)."""

_OVERLAY_STATE = {
    "restored_load.py": {
        "Overlay.__init__": [
            "self._importer = _external.PathFinder._path_importer_cache if importer is None "
            + "else importer",
            "self._lookups = lookups",
        ]
    }
}
"""Each binding of an overlay's ``_importer`` or ``_lookups``, by module and function, with the
text of the value it binds: ``Overlay.__init__`` binds the names its construction gives, as
``_OVERLAY_NAMES`` pins them there, and nothing else binds either."""

_GIVEN = frozenset({"importer", "lookups"})
"""The arguments of ``restored_load.Overlay`` that ``_OVERLAYS`` pins."""


class _Overlays(NamedTuple):
    """What the guard finds of the overlays of the decide path (``_helper_module_overlays``)."""

    made: dict[tuple[str, str], list[dict[str, str]]]
    """Each construction of ``restored_load.Overlay``, keyed as ``_OVERLAYS`` keys it."""
    names: dict[tuple[str, str, str], list[str]]
    """How each name its finders and lookups come from is bound, keyed as ``_OVERLAY_NAMES``
    keys it."""
    state: dict[str, dict[str, list[str]]]
    """Each binding of an overlay's ``_importer`` or ``_lookups``, keyed as ``_OVERLAY_STATE``
    keys it."""


def _helper_own_class_calls(overlay: ast.ClassDef) -> dict[str, list[ast.Call]]:
    """Each own-class construction in ``overlay``, by its method's or class body's name:
    ``type(self)(...)`` and ``self.__class__(...)`` through a method's first parameter, and
    calls of a decorated class method's first parameter, whatever its name. A call spelled
    ``cls(...)`` also counts anywhere in the class body, including methods, wrappers and
    lambdas. That last rule checks the spelling, not what value ``cls`` holds."""
    found = dict[str, list[ast.Call]]()
    for member in overlay.body:
        qualname = overlay.name
        first = None
        of_class = False
        if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef):
            qualname = f"{overlay.name}.{member.name}"
            given = [*member.args.posonlyargs, *member.args.args]
            first = given[0].arg if given else None
            of_class = any(
                decide_path_resolution.decorator_name(decorator) == "classmethod"
                for decorator in member.decorator_list
            )
        for node in ast.walk(member):
            match node:
                case ast.Call(
                    func=ast.Call(func=ast.Name(id="type"), args=[ast.Name(id=name)])
                    | ast.Attribute(value=ast.Name(id=name), attr="__class__")
                ) if name == first:
                    found.setdefault(qualname, []).append(node)
                case ast.Call(func=ast.Name(id=name)) if name == "cls" or (
                    of_class and name == first
                ):
                    found.setdefault(qualname, []).append(node)
                case _:
                    pass
    return found


def _helper_makes_overlay(node: ast.AST) -> bool:
    """Whether ``node`` names ``restored_load.Overlay``, the one class of pivot of that name, to
    call it or to hold it: by that name, however its module is reached
    (``restored_load.Overlay``, ``restored.Overlay`` where a function is given the module,
    ``Overlay`` inside it), or by that name as text (``globals()['Overlay']``,
    ``getattr(module, 'Overlay')``). ``Overlay``'s own methods may make one through the class of
    their first parameter too (``_helper_own_class_calls``)."""
    match node:
        case (
            ast.Name(id="Overlay", ctx=ast.Load())
            | ast.Attribute(attr="Overlay", ctx=ast.Load())
            | ast.Subscript(slice=ast.Constant(value="Overlay"))
            | ast.Call(func=ast.Name(id="getattr"), args=[_, ast.Constant(value="Overlay"), *_])
        ):
            return True
        case _:
            return False


def _helper_binds_state(node: ast.AST) -> bool:
    """Whether ``node`` binds or deletes an attribute named ``_importer`` or ``_lookups``
    (``self._lookups = None``), names one as text (``setattr(self, '_lookups', None)``) or as a
    keyword (``vars(self).update(_lookups=None)``), or binds that name in a class body or a
    function (a ``property`` in its place: ``_lookups = property(...)``, ``def _lookups``)."""
    match node:
        case (
            ast.Attribute(attr="_importer" | "_lookups", ctx=ast.Store() | ast.Del())
            | ast.Name(id="_importer" | "_lookups", ctx=ast.Store() | ast.Del())
            | ast.Constant(value="_importer" | "_lookups")
            | ast.keyword(arg="_importer" | "_lookups")
            | ast.FunctionDef(name="_importer" | "_lookups")
            | ast.AsyncFunctionDef(name="_importer" | "_lookups")
        ):
            return True
        case _:
            return False


def _helper_state_value(node: ast.AST, parent: ast.AST | None) -> tuple[str, ast.expr | None]:
    """How ``node``, which binds an overlay's ``_importer`` or ``_lookups``
    (``_helper_binds_state``), binds it, with ``parent`` the node that holds it: the target and
    the value of a binding statement, with that value; ``def`` and the name of a function; or
    the statement or call that holds it."""
    match node, parent:
        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name), _:
            return f"def {name}", None
        case _, ast.Assign(value=value) | ast.AnnAssign(value=value) | ast.AugAssign(
            value=value
        ) if value is not None:
            return f"{ast.unparse(node)} = {ast.unparse(value)}", value
        case _, None:
            return ast.unparse(node), None
        case _:
            return ast.unparse(parent), None


def _helper_name_bindings(scope: ast.AST, name: str) -> list[str]:
    """How ``scope`` (a module, or a function) binds ``name`` anywhere in it: by an ``import``, a
    ``def`` or a ``class``, a binding of a value (an assignment, a loop, an ``except``'s name, a
    ``case`` capture, a ``del``, a subscript by the name as text: ``globals()['name'] = ...``), a
    store of an attribute of that name (``sys.modules[__name__].name = ...``, or through the
    module imported in itself), a keyword (``globals().update(name=...)``), the name as text
    elsewhere (``globals().update({'name': ...})``, ``setattr(module, 'name', ...)``), a
    parameter, or a ``global`` or ``nonlocal`` statement."""
    kinds = list[str]()
    for node in ast.walk(scope):
        match node:
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                kinds.extend(
                    "import"
                    for alias in aliases
                    if (alias.asname or alias.name.partition(".")[0]) == name
                )
            case ast.FunctionDef(name=bound) | ast.AsyncFunctionDef(name=bound) if bound == name:
                kinds.append("def")
            case ast.ClassDef(name=bound) if bound == name:
                kinds.append("class")
            case (
                ast.Name(id=bound, ctx=ast.Store() | ast.Del())
                | ast.ExceptHandler(name=bound)
                | ast.MatchAs(name=bound)
                | ast.MatchStar(name=bound)
                | ast.MatchMapping(rest=bound)
                | ast.Subscript(slice=ast.Constant(value=bound), ctx=ast.Store() | ast.Del())
            ) if bound == name:
                kinds.append("bound")
            case ast.Attribute(attr=bound, ctx=ast.Store() | ast.Del()) if bound == name:
                kinds.append("attribute")
            case ast.keyword(arg=bound) if bound == name:
                kinds.append("keyword")
            case ast.Constant(value=bound) if bound == name:
                kinds.append("text")
            case ast.arg(arg=bound) if bound == name:
                kinds.append("parameter")
            case ast.Global(names=names) | ast.Nonlocal(names=names) if name in names:
                kinds.append("global")
            case _:
                pass
    return sorted(kinds)


def _helper_given(call: ast.Call) -> dict[str, str]:
    """The arguments of ``_GIVEN`` the construction ``call`` gives, as written, and ``**`` for
    each mapping it unpacks."""
    return {
        "**" if keyword.arg is None else keyword.arg: ast.unparse(keyword.value)
        for keyword in call.keywords
        if keyword.arg is None or keyword.arg in _GIVEN
    }


def _helper_module_overlays(module: str, tree: ast.Module) -> _Overlays:
    """What ``tree``, the module ``module``, holds of the overlays (``_Overlays``): each
    construction of ``restored_load.Overlay`` (``_helper_makes_overlay``, and in ``Overlay``'s
    methods ``_helper_own_class_calls``), with the arguments of ``_GIVEN`` it gives
    (``_helper_given``), or, where the class is held and not called there, ``held`` and how it
    is held; how the module binds each plain name given as one of those arguments; each binding
    of an overlay's ``_importer`` or ``_lookups`` (``_helper_binds_state``) with the value it
    binds; and how the function that binds it binds each name that value reads, and how the
    module binds a name that function does not (``_helper_name_bindings``)."""
    found = _Overlays({}, {}, {})
    parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    places = dict[str, list[ast.AST]]()
    _helper_places(tree, "", False, _helper_makes_overlay, places)
    calls = dict[str, list[ast.Call]]()
    for qualname, nodes in places.items():
        for node in nodes:
            parent = parents.get(id(node))
            if isinstance(parent, ast.Call) and parent.func is node:
                calls.setdefault(qualname, []).append(parent)
            else:
                found.made.setdefault((module, qualname), []).append(
                    {"held": ast.unparse(parent or node)}
                )
    if module == "restored_load.py":
        for overlay in tree.body:
            if isinstance(overlay, ast.ClassDef) and overlay.name == "Overlay":
                for qualname, made in _helper_own_class_calls(overlay).items():
                    calls.setdefault(qualname, []).extend(made)
    for qualname, made in calls.items():
        for call in made:
            found.made.setdefault((module, qualname), []).append(_helper_given(call))
            for keyword in call.keywords:
                if keyword.arg in _GIVEN and isinstance(keyword.value, ast.Name):
                    found.names[(module, "", keyword.value.id)] = _helper_name_bindings(
                        tree, keyword.value.id
                    )
    bound = dict[str, list[ast.AST]]()
    _helper_places(tree, "", False, _helper_binds_state, bound)
    for qualname, nodes in bound.items():
        texts = list[str]()
        for node in nodes:
            text, value = _helper_state_value(node, parents.get(id(node)))
            texts.append(text)
            if value is None:
                continue
            scope = _helper_definition(tree, qualname)
            for name in sorted({part.id for part in ast.walk(value) if isinstance(part, ast.Name)}):
                kinds = found.names[(module, qualname, name)] = _helper_name_bindings(scope, name)
                if not kinds:
                    found.names[(module, "", name)] = _helper_name_bindings(tree, name)
        found.state.setdefault(module, {})[qualname] = sorted(texts)
    return found


def _helper_overlays(modules: Mapping[str, _Overlays]) -> _Overlays:
    """What ``modules``, each module's own (``_helper_module_overlays``), hold together."""
    found = _Overlays({}, {}, {})
    for overlays in modules.values():
        found.made.update(overlays.made)
        found.names.update(overlays.names)
        found.state.update(overlays.state)
    return found


@pytest.fixture(scope="module")
def module_overlays(sources: dict[str, ast.Module]) -> dict[str, _Overlays]:
    return {module: _helper_module_overlays(module, tree) for module, tree in sources.items()}


@pytest.mark.parametrize(
    ("module", "function", "changes", "held"),
    [
        pytest.param("view_finder.py", "_overlay", [], True, id="control-the-overlays-as-built"),
        pytest.param(
            "view_finder.py",
            "_overlay",
            [("importer=_held_finder, lookups=archive_scope)", "importer=_held_finder)")],
            False,
            id="the-parents-overlay-built-without-lookups",
        ),
        pytest.param(
            "view_finder.py",
            "_overlay",
            [("asked=facts.asked, lookups=archive_scope)", "asked=facts.asked)")],
            False,
            id="the-parents-observed-overlay-built-without-lookups",
        ),
        pytest.param(
            "view_finder.py",
            "_overlay",
            [("asked=facts.asked, lookups=archive_scope)", "asked=facts.asked, lookups=None)")],
            False,
            id="the-parents-observed-overlay-given-none-as-its-lookups",
        ),
        pytest.param(
            "view_finder.py",
            "_overlay",
            [("importer=_held_finder, ", "")],
            False,
            id="the-parents-overlay-built-without-its-finders",
        ),
        pytest.param(
            "view_finder.py",
            "_overlay",
            [("importer=facts.entry_finder, ", "")],
            False,
            id="the-parents-observed-overlay-built-without-its-finders",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay.fact",
            [("importer=self._importer, ", "")],
            False,
            id="a-fact-asked-again-without-the-overlays-finders",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay.fact",
            [(", lookups=self._lookups)", ")")],
            False,
            id="a-fact-asked-again-without-the-overlays-lookups",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay._archive",
            [("    if " + _HOOKS_FINDER, "    self._lookups = None\n    if " + _HOOKS_FINDER)],
            False,
            id="the-lookups-dropped-inside-archive",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay._archive",
            [
                (
                    "    if " + _HOOKS_FINDER,
                    "    setattr(self, '_lookups', None)\n    if " + _HOOKS_FINDER,
                )
            ],
            False,
            id="the-lookups-dropped-by-name-inside-archive",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay._archive",
            [
                (
                    "    if " + _HOOKS_FINDER,
                    "    vars(self).update(_lookups=None)\n    if " + _HOOKS_FINDER,
                )
            ],
            False,
            id="the-lookups-dropped-by-keyword-inside-archive",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay._route",
            [
                (
                    "self._archive(entry)",
                    "Overlay(self.backend, self._walk, self._archives)._archive(entry)",
                )
            ],
            False,
            id="the-route-asks-an-overlay-built-without-lookups",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay._route",
            [
                (
                    "self._archive(entry)",
                    "type(self)(self.backend, self._walk, self._archives)._archive(entry)",
                )
            ],
            False,
            id="the-route-asks-an-overlay-of-its-own-class-built-without-lookups",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay._route",
            [
                (
                    "self._archive(entry)",
                    "self.__class__(self.backend, self._walk, self._archives)._archive(entry)",
                )
            ],
            False,
            id="the-route-asks-an-overlay-of-selfs-class-built-without-lookups",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay._route",
            [
                (
                    "self._archive(entry)",
                    "globals()['Overlay'](self.backend, self._walk, self._archives)"
                    + "._archive(entry)",
                )
            ],
            False,
            id="the-route-asks-an-overlay-built-by-the-classs-name-as-text",
        ),
        pytest.param(
            "view_finder.py",
            "_overlay",
            [("    if facts is None:", "    make = restored_load.Overlay\n    if facts is None:")],
            False,
            id="the-parents-overlay-class-held-under-another-name",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay.__init__",
            [("self._lookups: Lookups | None = lookups", "self._lookups: Lookups | None = None")],
            False,
            id="every-overlay-made-without-the-lookups-it-is-given",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay.__init__",
            [
                (
                    "_external.PathFinder._path_importer_cache if importer is None else importer",
                    "_external.PathFinder._path_importer_cache",
                )
            ],
            False,
            id="every-overlay-made-without-the-finders-it-is-given",
        ),
        pytest.param(
            "view_finder.py",
            "_overlay",
            [("    if facts is None:", "    archive_scope = None\n    if facts is None:")],
            False,
            id="the-parents-lookups-rebound-where-its-overlay-is-made",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay.__init__",
            [
                (
                    "    self._lookups: Lookups | None = lookups",
                    "    lookups = None\n    self._lookups: Lookups | None = lookups",
                )
            ],
            False,
            id="every-overlay-made-with-its-lookups-parameter-rebound",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay.__init__",
            [("    self._importer: ", "    importer = None\n    self._importer: ")],
            False,
            id="every-overlay-made-with-its-finders-parameter-rebound",
        ),
    ],
)
def test_each_overlay_is_given_the_lookups_and_finders_of_its_process(
    module_overlays: dict[str, _Overlays],
    module: str,
    function: str,
    changes: list[tuple[str, str]],
    held: bool,
) -> None:
    """Each construction of ``restored_load.Overlay`` on the decide path gives the finders and
    the lookups ``_OVERLAYS`` names for it, each plain name it gives is bound in its module as
    ``_OVERLAY_NAMES`` says, and only ``Overlay.__init__`` binds an overlay's ``_importer`` and
    ``_lookups``, to the value ``_OVERLAY_STATE`` writes, whose names that function binds as
    ``_OVERLAY_NAMES`` says: the native route's test (``_HOOKS_FINDER``) reads a lookup given
    no ``lookups`` as a child's, which holds only while the parent gives every overlay it builds
    its lookups. Fails here: a construction added by the class's name or by that name as text;
    in ``Overlay``'s methods, a direct construction through ``type`` or ``__class__`` of the
    first parameter, or through a decorated class method's first parameter; a call spelled
    ``cls(...)`` anywhere in its class body, including methods, wrappers and lambdas; the
    explicitly named ``Overlay`` class held under another name or given to a call on the
    decide path; an argument dropped or given another value; a name given bound again in its
    module, by a binding statement, an attribute store (``sys.modules[__name__].name``, or the
    module imported in itself), as text, as a keyword or by a ``case`` capture too; ``_importer``
    or ``_lookups`` bound to another value or elsewhere, by its name as text or as a keyword
    too, or a name of theirs bound in a class body; a name the value they are bound to reads
    bound again in ``Overlay.__init__``, or, where that function does not bind it, anywhere in
    its module.

    Not seen here: a held own-class value, except for calls spelled ``cls(...)``
    (``klass = type(self); klass(...)`` is not followed); a partial application through
    ``type(self)``, ``self.__class__`` or a class parameter; a class method not written as a
    decorator, including a wrapped function or lambda, unless its call is spelled ``cls(...)``;
    ``__init_subclass__`` constructing through a name other than ``cls`` without a classmethod
    decorator; a module off the decide path; another module's store into these modules
    (``view_finder.archive_scope = None`` made elsewhere), since the names are pinned in their
    own module alone; and code that reaches the attributes or the names by no name of theirs
    (``vars(self).update(dict.fromkeys([key]))``). Rebinding ``_overlay``'s ``facts`` or a
    method's ``self`` can also keep the pinned text; ``OUTSIDE`` describes this separate
    call-text limit. The behaviour rows of ``test_view_finder`` hold what the parent's lookup
    of an untouched archive gives."""
    found = _helper_overlays(
        {
            **module_overlays,
            module: _helper_module_overlays(module, _helper_mutated(module, function, changes)),
        }
    )

    assert (found == _Overlays(_OVERLAYS, _OVERLAY_NAMES, _OVERLAY_STATE)) == held, (
        f"give each overlay its process's finders and lookups, as _OVERLAYS names: {found}"
    )


@pytest.mark.parametrize(
    ("module", "added", "held"),
    [
        pytest.param("view_finder.py", "", True, id="control-the-parents-module-as-it-is"),
        pytest.param(
            "view_finder.py",
            "archive_scope = None\n",
            False,
            id="the-parents-lookups-rebound-at-the-top",
        ),
        pytest.param(
            "view_finder.py",
            "def _held_finder(entry):\n    return None\n",
            False,
            id="the-parents-finders-defined-again-at-the-top",
        ),
        pytest.param(
            "view_finder.py",
            "globals()['archive_scope'] = None\n",
            False,
            id="the-parents-lookups-rebound-by-name-as-text",
        ),
        pytest.param(
            "view_finder.py",
            "globals().update(archive_scope=None)\n",
            False,
            id="the-parents-lookups-rebound-by-keyword",
        ),
        pytest.param(
            "view_finder.py",
            "match None:\n    case archive_scope:\n        pass\n",
            False,
            id="the-parents-lookups-rebound-by-a-capture",
        ),
        pytest.param(
            "view_finder.py",
            "sys.modules[__name__].archive_scope = None\n",
            False,
            id="the-parents-lookups-stored-on-its-module",
        ),
        pytest.param(
            "view_finder.py",
            "from pivot import view_finder as own\nown.archive_scope = None\n",
            False,
            id="the-parents-lookups-stored-through-its-module-imported-in-itself",
        ),
        pytest.param(
            "view_finder.py",
            "globals().update({'archive_scope': None})\n",
            False,
            id="the-parents-lookups-rebound-by-name-as-a-mappings-key",
        ),
        pytest.param(
            "view_finder.py",
            "setattr(sys.modules[__name__], 'archive_scope', None)\n",
            False,
            id="the-parents-lookups-set-on-its-module-by-name-as-text",
        ),
        pytest.param(
            "view_finder.py",
            "match []:\n    case [*archive_scope]:\n        pass\n",
            False,
            id="the-parents-lookups-rebound-by-a-star-capture",
        ),
        pytest.param(
            "view_finder.py",
            "match {}:\n    case {**archive_scope}:\n        pass\n",
            False,
            id="the-parents-lookups-rebound-by-a-mappings-rest-capture",
        ),
        pytest.param(
            "restored_load.py",
            "_external = None\n",
            False,
            id="the-default-finders-module-rebound-at-the-top",
        ),
    ],
)
def test_an_overlay_name_rebound_at_its_modules_top_fails_the_guard(
    module_overlays: dict[str, _Overlays], module: str, added: str, held: bool
) -> None:
    """Each plain name the parent's overlay is given, and ``_external`` in the value its
    initializer binds, has only the module-top binding ``_OVERLAY_NAMES`` names: another
    binding there fails without changing the construction's or initializer's text."""
    tree = decide_path_resolution.parse(module)
    tree.body.extend(ast.parse(added).body)
    found = _helper_overlays({**module_overlays, module: _helper_module_overlays(module, tree)})

    assert (found == _Overlays(_OVERLAYS, _OVERLAY_NAMES, _OVERLAY_STATE)) == held, (
        f"keep each overlay name's module-top binding, as _OVERLAY_NAMES says: {found.names}"
    )


@pytest.mark.parametrize(
    ("added", "held"),
    [
        pytest.param(
            "_other = None\n\ndef _held(self):\n    return None\n\n"
            + "@staticmethod\ndef _apply(function, value):\n    return function(value)\n",
            True,
            id="control-other-names-and-a-static-call-in-the-overlays-class-body",
        ),
        pytest.param("_lookups = None\n", False, id="the-lookups-bound-in-the-overlays-class-body"),
        pytest.param(
            "_importer = property(lambda self: None)\n",
            False,
            id="the-finders-bound-to-a-property-in-the-overlays-class-body",
        ),
        pytest.param(
            "@property\ndef _lookups(self):\n    return None\n",
            False,
            id="the-lookups-defined-as-a-method-of-the-overlay",
        ),
        pytest.param(
            "def _importer(self, entry):\n    return None\n",
            False,
            id="the-finders-defined-as-a-method-of-the-overlay",
        ),
        pytest.param(
            "@classmethod\ndef _fresh(cls, backend, walk, archives):\n"
            + "    return cls(backend, walk, archives)\n",
            False,
            id="an-overlay-made-by-a-class-method-through-cls",
        ),
        pytest.param(
            "@classmethod\ndef _fresh(klass, backend, walk, archives):\n"
            + "    return klass(backend, walk, archives)\n",
            False,
            id="an-overlay-made-by-a-class-method-through-another-name",
        ),
        pytest.param(
            "def _fresh(self, backend, walk, archives):\n"
            + "    cls = type(self)\n    return cls(backend, walk, archives)\n",
            False,
            id="an-overlay-made-by-an-instance-method-through-held-cls",
        ),
        pytest.param(
            "def _fresh(cls, backend, walk, archives):\n"
            + "    return cls(backend, walk, archives)\n"
            + "_fresh = classmethod(_fresh)\n",
            False,
            id="an-overlay-made-by-a-non-decorator-class-method-through-cls",
        ),
        pytest.param(
            "_fresh = classmethod(lambda cls, backend, walk, archives: "
            + "cls(backend, walk, archives))\n",
            False,
            id="an-overlay-made-by-a-lambda-class-method-through-cls",
        ),
        pytest.param(
            "_fresh = classmethod(functools.cache(lambda cls, backend, walk, archives: "
            + "cls(backend, walk, archives)))\n",
            False,
            id="an-overlay-made-by-a-wrapped-class-method-through-cls",
        ),
        pytest.param(
            "def __init_subclass__(cls):\n    cls(None, None, None)\n",
            False,
            id="an-overlay-made-by-init-subclass-through-cls",
        ),
        pytest.param(
            "def _held(self):\n    cls = type(self)\n    return cls\n",
            True,
            id="control-a-held-own-class-with-no-construction",
        ),
    ],
)
def test_a_class_body_addition_that_binds_overlay_state_or_makes_one_fails_the_guard(
    module_overlays: dict[str, _Overlays], added: str, held: bool
) -> None:
    """An addition to ``Overlay``'s class body that binds ``_lookups`` or ``_importer``, or
    constructs through a decorated class method's first parameter or a call spelled
    ``cls(...)``, fails. The spelling rule includes a held ``cls`` in an instance method,
    classmethods made without decorators, wrapped functions and lambdas, and
    ``__init_subclass__``. Other names, a static method's call of a parameter not named ``cls``
    and a held own-class value with no call do not fail."""
    tree = decide_path_resolution.parse("restored_load.py")
    overlay = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Overlay"
    )
    overlay.body[1:1] = ast.parse(added).body
    found = _helper_overlays(
        {**module_overlays, "restored_load.py": _helper_module_overlays("restored_load.py", tree)}
    )

    assert (found == _Overlays(_OVERLAYS, _OVERLAY_NAMES, _OVERLAY_STATE)) == held, (
        f"bind an overlay's lookups and finders in Overlay.__init__ alone: {found}"
    )


_PINNED_PARAMETERS = {("remote/terminal.py", "_open", "path"): ["parameter"]}


def _helper_pinned_parameters(
    sources: Mapping[str, ast.Module],
) -> dict[tuple[str, str, str], list[str]]:
    """How each function ``_PINNED_PARAMETERS`` names binds its pinned name, in ``sources``."""
    return {
        (module, qualname, name): _helper_name_bindings(
            _helper_function(sources[module], qualname), name
        )
        for module, qualname, name in _PINNED_PARAMETERS
    }


_OPEN_STARTS = "    tty = None\n"
"""The first statement of ``terminal._open``'s body, as ``ast.unparse`` writes it."""


@pytest.mark.parametrize(
    ("changes", "held"),
    [
        pytest.param([], True, id="control-the-terminals-opener-as-written"),
        pytest.param(
            [(_OPEN_STARTS, "    path = 'dvc.lock'\n" + _OPEN_STARTS)],
            False,
            id="the-openers-path-assigned-inside-it",
        ),
        pytest.param(
            [(_OPEN_STARTS, "    path += ''\n" + _OPEN_STARTS)],
            False,
            id="the-openers-path-augmented-inside-it",
        ),
        pytest.param(
            [("if path is not None:", "if (path := 'dvc.lock') is not None:")],
            False,
            id="the-openers-path-bound-by-a-walrus-inside-it",
        ),
        pytest.param(
            [(_OPEN_STARTS, "    for path in ['dvc.lock']:\n        pass\n" + _OPEN_STARTS)],
            False,
            id="the-openers-path-bound-by-a-loop-inside-it",
        ),
        pytest.param(
            [(_OPEN_STARTS, "    with open('dvc.lock') as path:\n        pass\n" + _OPEN_STARTS)],
            False,
            id="the-openers-path-bound-by-a-with-inside-it",
        ),
        pytest.param(
            [
                (
                    _OPEN_STARTS,
                    "    try:\n        pass\n    except OSError as path:\n        pass\n"
                    + _OPEN_STARTS,
                )
            ],
            False,
            id="the-openers-path-bound-by-an-except-inside-it",
        ),
        pytest.param(
            [(_OPEN_STARTS, "    tty = None\n    other = 'dvc.lock'\n")],
            True,
            id="control-another-name-bound-inside-the-opener",
        ),
    ],
)
def test_a_pinned_parameter_is_bound_only_as_the_parameter(
    sources: dict[str, ast.Module], changes: list[tuple[str, str]], held: bool
) -> None:
    """``terminal._open`` binds ``path`` as its parameter alone (``_PINNED_PARAMETERS``), so its
    listed ``os.open(path, ...)`` opens the path its callers' listed keys give; a binding of
    ``path`` added inside it, which keeps that key's text, fails here, and another name bound
    there does not."""
    module = "remote/terminal.py"
    found = _helper_pinned_parameters(
        {**sources, module: _helper_mutated(module, "_open", changes)}
    )

    assert (found == _PINNED_PARAMETERS) == held, (
        f"bind the terminal opener's path as its parameter alone: {found}"
    )


@pytest.mark.parametrize(
    ("held", "guarded"),
    [
        pytest.param("return finder.find_spec(name, target)", True, id="the-call-under-the-test"),
        pytest.param(
            "def later():\n            return finder.find_spec(name, target)",
            False,
            id="the-call-in-a-function-defined-under-the-test",
        ),
        pytest.param(
            "later = lambda: finder.find_spec(name, target)",
            False,
            id="the-call-in-a-lambda-made-under-the-test",
        ),
        pytest.param(
            "class Later:\n            def spec(self):\n"
            + "                return finder.find_spec(name, target)",
            False,
            id="the-call-in-a-method-of-a-class-defined-under-the-test",
        ),
        pytest.param(
            "class Now:\n            spec = finder.find_spec(name, target)",
            True,
            id="the-call-in-the-body-of-a-class-defined-under-the-test",
        ),
    ],
)
def test_a_function_defined_under_the_native_test_holds_none_of_it(
    held: str, guarded: bool
) -> None:
    """A call in the body of a function or a lambda defined under the native test runs later,
    where the test need no longer hold, so its line is no guarded line (``_helper_guarded_lines``);
    one the test's body makes itself, or a class's body defined there, which runs at once, is."""
    function = ast.parse(
        "def entry_spec(self, finder, found, name, target):\n"
        + "    if found.reached and not found.touched "
        + "and self.backend.digest(found.path) is None:\n"
        + f"        {held}\n"
    ).body[0]
    assert isinstance(function, ast.FunctionDef)
    (line,) = {
        node.lineno
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "finder.find_spec"
    }

    assert (line in _helper_guarded_lines(function.body, frozenset(), _NATIVE_TEST)) == guarded, (
        "a call deferred under the native test is not guarded by it"
    )


_ZIPIMPORTER_READS = frozenset(
    {
        "__init__",
        "_get_files",
        "get_code",
        "get_data",
        "get_filename",
        "get_resource_reader",
        "get_source",
        "load_module",
    }
)
"""The methods of zipimport's path hook, its finder class, whose own code reads the archive: its
directory (``_read_directory``) or a member (``_get_data``, ``_get_module_code``), or makes a
reader that opens it (``ZipReader``). ``find_spec`` and ``is_package`` read only through
``_get_files``."""

_ZIPIMPORT_READERS = frozenset({"_get_data", "_get_module_code", "_read_directory", "ZipReader"})
"""The functions of zipimport's module, and the reader it imports, that open an archive."""

_BASE_READS = {"zipimporter": _ZIPIMPORTER_READS}
"""Each read held as a value a class of pivot may take as its base, by its name, with the methods
of it whose code reads (``_ZIPIMPORTER_READS``); of any other such base, its ``__init__``."""

_BASE_METHODS = frozenset({"__init__"}).union(*_BASE_READS.values())
"""Every method name ``_BASE_READS`` gives a read, ``__init__`` included."""


def test_the_zipimporter_methods_the_guard_names_are_those_that_read() -> None:
    """``_ZIPIMPORTER_READS`` is each method of the interpreter's ``zipimport.zipimporter`` whose
    code names a function that opens the archive (``_ZIPIMPORT_READERS``)."""
    tree = ast.parse(pathlib.Path(zipimport.__file__).read_text(encoding="utf-8"))
    finder = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "zipimporter"
    )
    reading = {
        method.name
        for method in finder.body
        if isinstance(method, ast.FunctionDef)
        and any(
            (isinstance(node, ast.Name) and node.id in _ZIPIMPORT_READERS)
            or (isinstance(node, ast.alias) and node.name in _ZIPIMPORT_READERS)
            for node in ast.walk(method)
        )
    }

    assert reading == _ZIPIMPORTER_READS, (
        "name each zipimporter method whose code reads the archive"
    )


def _helper_read_name(tree: ast.Module, base: ast.expr) -> str:
    """The read name ``base`` spells: an attribute's final name, or the attribute name that a
    plain name is bound to by an assignment at ``tree``'s top. For an attribute on a module
    that ``tree`` imports at its top, resolve that plain name in the imported module's disk
    source (``restored_archive._ZIPIMPORTER`` to ``zipimporter``). Function-local imports and
    directly imported names are not followed."""
    match base:
        case ast.Attribute(value=receiver, attr=name):
            module = decide_path_resolution.imported(tree).modules.get(ast.unparse(receiver))
            if module is None:
                return name
            return _helper_read_name(_helper_parsed(module), ast.Name(id=name))
        case ast.Name(id=name):
            return next(
                (
                    value.attr
                    for node in tree.body
                    for target, value in decide_path_scan.bound_to(node)
                    if isinstance(target, ast.Name)
                    and target.id == name
                    and isinstance(value, ast.Attribute)
                ),
                name,
            )
        case _:
            return ast.unparse(base)


_helper_parsed = functools.cache(decide_path_resolution.parse)
"""A module of pivot, by its package path, parsed from disk once
(``decide_path_resolution.parse``); its tree is only read. This cache does not use ``sources``
or any mutation a test makes to that fixture's trees."""


def _helper_calls_super(node: ast.AST) -> bool:
    """Whether ``node`` calls ``super``, with or without its arguments."""
    match node:
        case ast.Call(func=ast.Name(id="super")):
            return True
        case _:
            return False


class _Subclasses(NamedTuple):
    """The classes of a module whose base is a read held as a value
    (``_helper_reaching_subclasses``)."""

    reaching: list[str]
    """The name of each that lets a reading method of that read run for it."""
    reads: dict[str, set[str]]
    """The reads each, by its name, has as a base, directly or through a class between."""


def _helper_reaching_subclasses(
    tree: ast.Module, found: Reads, outer: Mapping[str, set[str]] | None = None
) -> _Subclasses:
    """Each class of ``tree`` with a base the scan reads as a read held as a value there
    (``found``: ``restored_archive.Loader``, whose base is zipimport's path hook), or a base that
    is such a class, of ``tree`` or of another module (``outer``, by the class's name, however
    its module is reached), and which of them lets a method of that read whose code reads
    (``_BASE_READS``) run for it: by defining none of its own of that name (of a direct base
    only, since a class between holds its own), by calling ``super()``, or by naming the method
    on the read itself (``_helper_names_a_base_read``)."""
    held = {(call.line, call.call) for calls in found.raw.values() for call in calls}
    classes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    known = dict(outer or {})
    reads_of = dict[str, set[str]]()
    reaching = list[str]()
    while True:
        more = False
        for node in classes:
            if node.name in reads_of:
                continue
            direct = {
                _helper_read_name(tree, base)
                for base in node.bases
                if (base.lineno, ast.unparse(base)) in held
            }
            names = direct.union(
                *(
                    known[written]
                    for base in node.bases
                    if (written := decide_path_resolution.decorator_name(base)) is not None
                    and written in known
                )
            )
            if not names:
                continue
            more = True
            reads_of[node.name] = known[node.name] = names
            own = {
                member.name
                for member in node.body
                if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef)
            }
            left = frozenset[str]().union(*(_BASE_READS.get(name, {"__init__"}) for name in direct))
            if left - own or any(
                _helper_calls_super(part) or _helper_names_a_base_read(tree, part, names)
                for part in ast.walk(node)
            ):
                reaching.append(node.name)
        if not more:
            return _Subclasses(sorted(reaching), reads_of)


def _helper_names_a_base_read(tree: ast.Module, node: ast.AST, bases: Collection[str]) -> bool:
    """Whether ``node`` names, on a read of ``bases`` (``_helper_read_name``: ``_ZIPIMPORTER``,
    ``zipimport.zipimporter``), a method of it whose code reads (``_BASE_READS``): as an
    attribute (``_ZIPIMPORTER.get_source``), by its name as text (``getattr(_ZIPIMPORTER,
    'get_source')``), or out of its namespace (``_ZIPIMPORTER.__dict__['get_source']``,
    ``vars(_ZIPIMPORTER)['get_source']``)."""
    match node:
        case (
            ast.Attribute(value=receiver, attr=name)
            | ast.Call(
                func=ast.Name(id="getattr"), args=[receiver, ast.Constant(value=str(name)), *_]
            )
            | ast.Subscript(
                value=ast.Attribute(value=receiver, attr="__dict__")
                | ast.Call(func=ast.Name(id="vars"), args=[receiver]),
                slice=ast.Constant(value=str(name)),
            )
        ) if name in _BASE_METHODS:
            read = _helper_read_name(tree, receiver)
            return read in bases and name in _BASE_READS.get(read, {"__init__"})
        case _:
            return False


def _helper_base_reads_named(tree: ast.Module) -> list[str]:
    """The qualified name of each function of ``tree``, or ``""`` for its top, whose code names
    a reading method on a read ``_BASE_READS`` lists (``_helper_names_a_base_read``), which runs
    that read's reading code where no call the guard holds stands, a class's base or not."""
    found = dict[str, list[ast.AST]]()
    _helper_places(
        tree, "", False, lambda node: _helper_names_a_base_read(tree, node, _BASE_READS), found
    )
    return sorted(found)


def test_no_subclass_of_a_read_lets_its_base_read(
    sources: dict[str, ast.Module], reads: dict[str, Reads]
) -> None:
    """A class of a guarded module whose base is a read held as a value, or a class of any
    guarded module that has such a class as its base, defines its own of each method of that
    read whose code reads (``_BASE_READS``: for ``restored_archive.Loader``, a zipimporter,
    ``_ZIPIMPORTER_READS``), calls no ``super()`` and names none on the read itself; and no
    function of a guarded module names one on the read either: a method a class left to its
    base, or reached through ``super()`` or on the read, would run the read's code where no call
    the guard holds stands.

    Cross-module zipimporter method names are followed through module-top imports only.
    Function-local imports, directly imported ``_ZIPIMPORTER``, aliases of that hook, and its
    cross-module construction or subclassing remain unhandled. ``_helper_parsed`` reads the imported
    module from disk, not from the ``sources`` fixture or a mutated tree."""
    outer = dict[str, set[str]]()
    for module in MODULES:
        outer.update(_helper_reaching_subclasses(sources[module], reads[module]).reads)
    reaching = {
        module: found
        for module in MODULES
        if (
            found := [
                *_helper_reaching_subclasses(sources[module], reads[module], outer).reaching,
                *_helper_base_reads_named(sources[module]),
            ]
        )
    }

    assert reaching == {}, (
        f"give these classes each reading method of their base and no super(): {reaching}"
    )


_GET_SOURCE = "return self._through('get_source', fullname)"
"""``Loader.get_source``'s body, as ``ast.unparse`` writes it."""


@pytest.mark.parametrize(
    ("function", "changes", "removed", "added", "subclasses", "named_readers"),
    [
        pytest.param(
            "Loader.__init__",
            [],
            [],
            "",
            [],
            [],
            id="control-the-loader-lets-none-of-its-bases-reads-run",
        ),
        pytest.param(
            "Loader.__init__",
            [
                (
                    "    self.archive = archive\n",
                    "    super().__init__(archive)\n    self.archive = archive\n",
                )
            ],
            [],
            "",
            ["Loader"],
            [],
            id="the-loaders-init-runs-zipimporters",
        ),
        pytest.param(
            "Loader.__init__",
            [],
            ["get_data"],
            "",
            ["Loader"],
            [],
            id="the-loader-without-its-get-data",
        ),
        pytest.param(
            "Loader.__init__",
            [],
            ["get_code"],
            "",
            ["Loader"],
            [],
            id="the-loader-without-its-get-code",
        ),
        pytest.param(
            "Loader.__init__",
            [],
            ["get_source"],
            "",
            ["Loader"],
            [],
            id="the-loader-without-its-get-source",
        ),
        pytest.param(
            "Loader.get_source",
            [(_GET_SOURCE, "return _ZIPIMPORTER.get_source(self, fullname)")],
            [],
            "",
            ["Loader"],
            ["Loader.get_source"],
            id="the-loaders-get-source-calls-its-bases",
        ),
        pytest.param(
            "Loader.get_source",
            [(_GET_SOURCE, "return getattr(_ZIPIMPORTER, 'get_source')(self, fullname)")],
            [],
            "",
            ["Loader"],
            ["Loader.get_source"],
            id="the-loaders-get-source-takes-its-bases-by-name",
        ),
        pytest.param(
            "Loader.__init__",
            [],
            [],
            "class Kept(Loader):\n    def get_data(self, pathname):\n"
            + "        return super(Loader, self).get_data(pathname)\n",
            ["Kept"],
            [],
            id="a-subclass-of-the-loader-reaching-zipimporters-through-super",
        ),
        pytest.param(
            "Loader.__init__",
            [],
            [],
            "class Kept(Loader):\n    def get_data(self, pathname):\n"
            + "        return _ZIPIMPORTER.get_data(self, pathname)\n",
            ["Kept"],
            ["Kept.get_data"],
            id="a-subclass-of-the-loader-calling-zipimporters",
        ),
        pytest.param(
            "Loader.get_source",
            [(_GET_SOURCE, "return _ZIPIMPORTER.__dict__['get_source'](self, fullname)")],
            [],
            "",
            ["Loader"],
            ["Loader.get_source"],
            id="the-loaders-get-source-takes-its-bases-out-of-its-namespace",
        ),
        pytest.param(
            "Loader.__init__",
            [],
            [],
            "def peek(loader, name):\n    return _ZIPIMPORTER.get_source(loader, name)\n",
            [],
            ["peek"],
            id="a-function-of-the-module-calling-zipimporters",
        ),
        pytest.param(
            "Loader.__init__",
            [],
            [],
            "def peek(loader, name):\n    return vars(_ZIPIMPORTER)['get_data'](loader, name)\n",
            [],
            ["peek"],
            id="a-function-of-the-module-taking-zipimporters-out-of-its-namespace",
        ),
        pytest.param(
            "Loader.__init__",
            [],
            [],
            "class Kept(Loader):\n    pass\n",
            [],
            [],
            id="control-a-subclass-of-the-loader-with-its-methods",
        ),
    ],
)
def test_a_subclass_of_a_read_that_lets_its_base_read_is_reported(
    read_contexts: dict[str, ReadContext],
    function: str,
    changes: list[tuple[str, str]],
    removed: list[str],
    added: str,
    subclasses: list[str],
    named_readers: list[str],
) -> None:
    """``restored_archive.Loader`` answers each reading method of zipimporter with its own: one
    whose ``__init__`` calls zipimporter's, that lacks its own ``get_data``, ``get_code`` or
    ``get_source``, or whose method calls zipimporter's on the class, by attribute, by name as
    text or out of its namespace, a subclass of it that reaches zipimporter's through ``super``
    or on the class, and a function of the module that calls zipimporter's on the class (by its
    qualified name, beside the class), where zipimporter's would run and read the archive, is
    reported."""
    module = "restored_archive.py"
    tree = _helper_mutated(module, function, changes)
    loader = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Loader"
    )
    loader.body = [
        member
        for member in loader.body
        if not (isinstance(member, ast.FunctionDef) and member.name in removed)
    ]
    tree.body.extend(ast.parse(added).body)
    found = decide_path_scan.module_reads(read_contexts[module], tree)

    assert _helper_reaching_subclasses(tree, found).reaching == subclasses, (
        "report each subclass that leaves or reaches its base's reading code"
    )
    assert _helper_base_reads_named(tree) == named_readers, (
        "report each function that names a reading method on zipimport's hook"
    )


@pytest.mark.parametrize(
    ("source", "subclasses", "named_readers"),
    [
        pytest.param(
            "class Kept(restored_archive.Loader):\n    def get_data(self, pathname):\n"
            + "        return super(restored_archive.Loader, self).get_data(pathname)\n",
            ["Kept"],
            [],
            id="a-subclass-of-the-loader-in-another-module-reaching-zipimporters-through-super",
        ),
        pytest.param(
            "class Kept(restored_archive.Loader):\n    def get_data(self, pathname):\n"
            + "        return super().get_data(pathname)\n",
            ["Kept"],
            [],
            id="a-subclass-of-the-loader-in-another-module-calling-super",
        ),
        pytest.param(
            "def peek(loader, name):\n"
            + "    return restored_archive._ZIPIMPORTER.get_data(loader, name)\n",
            [],
            ["peek"],
            id="a-function-of-another-module-calling-zipimporters-through-the-loaders-module",
        ),
        pytest.param(
            "class Kept(restored_archive.Loader):\n    pass\n",
            [],
            [],
            id="control-a-subclass-of-the-loader-in-another-module",
        ),
    ],
)
def test_a_subclass_of_a_reads_subclass_in_another_module_is_held_too(
    sources: dict[str, ast.Module],
    reads: dict[str, Reads],
    read_contexts: dict[str, ReadContext],
    source: str,
    subclasses: list[str],
    named_readers: list[str],
) -> None:
    """A class of another guarded module whose base is ``restored_archive.Loader`` is held as
    ``Loader`` is (``_helper_reaching_subclasses``, given the reads of every module's classes),
    and so is a function there that names zipimporter's reading method through the loader's
    module (``restored_archive._ZIPIMPORTER``, ``_helper_base_reads_named``). One that reaches
    zipimporter's code past ``Loader`` (``super(restored_archive.Loader, self)``) is reported;
    so is one that calls ``super()`` with no arguments, which reaches ``Loader``'s own method:
    the check holds every call of ``super`` in such a class, not telling which class it
    reaches. Only the calling module's tree is synthetic here. The module-top import resolves
    ``restored_archive._ZIPIMPORTER`` in ``restored_archive.py`` on disk, not in ``sources``."""
    outer = _helper_reaching_subclasses(
        sources["restored_archive.py"], reads["restored_archive.py"]
    ).reads
    tree = ast.parse("from pivot import restored_archive\n\n\n" + source)
    found = decide_path_scan.module_reads(read_contexts["view_finder.py"], tree)

    assert _helper_reaching_subclasses(tree, found, outer).reaching == subclasses, (
        "report each subclass that reaches the loader's reading code in another module"
    )
    assert _helper_base_reads_named(tree) == named_readers, (
        "report each function that names zipimport's reading methods through the loader's module"
    )


_HELD_METHOD = (
    "import os\n\n\nclass Reads:\n    def realpath(self, path):\n"
    + "        return os.path.realpath(path)\n"
)
"""A class whose method is named like a read and reads the disk itself, at a module path pivot
has (the scan resolves an import only to a module pivot's source holds)."""

_HELD_MODULE = "installed_distribution_io.py"
"""The module path the synthetic class of ``_HELD_METHOD`` takes the place of."""


@pytest.mark.parametrize(
    ("guarded", "caller_raw", "method_raw"),
    [
        pytest.param(
            frozenset({"m.py", _HELD_MODULE}),
            [],
            ["os.path.realpath"],
            id="a-method-of-a-guarded-module-held-where-it-is-defined",
        ),
        pytest.param(
            frozenset({"m.py"}),
            ["reads.realpath"],
            [],
            id="a-method-of-a-module-outside-the-guard-held-at-its-caller",
        ),
    ],
)
def test_a_method_an_annotation_names_is_held_where_it_reads(
    guarded: frozenset[str], caller_raw: list[str], method_raw: list[str]
) -> None:
    """A call named like a read on an instance whose class the scan reads from its annotation
    (``reads: installed_distribution_io.Reads``) is no read by its name: the method's own reads
    are held where it is defined, in a guarded module, or, outside the guard, the method is a
    reader, whose call is its caller's read."""
    caller = ast.parse(
        "from pivot import installed_distribution_io\n\n\n"
        + "def f(path, reads: installed_distribution_io.Reads):\n"
        + "    return reads.realpath(path)\n"
    )
    sources = {"m.py": caller, _HELD_MODULE: ast.parse(_HELD_METHOD)}
    contexts = decide_path_scan.read_contexts(
        sources,
        guarded,
        frozenset(),
        {},
        NAMES,
        frozenset(),
        resolutions=decide_path_resolution.resolutions(sources, guarded),
    )
    found = {
        module: decide_path_scan.module_reads(contexts[module], sources[module])
        for module in guarded
    }
    method = found.get(_HELD_MODULE, found["m.py"])

    assert (
        [read.call for read in found["m.py"].raw.get("f", [])],
        [read.call for read in method.raw.get("Reads.realpath", [])],
    ) == (caller_raw, method_raw), "a method an annotation names is held where it reads"


def test_the_answers_are_the_classes_their_roles_in_the_source_name() -> None:
    """``decide_path_scan.ANSWERS`` follows the source: the class the walk's state names for the
    run's downloads (``settle.Foresight``'s field that is no foresight) and the class the realpath
    walk returns; a source that names another class there answers with that one."""
    settle = decide_path_resolution.parse("executor/settle.py")
    walk = decide_path_resolution.parse("path_walk.py")
    for node in ast.walk(settle):
        if isinstance(node, ast.Attribute) and node.attr == "Published":
            node.attr = "Model"
    for node in ast.walk(walk):
        if isinstance(node, ast.FunctionDef) and node.name == "resolve_path":
            node.returns = ast.Name(id="Walked")

    assert (
        decide_path_scan.ANSWERS,
        decide_path_scan.downloads_class(settle),
        decide_path_scan.resolution_class(walk),
    ) == (
        frozenset({decide_path_scan.downloads_class(), decide_path_scan.resolution_class()}),
        ("storage/cache.py", "Model"),
        ("path_walk.py", "Walked"),
    ), "the answers are what the walk's state and the realpath walk name"


def test_the_model_of_no_cache_names_none() -> None:
    """The one function ``OUTSIDE`` lists for ``NO_CACHE`` (``ownership.stage_members``) binds
    ``cache_dir`` only to None where its caller gives no claims, and makes ``cache.Published``
    of it only there: a binding of ``cache_dir`` to a cache, or a model made where claims are
    given, fails here."""
    listed = sorted(
        (module, function)
        for module, entries in OUTSIDE.items()
        for function, given in entries.items()
        if NO_CACHE in given.values()
    )
    node = _helper_function(decide_path_resolution.parse("storage/ownership.py"), "stage_members")
    bound = sorted(
        ast.unparse(statement.value)
        for statement in ast.walk(node)
        if isinstance(statement, ast.Assign)
        and [ast.unparse(target) for target in statement.targets] in (["cache_dir"], ["published"])
    )

    assert (listed, bound) == (
        [("storage/ownership.py", "stage_members")],
        [
            "claims['cache_dir'] if claims is not None else None",
            "claims['published'] if claims is not None else cache.Published(cache_dir)",
        ],
    ), "the model of no cache is made only where no claims give a cache directory"


_MAKING_FLAGS = frozenset({"O_APPEND", "O_CREAT", "O_TMPFILE", "O_TRUNC"})
"""The flags of ``os.open`` that make or change a file: an open with none of them reads only."""


def _helper_bound_flags(
    tree: ast.Module, function: ast.FunctionDef | ast.AsyncFunctionDef
) -> dict[str, ast.expr]:
    """Each name ``tree`` binds at its top, or ``function`` binds in its own body (an assignment,
    an annotated one or an augmented one, ``flags |= os.O_CREAT``), with what it binds: every
    value a name of ``function`` is given, together, in place of its module's."""
    bound = dict[str, list[ast.expr]]()
    for node in decide_path_resolution.own_nodes(function):
        match node:
            case (
                ast.Assign(targets=[ast.Name(id=name)], value=value)
                | ast.AugAssign(target=ast.Name(id=name), value=value)
                | ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value)
            ):
                bound.setdefault(name, []).append(value)
            case _:
                pass
    return {
        **decide_path_resolution.constants(tree),
        **{name: ast.Tuple(elts=values, ctx=ast.Load()) for name, values in bound.items()},
    }


def _helper_making_opens(
    outside: Mapping[str, Mapping[str, Mapping[str, str]]], trees: Mapping[str, ast.Module]
) -> list[str]:
    """Each ``os.open`` ``outside`` lists for a probe of a lock (``LOCK_PROBE``, ``FLOCK_SUPPORT``)
    whose flags make or change a file (``_MAKING_FLAGS``), or hold bits the guard cannot read
    (``decide_path_scan.open_flags``' unread parts, the write scan's rule: flags a caller gives),
    by module and function: each call its entry names in the function's source (``trees``) that
    calls ``open`` on a name the module or the function binds to ``os``, with the flags it gives,
    a name its function or its module binds standing for those it binds
    (``_helper_bound_flags``)."""
    found = list[str]()
    for module, entries in outside.items():
        for function, given in entries.items():
            probes = {
                key.partition(" #")[0]
                for key, reason in given.items()
                if reason in {LOCK_PROBE, FLOCK_SUPPORT}
            }
            if not probes:
                continue
            tree = trees[module]
            node = _helper_function(tree, function)
            held = decide_path_scan.os_names(tree.body) | decide_path_scan.os_names(node.body)
            bound = _helper_bound_flags(tree, node)
            for call in ast.walk(node):
                if not (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "open"
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id in held
                    and ast.unparse(call) in probes
                ):
                    continue
                flags = decide_path_scan.open_flags(call, bound)
                if flags.named & _MAKING_FLAGS or flags.unread:
                    found.append(f"{module}: {function}: {ast.unparse(call)}")
    return sorted(found)


@pytest.mark.parametrize(
    ("source", "added", "making"),
    [
        pytest.param("", {}, [], id="the-probes-as-they-are"),
        pytest.param(
            "import os\n\n\ndef f(landing):\n    return os.open(landing, os.O_RDWR | os.O_CREAT)\n",
            {"os.open(landing, os.O_RDWR | os.O_CREAT)": FLOCK_SUPPORT},
            ["m.py: f: os.open(landing, os.O_RDWR | os.O_CREAT)"],
            id="a-flock-probe-that-makes-its-file",
        ),
        pytest.param(
            "import os\n\n\ndef f(landing):\n    return os.open(landing, os.O_RDWR | os.O_TRUNC)\n",
            {"os.open(landing, os.O_RDWR | os.O_TRUNC)": LOCK_PROBE},
            ["m.py: f: os.open(landing, os.O_RDWR | os.O_TRUNC)"],
            id="a-lock-probe-that-empties-its-file",
        ),
        pytest.param(
            "import os\n\n_FLAGS = os.O_RDWR | os.O_CREAT\n\n\n"
            + "def f(landing):\n    return os.open(landing, _FLAGS)\n",
            {"os.open(landing, _FLAGS)": FLOCK_SUPPORT},
            ["m.py: f: os.open(landing, _FLAGS)"],
            id="a-probe-given-flags-a-name-of-its-module-binds",
        ),
        pytest.param(
            "import os as _os\n\n\n"
            + "def f(landing):\n    return _os.open(landing, _os.O_RDWR | _os.O_TRUNC)\n",
            {"_os.open(landing, _os.O_RDWR | _os.O_TRUNC)": LOCK_PROBE},
            ["m.py: f: _os.open(landing, _os.O_RDWR | _os.O_TRUNC)"],
            id="a-probe-through-os-imported-under-another-name",
        ),
        pytest.param(
            "import os\n\n\n"
            + "def f(landing):\n    flags = os.O_RDWR | os.O_CREAT\n"
            + "    return os.open(landing, flags)\n",
            {"os.open(landing, flags)": FLOCK_SUPPORT},
            ["m.py: f: os.open(landing, flags)"],
            id="a-probe-given-flags-a-name-of-its-function-binds",
        ),
        pytest.param(
            "import os\n\n\n"
            + "def f(landing):\n    flags = os.O_RDWR\n    flags |= os.O_TRUNC\n"
            + "    return os.open(landing, flags)\n",
            {"os.open(landing, flags)": LOCK_PROBE},
            ["m.py: f: os.open(landing, flags)"],
            id="a-probe-whose-flags-gain-one-that-empties-its-file",
        ),
        pytest.param(
            "import os\n\n\ndef f(landing, flags):\n    return os.open(landing, flags)\n",
            {"os.open(landing, flags)": FLOCK_SUPPORT},
            ["m.py: f: os.open(landing, flags)"],
            id="a-probe-given-flags-its-caller-chooses",
        ),
        pytest.param(
            "import os\n\n\ndef f(landing, extra):\n    return os.open(landing, os.O_RDWR | extra)\n",
            {"os.open(landing, os.O_RDWR | extra)": FLOCK_SUPPORT},
            ["m.py: f: os.open(landing, os.O_RDWR | extra)"],
            id="a-probe-given-a-known-flag-beside-bits-its-caller-chooses",
        ),
        pytest.param(
            "import os\n\n\ndef f(landing):\n    return os.open(landing, os.O_RDWR | 64)\n",
            {"os.open(landing, os.O_RDWR | 64)": LOCK_PROBE},
            ["m.py: f: os.open(landing, os.O_RDWR | 64)"],
            id="a-probe-given-a-known-flag-beside-a-number",
        ),
        pytest.param(
            "import os\n\n\n"
            + "def f(landing):\n    flags = os.O_RDWR | os.O_NONBLOCK\n"
            + "    return os.open(landing, flags)\n",
            {"os.open(landing, flags)": FLOCK_SUPPORT},
            [],
            id="control-a-probe-given-flags-a-name-binds-to-read-and-write",
        ),
        pytest.param(
            "import os\n\n\n"
            + "def f(landing):\n    return os.open(landing, os.O_RDWR | os.O_NONBLOCK)\n",
            {"os.open(landing, os.O_RDWR | os.O_NONBLOCK)": FLOCK_SUPPORT},
            [],
            id="control-a-probe-that-opens-to-read-and-write",
        ),
    ],
)
def test_a_probe_of_a_lock_opens_it_with_no_flag_that_writes_or_makes(
    sources: dict[str, ast.Module], source: str, added: dict[str, str], making: list[str]
) -> None:
    """Each open ``OUTSIDE`` lists for a probe of a lock (``LOCK_PROBE``: ``artifact_lock
    .exclusive_try``; ``FLOCK_SUPPORT``: ``artifact_lock.flock_refused``) opens a file that
    stands, to read and write or read-only, with no flag that makes it or changes its bytes
    (``_MAKING_FLAGS``), so in a prediction the probe changes nothing on the disk: an open given
    such a flag, spelled out or bound to a name of its function or its module, or bits the guard
    cannot read (flags its caller chooses, alone or beside a known flag, or a number), fails
    here."""
    outside = {**OUTSIDE, "m.py": {"f": added}}

    assert _helper_making_opens(outside, {**sources, "m.py": ast.parse(source)}) == making, (
        "a probe of a lock opens a file that stands, and makes or changes none"
    )


_BACKEND_METHODS = frozenset(
    method.name
    for node in ast.walk(decide_path_resolution.parse("restored_load.py"))
    if isinstance(node, ast.ClassDef) and node.name == "Backend"
    for method in node.body
    if isinstance(method, ast.FunctionDef)
)
"""The overlay's backend methods, read once from its protocol for synthetic view classes."""


_BACKEND = (
    "class RecordsBackend:\n"
    + "".join(
        f"    def {method}(self, path):\n        return path\n\n"
        for method in sorted(_BACKEND_METHODS - {"extension"})
    )
    + "    def extension(self, path):\n        return os.statvfs(path)\n\n\n"
)
"""A class that implements the shared import overlay's backend (``restored_load.Backend``) under
the name of a child's (``restored_records.RecordsBackend``), which ``VIEW_CLASSES`` names: a view
type there."""

_PATH_HOOK_ASKED = (
    "class Overlay:\n    def hooked(self, entry):\n"
    + "        for hook in tuple(sys.path_hooks):\n            return hook(entry)\n"
)
"""A method of the shared import overlay that calls a search path entry's hook on it, as
``restored_load.Overlay._route`` asks a third-party one."""

_FLOCK_PROBE = (
    "def refused(path, view: View):\n    landing = view.resolve(path)\n"
    + "    return os.open(landing, os.O_RDONLY) if view.standing(landing) else None\n"
)
"""A probe of ``flock()`` support on a path the view resolved and found standing, as
``artifact_lock.flock_refused`` makes one."""


@pytest.mark.parametrize(
    ("module", "source", "function", "excepted", "bypasses"),
    [
        pytest.param(
            "state_dir.py",
            "def on_read_only(path, view: View):\n"
            + "    if view.removed(path):\n        return None\n    return os.statvfs(path)\n",
            "on_read_only",
            {},
            {("state_dir.py", "on_read_only"): ["os.statvfs(path)"]},
            id="a-statvfs-past-a-check-through-the-view",
        ),
        pytest.param(
            "storage/lock.py",
            "def find(stages_dir, view: View):\n"
            + "    return [p for p in stages_dir.rglob('*.lock') if not view.removed(p)]\n",
            "find",
            {},
            {("storage/lock.py", "find"): ["stages_dir.rglob('*.lock')"]},
            id="an-rglob-past-a-check-through-the-view",
        ),
        pytest.param(
            "storage/ownership.py",
            "def walk(top, view: View):\n"
            + "    return [e for e in os.scandir(top) if view.skipped(top) is None]\n",
            "walk",
            {},
            {("storage/ownership.py", "walk"): ["os.scandir(top)"]},
            id="a-scandir-past-the-views-entries",
        ),
        pytest.param(
            "storage/ownership.py",
            "def walk(top):\n    return os.scandir(top)\n",
            "walk",
            {},
            {("storage/ownership.py", "walk"): ["os.scandir(top)"]},
            id="a-raw-call-no-exception-names",
        ),
        pytest.param(
            "storage/workspace.py",
            "def on_read_only(path):\n    return os.statvfs(path)\n",
            "on_read_only",
            {},
            {},
            id="the-views-own-module",
        ),
        pytest.param(
            "restored_records.py",
            _BACKEND,
            "RecordsBackend.extension",
            {},
            {},
            id="a-view-types-own-method",
        ),
        pytest.param(
            "restored_records.py",
            _BACKEND.replace("class RecordsBackend:", "class Records:"),
            "Records.extension",
            {},
            {("restored_records.py", "Records.extension"): ["os.statvfs(path)"]},
            id="a-method-of-a-class-with-every-backend-method-the-guard-does-not-name",
        ),
        pytest.param(
            "storage/cache.py",
            "def object_device(cache_path):\n    return os.statvfs(cache_path)\n",
            "object_device",
            {},
            {("storage/cache.py", "object_device"): ["os.statvfs(cache_path)"]},
            id="a-cache-object-read-outside-the-cache-model",
        ),
        pytest.param(
            "storage/cache.py",
            "class Published:\n    def size(self, cache_path):\n        return os.stat(cache_path)\n",
            "Published.size",
            {},
            {},
            id="the-cache-models-own-method",
        ),
        pytest.param(
            "storage/artifact_lock.py",
            _FLOCK_PROBE,
            "refused",
            {"refused": ("os.open(landing, os.O_RDONLY)",)},
            {},
            id="a-probe-of-flock-support-named-by-its-call",
        ),
        pytest.param(
            "storage/artifact_lock.py",
            _FLOCK_PROBE,
            "refused",
            {"refused": ("os.open(landing, os.O_RDWR)",)},
            {("storage/artifact_lock.py", "refused"): ["os.open(landing, os.O_RDONLY)"]},
            id="the-probe-where-the-exception-names-another-call",
        ),
        pytest.param(
            "restored_load.py",
            _PATH_HOOK_ASKED,
            "Overlay.hooked",
            {"Overlay.hooked": ("hook(entry)",)},
            {},
            id="a-third-party-path-hook-named-by-its-call",
        ),
        pytest.param(
            "restored_load.py",
            _PATH_HOOK_ASKED,
            "Overlay.hooked",
            {"Overlay.finder_spec": ("hook(entry)",)},
            {("restored_load.py", "Overlay.hooked"): ["hook(entry)"]},
            id="the-hook-where-the-exception-names-another-function",
        ),
    ],
)
def test_a_raw_call_outside_a_views_code_fails_the_guard_but_a_named_exception(
    module: str,
    source: str,
    function: str,
    excepted: dict[str, tuple[str, ...]],
    bypasses: dict[tuple[str, str], list[str]],
) -> None:
    """A raw call outside a view's own code fails the guard unless an exception names that call in
    that function (``excepted``): past a check through the view (an ``os.statvfs``, an ``rglob``,
    a ``scandir`` past the view's entries), for a cache object outside the cache model
    (``cache.Published``), or named by no exception, or by one for another call or function. It
    passes in the view's own modules, a method of a view type the guard names (``VIEW_CLASSES``),
    not of another class that defines the same methods, the cache model's, and where its exception
    names it (a probe of ``flock()``, a third-party path hook asked as it is)."""
    tree = ast.parse(source)
    context = _helper_context(module, sources={module: tree})
    found = {module: decide_path_scan.module_reads(context, tree)}
    view_classes = context.resolution.classes.view_classes

    assert _helper_bypasses(found, view_classes, {module: excepted}) == bypasses, (
        "a raw call outside a view's own code fails the guard but where a named exception lists it"
    )


@pytest.mark.parametrize(
    ("read", "calls"),
    [
        pytest.param("os.path.realpath(path)", ["os.path.realpath"], id="realpath"),
        pytest.param("path.resolve()", ["path.resolve"], id="resolve"),
        pytest.param("os.walk(path)", ["os.walk"], id="walk"),
        pytest.param("os.lstat(path)", ["os.lstat"], id="lstat"),
        pytest.param("open(path)", ["open"], id="open"),
        pytest.param(
            "zipimport._get_data(archive, toc_entry)", ["zipimport._get_data"], id="_get_data"
        ),
        pytest.param("io.open_code(path)", ["io.open_code"], id="open_code"),
        pytest.param(
            "frame.f_globals['_io'].open_code(path).close()",
            ["frame.f_globals['_io'].open_code"],
            id="open_code-of-a-modules-io-taken-from-its-frame",
        ),
        pytest.param("path.read_bytes()", ["path.read_bytes"], id="read_bytes"),
        pytest.param("path.read_text()", ["path.read_text"], id="read_text"),
        pytest.param("os.statvfs(path)", ["os.statvfs"], id="statvfs"),
        pytest.param("path_forms.forms(path)", ["path_forms.forms"], id="forms"),
        pytest.param("path_forms.forms_trie(paths)", ["path_forms.forms_trie"], id="forms_trie"),
        pytest.param("path_forms.resolved(path)", ["path_forms.resolved"], id="resolved"),
        pytest.param("glob.iglob(pattern)", ["glob.iglob"], id="iglob"),
        pytest.param("os.path.getsize(path)", ["os.path.getsize"], id="getsize"),
        pytest.param("os.path.getmtime(path)", ["os.path.getmtime"], id="getmtime"),
        pytest.param("os.fwalk(path)", ["os.fwalk"], id="fwalk"),
        pytest.param("os.path.ismount(path)", ["os.path.ismount"], id="ismount"),
        pytest.param("path.is_mount()", ["path.is_mount"], id="is_mount"),
        pytest.param("path.is_fifo()", ["path.is_fifo"], id="is_fifo"),
        pytest.param("path.is_socket()", ["path.is_socket"], id="is_socket"),
        pytest.param("path.is_block_device()", ["path.is_block_device"], id="is_block_device"),
        pytest.param("path.is_char_device()", ["path.is_char_device"], id="is_char_device"),
        pytest.param("os.path.getctime(path)", ["os.path.getctime"], id="getctime"),
        pytest.param("os.path.getatime(path)", ["os.path.getatime"], id="getatime"),
        pytest.param("path.owner()", ["path.owner"], id="owner"),
        pytest.param("path.group()", ["path.group"], id="group"),
        pytest.param("shutil.disk_usage(path)", ["shutil.disk_usage"], id="disk_usage"),
        pytest.param("os.getxattr(path, name)", ["os.getxattr"], id="getxattr"),
        pytest.param("os.listxattr(path)", ["os.listxattr"], id="listxattr"),
        pytest.param("os.pathconf(path, name)", ["os.pathconf"], id="pathconf"),
        pytest.param(
            "loader.path_stats(path)", ["loader.path_stats"], id="a-loaders-source-status"
        ),
        pytest.param(
            "loader.create_module(spec)", ["loader.create_module"], id="a-loaders-extension-module"
        ),
        pytest.param(
            "_imp.create_dynamic(spec)", ["_imp.create_dynamic"], id="an-extension-loaded"
        ),
        pytest.param(
            "importlib.util.find_spec(name)", ["importlib.util.find_spec"], id="find_spec"
        ),
        pytest.param("inspect.getsourcefile(path)", ["inspect.getsourcefile"], id="getsourcefile"),
        pytest.param("subprocess.run([path])", ["subprocess.run"], id="a-process-started"),
        pytest.param(
            "path_forms.forms(disk.DISK, path)",
            ["path_forms.forms", "disk.DISK"],
            id="a-read-of-the-disk",
        ),
        pytest.param(
            "listing.read(None, record, cache_dir, view=disk.DISK)",
            ["disk.DISK"],
            id="the-disk-given-as-the-view",
        ),
        pytest.param(
            "disk = disk.DISK\nlisting.read(None, record, cache_dir, view=disk)",
            ["disk.DISK"],
            id="a-variable-bound-to-the-disk",
        ),
        pytest.param(
            "listing.read(None, record, cache_dir, view=disk.Disk())",
            ["disk.Disk()"],
            id="a-disk-made",
        ),
        pytest.param(
            "if (find := getattr(finder, 'find_spec', None)) is not None:\n    find(name)",
            ["find"],
            id="a-read-bound-by-a-walrus",
        ),
        pytest.param("for hook in sys.path_hooks:\n    hook(path)", ["hook"], id="a-path-hook"),
        pytest.param("finder._get_files()", ["finder._get_files"], id="an-archives-directory"),
        pytest.param(
            "finder.find_loader(name)", ["finder.find_loader"], id="a-legacy-finders-loader"
        ),
    ],
)
def test_a_read_outside_the_view_added_to_a_decide_path_function_fails_the_guard(
    reads: dict[str, Reads], read_contexts: dict[str, ReadContext], read: str, calls: list[str]
) -> None:
    """A read outside the view added to a function that reads through the view and is not
    outside, a use of the disk included: the guard names that function, with that read alone."""
    module, function = _helper_viewing_function(reads)
    changed = {
        **reads,
        module: decide_path_scan.module_reads(
            read_contexts[module], _helper_with_call(module, function, read)
        ),
    }

    before = _helper_unlisted_reads(reads, OUTSIDE)
    after = _helper_unlisted_reads(changed, OUTSIDE)

    added = {key: [found.call for _, found in after[key]] for key in after.keys() - before.keys()}
    assert added == {(module, function): calls}, (
        f"{read!r} added to {module}: {function} fails the guard there alone"
    )


def test_a_call_of_a_listed_reader_added_to_a_decide_path_function_fails_the_guard(
    reads: dict[str, Reads], read_contexts: dict[str, ReadContext]
) -> None:
    """A call, with no view, of a function of the same module that ``OUTSIDE`` lists with a
    reason that holds only where it is called (``CALLER_REASONS``), added to a function that
    reads through the view and is not outside: the guard names that function, with that call
    alone, so the new caller answers for that reason."""
    module, function, reader = next(
        (module, function, listed)
        for module in MODULES
        for function in sorted(reads[module].viewed)
        if function not in reads[module].raw and function not in OUTSIDE.get(module, {})
        for listed, entry in sorted(OUTSIDE.get(module, {}).items())
        if CALLER_REASONS & set(entry.values()) and "." not in listed
    )
    changed = {
        **reads,
        module: decide_path_scan.module_reads(
            read_contexts[module], _helper_with_call(module, function, f"{reader}(path)")
        ),
    }

    before = _helper_unlisted_reads(reads, OUTSIDE)
    after = _helper_unlisted_reads(changed, OUTSIDE)

    added = {key: [found.call for _, found in after[key]] for key in after.keys() - before.keys()}
    assert added == {(module, function): [reader]}, (
        f"a call of {reader} added to {module}: {function} fails the guard there alone"
    )


@pytest.mark.parametrize("function", ["expand_current", "walk_run_cache"])
def test_prediction_target_resolution_keeps_its_read_checks(
    reads: dict[str, Reads], read_contexts: dict[str, ReadContext], function: str
) -> None:
    """Dry-run target resolution reaches both helpers before the start; a raw read added to
    either, which its entry does not list, fails the guard though the function is listed
    ``START`` for its own reads."""
    found = decide_path_scan.module_reads(
        read_contexts["status.py"], _helper_with_call("status.py", function, "path.stat()")
    )

    before = _helper_unlisted_reads(reads, OUTSIDE)
    after = _helper_unlisted_reads({**reads, "status.py": found}, OUTSIDE)

    assert {
        key: [call.call for _, call in calls] for key, calls in after.items() if key not in before
    } == {("status.py", function): ["path.stat"]}, (
        f"a path.stat() added to status.py: {function} fails the guard"
    )


@pytest.mark.parametrize(
    ("source", "run_alone", "outside"),
    [
        pytest.param(
            "def f(view: View, path):\n    return path_forms.forms(view, path)\n",
            frozenset[str](),
            {},
            id="the-view-first",
        ),
        pytest.param(
            "def f(path):\n    return path_forms.forms(path)\n",
            frozenset[str](),
            {"f": ["path_forms.forms"]},
            id="no-view",
        ),
        pytest.param(
            "def f(view: state_dir.View, path):\n    return listing.read_bytes(path, view=view)\n",
            frozenset[str](),
            {},
            id="the-view-by-keyword",
        ),
        pytest.param(
            "def f(path, other):\n    return listing.read_bytes(path, view=other)\n",
            frozenset[str](),
            {"f": ["listing.read_bytes"]},
            id="another-value-by-keyword",
        ),
        pytest.param(
            "def f(view: View, path):\n"
            + "    with open(view.open_regular(path), 'rb') as source:\n"
            + "        return source.read()\n",
            frozenset[str](),
            {},
            id="a-descriptor-the-view-opened",
        ),
        pytest.param(
            "def f(view: View, path):\n"
            + "    with open(view.resolve(path), 'rb') as source:\n"
            + "        return source.read()\n",
            frozenset[str](),
            {"f": ["open"]},
            id="a-path-the-view-resolved-opened-on-the-disk",
        ),
        pytest.param(
            "class Store:\n    def skipped(self, directory):\n        return self.resolve(directory)\n",
            frozenset[str](),
            {"Store.skipped": ["self.resolve"]},
            id="self-of-another-type",
        ),
        pytest.param(
            "def f(path):\n    return DISK.resolve(path)\n",
            None,
            {},
            id="the-disk-in-the-views-module",
        ),
        pytest.param(
            "def f(path):\n    return Disk().resolve(path)\n",
            None,
            {},
            id="a-disk-made-in-the-views-module",
        ),
        pytest.param(
            "def f(path):\n    return listing.read(path, view=disk.DISK)\n",
            frozenset({"f"}),
            {},
            id="the-disk-in-a-function-of-the-run-alone",
        ),
        pytest.param(
            "def f(path):\n    return path.stat()\n",
            frozenset({"f"}),
            {},
            id="a-raw-read-in-a-function-no-prediction-calls",
        ),
        pytest.param(
            "def f(path):\n    return listing.read(path, view=disk.DISK)\n",
            frozenset[str](),
            {"f": ["disk.DISK"]},
            id="the-disk-given-as-the-view-elsewhere",
        ),
        pytest.param(
            "def f(path):\n    return path_forms.forms(disk.DISK, path)\n",
            frozenset[str](),
            {"f": ["path_forms.forms", "disk.DISK"]},
            id="a-read-of-the-disk-elsewhere",
        ),
        pytest.param(
            "def f(path):\n    view = disk.DISK\n    return view.lstat(path)\n",
            frozenset[str](),
            {"f": ["disk.DISK", "view.lstat"]},
            id="a-name-bound-to-the-disk-elsewhere",
        ),
        pytest.param(
            "def f(path):\n    disk = disk.DISK\n    return listing.read(path, view=disk)\n",
            frozenset[str](),
            {"f": ["disk.DISK"]},
            id="a-variable-bound-to-the-disk-given-as-the-view",
        ),
        pytest.param(
            "def f(path):\n    return listing.read(path, view=disk.Disk())\n",
            frozenset[str](),
            {"f": ["disk.Disk()"]},
            id="a-disk-made-given-as-the-view",
        ),
        pytest.param(
            "def f(path, view: state_dir.View | None):\n"
            + "    return listing.read(path, view=view if view is not None else disk.DISK)\n",
            frozenset[str](),
            {"f": ["disk.DISK"]},
            id="a-conditional-choosing-the-disk",
        ),
        pytest.param(
            "def f(path, view: state_dir.View = disk.DISK):\n"
            + "    return listing.read(path, view=view)\n",
            frozenset[str](),
            {"f": ["disk.DISK"]},
            id="the-disk-as-a-default",
        ),
        pytest.param(
            "def f(path):\n    return listing.read(path, view=workspace.Foreseen.empty())\n",
            frozenset[str](),
            {"f": ["workspace.Foreseen.empty()"]},
            id="an-empty-foreseen-made-in-place",
        ),
        pytest.param(
            "def f(path):\n    return listing.read(path, view=workspace.Foreseen.empty())\n",
            None,
            {},
            id="an-empty-foreseen-in-the-views-module",
        ),
        pytest.param(
            "def f(path, view: View, foresee: ForeseenStores | None):\n"
            + "    if foresee is None:\n"
            + "        return listing.read(path, view=disk.DISK)\n"
            + "    return listing.read(path, view=view)\n",
            frozenset[str](),
            {},
            id="the-disk-in-the-runs-branch-of-a-write-switch",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    if foresee is not None:\n"
            + "        return listing.read(path, view=disk.DISK)\n"
            + "    return None\n",
            frozenset[str](),
            {"f": ["disk.DISK"]},
            id="the-disk-in-a-predictions-branch",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    if foresee is not None:\n"
            + "        return None\n"
            + "    return listing.read(path, view=disk.DISK)\n",
            frozenset[str](),
            {},
            id="the-disk-after-a-switch-whose-other-branch-returns",
        ),
        pytest.param(
            "def f(resolved, path):\n    return resolved(path)\n",
            frozenset[str](),
            {},
            id="a-parameter-named-as-a-read",
        ),
        pytest.param(
            "def f(resolved):\n    del resolved\n\n\ndef g(path):\n    return resolved(path)\n",
            frozenset[str](),
            {"g": ["resolved"]},
            id="that-name-in-a-function-without-the-parameter",
        ),
        pytest.param(
            "def f(url):\n    match = PATTERN.fullmatch(url)\n    return match.group(1)\n",
            frozenset[str](),
            {},
            id="a-regex-match-group-by-position",
        ),
        pytest.param(
            "def f(match: re.Match[str]):\n    return match.group()\n",
            frozenset[str](),
            {},
            id="a-group-of-a-parameter-annotated-a-match",
        ),
        pytest.param(
            "def f(text):\n    found = PATTERN.search(text)\n    return found.group()\n",
            frozenset[str](),
            {},
            id="a-group-of-a-search",
        ),
        pytest.param(
            "def f(text, shown):\n"
            + "    for match, other in zip(A.finditer(text), A.finditer(shown), strict=True):\n"
            + "        return match.group() + other.group()\n",
            frozenset[str](),
            {},
            id="a-group-of-a-finditer-loop",
        ),
        pytest.param(
            "def url_match(url) -> re.Match[str] | None:\n    return None\n\n\n"
            + "def f(url):\n    found = url_match(url)\n    return found.group()\n",
            frozenset[str](),
            {},
            id="a-group-of-a-function-that-returns-a-match",
        ),
        pytest.param(
            "def f(path):\n    return path.owner()\n",
            frozenset[str](),
            {"f": ["path.owner"]},
            id="the-owner-of-a-path",
        ),
        pytest.param(
            "def f(path):\n    return path.group(follow_symlinks=False)\n",
            frozenset[str](),
            {"f": ["path.group"]},
            id="the-group-of-a-path-by-keyword",
        ),
        pytest.param(
            "def f(path):\n    return disk.DISK.lstat(path)\n",
            frozenset[str](),
            {"f": ["disk.DISK"]},
            id="a-method-of-the-disk-is-its-use-of-the-disk-alone",
        ),
        pytest.param(
            "def f(path):\n    return os.lstat(path)\n",
            frozenset[str](),
            {"f": ["os.lstat"]},
            id="the-same-read-past-any-view",
        ),
    ],
)
def test_a_read_goes_through_the_view_only_where_the_guard_finds_a_view(
    source: str, run_alone: frozenset[str] | None, outside: dict[str, list[str]]
) -> None:
    """A read is through the view where the view is the receiver or any argument, or ``self`` in
    a method of a view type; each use of the disk is a read at its line, whatever takes it (a
    variable, a conditional, a parameter's default), and so is an empty view made in place
    (``Foreseen.empty()``, the disk as it stands before the run), but in one of the view's own
    modules (``run_alone`` None), in a function of the run alone (of ``run_alone``) and in the run's
    branch of a write switch; a plain name a function takes as a parameter is the callable passed,
    not a read; and a regex match's ``group`` is no read, where a path's ``owner`` and ``group``
    are."""
    tree = ast.parse(source)
    found = decide_path_scan.module_reads(
        _helper_context(
            disk=run_alone is None,
            run_alone=run_alone or (),
            sources={"m.py": tree},
        ),
        tree,
    )

    assert {function: [read.call for read in calls] for function, calls in found.raw.items()} == (
        outside
    ), "the guard holds exactly the reads that are not through a view"


_SELF_RESOLVED = (
    "class RecordsBackend:\n"
    + "".join(
        f"    def {method}(self, path):\n        return path\n\n"
        for method in sorted(_BACKEND_METHODS)
    )
    + "    def skipped(self, directory):\n        return self.resolve(directory)\n"
)
"""A class that defines every method of the shared import overlay's backend, under the name of
a child's (``restored_records.RecordsBackend``), with a read through ``self``."""


@pytest.mark.parametrize(
    ("module", "name", "raw"),
    [
        pytest.param("restored_records.py", "RecordsBackend", {}, id="self-of-a-view-type"),
        pytest.param(
            "restored_records.py",
            "Records",
            {"Records.skipped": ["self.resolve"]},
            id="self-of-a-class-with-every-backend-method-under-another-name",
        ),
        pytest.param(
            "m.py",
            "RecordsBackend",
            {"RecordsBackend.skipped": ["self.resolve"]},
            id="self-of-a-class-with-every-backend-method-in-another-module",
        ),
    ],
)
def test_self_is_the_view_only_in_a_view_type_the_guard_names(
    module: str, name: str, raw: dict[str, list[str]]
) -> None:
    """``self`` in a method is the view only where its class is a view type the guard names
    (``decide_path_resolution.VIEW_CLASSES``): a class that defines every method of a protocol,
    under another name or in another module, is no view type, so a read through its ``self`` is a
    read."""
    tree = ast.parse(_SELF_RESOLVED.replace("RecordsBackend", name))
    found = decide_path_scan.module_reads(_helper_context(module, sources={module: tree}), tree)

    assert {function: [read.call for read in calls] for function, calls in found.raw.items()} == (
        raw
    ), "self is the view only in a view type the guard names"


_EVIDENCE = (
    "class Held:\n    owner: int\n\n\n"
    + "class Evidence:\n    defaults: dict[int, Held]\n\n\n"
    + "def scope_view() -> View:\n    return VIEW\n\n\n"
)
"""A class with a field named like a path's ``owner``, a class holding a mapping of it, and a
function that returns a view."""


@pytest.mark.parametrize(
    ("source", "outside"),
    [
        pytest.param(
            "def f(func):\n    return inspect.getsourcefile(func)\n",
            ["inspect.getsourcefile"],
            id="a-standard-library-file-read",
        ),
        pytest.param(
            "def f(func):\n    return inspect.isfunction(func)\n", [], id="a-function-reading-none"
        ),
        pytest.param(
            "def f(args):\n    return subprocess.run(args)\n",
            ["subprocess.run"],
            id="a-process-started",
        ),
        pytest.param("def f(tree):\n    return ast.walk(tree)\n", [], id="a-syntax-tree-walked"),
        pytest.param(
            "def f(finder, name):\n    find = getattr(finder, 'find_spec', None)\n"
            + "    return find(name, None)\n",
            ["find"],
            id="a-name-bound-to-a-read-by-getattr",
        ),
        pytest.param(
            "def f(finder, name):\n    find = getattr(finder, 'name', None)\n"
            + "    return find(name, None)\n",
            [],
            id="a-name-bound-to-another-attribute",
        ),
        pytest.param(
            "def f(path, realpath=os.path.realpath):\n    return realpath(path)\n",
            ["os.path.realpath"],
            id="a-default-that-names-a-read",
        ),
        pytest.param(
            "from os import lstat as stat_of\n\n\n"
            + "def f(path, reader=stat_of):\n    return reader(path)\n",
            ["stat_of"],
            id="a-default-that-names-a-read-an-import-binds",
        ),
        pytest.param(
            "def f(path, key=str.lower):\n    return key(path)\n",
            [],
            id="a-default-that-names-no-read",
        ),
        pytest.param(
            "from os import lstat as stat_of\n\n\n"
            + "def f(path):\n    return (lambda reader=stat_of: reader(path))()\n",
            ["stat_of"],
            id="a-lambdas-default-that-names-a-read-an-import-binds",
        ),
        pytest.param(
            "def f(path):\n    return (lambda *, reader=os.path.realpath: reader(path))()\n",
            ["os.path.realpath"],
            id="a-lambdas-keyword-only-default-that-names-a-read",
        ),
        pytest.param(
            "def f(path):\n    return (lambda key=str.lower: key(path))()\n",
            [],
            id="a-lambdas-default-that-names-no-read",
        ),
        pytest.param(
            "def f(path, given):\n    return (lambda realpath: realpath(path))(given)\n",
            [],
            id="a-lambdas-parameter-named-like-a-read",
        ),
        pytest.param(
            "from os import lstat as stat_of\n\n\n"
            + "def f(paths, given):\n"
            + "    return (lambda stat_of: list(map(stat_of, paths)))(given)\n",
            [],
            id="a-lambdas-parameter-hides-a-read-an-import-binds",
        ),
        pytest.param(
            "from os import lstat as stat_of\n\n\n"
            + "def f(path):\n    return (lambda stat_of=stat_of: stat_of(path))()\n",
            ["stat_of"],
            id="a-lambdas-default-is-read-past-its-parameter-of-that-name",
        ),
        pytest.param(
            "def f(view: View, path, other):\n    return (lambda view: view.lstat(path))(other)\n",
            ["view.lstat"],
            id="a-lambdas-parameter-hides-a-view-of-its-name",
        ),
        pytest.param(
            "def f(held: Held):\n    return held.owner()\n",
            [],
            id="the-owner-field-of-a-class-of-pivot",
        ),
        pytest.param(
            "def f(evidence: Evidence, key):\n    held = evidence.defaults.get(key)\n"
            + "    return held.owner()\n",
            [],
            id="a-value-a-typed-mapping-gives",
        ),
        pytest.param(
            "def f(evidence: Evidence):\n    for held in evidence.defaults.values():\n"
            + "        held.owner()\n",
            [],
            id="a-value-of-a-loop-over-a-typed-mapping",
        ),
        pytest.param(
            "def f(evidence, key):\n    held = evidence.defaults.get(key)\n"
            + "    return held.owner()\n",
            ["held.owner"],
            id="a-value-of-a-mapping-of-no-known-class",
        ),
        pytest.param(
            "def f(path):\n    return path_forms.forms(scope_view(), path)\n",
            [],
            id="a-call-that-returns-a-view",
        ),
        pytest.param(
            "def f(view: View, name):\n"
            + "    return find_spec(name, path_finder=functools.partial(path_spec, view=view))\n",
            [],
            id="a-callable-given-the-view",
        ),
        pytest.param(
            "def f(name):\n"
            + "    return find_spec(name, path_finder=functools.partial(path_spec, view=None))\n",
            ["find_spec"],
            id="a-callable-given-no-view",
        ),
        pytest.param(
            "def f(view: View, name):\n"
            + "    return find_spec(name, path_finder=lambda part, path: view.lookup(part))\n",
            [],
            id="a-lambda-that-reads-through-the-view",
        ),
        pytest.param(
            "def f(finder, name):\n"
            + "    if (find := getattr(finder, 'find_spec', None)) is not None:\n"
            + "        return find(name, None)\n",
            ["find"],
            id="a-name-bound-to-a-read-by-a-walrus",
        ),
        pytest.param(
            "def f(entry):\n    for hook in sys.path_hooks:\n        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-called",
        ),
        pytest.param(
            "def f(entry):\n    for hook in tuple(sys.path_hooks):\n        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-of-a-copy-of-them-called",
        ),
        pytest.param(
            "def f(entry, hooks):\n    for hook in hooks:\n        return hook(entry)\n",
            [],
            id="another-callable-called",
        ),
        pytest.param(
            "def f(entries):\n    for hook in sys.path_hooks:\n        return map(hook, entries)\n",
            ["hook"],
            id="a-path-hook-given-to-a-function-that-calls-it",
        ),
        pytest.param(
            "def f(entry):\n    for hook in sys.path_hooks:\n"
            + "        return (lambda hook=hook: hook(entry))()\n",
            ["hook"],
            id="a-path-hook-a-lambdas-default-holds",
        ),
        pytest.param(
            "def f(entry):\n    return [list(map(hook, [entry])) for hook in sys.path_hooks]\n",
            ["hook"],
            id="a-path-hook-a-comprehensions-loop-binds-held",
        ),
        pytest.param(
            "def f(entry):\n    return sys.path_hooks[0](entry)\n",
            ["sys.path_hooks[0]"],
            id="a-path-hook-taken-by-its-place-and-called",
        ),
        pytest.param(
            "def f(entries):\n    return map(tuple(sys.path_hooks)[-1], entries)\n",
            ["tuple(sys.path_hooks)[-1]"],
            id="a-path-hook-of-a-copy-taken-by-its-place-and-held",
        ),
        pytest.param(
            "def f(entry):\n    for hook in sys.path_hooks[1:]:\n        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-of-a-slice-called",
        ),
        pytest.param(
            "def f(entry):\n    for i, hook in enumerate(sys.path_hooks):\n"
            + "        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-an-enumerations-loop-binds",
        ),
        pytest.param(
            "def f(entry):\n    hooks = sys.path_hooks\n    for hook in hooks:\n"
            + "        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-of-a-name-bound-to-them",
        ),
        pytest.param(
            "HOOKS = sys.path_hooks\n\n\ndef f(entry):\n    for hook in HOOKS:\n"
            + "        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-of-a-name-the-module-binds-to-them",
        ),
        pytest.param(
            "def f(entry):\n    for hook in filter(None, sys.path_hooks):\n"
            + "        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-of-a-filtered-copy",
        ),
        pytest.param(
            "def f(entry):\n    for hook in sys.path_hooks.copy():\n        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-of-a-copy-made-by-its-method",
        ),
        pytest.param(
            "def f(entry):\n    return next(iter(sys.path_hooks))(entry)\n",
            ["next(iter(sys.path_hooks))"],
            id="a-path-hook-taken-as-the-next-of-them",
        ),
        pytest.param(
            "def f(entry):\n    return [*sys.path_hooks][0](entry)\n",
            ["[*sys.path_hooks][0]"],
            id="a-path-hook-of-a-display-that-unpacks-them",
        ),
        pytest.param(
            "def f(entry):\n    first, *rest = sys.path_hooks\n    return first(entry)\n",
            ["first"],
            id="a-path-hook-an-unpacking-binds",
        ),
        pytest.param(
            "def f(entry):\n    hook = sys.path_hooks[0]\n    return hook(entry)\n",
            ["sys.path_hooks[0]", "hook"],
            id="a-path-hook-bound-to-a-name-and-called",
        ),
        pytest.param(
            "def f(entry):\n    for i in range(len(sys.path_hooks)):\n        return i\n",
            [],
            id="control-a-count-of-the-path-hooks",
        ),
        pytest.param(
            "def f(entry):\n    for hook in copy.copy(sys.path_hooks):\n"
            + "        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-of-a-copy-the-copy-module-makes",
        ),
        pytest.param(
            "def f(entry):\n    for hook in collections.deque(sys.path_hooks):\n"
            + "        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-of-a-deque-of-them",
        ),
        pytest.param(
            "def f(entry):\n    for hook in ordered(sys.path_hooks):\n        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-of-what-a-helper-gives-for-them",
        ),
        pytest.param(
            "def f(entry):\n    for hook in ordered(sys.path_hooks, 1):\n"
            + "        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-of-what-a-helper-gives-for-them-not-last",
        ),
        pytest.param(
            "def f(entry):\n    for hook in ordered(hooks=sys.path_hooks):\n"
            + "        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-of-what-a-helper-gives-for-them-by-keyword",
        ),
        pytest.param(
            "def f(entry):\n    for i, hook in zip(range(9), sys.path_hooks):\n"
            + "        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-a-zips-loop-binds",
        ),
        pytest.param(
            "def f(entry):\n    for hook in getattr(sys, 'path_hooks'):\n"
            + "        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-of-them-taken-by-name-as-text",
        ),
        pytest.param(
            "def f(entry):\n    for hook in vars(sys)['path_hooks']:\n        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-of-them-taken-from-the-modules-namespace",
        ),
        pytest.param(
            "def f(entry):\n    for hook in sys.path_hooks.__iter__():\n"
            + "        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-of-their-own-iterator",
        ),
        pytest.param(
            "def f(entry):\n"
            + "    for i, (j, hook) in enumerate(zip(range(9), sys.path_hooks)):\n"
            + "        return hook(entry)\n",
            ["hook"],
            id="a-path-hook-a-nested-loop-tuple-binds",
        ),
        pytest.param(
            "def f(entry):\n    hook = random.choice(sys.path_hooks)\n    return hook(entry)\n",
            ["random.choice(sys.path_hooks)", "hook"],
            id="a-path-hook-one-call-picks-out-of-them",
        ),
        pytest.param(
            "def f(entry):\n    hook = min(sys.path_hooks, key=id)\n    return hook(entry)\n",
            ["min(sys.path_hooks, key=id)", "hook"],
            id="a-path-hook-the-least-of-them",
        ),
        pytest.param(
            "def f(entry):\n    hook = max(sys.path_hooks, key=id)\n    return hook(entry)\n",
            ["max(sys.path_hooks, key=id)", "hook"],
            id="a-path-hook-the-greatest-of-them",
        ),
        pytest.param(
            "def f(entry):\n    hook = operator.itemgetter(0)(sys.path_hooks)\n"
            + "    return hook(entry)\n",
            ["operator.itemgetter(0)(sys.path_hooks)", "hook"],
            id="a-path-hook-an-item-getter-takes-out-of-them",
        ),
        pytest.param(
            "def f(entry):\n    hook = sys.path_hooks.__getitem__(0)\n    return hook(entry)\n",
            ["sys.path_hooks.__getitem__(0)", "hook"],
            id="a-path-hook-taken-by-their-item-method",
        ),
        pytest.param(
            "def f(entry):\n    for i, hook in enumerate(sys.path_hooks):\n        return i\n",
            [],
            id="control-the-count-an-enumeration-gives",
        ),
        pytest.param(
            "def f(entry):\n    hook = sys.path_hooks.pop()\n    return hook(entry)\n",
            ["sys.path_hooks.pop()", "hook"],
            id="a-path-hook-popped-out-of-them",
        ),
        pytest.param(
            "def f(finder, name):\n    find: object = getattr(finder, 'find_spec', None)\n"
            + "    return find(name)\n",
            ["find"],
            id="a-name-an-annotated-assignment-binds-to-a-read-by-its-name",
        ),
        pytest.param(
            "def f(entry):\n    return sys.path_hooks[0] is zipimport.zipimporter\n",
            [],
            id="a-path-hook-taken-by-its-place-and-compared",
        ),
        pytest.param(
            "def f(entry):\n    return zipimport.zipimporter(entry)\n",
            ["zipimport.zipimporter"],
            id="zipimports-path-hook-called",
        ),
        pytest.param(
            "_zip = sys.modules['zipimport']\n\n\n"
            + "def f(entry):\n    return _zip.zipimporter(entry)\n",
            ["_zip.zipimporter"],
            id="zipimports-path-hook-called-through-the-module-the-import-system-holds",
        ),
        pytest.param(
            "def f(finder):\n    recorded(zipimport.zipimporter)\n"
            + "    return type(finder) is zipimport.zipimporter\n",
            ["zipimport.zipimporter"],
            id="zipimports-path-hook-held-and-compared",
        ),
        pytest.param(
            "def f(entry):\n    return pkgutil.get_importer(entry)\n",
            ["pkgutil.get_importer"],
            id="pkgutils-importer-of-an-entry-asked",
        ),
        pytest.param(
            "def f(entry):\n"
            + "    return importlib.machinery.PathFinder._path_importer_cache(entry)\n",
            ["importlib.machinery.PathFinder._path_importer_cache"],
            id="path-finders-cached-finder-of-an-entry-asked",
        ),
        pytest.param(
            "_ext = sys.modules['_frozen_importlib_external']\n\n\n"
            + "def f(entry):\n    return _ext.PathFinder._path_hooks(entry)\n",
            ["_ext.PathFinder._path_hooks"],
            id="the-import-systems-path-finder-asking-the-path-hooks",
        ),
        pytest.param(
            "def f(entry):\n    return importlib.machinery.PathFinder.invalidate_caches()\n",
            [],
            id="control-another-method-of-the-path-finder",
        ),
        pytest.param(
            "def f(finder):\n    return finder._get_files()\n",
            ["finder._get_files"],
            id="an-archives-directory-read-by-its-finder",
        ),
        pytest.param(
            "def f(finder, name):\n    return finder.find_loader(name)\n",
            ["finder.find_loader"],
            id="a-legacy-finders-loader-asked",
        ),
        pytest.param(
            "def f(path):\n    return vars(os)['lstat'](path)\n",
            ["vars(os)['lstat']"],
            id="a-read-taken-from-a-modules-namespace",
        ),
        pytest.param(
            "def f(path):\n    return os.__dict__['lstat'](path)\n",
            ["os.__dict__['lstat']"],
            id="a-read-taken-from-a-modules-dict",
        ),
        pytest.param(
            "def f(path):\n    return operator.methodcaller('is_file')(path)\n",
            ["operator.methodcaller"],
            id="a-read-made-a-caller-of-its-name",
        ),
        pytest.param(
            "def f():\n    return vars(os)['getpid']()\n",
            [],
            id="another-name-taken-from-a-modules-namespace",
        ),
        pytest.param(
            "def f(name):\n    return operator.methodcaller('upper')(name)\n",
            [],
            id="a-caller-of-a-method-that-reads-nothing",
        ),
        pytest.param(
            "from os import lstat as stat_of\n\n\ndef f(paths):\n    return [stat_of(p) for p in paths]\n",
            ["stat_of"],
            id="a-read-imported-under-a-new-name-at-the-modules-top",
        ),
        pytest.param(
            "def f(view: View, paths):\n    return list(map(view.resolve, paths))\n",
            [],
            id="a-views-own-read-given-as-a-value",
        ),
        pytest.param(
            "def f(held: Held):\n    return held.owner\n",
            [],
            id="a-field-of-a-class-of-pivot-named-like-a-read",
        ),
        pytest.param(
            "def f(run):\n    return run.owner\n",
            [],
            id="a-field-named-like-a-read-other-types-share",
        ),
        pytest.param(
            "def f(args):\n    return subprocess.run(args, stdout=subprocess.PIPE)\n",
            ["subprocess.run"],
            id="a-constant-of-a-module-that-reads",
        ),
        pytest.param(
            "def f(finder):\n    find = getattr(finder, 'find_spec', None)\n"
            + "    return find is None or os.access in os.supports_effective_ids\n",
            [],
            id="a-read-compared-not-called",
        ),
        pytest.param(
            "def f(entry):\n    for hook in sys.path_hooks:\n        recorded(hook)\n",
            ["hook"],
            id="a-path-hook-given-to-another-function",
        ),
        pytest.param(
            "def f(entry):\n    for hook in sys.path_hooks:\n"
            + "        if hook is zipimport.zipimporter:\n            return None\n",
            [],
            id="a-path-hook-compared-not-called",
        ),
    ],
)
def test_a_read_no_name_holds_on_its_own_is_one(source: str, outside: list[str]) -> None:
    """A call of a function of the standard library that reads files under a name ``NAMES``
    cannot hold on any receiver (``decide_path_scan.MODULE_READS``, zipimport's path hook among
    them), a process started, a name bound to a read by ``getattr`` (by a binding statement), a
    path hook called or held as a value, which its taker may call (a name bound to one hook of
    ``sys.path_hooks``, of a call that may give them back or of a slice of them, or one taken by
    its place), but compared, and a function's or a lambda's parameter default that names a
    read, or a name an import binds to one, are reads, a lambda's in the function it stands in;
    so is a read taken by its name from a module's namespace or a method caller, and a read
    imported under a new name at a module's top. Reads held as values or bound to new names
    inside a guarded function are mutation cases of
    ``test_a_changed_read_is_reported_and_its_control_is_not``. A function of ``ast``, another
    callable called or given, a lambda's parameter, a view's own method given as a value, and
    ``owner`` on an instance of a class of pivot (a value a mapping it declares gives included),
    are not; a lambda's parameter holds no read nor view the code around binds its name to, so a
    read on one named like a view is outside the view. A call that returns a view, a callable
    made around the view and a lambda that reads through it each give a read the view."""
    tree = ast.parse(_EVIDENCE + source)
    found = decide_path_scan.module_reads(_helper_context(sources={"m.py": tree}), tree)

    assert [read.call for read in found.raw.get("f", [])] == outside, (
        "the guard holds each read, and only reads"
    )


@pytest.mark.parametrize(
    ("owner", "outside"),
    [
        pytest.param("Walker", [], id="a-method-its-class-defines"),
        pytest.param("Plain", ["self.walk"], id="a-method-its-class-does-not-define"),
    ],
)
def test_a_method_of_its_own_class_named_as_a_read_is_its_code(
    owner: str, outside: list[str]
) -> None:
    """A call through ``self`` of a method its class defines, under a name ``NAMES`` holds
    (``self.read_bytes`` in ``restored_load.Overlay``), is code of pivot whose reads are held
    where it is defined; one its class does not define is a read by its name."""
    tree = ast.parse(
        "class Walker:\n    def walk(self, path):\n        return path\n\n"
        + "    def f(self, path):\n        return self.walk(path)\n\n\n"
        + "class Plain:\n    def f(self, path):\n        return self.walk(path)\n"
    )
    found = decide_path_scan.module_reads(_helper_context(sources={"m.py": tree}), tree)

    assert [read.call for read in found.raw.get(f"{owner}.f", [])] == outside, (
        "a method of its own class is no read by its name"
    )


@pytest.mark.parametrize(
    ("method", "outside"),
    [
        pytest.param("trial", [], id="a-method-that-returns-a-view"),
        pytest.param("bits", ["path_forms.forms"], id="a-method-that-returns-no-view"),
    ],
)
def test_a_view_method_that_returns_a_view_gives_one(method: str, outside: list[str]) -> None:
    """The result of a method of a view whose return annotation is a view is a view
    (``foreseen.workspace.trial()``); another method's result is not."""
    tree = ast.parse(
        f"def f(view: Foreseen, path):\n    held = view.{method}()\n"
        + "    return path_forms.forms(held, path)\n"
    )
    sources = {
        "m.py": tree,
        "storage/workspace.py": decide_path_resolution.parse("storage/workspace.py"),
    }
    found = decide_path_scan.module_reads(_helper_context(sources=sources), tree)

    assert [read.call for read in found.raw.get("f", [])] == outside, (
        "a view's method that returns a view gives one"
    )


_VALUES_SOURCE = (
    "def reader(path):\n    return path\n\n\n"
    + "def given(view: View, path):\n    return path\n\n\n"
    + "class Kind:\n    pass\n\n\n"
    + "alias = reader\n\n\n"
)
"""A reader, a function that reads through a view it is given, a class, and a module alias of the
reader."""


@pytest.mark.parametrize(
    ("source", "raw", "viewed"),
    [
        pytest.param(
            "def f(path):\n    return combine(path, reader)\n",
            ["reader"],
            [],
            id="given-to-another-function",
        ),
        pytest.param(
            "def f(path):\n    for each in (reader, given):\n        each(path)\n",
            ["reader"],
            [],
            id="held-in-a-tuple",
        ),
        pytest.param(
            "def f(path):\n    return functools.cache(functools.partial(reader, path))\n",
            ["reader"],
            [],
            id="wrapped-in-a-partial-with-no-view",
        ),
        pytest.param(
            "def f(view: View, path):\n    return combine(path, functools.partial(reader, view=view))\n",
            [],
            ["reader"],
            id="wrapped-in-a-partial-that-gives-the-view",
        ),
        pytest.param("def f(path):\n    return reader(path)\n", ["reader"], [], id="called"),
        pytest.param(
            "def f(reader, path):\n    return combine(path, reader)\n",
            [],
            [],
            id="a-parameter-of-that-name",
        ),
        pytest.param("def f(path):\n    return combine(path, Kind)\n", [], [], id="a-class"),
        pytest.param("def f(path):\n    return path\n", [], [], id="a-module-alias-only"),
    ],
)
def test_a_reader_named_as_a_value_is_a_read(
    source: str, raw: list[str], viewed: list[str]
) -> None:
    """A reader named as a value, not called (given to another function, held in a tuple, wrapped
    in a ``functools.partial``), is a read of it at that line, as its call is, and through the
    view where a ``functools.partial`` gives it the view; a parameter of that name, a class, and
    a name the module binds to the reader at its top are not."""
    tree = ast.parse(_VALUES_SOURCE + source)
    found = decide_path_scan.module_reads(
        _helper_context(readers={("m.py", "reader")}, sources={"m.py": tree}), tree
    )

    assert (
        [read.call for read in found.raw.get("f", [])],
        [read.call for read in found.viewed.get("f", [])],
    ) == (raw, viewed), "a reader named as a value is a read where it is named"
    assert "<module>" not in found.raw, "a module alias of a reader is followed, not read"


@pytest.mark.parametrize(
    ("caller", "checks"),
    [
        pytest.param(
            "def f(view: View, path):\n    return touched(view, path)\n",
            ["touched"],
            id="the-view-given",
        ),
        pytest.param("def f(path):\n    return touched(None, path)\n", [], id="no-view-given"),
        pytest.param(
            "def f(view: View, path):\n    return plain(view, path)\n",
            [],
            id="to-a-helper-that-asks-nothing",
        ),
    ],
)
def test_a_call_that_gives_the_view_to_a_helper_that_asks_it_is_a_check(
    caller: str, checks: list[str]
) -> None:
    """A call that gives the view to a function of pivot that asks the view itself
    (``ReadContext.checkers``) is a check of its caller, as a call of the view's own method is;
    one that gives no view, or gives it to a function that asks nothing, is not."""
    tree = ast.parse(
        "def touched(view: View, path):\n    return view.restored(path)\n\n\n"
        + "def plain(view: View, path):\n    return path\n\n\n"
        + caller
    )
    context = _helper_context(sources={"m.py": tree})._replace(
        checkers=frozenset({("m.py", "touched")})
    )
    found = decide_path_scan.module_reads(context, tree)

    assert [check.call for check in found.checks.get("f", [])] == checks, (
        "a call that gives the view to a helper that asks it is a check"
    )


@pytest.mark.parametrize(
    ("checks", "unchecked"),
    [
        pytest.param(
            {},
            {("m.py", "f"): "asks ('reader',), where CHECKS gives ()"},
            id="a-caller-checks-does-not-pin",
        ),
        pytest.param({"m.py": {"f": ("reader",)}}, {}, id="a-caller-checks-pins"),
    ],
)
def test_a_caller_that_gives_the_view_to_a_reader_resting_on_its_check_is_pinned(
    checks: dict[str, dict[str, tuple[str, ...]]], unchecked: dict[tuple[str, str], str]
) -> None:
    """A call that gives the view to a reader ``OUTSIDE`` lists for a reason that rests on a
    check its callers make (``CALLER_CHECKS``: ``PAST_VIEW``) is a check of the caller, which
    ``CHECKS`` pins; a call of a function listed for another reason (``CONTROL_PATHS``) pins no
    caller."""
    tree = ast.parse(
        "def reader(path, view: View):\n    return os.stat(path)\n\n\n"
        + "def control(path, view: View):\n    return os.stat(path)\n\n\n"
        + "def f(path, view: View):\n    return reader(path, view)\n\n\n"
        + "def g(path, view: View):\n    return control(path, view)\n"
    )
    outside = {
        "m.py": {
            "reader": {"os.stat(path)": PAST_VIEW},
            "control": {"os.stat(path)": CONTROL_PATHS},
        }
    }
    context = _helper_context(readers={("m.py", "reader")}, sources={"m.py": tree})._replace(
        checkers=_helper_checked(outside, frozenset())
    )
    found = {"m.py": decide_path_scan.module_reads(context, tree)}

    assert _helper_unchecked(found, outside, checks, frozenset()) == unchecked, (
        "a caller that gives the view to a reader resting on its check is pinned"
    )


_RECEIVERS = (
    "class Store:\n    def remove(self, paths):\n        return paths\n\n\n"
    + "class Db:\n    def __enter__(self) -> Self:\n        return self\n\n"
    + "    def put(self, rows):\n        return rows\n\n\n"
    + "class Other:\n    def __enter__(self) -> int:\n        return 0\n\n"
    + "    def put(self, rows):\n        return rows\n\n\n"
    + "class Holder:\n    store: Store\n\n"
    + "    def f(self, paths):\n        return self.store.remove(paths)\n\n"
    + "    def g(self, paths):\n        held = self.store\n        return held.remove(paths)\n\n\n"
)
"""Classes whose methods the receiver cases below call."""


@pytest.mark.parametrize(
    ("caller", "function", "method", "found"),
    [
        pytest.param("", "Holder.f", "Store.remove", True, id="an-attribute-of-self"),
        pytest.param("", "Holder.g", "Store.remove", True, id="a-name-bound-to-an-attribute"),
        pytest.param(
            "def h(rows):\n    with Db() as db:\n        return db.put(rows)\n",
            "h",
            "Db.put",
            True,
            id="a-with-of-an-instance-its-enter-gives",
        ),
        pytest.param(
            "def h(rows):\n    with Other() as db:\n        return db.put(rows)\n",
            "h",
            "Other.put",
            False,
            id="a-with-whose-enter-gives-another-value",
        ),
        pytest.param(
            "def h(rows):\n    held = {0: Store()}\n    return held[0].remove(rows)\n",
            "h",
            "Store.remove",
            True,
            id="an-element-of-a-literal-container",
        ),
        pytest.param(
            "def h(store: Store, rows):\n    return store.remove(rows)\n",
            "h",
            "Store.remove",
            True,
            id="a-parameter-annotated-with-the-class",
        ),
        pytest.param(
            "def h(rows):\n    return Store().remove(rows)\n",
            "h",
            "Store.remove",
            True,
            id="an-instance-made-in-place",
        ),
        pytest.param(
            "def h(rows):\n    held = {n: Store() for n in rows}\n    return held[0].remove(rows)\n",
            "h",
            "Store.remove",
            True,
            id="an-element-of-a-comprehension",
        ),
        pytest.param(
            "def h(rows):\n    for held in [Store()]:\n        held.remove(rows)\n",
            "h",
            "Store.remove",
            True,
            id="the-target-of-a-loop-over-a-literal-container",
        ),
        pytest.param(
            "def h(rows):\n    return [held.remove(rows) for held in (Store(), Store())]\n",
            "h",
            "Store.remove",
            True,
            id="the-target-of-a-comprehension",
        ),
        pytest.param(
            "def h(rows):\n    stores = [Store(), Store()]\n    for held in stores:\n"
            + "        held.remove(rows)\n",
            "h",
            "Store.remove",
            True,
            id="the-target-of-a-loop-over-a-name-bound-to-a-container",
        ),
        pytest.param(
            "def h(rows):\n    for held in (Store(), Db()):\n        held.remove(rows)\n",
            "h",
            "Store.remove",
            False,
            id="the-target-of-a-loop-over-instances-of-two-classes",
        ),
    ],
)
def test_a_method_is_found_through_each_receiver_the_scan_can_type(
    caller: str, function: str, method: str, found: bool
) -> None:
    """A method call is resolved through a parameter annotated with the class, an instance made
    in place, an attribute or a subscript whose class the scan can tell (``self.store.remove``),
    a name bound to one, a name a ``with`` binds where the instance's ``__enter__`` gives it, an
    element of a name bound to a literal container or a comprehension of instances of one class,
    and the target of a loop or a comprehension over such a container; a ``with`` whose
    ``__enter__`` gives another value, and a loop over instances of two classes, bind nothing."""
    tree = ast.parse(_RECEIVERS + caller)
    context = _helper_write_context(tree)._replace(helpers=None)
    writes = decide_path_scan.module_writes(context, tree)

    assert (("m.py", method) in [call.helper for call in writes.raw.get(function, [])]) == found, (
        "the scan resolves the method through the receiver's class"
    )


@pytest.mark.parametrize(
    ("source", "writes"),
    [
        pytest.param(
            "def f(held, paths):\n    held.remove_outputs(paths)\n",
            ["held.remove_outputs"],
            id="a-listed-method-name-on-an-untyped-receiver",
        ),
        pytest.param(
            "def f(held, data):\n    held.write(data)\n",
            ["held.write"],
            id="a-listed-write-on-an-untyped-receiver",
        ),
        pytest.param(
            "def f(path, data):\n    with open(path, 'rb') as held:\n        held.write(data)\n",
            [],
            id="a-write-on-a-file-it-opened",
        ),
        pytest.param(
            "def f(fd, data):\n    held = os.fdopen(fd)\n    held.write(data)\n",
            [],
            id="a-write-on-a-descriptor-it-opened",
        ),
        pytest.param(
            "def f(fd, data):\n    held: object = os.fdopen(fd)\n    held.write(data)\n",
            [],
            id="a-write-on-a-descriptor-it-opened-under-an-annotation",
        ),
        pytest.param(
            "def f(text):\n    sys.stderr.write(text)\n", [], id="a-write-on-a-standard-stream"
        ),
        pytest.param(
            "import os\n\n\ndef f(fd, data):\n    os.write(fd, data)\n",
            [],
            id="a-write-on-a-descriptor",
        ),
        pytest.param(
            "import os as system\n\n\ndef f(fd, data):\n    system.write(fd, data)\n",
            [],
            id="a-write-on-a-descriptor-through-os-under-another-name",
        ),
        pytest.param(
            "_os = sys.modules['_frozen_importlib_external']._os\n\n\n"
            + "def f(fd, data):\n    _os.write(fd, data)\n",
            [],
            id="a-write-on-a-descriptor-through-the-import-systems-own-os",
        ),
        pytest.param(
            "def f(_os, data):\n    _os.write(data)\n",
            ["_os.write"],
            id="a-write-on-a-receiver-only-named-like-os",
        ),
        pytest.param(
            "def f(held, paths):\n    held.other(paths)\n", [], id="a-name-no-entry-lists"
        ),
        pytest.param(
            "def f():\n    invalidate = getattr(importlib, 'invalidate_caches')\n"
            + "    invalidate()\n",
            ["invalidate"],
            id="a-name-bound-to-a-write-by-getattr",
        ),
        pytest.param(
            "def f():\n"
            + "    if (invalidate := getattr(importlib, 'invalidate_caches', None)) is not None:\n"
            + "        invalidate()\n",
            ["invalidate"],
            id="a-name-bound-to-a-write-by-a-walrus",
        ),
    ],
)
def test_a_write_no_class_tells_is_held_by_its_name(source: str, writes: list[str]) -> None:
    """A method call on a receiver whose class the scan cannot tell is a write where a method of
    that name is listed as writing where it is called (``WriteContext.fallback``, as the guard
    gives it, ``_helper_write_fallback``), ``write`` included, but a file's own ``write`` (on a
    file the function opens, a standard stream, or a descriptor through the ``write`` of a name
    its module binds to ``os``: ``import os``, under another name too, or the import system's own
    ``os``, which ``restored_records`` binds), which is the open's; a call of a name bound to a
    write by ``getattr`` (by a binding statement) is that write."""
    tree = ast.parse(source)
    context = _helper_write_context(tree)._replace(fallback=_helper_write_fallback())
    found = decide_path_scan.module_writes(context, tree)

    assert [call.call for call in found.raw.get("f", [])] == writes, (
        "the write scan holds a write by its name where no class tells it"
    )


@pytest.mark.parametrize(
    ("source", "line", "expression", "key"),
    [
        pytest.param(
            "def f():\n    d = disk.DISK\n",
            2,
            "disk.DISK",
            "disk.DISK in d = disk.DISK",
            id="bound",
        ),
        pytest.param(
            "def f():\n    return listing.read(view=Disk())\n",
            2,
            "Disk()",
            "Disk() in listing.read(view=Disk())",
            id="made",
        ),
        pytest.param(
            "def f(view):\n    return view if view is not None else disk.DISK\n",
            2,
            "disk.DISK",
            "disk.DISK in return view if view is not None else disk.DISK",
            id="conditional",
        ),
        pytest.param(
            "def f(view=disk.DISK):\n    return view\n",
            1,
            "disk.DISK",
            "view=disk.DISK",
            id="default",
        ),
        pytest.param(
            "def f():\n    return listing.read(view=disk.DISK)\n",
            2,
            "disk.DISK",
            "disk.DISK in listing.read(view=disk.DISK)",
            id="argument",
        ),
        pytest.param(
            "def f(view):\n    if view is disk.DISK:\n        return None\n",
            2,
            "disk.DISK",
            "disk.DISK in view is disk.DISK",
            id="tested-in-an-if",
        ),
        pytest.param(
            "def f(path):\n    try:\n        return path\n"
            + "    except disk.DISK.Error:\n        return None\n",
            4,
            "disk.DISK",
            "disk.DISK in disk.DISK.Error",
            id="named-in-an-except-clause",
        ),
        pytest.param(
            "def f(path):\n    return listing.read(path, view=lambda: disk.DISK)\n",
            2,
            "disk.DISK",
            "disk.DISK in listing.read(path, view=lambda: disk.DISK)",
            id="in-a-lambda-given-to-a-call",
        ),
        pytest.param(
            "def f():\n    from pivot.storage.disk import DISK as disk\n    return disk\n",
            3,
            "disk",
            "disk in return disk",
            id="an-imported-disk-alias",
        ),
        pytest.param(
            "def f():\n    from pivot.storage.disk import Disk as RuntimeDisk\n    return RuntimeDisk()\n",
            3,
            "RuntimeDisk()",
            "RuntimeDisk() in return RuntimeDisk()",
            id="an-imported-disk-constructor-alias",
        ),
    ],
)
def test_each_disk_use_is_a_read_at_its_own_line(
    source: str, line: int, expression: str, key: str
) -> None:
    """Binding, constructing, choosing or passing the disk reports the expression's own line,
    even when no named reader is called, keyed by where it stands: the call that takes it, else
    its statement (the test of an ``if``, the class an ``except`` names), or a parameter's
    default with its parameter."""
    found = decide_path_scan.module_reads(_helper_context(), ast.parse(source))

    assert found.raw == {
        "f": [decide_path_resolution.Call(line, expression, disk=True, written=key)]
    }


_FORESIGHT_TAKERS = (
    "def g(path, foresee: ForeseenStores | None):\n    return path\n\n\n"
    + "def h(path, foresee: ForeseenStores | None = None):\n    return path\n\n\n"
    + "def hashed(path, *, published: Published):\n    return path\n\n\n"
    + "class Lock:\n    def read(self, *, foresee: ForeseenStores | None):\n        return None\n\n\n"
    + "def make_lock() -> Lock:\n    return Lock()\n\n\n"
    + "class Inputs(NamedTuple):\n    path: str\n    foresight: ForeseenStores | None\n\n\n"
    + "@dataclasses.dataclass\nclass Held:\n    foresee: ForeseenStores | None\n\n\n"
    + "class Defaulted(NamedTuple):\n    path: str\n    foresight: ForeseenStores | None = None\n\n\n"
)
"""Functions with a required foresight parameter (``g``, ``Lock.read``), one whose foresight has
a default (``h``), one that takes what the run's downloads publish (``hashed``), records with a
foresight field (``Inputs``, ``Held``), and one whose foresight field has a None default
(``Defaulted``)."""


@pytest.mark.parametrize(
    ("caller", "outside"),
    [
        pytest.param("def f(path):\n    return g(path, None)\n", ["g"], id="none-by-position"),
        pytest.param(
            "def f(path):\n    return g(path, foresee=None)\n", ["g"], id="none-by-keyword"
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores):\n    return g(path, foresee)\n",
            [],
            id="a-foresight-given",
        ),
        pytest.param(
            "def f(path):\n    return h(path, None)\n",
            ["h"],
            id="none-for-a-foresight-with-a-default",
        ),
        pytest.param(
            "def f(path):\n    return Inputs(path, None)\n",
            ["Inputs"],
            id="a-records-foresight-field-given-none-by-position",
        ),
        pytest.param(
            "def f(path):\n    return Held(foresee=None if path else path)\n",
            ["Held"],
            id="a-records-foresight-field-given-none-by-a-conditional",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores):\n    return Inputs(path, foresight=foresee)\n",
            [],
            id="a-records-foresight-field-given-a-foresight",
        ),
        pytest.param(
            "def passes(path, foresee: ForeseenStores | None):\n    return g(path, foresee)\n\n\n"
            + "def f(path):\n    return passes(path, None)\n",
            ["passes"],
            id="none-passed-on-through-a-parameter-counted-where-given",
        ),
        pytest.param(
            "def f(name):\n    return Lock().read(foresee=None)\n",
            ["Lock().read"],
            id="a-method-of-an-instance-made",
        ),
        pytest.param(
            "def f(name):\n    held = Lock()\n    return held.read(foresee=None)\n",
            ["held.read"],
            id="a-method-of-a-variable-bound-to-an-instance",
        ),
        pytest.param(
            "def f(held: Lock | None):\n    return held.read(foresee=None)\n",
            ["held.read"],
            id="a-method-of-a-parameter-annotated-with-the-class",
        ),
        pytest.param(
            "def f(name):\n    return make_lock().read(foresee=None)\n",
            ["make_lock().read"],
            id="a-method-of-a-factory-result",
        ),
        pytest.param(
            "def f(name):\n    held = make_lock()\n    return held.read(foresee=None)\n",
            ["held.read"],
            id="a-method-of-a-variable-bound-to-a-factory-result",
        ),
        pytest.param(
            "def f(held):\n    return held.read(foresee=None)\n",
            ["held.read"],
            id="a-method-of-a-receiver-of-no-known-type-by-its-name",
        ),
        pytest.param(
            "def f(held):\n    return held.read(foresee=held)\n",
            [],
            id="a-foresight-given-to-a-receiver-of-no-known-type",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    if foresee is None:\n"
            + "        return g(path, None)\n"
            + "    return g(path, foresee)\n",
            [],
            id="none-in-the-runs-branch",
        ),
        pytest.param(
            "def f(path, d):\n    return g(path, foresee=None if d else d)\n",
            ["g"],
            id="RC-none-chosen-by-a-conditional",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores):\n"
            + "    for stores in (foresee, None):\n        g(path, stores)\n",
            ["g"],
            id="none-through-a-loop-over-a-tuple",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores):\n"
            + "    for stores in (foresee,):\n        g(path, stores)\n",
            [],
            id="a-loop-over-foresights-alone",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores):\n    return g(path, foresee and None)\n",
            ["g"],
            id="none-chosen-by-an-and",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores):\n    return g(path, foresee or None)\n",
            ["g"],
            id="none-chosen-by-an-or",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores):\n    return g(path, None or foresee)\n",
            [],
            id="none-an-or-passes-over",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores):\n"
            + "    nothing = None if path else foresee\n    return g(path, nothing)\n",
            ["g"],
            id="a-name-each-binding-of-which-can-be-none",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores):\n"
            + "    found = None\n    found = foresee\n    return g(path, found)\n",
            [],
            id="a-name-bound-to-a-foresight-too",
        ),
        pytest.param(
            "def f(path):\n    return hashed(path, published=None)\n",
            ["hashed"],
            id="none-for-what-the-downloads-publish",
        ),
        pytest.param(
            "def f(path, published: Published):\n    return hashed(path, published=published)\n",
            [],
            id="what-the-downloads-publish-given",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    return hashed(path, published=None if foresee is None else foresee.published)\n",
            [],
            id="none-for-what-the-downloads-publish-in-the-runs-branch",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    return hashed(path, published=foresee.published if foresee is None else None)\n",
            ["hashed"],
            id="none-for-what-the-downloads-publish-in-a-predictions-branch",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    published = None if foresee is None else foresee.published\n"
            + "    return hashed(path, published=published)\n",
            [],
            id="none-of-the-runs-branch-held-under-a-name",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    published = foresee.published if foresee is None else None\n"
            + "    return hashed(path, published=published)\n",
            ["hashed"],
            id="none-of-a-predictions-branch-held-under-a-name",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    foresee = other(path)\n"
            + "    return hashed(path, published=None if foresee is None else foresee.published)\n",
            ["hashed"],
            id="the-runs-branch-of-a-foresight-rebound-in-its-function",
        ),
        pytest.param(
            "def f(path):\n    return Defaulted(path)\n",
            ["Defaulted"],
            id="a-records-foresight-field-left-to-its-none-default",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores):\n    return Defaulted(path, foresee)\n",
            [],
            id="a-records-defaulted-foresight-field-given",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores):\n"
            + "    match None:\n        case foresee:\n            pass\n"
            + "    return g(path, foresee)\n",
            ["g"],
            id="none-bound-by-a-match-capture",
        ),
    ],
)
def test_a_none_given_for_a_foresight_reads_the_disk(caller: str, outside: list[str]) -> None:
    """A call that gives None for a foresight parameter of the function or method it calls, or
    for what the run's downloads publish (``published``), with a default or without (the
    constant, a name each binding of which can be None, a match's capture of None included, a
    conditional either branch of which can be, an ``and`` any of whose values can be, an ``or``
    whose last value can be, or the target of a loop over a literal tuple, list or set an element
    of which can be), or leaves a record's foresight field to its None default, through an
    instance where the scan can tell the receiver's class, or by keyword to a method whose
    receiver's class it cannot tell where a method of pivot by that name takes that parameter as
    a foresight, reads the disk at its line, as that function's run's branch does; a None a
    foresight parameter passes on is counted where its caller gives it; a foresight given, and a
    call in the run's branch, are no such read."""
    tree = ast.parse(_FORESIGHT_TAKERS + caller)
    found = decide_path_scan.module_reads(_helper_context(sources={"m.py": tree}), tree)

    assert [read.call for read in found.raw.get("f", []) if read.disk] == outside, (
        "a None given for a foresight is a read of the disk"
    )


@pytest.mark.parametrize(
    ("source", "raw"),
    [
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n    return listing.read(path, foresee)\n",
            [],
            id="a-read-given-the-foresight",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    foresee = make(path)\n    return listing.read(path, foresee)\n",
            ["listing.read(path, foresee)"],
            id="a-foresight-parameter-rebound-in-its-function",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    def drop():\n        nonlocal foresee\n        foresee = None\n\n"
            + "    drop()\n    return listing.read(path, foresee)\n",
            ["listing.read(path, foresee)"],
            id="a-foresight-parameter-rebound-by-a-nested-functions-nonlocal",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    match None:\n        case foresee:\n            pass\n"
            + "    return listing.read(path, foresee)\n",
            ["listing.read(path, foresee)"],
            id="a-foresight-parameter-rebound-by-a-match-capture",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    try:\n        return None\n"
            + "    except OSError as foresee:\n        return listing.read(path, foresee)\n",
            ["listing.read(path, foresee)"],
            id="a-foresight-parameter-rebound-by-an-except-clause",
        ),
        pytest.param(
            "def f(path, foresight: Foresight):\n    return listing.read(path, foresight)\n",
            [],
            id="a-read-given-a-steps-foresight",
        ),
        pytest.param(
            "def f(path, published, view: Foreseen):\n"
            + "    return listing.read(path, lock.ForeseenStores(published, view))\n",
            [],
            id="a-foresight-made-in-place",
        ),
        pytest.param(
            "def f(path, cache_dir):\n"
            + "    return listing.read(path, lock.ForeseenStores.empty(cache_dir))\n",
            [
                "lock.ForeseenStores.empty(cache_dir) in "
                + "listing.read(path, lock.ForeseenStores.empty(cache_dir))"
            ],
            id="empty-stores-made-in-place",
        ),
        pytest.param(
            "def f(path, view: Foreseen, cache_dir):\n"
            + "    return listing.read(path, lock.ForeseenStores(cache.Published(cache_dir), view))\n",
            [
                "cache.Published(cache_dir) in "
                + "lock.ForeseenStores(cache.Published(cache_dir), view)"
            ],
            id="a-foresight-made-in-place-with-nothing-published",
        ),
        pytest.param(
            "def f(path, foresight: Foresight, cache_dir):\n"
            + "    return listing.read(\n"
            + "        path, lock.ForeseenStores(cache.Published(cache_dir), "
            + "foresight.workspace.copy())\n    )\n",
            [
                "cache.Published(cache_dir) in "
                + "lock.ForeseenStores(cache.Published(cache_dir), foresight.workspace.copy())"
            ],
            id="the-walks-view-with-nothing-published",
        ),
        pytest.param(
            "def f(path, foresight: Foresight):\n"
            + "    return listing.read(path, Foresight(foresight.published, "
            + "foresight.restores._replace(workspace=workspace.Foreseen.empty())))\n",
            [
                "workspace.Foreseen.empty() in "
                + "foresight.restores._replace(workspace=workspace.Foreseen.empty())"
            ],
            id="a-steps-foresight-made-in-place-with-an-empty-view",
        ),
        pytest.param(
            "def f(path, published: cache.Published | None = None):\n"
            + "    return listing.published_read(path, published)\n",
            ["published=None"],
            id="what-the-downloads-publish-defaulting-to-none",
        ),
        pytest.param(
            "def f(path, published: cache.Published | None, cache_dir):\n"
            + "    model = cache.Published(cache_dir) if published is None else published\n"
            + "    return listing.published_read(path, model)\n",
            [],
            id="nothing-published-in-place-of-a-callers-none",
        ),
        pytest.param(
            "def f(path, published: cache.Published | None, cache_dir):\n"
            + "    model = published if published is None else cache.Published(cache_dir)\n"
            + "    return listing.published_read(path, model)\n",
            [
                "cache.Published(cache_dir) in "
                + "model = published if published is None else cache.Published(cache_dir)"
            ],
            id="nothing-published-in-place-of-what-a-caller-gives",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenRestores | None):\n"
            + "    return listing.read(path, foresee)\n",
            ["listing.read(path, foresee)"],
            id="a-read-given-a-foresight-no-holder-reads-through",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None = None):\n"
            + "    return listing.read(path, foresee)\n",
            ["foresee=None"],
            id="a-foresight-that-defaults-to-none",
        ),
        pytest.param(
            "def f(path, foresight: Foresight | None = None):\n"
            + "    return listing.read(path, foresight)\n",
            ["foresight=None"],
            id="a-steps-foresight-that-defaults-to-none",
        ),
        pytest.param(
            "def f(path, foreseen: ForeseenRestores | None = None):\n"
            + "    return listing.read(path, foreseen)\n",
            ["foreseen=None", "listing.read(path, foreseen)"],
            id="a-foresight-no-holder-reads-through-that-defaults-to-none",
        ),
        pytest.param(
            "def f(scope) -> ForeseenStores | None:\n"
            + "    return None if scope is None else scope.foresee\n",
            ["return None if scope is None else scope.foresee"],
            id="a-none-returned-for-a-foresight",
        ),
        pytest.param(
            "def f(scope) -> ForeseenStores | None:\n"
            + "    if scope is None:\n        return\n    return scope.foresee\n",
            ["return"],
            id="a-bare-return-from-a-function-that-returns-a-foresight",
        ),
        pytest.param(
            "def f(scope) -> ForeseenStores | None:\n    found = None\n    return found\n",
            ["return found"],
            id="a-name-bound-to-none-returned",
        ),
        pytest.param(
            "def f(scope) -> ForeseenStores | None:\n    return scope.foresee or None\n",
            ["return scope.foresee or None"],
            id="a-none-returned-by-an-or",
        ),
        pytest.param(
            "def f(foresight: ForeseenRestores) -> ForeseenStores | None:\n"
            + "    return None if foresight is None else foresight.stores\n",
            [],
            id="none-returned-in-the-runs-branch",
        ),
        pytest.param(
            "def f(scope) -> int | None:\n    return None\n",
            [],
            id="a-none-returned-for-no-foresight",
        ),
    ],
)
def test_a_foresight_its_holder_reads_through_gives_the_view_and_its_none_reads_the_disk(
    source: str, raw: list[str]
) -> None:
    """A read given a foresight its holder reads the workspace through (``ForeseenStores``,
    ``lock.view_of``; a step's ``settle.Foresight``), one made in place included, is given the
    view, but where its function, or a function in it by ``nonlocal``, binds that parameter anew
    (an assignment, a match's capture, an ``except`` clause's name); an empty or absent state made
    in place (``ForeseenStores.empty``, ``Foreseen.empty()``, a ``cache.Published`` made, as
    ``ForeseenStores(cache.Published(...), view)`` makes one) is a read of the disk as it stands
    before the run, keyed where it stands, as ``DISK`` is; the None any foresight, or what the
    run's downloads publish, defaults to (a view, foreseen restores included) is a read of the
    disk at the default, keyed ``foresee=None``, as a ``view=DISK`` default is; and a None that a
    function whose return annotation is a foresight returns outside the run's branch (the
    constant, a bare ``return``, a name each binding of which can be None, either branch of a
    conditional, an ``and``'s values, an ``or``'s last) is a read of the disk at that ``return``,
    keyed by it as written, as ``DISK`` returned for a view is."""
    tree = ast.parse(source)
    context = _helper_context(
        readers={("storage/listing.py", "read")},
        sources={"m.py": tree},
        imports=decide_path_resolution.Imports({"listing": "storage/listing.py"}, {}),
    )
    found = decide_path_scan.module_reads(context, tree)

    assert [read.key for read in found.raw.get("f", [])] == raw, (
        "a read given a foresight read through is given the view, and its None reads the disk"
    )


def test_only_state_factories_make_empty_state_for_their_callers() -> None:
    """A state factory's caller owns its initial empty state. Other state methods retain the
    state they were given; making a fresh model inside ``copy`` is a disk read there."""
    tree = ast.parse(
        "class Published:\n    def copy(self):\n        return Published(self.cache_dir)\n\n\n"
        + "class ForeseenStores(NamedTuple):\n    published: Published\n\n"
        + "    @classmethod\n    def empty(cls, cache_dir):\n"
        + "        return cls(Published(cache_dir), Foreseen.empty())\n\n\n"
        + "def f(cache_dir):\n    return ForeseenStores.empty(cache_dir)\n"
    )
    found = decide_path_scan.module_reads(_helper_context(sources={"m.py": tree}), tree)

    assert {function: [read.call for read in calls] for function, calls in found.raw.items()} == {
        "Published.copy": ["Published(self.cache_dir)"],
        "f": ["ForeseenStores.empty(cache_dir)"],
    }, "only the factory delegates its initial empty state to its caller"


def test_the_state_factories_are_the_class_methods_that_make_a_state(
    sources: dict[str, ast.Module],
) -> None:
    """A new state classmethod returning its state class must be counted at its callers."""
    defined = {
        method.name
        for (module, name), record in decide_path_resolution.definitions(sources).items()
        if name in decide_path_resolution.STATE_TYPES and isinstance(record, ast.ClassDef)
        for method in record.body
        if isinstance(method, ast.FunctionDef)
        and any(
            decide_path_resolution.decorator_name(decorator) == "classmethod"
            for decorator in method.decorator_list
        )
        and decide_path_resolution.is_type(method.returns, frozenset({name, "Self"}))
    }

    assert defined == decide_path_scan.STATE_FACTORIES, (
        "count every state classmethod returning its own class as a factory"
    )


@pytest.mark.parametrize(
    "call",
    [
        pytest.param("lock.StageLock(name, stages_dir).read", id="constructor"),
        pytest.param("expansion.stage_lock(producer, stages_dir).read", id="factory"),
    ],
)
def test_a_stage_lock_read_with_no_foresight_reads_the_disk(call: str) -> None:
    """A StageLock read, directly constructed or returned by expansion.stage_lock, with
    foresee=None reads the disk and stores a lock's inline listings."""
    tree = ast.parse(
        "from pivot.storage import lock\nfrom pivot import expansion\n\n\n"
        + f"def f(name, producer, stages_dir):\n    return {call}(foresee=None)\n"
    )
    sources = {
        module: decide_path_resolution.parse(module)
        for module in ("storage/lock.py", "expansion.py")
    }
    context = _helper_context(sources=sources, imports=decide_path_resolution.imported(tree))

    assert decide_path_scan.module_reads(context, tree).raw == {
        "f": [
            decide_path_resolution.Call(
                6, call, ("storage/lock.py", "StageLock.read"), True, f"{call}(foresee=None)"
            )
        ]
    }, "a stage lock read with no foresight reads the disk"


_READER_SOURCE = "class Finder:\n    def find(self, path):\n        return path\n\n\n"
"""A class whose method the scan below is given as a reader."""


@pytest.mark.parametrize(
    ("source", "outside"),
    [
        pytest.param(
            "def f(path):\n    from pivot.storage import listing\n\n    return listing.read(path)\n",
            ["listing.read"],
            id="a-module-imported-in-the-function",
        ),
        pytest.param(
            "def g():\n    from pivot.storage import listing\n\n\n"
            + "def f(path):\n    return listing.read(path)\n",
            [],
            id="a-module-imported-in-another-function",
        ),
        pytest.param(
            "from pivot.storage import listing\n\n\ndef f(path):\n    return listing.read(path)\n",
            ["listing.read"],
            id="a-module-imported-at-the-top",
        ),
        pytest.param(
            "def f(path):\n    from pivot.storage.listing import read\n\n    return read(path)\n",
            ["read"],
            id="a-function-imported-by-its-name",
        ),
        pytest.param(
            "def f(path):\n    import pivot.storage.listing\n    return pivot.storage.listing.read(path)\n",
            ["pivot.storage.listing.read"],
            id="a-dotted-module-imported-without-an-alias",
        ),
        pytest.param(
            "def f(path):\n    import pivot.storage.listing as listings\n    return listings.read(path)\n",
            ["listings.read"],
            id="a-dotted-module-imported-with-an-alias",
        ),
        pytest.param(
            "def f(path):\n    return Finder().find(path)\n",
            ["Finder().find"],
            id="a-method-of-an-instance-made",
        ),
        pytest.param(
            "def f(path):\n    finder = Finder()\n    return finder.find(path)\n",
            ["finder.find"],
            id="a-method-of-a-variable-bound-to-an-instance",
        ),
        pytest.param(
            "def f(finder: Finder, path):\n    return finder.find(path)\n",
            ["finder.find"],
            id="a-method-of-a-parameter-annotated-with-the-class",
        ),
    ],
)
def test_a_call_of_a_reader_counts_through_each_import_and_instance(
    source: str, outside: list[str]
) -> None:
    """A call of a reader is a read where the scan can tell the function it calls: through a
    module imported at the top or in the function around the call (not in another function), a
    function imported by its name, and a method of an instance made, or of a name bound to one."""
    tree = ast.parse(_READER_SOURCE + source)
    context = _helper_context(
        readers={("storage/listing.py", "read"), ("m.py", "Finder.find")},
        sources={"m.py": tree},
        imports=decide_path_resolution.imported(tree),
    )

    assert [
        read.call for read in decide_path_scan.module_reads(context, tree).raw.get("f", [])
    ] == (outside), "the guard holds each call of a reader it can tell"


@pytest.mark.parametrize(
    "bound",
    [
        pytest.param("outside = located\n", id="a-name-its-module-binds-at-its-top"),
        pytest.param(
            "if CHOICE:\n    outside = located\nelse:\n    outside = plain\n",
            id="a-name-bound-to-one-of-two-functions-in-two-branches",
        ),
    ],
)
def test_a_function_that_calls_a_reader_without_the_view_is_one(bound: str) -> None:
    """In a module outside the guarded ones, a function that reads outside the view, or calls a
    reader without giving it a view, through any number of calls, is a reader, and so is a name
    its module binds at its top that may be bound to one (one branch binding it to a reader and
    the other to another function included), but not one whose signature only names a starter
    class as a type (``queue: Queue``); in a guarded module only a function listed with a reason
    that holds where it is called is one, so its callers answer for that reason, and one listed
    with any other reason is not."""
    sources = {
        "project.py": ast.parse(
            "from multiprocessing import Queue\n\n\n"
            + "def real_location_outside(path, root):\n    return os.path.realpath(path)\n\n\n"
            + "def located(path, root):\n    return real_location_outside(path, root)\n\n\n"
            + "def plain(path):\n    return path\n\n\n"
            + "def queued(queue: Queue) -> Queue:\n    return queue\n\n\n"
            + "def given(view: View, path):\n    return real_location_outside(view, path)\n\n\n"
            + bound
        ),
        "m.py": ast.parse(
            "def after_a_view_read(path):\n    return os.lstat(path)\n\n\n"
            + "def control(path):\n    return os.path.realpath(path)\n\n\n"
            + "def unlisted(path):\n    return os.stat(path)\n"
        ),
    }
    contexts = {module: _helper_context(module)._replace(readers=None) for module in sources}
    outside = {"m.py": {"after_a_view_read": PAST_VIEW, "control": CONTROL_PATHS}}
    listed = {
        (module, function)
        for module, entries in outside.items()
        for function, reason in entries.items()
        if reason in CALLER_REASONS
    }

    assert decide_path_scan.readers(contexts, sources, listed, {"m.py"}) == {
        ("project.py", "real_location_outside"),
        ("project.py", "located"),
        ("project.py", "outside"),
        ("m.py", "after_a_view_read"),
    }, "the readers are the functions whose callers answer for their reads"


@pytest.mark.parametrize(
    "function",
    [
        "_QueueLoggingHandler.__init__",
        "_QueueWriter.__init__",
        "_queue_logging",
    ],
)
def test_a_workers_queue_annotation_makes_no_reader(
    function: str, sources: dict[str, ast.Module], read_contexts: dict[str, ReadContext]
) -> None:
    """A worker's logging function whose signature names the queue class imported from
    ``multiprocessing`` only as a type is no reader: the row holds only while the function is
    there and its signature names ``Queue``."""
    node = decide_path_resolution.definitions(sources).get(("executor/worker.py", function))
    assert isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef), (
        f"executor/worker.py defines {function}"
    )
    assert any(
        isinstance(part, ast.Name) and part.id == "Queue"
        for annotation in decide_path_resolution.signature_annotations(node)
        for part in ast.walk(annotation)
    ), f"{function}'s signature names Queue"
    readers = next(iter(read_contexts.values())).readers

    assert readers is not None
    assert ("executor/worker.py", function) not in readers, (
        "an imported queue type in a worker's signature starts no process and reads no path"
    )


@pytest.mark.parametrize(
    ("module", "function"),
    [
        ("code_files.py", "file_entries"),
        ("storage/cache.py", "hash_file_record"),
        ("storage/cache.py", "hash_directory"),
        ("parameters.py", "load_params_yaml"),
        ("ignore.py", "IgnoreFilter._patterns_through"),
        ("storage/ownership.py", "read_sidecar"),
    ],
)
def test_restored_content_reads_use_the_view(
    reads: dict[str, Reads], module: str, function: str
) -> None:
    """Each content reader consults the restored entries through its view, not the disk."""
    outside = [
        call
        for call in reads[module].raw.get(function, [])
        if call.disk or call.call.rpartition(".")[2] in {"restored", "writes_inside"}
    ]
    viewed = [
        call
        for call in reads[module].viewed.get(function, [])
        if call.call.rpartition(".")[2] == "restored"
    ]

    assert outside == []
    assert len(viewed) == 1


@pytest.mark.parametrize("receiver", ["disk.DISK", "disk.Disk()", "disk_alias"])
@pytest.mark.parametrize(
    ("module", "function"),
    [("code_files.py", "file_entries"), ("storage/cache.py", "hash_file_record")],
)
def test_a_restored_content_read_replaced_with_the_disk_is_rejected(
    read_contexts: dict[str, ReadContext], module: str, function: str, receiver: str
) -> None:
    """Replacing a real restored read's receiver with the disk creates a raw disk finding."""
    tree = decide_path_resolution.parse(module)
    definition = _helper_function(tree, function)
    call = next(
        node
        for node in ast.walk(definition)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "restored"
    )
    assert isinstance(call.func, ast.Attribute)
    call.func.value = ast.parse(receiver, mode="eval").body
    if receiver == "disk_alias":
        definition.body.insert(0, ast.parse("disk_alias = disk.DISK").body[0])
    after = decide_path_scan.module_reads(read_contexts[module], tree)

    assert [read.disk for read in after.raw[function] if read.disk] == [True]


_FORM_NAMES = frozenset({"forms", "forms_trie", "resolved"})
"""The names of the reads that take a path's resolved form (``path_forms``)."""


@pytest.mark.parametrize(
    ("module", "function", "through"),
    [
        pytest.param(
            "explain.py", "dependency_hashes", ["path_forms.forms"], id="restoring-dependency"
        ),
        pytest.param(
            "status.py", "_Walk._waiting_over", ["path_forms.forms"], id="waiting-instance-outputs"
        ),
        pytest.param(
            "orphans.py", "instance_paths", ["path_forms.forms_trie"], id="instance-paths"
        ),
    ],
)
def test_each_resolved_form_a_decision_takes_goes_through_the_view(
    reads: dict[str, Reads], module: str, function: str, through: list[str]
) -> None:
    """Each resolved form of a path the walk decides by: whether a dependency is one a
    ``--checkout-missing`` restore brings back (``explain.dependency_hashes``), and which waiting
    mapped stage's instance outputs a stage's dependency overlaps (``status._Walk._waiting_over``
    over ``orphans.instance_paths``). Each is read through the view, so a link the run's writes
    remove first leads nowhere, as in the run; none is read on the disk itself."""
    outside = [
        f"line {read.line}: {read.call}"
        for read in reads[module].raw.get(function, [])
        if read.call.rpartition(".")[2] in _FORM_NAMES
    ]
    viewed = sorted(
        {
            read.call
            for read in reads[module].viewed.get(function, [])
            if read.call.rpartition(".")[2] in _FORM_NAMES
        }
    )

    assert (outside, viewed) == ([], through), (
        f"{module}: {function} takes each resolved form through the view, none on the disk"
    )


def test_the_tracked_members_read_their_sidecar_and_listing_through_the_view(
    reads: dict[str, Reads],
) -> None:
    """``track.tracked_members`` reads a tracked directory's ``.pvt`` and committed listing
    through the view its caller gives, never ``DISK`` in its place, so in a prediction a listing
    link the run's start removes leads nowhere, as in the run."""
    through_disk = [
        f"line {read.line}: {read.call}"
        for read in reads["storage/track.py"].raw.get("tracked_members", [])
        if read.disk
    ]

    assert through_disk == [], "track.tracked_members reads through the view it is given"


@pytest.mark.parametrize(
    ("module", "callers"),
    [
        pytest.param("explain.py", ["_tracked_listing"], id="explain"),
        pytest.param(
            "cli/verify.py", ["_check_tracked_listing", "_tracked_input_objects"], id="verify"
        ),
    ],
)
def test_each_decision_reads_the_tracked_members_through_the_view(
    read_contexts: dict[str, ReadContext], module: str, callers: list[str]
) -> None:
    """Each call a prediction reaches of ``track.tracked_members`` (the walk's tracked hashes in
    ``explain``, and ``pivot verify``'s checks after its walk) gives it the view, so it reads the
    ``.pvt`` and the listing as the run finds them: no function of the module calls it without
    one, and ``callers`` call it with one. It is held as a reader here whether or not it reads
    outside the view itself, so each call of it is seen."""
    tree = decide_path_resolution.parse(module)
    track = read_contexts["storage/track.py"]
    members = ("storage/track.py", "tracked_members")
    context = track._replace(
        resolution=track.resolution._replace(
            module=module, imports=decide_path_resolution.imported(tree)
        ),
        readers=frozenset(track.readers or ()) | {members},
        run_alone=_helper_run_alone(module),
    )
    found = decide_path_scan.module_reads(context, tree)

    assert (
        [
            f"{function}: line {read.line}"
            for function, reads in sorted(found.raw.items())
            for read in reads
            if read.helper == members
        ],
        sorted(
            function
            for function, reads in found.viewed.items()
            if any(read.helper == members for read in reads)
        ),
    ) == ([], callers), f"each call in {module} gives track.tracked_members the view"


def test_a_stale_outside_entry_fails_the_guard(reads: dict[str, Reads]) -> None:
    """An outside entry for a function the module does not define, one for a function that
    makes no read outside the view, and a callee a listed function no longer reads outside the
    view: the guard names each."""
    module, function = _helper_viewing_function(reads)
    listed_module, listed = next(
        (name, entry) for name in MODULES for entry in sorted(OUTSIDE.get(name, {}))
    )
    outside = {
        name: {entry: dict(given) for entry, given in entries.items()}
        for name, entries in OUTSIDE.items()
    }
    outside.setdefault(module, {})[function] = {"os.stat": NOT_PREDICTED}
    outside[module]["_no_such_function"] = {"os.stat": NOT_PREDICTED}
    outside[listed_module][listed]["os.no_such_read"] = NOT_PREDICTED

    before = _helper_stale_reads(reads, OUTSIDE)
    after = _helper_stale_reads(reads, outside)

    assert {key: after[key] for key in after.keys() - before.keys()} == {
        (module, function): _NO_READ,
        (module, "_no_such_function"): "no such function",
        (listed_module, listed): f"{_NO_READ} of os.no_such_read",
    }, "the guard names each outside entry that no longer fits"


def test_every_write_outside_a_foreseen_write_point_is_on_the_outside_list(
    writes: dict[str, Writes],
) -> None:
    """Each write, in a module of ``MODULES``, that is not a foreseen write point, by module and
    function, whose function ``WRITES_OUTSIDE`` does not name: none."""
    unlisted = {
        key: ", ".join(f"line {found.line}: {found.call}" for found in calls)
        for key, calls in _helper_unlisted(writes, WRITES_OUTSIDE).items()
    }

    assert unlisted == {}, (
        "make these writes in the run's branch of a write switch (settle.StepWrites, "
        + "orphans.RemovalWrites, a foresight that is None), or put the function on "
        + f"WRITES_OUTSIDE with the reason that fits it: {_helper_lines(unlisted)}"
    )


def test_every_write_outside_entry_still_writes_outside_a_foreseen_write_point(
    writes: dict[str, Writes],
) -> None:
    """Each entry of ``WRITES_OUTSIDE`` that names a function that does not exist, or that makes
    no write outside a foreseen write point: none."""
    stale = _helper_stale(writes, WRITES_OUTSIDE)

    assert stale == {}, f"remove these entries from WRITES_OUTSIDE: {_helper_lines(stale)}"


@pytest.mark.parametrize(
    ("write", "call"),
    [
        pytest.param("os.chmod(path, 0o644)", "os.chmod", id="chmod"),
        pytest.param("os.unlink(path)", "os.unlink", id="unlink"),
        pytest.param("os.utime(path)", "os.utime", id="utime"),
        pytest.param("open(path, 'w')", "open", id="open-for-writing"),
        pytest.param(
            "importlib.invalidate_caches()",
            "importlib.invalidate_caches",
            id="the-import-caches-dropped",
        ),
        pytest.param(
            "cache.atomic_write_file(path, print)",
            "cache.atomic_write_file",
            id="atomic_write_file",
        ),
        pytest.param(
            "cache.linked_tree(path)",
            "cache.linked_tree",
            id="a-write-two-calls-down",
        ),
        pytest.param(
            "if (invalidate := getattr(importlib, 'invalidate_caches', None)) is not None:\n"
            + "    invalidate()",
            "invalidate",
            id="the-import-caches-dropped-through-a-walrus",
        ),
    ],
)
def test_a_write_added_to_a_decide_path_function_fails_the_guard(
    reads: dict[str, Reads],
    writes: dict[str, Writes],
    write_contexts: dict[str, WriteContext],
    write: str,
    call: str,
) -> None:
    """A write added to a function that reads through the view, makes no write and is on neither
    outside list: the guard names that function, with that write alone."""
    module, function = _helper_deciding_function(reads, writes, write_contexts)
    changed = {
        **writes,
        module: decide_path_scan.module_writes(
            write_contexts[module], _helper_with_call(module, function, write)
        ),
    }

    before = _helper_unlisted(writes, WRITES_OUTSIDE)
    after = _helper_unlisted(changed, WRITES_OUTSIDE)

    added = {key: [found.call for found in after[key]] for key in after.keys() - before.keys()}
    assert added == {(module, function): [call]}, (
        f"a {call} added to {module}: {function} fails the guard there alone"
    )


_ON_TERMINAL_OPENS = (
    "    _written(tty, ",
    "    with _open(text) as held:\n        pass\n    _written(tty, ",
)
"""The change that makes ``terminal._on_terminal``, which opens nothing, call
``terminal._open``."""


@pytest.mark.parametrize(
    ("module", "function", "changes", "added"),
    [
        pytest.param(
            "remote/terminal.py",
            "_on_terminal",
            [_ON_TERMINAL_OPENS],
            [("remote/terminal.py", "_on_terminal", "_open")],
            id="another-function-of-the-terminal-opens-a-path",
        ),
        pytest.param(
            "view_finder.py",
            "_held_finder",
            [
                (
                    "    if not os.path.isabs(entry):",
                    "    from pivot.remote import terminal\n"
                    + "    with terminal._open(entry) as held:\n"
                    + "        pass\n"
                    + "    if not os.path.isabs(entry):",
                )
            ],
            [("view_finder.py", "_held_finder", "terminal._open")],
            id="a-decide-path-module-opens-a-path-through-the-terminals-opener",
        ),
        pytest.param(
            "remote/terminal.py",
            "_opened",
            [("_open('/dev/tty')", "_open('dvc.lock')")],
            [],
            id="control-a-listed-caller-given-another-path-which-the-read-guard-holds",
        ),
    ],
)
def test_a_new_caller_of_the_terminals_opener_fails_the_write_guard(
    writes: dict[str, Writes],
    write_contexts: dict[str, WriteContext],
    module: str,
    function: str,
    changes: list[tuple[str, str]],
    added: list[tuple[str, str, str]],
) -> None:
    """``remote.terminal._open`` opens for writing the path its caller gives
    (``TERMINAL_PATH_OPEN``, a write caller reason), so a function that comes to call it, in the
    terminal's module or another, makes a write the write guard names there. The write guard
    keys a listed caller by its function, not by the path it gives, which the read guard pins by
    the call's text (``TERMINAL``)."""
    changed = {
        **writes,
        module: decide_path_scan.module_writes(
            write_contexts[module], _helper_mutated(module, function, changes)
        ),
    }

    before = _helper_unlisted(writes, WRITES_OUTSIDE)
    after = _helper_unlisted(changed, WRITES_OUTSIDE)

    assert [
        (*key, found.call) for key in sorted(after.keys() - before.keys()) for found in after[key]
    ] == added, f"a new caller of the terminal's opener in {module}: {function} is named there"


@pytest.mark.parametrize(
    "bound",
    [
        pytest.param("remove = top\n", id="a-name-its-module-binds-at-its-top"),
        pytest.param("if True:\n    remove = top\n", id="a-name-bound-in-an-if-at-its-top"),
        pytest.param(
            "try:\n    pass\nexcept ImportError:\n    remove = top\n",
            id="a-name-bound-in-a-handler-at-its-top",
        ),
        pytest.param(
            "if CHOICE:\n    remove = top\nelse:\n    remove = reads\n",
            id="a-name-bound-to-one-of-two-functions-in-two-branches",
        ),
    ],
)
def test_a_function_that_calls_a_write_helper_is_one_at_any_depth(bound: str) -> None:
    """A function whose only write is a call of a function that writes, through any number of
    calls, is a write helper, and so is a name its module binds to one at its top, in a block
    there too (``decide_path_resolution.aliases``); a function that makes that call only in the
    run's branch of a write switch, or makes none, is not."""
    tree = ast.parse(
        "def write(path):\n    os.unlink(path)\n\n\n"
        + "def middle(path):\n    write(path)\n\n\n"
        + "def top(path):\n    middle(path)\n\n\n"
        + "def foreseen(path, foresee: Foreseen | None):\n"
        + "    if foresee is None:\n        top(path)\n\n\n"
        + "def reads(path):\n    return len(path)\n\n\n"
        + bound
    )
    context = _helper_write_context(tree)._replace(helpers=None)

    assert decide_path_scan.write_helpers({"m.py": context}, {"m.py": tree}, frozenset()) == {
        ("m.py", "write"),
        ("m.py", "middle"),
        ("m.py", "top"),
        ("m.py", "remove"),
    }, "each function whose call reaches a write outside a foreseen write point is a write helper"


def test_a_write_stop_makes_its_callers_no_write_helpers() -> None:
    """A function of the write stops (listed with a write reason that holds wherever it is
    called, ``_helper_write_stops``) is no write helper, so a function that calls it makes no
    write by that call; the function that makes the write it calls stays one."""
    tree = ast.parse(
        "def write(path):\n    os.unlink(path)\n\n\n"
        + "def probe(path):\n    write(path)\n\n\n"
        + "def caller(path):\n    probe(path)\n"
    )
    context = _helper_write_context(tree)._replace(helpers=None)

    assert decide_path_scan.write_helpers(
        {"m.py": context}, {"m.py": tree}, frozenset({("m.py", "probe")})
    ) == {("m.py", "write")}, "a write stop and its callers are no write helpers"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "def f(path):\n    from pivot.storage import cache\n    cache.atomic_write_file(path, print)\n",
            ["cache.atomic_write_file"],
            id="a-module-imported-in-the-function",
        ),
        pytest.param(
            "def f(path):\n    from pivot.storage.cache import atomic_write_file\n    atomic_write_file(path, print)\n",
            ["atomic_write_file"],
            id="a-helper-imported-by-name",
        ),
        pytest.param(
            "def g():\n    from pivot.storage import cache\n\n"
            + "def f(path):\n    cache.atomic_write_file(path, print)\n",
            [],
            id="another-functions-import-does-not-leak",
        ),
    ],
)
def test_write_helpers_resolve_imports_inside_the_calling_function(
    source: str, expected: list[str]
) -> None:
    """A write helper imported inside its caller is held there, but not in a sibling scope."""
    tree = ast.parse(source)
    context = _helper_write_context(tree)._replace(
        helpers=frozenset({("storage/cache.py", "atomic_write_file")})
    )
    found = decide_path_scan.module_writes(context, tree)

    assert [call.call for call in found.raw.get("f", [])] == expected


@pytest.mark.parametrize(
    ("source", "writes"),
    [
        pytest.param(
            "_FLAGS = os.O_RDONLY | os.O_NOCTTY\n\n\ndef f(path):\n    return os.open(path, _FLAGS)\n",
            {},
            id="read-flags-bound-at-the-top",
        ),
        pytest.param(
            "_FLAGS = os.O_WRONLY | os.O_CREAT\n\n\ndef f(path):\n    return os.open(path, _FLAGS)\n",
            {"f": ["os.open"]},
            id="write-flags-bound-at-the-top",
        ),
        pytest.param(
            "def f(path, choose):\n    return os.open(path, choose())\n",
            {"f": ["os.open"]},
            id="flags-not-written-out",
        ),
        pytest.param(
            "def f(path):\n    return os.open(path, os.O_RDONLY | EXTRA)\n",
            {"f": ["os.open"]},
            id="a-read-flag-beside-bits-it-cannot-read",
        ),
        pytest.param(
            "def f(path, extra):\n    return os.open(path, os.O_RDONLY | extra)\n\n\n"
            + "def g(path, extra):\n    return f(path, os.O_RDONLY | extra)\n",
            {"g": ["f"]},
            id="a-read-flag-beside-bits-its-caller-chooses",
        ),
        pytest.param(
            "def f(path):\n    return os.open(path, os.O_RDONLY | 0)\n",
            {},
            id="a-read-flag-beside-no-bits",
        ),
        pytest.param(
            "def _open(path, flags):\n    return os.open(path, flags | os.O_CLOEXEC)\n\n\n"
            + "def reads(path):\n    return _open(path, os.O_RDONLY)\n\n\n"
            + "def writes(path):\n    return _open(path, flags=os.O_WRONLY | os.O_CREAT)\n",
            {"writes": ["_open"]},
            id="flags-its-caller-gives-decided-at-each-call",
        ),
        pytest.param(
            "def _open(path, flags):\n    return os.open(path, flags)\n\n\n"
            + "def g(path, flags):\n    return _open(path, flags)\n",
            {"g": ["_open"]},
            id="flags-a-caller-passes-on-from-its-own-caller",
        ),
        pytest.param(
            "def _open(path, flags):\n    flags |= os.O_CREAT\n    return os.open(path, flags)\n\n\n"
            + "def reads(path):\n    return _open(path, os.O_RDONLY)\n",
            {"_open": ["os.open"]},
            id="flags-its-caller-gives-and-it-adds-to",
        ),
        pytest.param(
            "class Files:\n    def open(self, path, flags):\n        return os.open(path, flags)\n",
            {"Files.open": ["os.open"]},
            id="flags-a-method-takes-from-its-caller",
        ),
        pytest.param(
            "def f(path):\n    return os.open(path, os.O_RDONLY | 64)\n",
            {"f": ["os.open"]},
            id="a-read-flag-beside-a-number",
        ),
        pytest.param(
            "def f(path, strict):\n"
            + "    return os.open(path, (os.O_NOFOLLOW if strict else os.O_RDONLY) | os.O_CLOEXEC)\n",
            {},
            id="read-flags-a-conditional-chooses-between",
        ),
        pytest.param(
            "def g(path, flags):\n    opener = lambda: os.open(path, flags)\n    return opener()\n\n\n"
            + "def reads(path):\n    return g(path, os.O_RDONLY)\n",
            {"g": ["os.open"]},
            id="flags-of-an-open-in-a-lambda-stay-its-functions",
        ),
        pytest.param(
            "def _open(path, flags, more):\n    os.open(path, flags)\n    return os.open(path, more)\n\n\n"
            + "def writes(path):\n    return _open(path, os.O_RDONLY, os.O_WRONLY)\n",
            {"writes": ["_open"]},
            id="flags-its-caller-gives-in-a-second-parameter",
        ),
        pytest.param(
            "def _open(path, flags):\n    return os.open(path, flags)\n\n\n"
            + "def reads(path):\n    return functools.partial(_open, flags=os.O_RDONLY)(path)\n\n\n"
            + "def writes(path):\n    return functools.partial(_open, flags=os.O_WRONLY)(path)\n",
            {"writes": ["functools.partial"]},
            id="flags-its-caller-gives-through-a-partial",
        ),
        pytest.param(
            "def _open(path, flags):\n    return os.open(path, flags)\n\n\nopen_flagged = _open\n\n\n"
            + "def writes(path):\n    return open_flagged(path, os.O_WRONLY)\n",
            {"writes": ["open_flagged"]},
            id="flags-its-caller-gives-through-a-name-its-module-binds",
        ),
        pytest.param(
            "def _open(path, flags):\n    return os.open(path, flags)\n\n\n"
            + "if True:\n    open_flagged = _open\n\n\n"
            + "def writes(path):\n    return open_flagged(path, os.O_WRONLY)\n",
            {"writes": ["open_flagged"]},
            id="flags-its-caller-gives-through-a-name-bound-in-a-block-at-the-top",
        ),
        pytest.param(
            "def _open(path, flags):\n    return os.open(path, flags)\n\n\n"
            + "def _named(path, flags):\n    return path\n\n\n"
            + "if CHOICE:\n    open_flagged = _open\nelse:\n    open_flagged = _named\n\n\n"
            + "def writes(path):\n    return open_flagged(path, os.O_WRONLY)\n",
            {"writes": ["open_flagged"]},
            id="flags-its-caller-gives-through-a-name-bound-to-one-of-two-functions",
        ),
        pytest.param(
            "def _open(path, flags):\n    def more():\n        nonlocal flags\n"
            + "        flags |= os.O_CREAT\n\n    more()\n    return os.open(path, flags)\n\n\n"
            + "def reads(path):\n    return _open(path, os.O_RDONLY)\n",
            {"_open": ["os.open"]},
            id="flags-its-caller-gives-and-a-function-in-it-adds-to",
        ),
        pytest.param(
            "def _open(path, flags):\n    return os.open(path, flags | os.O_CREAT)\n\n\n"
            + "def reads(path):\n    return _open(path, os.O_RDONLY)\n",
            {"_open": ["os.open"]},
            id="flags-its-caller-gives-beside-a-flag-that-writes",
        ),
        pytest.param(
            "def _open(path, flags):\n    return os.open(path, flags | EXTRA)\n\n\n"
            + "def reads(path):\n    return _open(path, os.O_RDONLY)\n",
            {"_open": ["os.open"]},
            id="flags-its-caller-gives-beside-bits-it-cannot-read",
        ),
        pytest.param(
            "def _open(path, flags):\n    return os.open(path, flags)\n\n\n"
            + "def writes(path, rest):\n    return _open(path, *rest)\n",
            {"writes": ["_open"]},
            id="flags-its-caller-gives-where-the-scan-cannot-tell-them",
        ),
        pytest.param(
            "def _open(path, flags, more):\n    os.open(path, flags)\n    return os.open(path, more)\n\n\n"
            + "def writes(path):\n    return _open(path, os.O_WRONLY, os.O_RDONLY)\n",
            {"writes": ["_open"]},
            id="flags-its-caller-gives-in-the-first-of-two-parameters",
        ),
        pytest.param(
            "def _open(path, flags):\n    return os.open(path, flags)\n\n\n"
            + "def writes(path):\n    opener = _open\n    return opener(path, os.O_WRONLY)\n",
            {"writes": ["_open"]},
            id="flags-its-caller-gives-through-a-local-alias",
        ),
        pytest.param(
            "def _open(path, flags):\n    return os.open(path, flags)\n\n\n"
            + "def writes(path, run):\n    return run(_open, path)\n",
            {"writes": ["_open"]},
            id="flags-its-caller-gives-through-a-callback",
        ),
        pytest.param(
            "from functools import partial as bind\n\n\n"
            + "def _open(path, flags):\n    return os.open(path, flags)\n\n\n"
            + "def writes(path):\n    return bind(_open, flags=os.O_WRONLY)(path)\n",
            {"writes": ["_open"]},
            id="flags-its-caller-gives-through-a-partial-imported-under-another-name",
        ),
        pytest.param(
            "def _open(path, flags):\n    return os.open(path, flags | ~flags)\n\n\n"
            + "def reads(path):\n    return _open(path, os.O_RDONLY)\n",
            {"_open": ["os.open"]},
            id="flags-its-caller-gives-beside-their-own-inverse",
        ),
    ],
)
def test_an_os_open_writes_by_the_flags_its_module_binds(
    source: str, writes: dict[str, list[str]]
) -> None:
    """An ``os.open`` whose flags are a name its module binds at its top writes by the flags that
    name binds, and one whose flags hold bits the scan cannot read counts as writing
    (``decide_path_scan.open_flags``' unread parts, the lock probe's rule too): a call's, a name
    it cannot follow, a number other than 0; a conditional's test only chooses between flags.
    Flags a function takes whole from its caller are that caller's: a direct call, a call through
    a name its module binds to the function or through a ``functools.partial`` of it, writes by
    the flags it gives (its caller's own, or none the scan can tell, included), unless the
    function changes them or is a method; the function held any other way (a local alias, a
    callback, a partial under another name) is a write where it is held."""
    tree = ast.parse(source)
    found = decide_path_scan.module_writes(_helper_write_context(tree), tree)

    assert {function: [write.call for write in calls] for function, calls in found.raw.items()} == (
        writes
    ), "the guard reads an os.open's flags through the names its module binds"


@pytest.mark.parametrize(
    ("bound", "expected"),
    [
        pytest.param(
            "if CHOICE:\n    a = b\n    b = x_open\nelse:\n    b = a\n    a = y_more\n",
            {
                ("m.py", "x_open"): ((1, "flags"),),
                ("m.py", "y_more"): ((2, "flags"),),
                ("m.py", "a"): ((1, "flags"), (2, "flags")),
                ("m.py", "b"): ((1, "flags"), (2, "flags")),
            },
            id="aliases-bound-to-each-other-through-branches",
        ),
        pytest.param(
            "a = x_open\nb = y_more\n",
            {
                ("m.py", "x_open"): ((1, "flags"),),
                ("m.py", "y_more"): ((2, "flags"),),
                ("m.py", "a"): ((1, "flags"),),
                ("m.py", "b"): ((2, "flags"),),
            },
            id="control-aliases-without-a-cycle",
        ),
    ],
)
def test_openers_follow_alias_cycles_without_repeating_work(
    bound: str, expected: dict[tuple[str, str], tuple[tuple[int | None, str], ...]]
) -> None:
    """Two aliases may reach each other as well as functions whose flags come from different
    parameters. Following each target once gives each alias every reachable parameter."""
    tree = ast.parse(
        "def x_open(path, flags):\n    return os.open(path, flags)\n\n\n"
        + "def y_more(path, mode, flags):\n    return os.open(path, flags)\n\n\n"
        + bound
    )
    remaining = 2000

    def bounded(frame: types.FrameType, event: str, _argument: object) -> TraceFunction | None:
        nonlocal remaining
        if frame.f_code is not decide_path_scan.openers.__code__:
            return None
        if event == "line":
            remaining -= 1
            assert remaining > 0, "following opener aliases must finish within a bounded walk"
        return bounded

    previous = sys.gettrace()
    sys.settrace(bounded)
    try:
        found = decide_path_scan.openers({"m.py": tree})
    finally:
        sys.settrace(previous)

    assert found == expected, "each opener alias has the flag parameters of every target it reaches"


@pytest.mark.parametrize(
    ("top", "reported"),
    [
        pytest.param("o = os\n", ["o.fork"], id="a-module-bound-by-an-assignment-at-the-top"),
        pytest.param("(o := os)\n", ["o.fork"], id="a-module-bound-by-a-walrus-at-the-top"),
        pytest.param(
            "if (o := os):\n    pass\n",
            ["o.fork"],
            id="a-module-bound-by-a-walrus-in-a-test-at-the-top",
        ),
        pytest.param(
            "import os as o\nimport json as o\n", [], id="the-last-import-of-a-name-at-the-top"
        ),
        pytest.param(
            "if CHOICE:\n    import os as o\nelse:\n    import json as o\n",
            ["o.fork"],
            id="a-name-bound-to-one-of-two-modules-in-two-branches-at-the-top",
        ),
        pytest.param(
            "try:\n    import os as o\nexcept ImportError:\n    import json as o\n",
            ["o.fork"],
            id="a-name-bound-to-another-module-in-a-handler-at-the-top",
        ),
        pytest.param("o = len\n", [], id="control-another-object-bound-at-the-top"),
    ],
)
def test_a_name_a_module_binds_at_its_top_to_a_module_starts_its_process(
    top: str, reported: list[str]
) -> None:
    """A name a module binds at its top to a module of ``decide_path_scan.MODULE_READS``, by an
    assignment or by ``:=`` in any expression there, starts that module's process where a
    function calls through it: a later binding in the same run of statements replaces an earlier
    one, and a binding in either branch of an ``if`` or a ``try`` counts, so a name one branch
    binds to ``os`` and the other to ``json`` may start a process."""
    tree = ast.parse(f"import os\n\n{top}\n\ndef f():\n    return o.fork()\n")
    context = _helper_context(sources={"m.py": tree}, imports=decide_path_resolution.imported(tree))
    found = decide_path_scan.module_reads(context, tree)

    assert [call.call for call in found.raw.get("f", [])] == reported, (
        "the guard follows a module through each name its module binds to it at its top"
    )


@pytest.mark.parametrize(
    ("source", "reported"),
    [
        pytest.param(
            "import subprocess\n\n\ndef f():\n    sp = subprocess\n    sp.run()\n    sp = None\n",
            {"f": ["sp.run"]},
            id="a-name-used-before-it-is-bound-to-none",
        ),
        pytest.param(
            "def f():\n    import subprocess as sp\n    sp.run()\n    import json as sp\n",
            {"f": ["sp.run"]},
            id="a-name-used-before-it-is-imported-again",
        ),
        pytest.param(
            "import os\n\no = os\no.fork()\no = None\n",
            {"<module>": ["o.fork"]},
            id="a-name-used-at-the-top-before-a-rebinding",
        ),
        pytest.param(
            "import os\n\no = os\n\n\ndef f():\n    return o.fork()\n\n\no = None\n",
            {"f": ["o.fork"]},
            id="a-function-defined-before-a-rebinding-at-the-top",
        ),
        pytest.param(
            "import os\n\no = os\no = None\no.fork()\n",
            {},
            id="control-a-name-used-after-its-rebinding",
        ),
        pytest.param(
            "import subprocess\n\n\ndef f():\n    import json as sp\n"
            + "    start = lambda: sp.run()\n    import subprocess as sp\n    start()\n",
            {"f": ["sp.run"]},
            id="a-lambda-called-after-a-name-is-imported-again",
        ),
        pytest.param(
            "import subprocess\n\n\ndef f():\n    import json as sp\n"
            + "    started = (sp.run() for _ in items)\n    import subprocess as sp\n"
            + "    list(started)\n",
            {"f": ["sp.run"]},
            id="a-generator-iterated-after-a-name-is-imported-again",
        ),
        pytest.param(
            "import subprocess\n\n\ndef f():\n    import json as sp\n"
            + "    started = (item for item in items for _ in sp.run())\n"
            + "    import subprocess as sp\n    list(started)\n",
            {"f": ["sp.run"]},
            id="a-generators-second-iterable-iterated-after-a-name-is-imported-again",
        ),
        pytest.param(
            "import subprocess\n\n\ndef f():\n    import json as sp\n"
            + "    started = (item for item in items if sp.run())\n"
            + "    import subprocess as sp\n    list(started)\n",
            {"f": ["sp.run"]},
            id="a-generators-condition-iterated-after-a-name-is-imported-again",
        ),
        pytest.param(
            "import subprocess\n\n\ndef f():\n    import json as sp\n"
            + "    started = (item for item in sp.run())\n    import subprocess as sp\n"
            + "    list(started)\n",
            {},
            id="control-a-generators-first-iterable-runs-where-it-is-made",
        ),
        pytest.param(
            "import subprocess\n\n\ndef f():\n    import json as sp\n"
            + "    found = [sp.run() for _ in items]\n    import subprocess as sp\n",
            {},
            id="control-a-list-made-before-a-name-is-imported-again",
        ),
        pytest.param(
            "import subprocess\n\n\ndef f():\n    sp = None\n    start = lambda: sp.run()\n"
            + "    start()\n",
            {},
            id="control-a-lambda-whose-name-is-bound-to-no-module",
        ),
        pytest.param(
            "import subprocess\n\n\ndef f():\n    sp = None\n"
            + "    return (sp := subprocess) and sp.run()\n",
            {"f": ["sp.run"]},
            id="a-use-after-a-walrus-in-the-same-statement",
        ),
        pytest.param(
            "import subprocess\n\n\ndef f():\n    sp = None\n    while sp.run():\n"
            + "        sp = subprocess\n",
            {"f": ["sp.run"]},
            id="a-while-test-after-its-body-rebinds",
        ),
        pytest.param(
            "import subprocess\n\n\ndef f():\n    x = None\n    while (y := subprocess):\n"
            + "        x.run()\n        x = y\n",
            {"f": ["x.run"]},
            id="a-use-after-a-walrus-in-a-while-test-binds-on-an-earlier-pass",
        ),
    ],
)
def test_a_use_is_judged_by_the_bindings_where_it_stands(
    source: str, reported: dict[str, list[str]]
) -> None:
    """A use of a name bound to a module of ``decide_path_scan.MODULE_READS`` is judged by what
    the name may be bound to where the use is evaluated, not where its block ends: what the
    statement around it runs from, with what each ``:=`` in that statement binds (a use before
    the name is bound to something else starts that module's process), a ``while`` test by what
    the loop's body binds too, since it runs again after each pass, and a loop's body by what its
    test binds on an earlier pass. A function's body, a lambda's and the parts of a generator
    expression its iteration runs (each but its first iterable) see every binding the body
    around holds from their statement on, since they run where they are called; a list made in
    place, and a generator expression's first iterable, run where they stand."""
    tree = ast.parse(source)
    context = _helper_context(sources={"m.py": tree}, imports=decide_path_resolution.imported(tree))
    found = decide_path_scan.module_reads(context, tree)

    assert {
        function: [call.call for call in calls] for function, calls in found.raw.items()
    } == reported, "the guard judges each use by the bindings where it stands"


@pytest.mark.parametrize(
    ("body", "reported"),
    [
        pytest.param(
            "    sp = None\n    match items:\n"
            + "        case [x] if (sp := subprocess) and sp.run():\n            pass\n",
            ["sp.run"],
            id="a-use-after-a-walrus-in-a-case-guard",
        ),
        pytest.param(
            "    sp = None\n    match items:\n        case [x] if (sp := subprocess):\n"
            + "            sp.run()\n",
            ["sp.run"],
            id="a-case-body-after-a-walrus-in-its-guard",
        ),
        pytest.param(
            "    sp = None\n    match items:\n        case [x] if (sp := subprocess) and x:\n"
            + "            pass\n        case _:\n            sp.run()\n",
            ["sp.run"],
            id="a-later-case-after-a-walrus-in-an-earlier-guard",
        ),
        pytest.param(
            "    def g(x=(sp := subprocess)):\n        pass\n    sp.run()\n",
            ["sp.run"],
            id="a-use-after-a-walrus-in-a-functions-default",
        ),
        pytest.param(
            "    @register(sp := subprocess)\n    def g():\n        pass\n    sp.run()\n",
            ["sp.run"],
            id="a-use-after-a-walrus-in-a-decorator",
        ),
        pytest.param(
            "    class K(base(sp := subprocess)):\n        pass\n    sp.run()\n",
            ["sp.run"],
            id="a-use-after-a-walrus-in-a-classs-base",
        ),
        pytest.param(
            "    start = lambda x=(sp := subprocess): x\n    sp.run()\n",
            ["sp.run"],
            id="a-use-after-a-walrus-in-a-lambdas-default",
        ),
        pytest.param(
            "    try:\n        g()\n    except errors(sp := subprocess):\n        pass\n"
            + "    sp.run()\n",
            ["sp.run"],
            id="a-use-after-a-walrus-in-an-except-clauses-type",
        ),
        pytest.param(
            "    sp = None\n    for item in items:\n        sp.run()\n"
            + "        def g(x=(sp := subprocess)):\n            pass\n",
            ["sp.run"],
            id="a-loops-next-pass-after-a-walrus-in-a-functions-default",
        ),
        pytest.param(
            "    def g(x=(stat_of := getattr(os, 'lstat'))):\n        pass\n"
            + "    return stat_of(PATH)\n",
            ["stat_of"],
            id="a-read-bound-by-a-walrus-in-a-functions-default",
        ),
        pytest.param(
            "    start = lambda x=(stat_of := getattr(os, 'lstat')): x\n"
            + "    return stat_of(PATH)\n",
            ["stat_of"],
            id="a-read-bound-by-a-walrus-in-a-lambdas-default",
        ),
        pytest.param(
            "    def g():\n        stat_of = getattr(os, 'lstat')\n    return stat_of(PATH)\n",
            [],
            id="control-a-read-bound-in-a-functions-body-is-the-functions",
        ),
        pytest.param(
            "    sp = None\n    start = lambda: (sp := subprocess)\n    sp.run()\n",
            [],
            id="control-a-walrus-in-a-lambdas-body-binds-in-the-lambda",
        ),
    ],
)
def test_a_walrus_binds_where_its_part_runs(body: str, reported: list[str]) -> None:
    """A ``:=`` binds in the scope around where its part runs: a ``case`` guard before its body
    and the cases after it, a definition's decorators, defaults and bases before the definition's
    name (a loop's next pass too, and a read it binds is the read's alias there), and an
    ``except`` clause's type before the code after the ``try``; one in a lambda's body binds in
    the lambda, and a function's body binds in the function."""
    tree = ast.parse(f"import subprocess\n\n\ndef f(items):\n{body}")
    context = _helper_context(sources={"m.py": tree}, imports=decide_path_resolution.imported(tree))
    found = decide_path_scan.module_reads(context, tree)

    assert [call.call for call in found.raw.get("f", [])] == reported, (
        "the guard binds each walrus where its part runs"
    )


@pytest.mark.parametrize(
    ("body", "reported"),
    [
        pytest.param(
            "    try:\n        sp = subprocess\n        g()\n        sp = None\n"
            + "    except OSError:\n        sp.run()\n",
            ["sp.run"],
            id="a-use-in-a-handler",
        ),
        pytest.param(
            "    try:\n        sp = subprocess\n        g()\n        sp = None\n"
            + "    finally:\n        sp.run()\n",
            ["sp.run"],
            id="a-use-in-a-finally",
        ),
        pytest.param(
            "    for item in items:\n        sp = subprocess\n        if item:\n            break\n"
            + "        sp = None\n    sp.run()\n",
            ["sp.run"],
            id="a-use-after-a-break",
        ),
        pytest.param(
            "    with contextlib.suppress(OSError):\n        sp = subprocess\n        g()\n"
            + "        sp = None\n    sp.run()\n",
            ["sp.run"],
            id="a-use-after-a-with-whose-manager-may-suppress",
        ),
        pytest.param(
            "    a = b = None\n    for item in items:\n        b.run()\n        b = a\n"
            + "        a = subprocess\n",
            ["b.run"],
            id="a-use-through-a-chain-of-two-assignments-in-a-loop",
        ),
        pytest.param(
            "    a = b = c = None\n    for item in items:\n        c.run()\n        c = b\n"
            + "        b = a\n        a = subprocess\n",
            ["c.run"],
            id="a-use-through-a-chain-of-three-assignments-in-a-loop",
        ),
        pytest.param(
            "    o = m = None\n    for item in items:\n        m.run()\n"
            + "        m = locals()['o']\n        o = subprocess\n",
            ["m.run"],
            id="a-use-through-a-name-a-loop-binds-by-its-text",
        ),
        pytest.param(
            "    try:\n        sp = subprocess\n        g()\n        sp = None\n"
            + "    except sp.run():\n        pass\n",
            ["sp.run"],
            id="a-use-in-an-except-clauses-type",
        ),
        pytest.param(
            "    try:\n        sp = subprocess\n        sp = None\n    except OSError:\n"
            + "        sp = None\n    sp.run()\n",
            [],
            id="control-a-use-after-a-try-each-of-whose-ends-rebinds",
        ),
    ],
)
def test_a_use_sees_each_binding_a_block_left_in_its_middle_holds(
    body: str, reported: list[str]
) -> None:
    """A block can be left in its middle: a handler, its ``except`` clause's type, or a
    ``finally`` can start after any statement of its ``try``, the code after a ``with`` after
    any statement of its body (its manager may suppress an exception), and a loop's pass where
    an earlier pass, or a ``break``, left off. A use there sees every binding the block held at
    any of those statements."""
    tree = ast.parse(f"import contextlib\nimport subprocess\n\n\ndef f():\n{body}")
    context = _helper_context(sources={"m.py": tree}, imports=decide_path_resolution.imported(tree))
    found = decide_path_scan.module_reads(context, tree)

    assert [call.call for call in found.raw.get("f", [])] == reported, (
        "the guard sees each binding a block left in its middle holds"
    )


@pytest.mark.parametrize(
    ("loop", "depth"),
    [
        pytest.param("for item{level} in items:", 24, id="for-loops-nested-24-deep"),
        pytest.param("while flag{level}:", 24, id="while-loops-nested-24-deep"),
        pytest.param("for item{level} in items:", 1, id="control-one-loop"),
    ],
)
def test_a_flow_takes_each_loop_body_a_bounded_number_of_times(loop: str, depth: int) -> None:
    """Each loop's body is walked once, not once more for each loop around it: a loop around
    takes only the bindings in it again, each once and once more each time a name it reads
    gains a value, so a binding nested deep is taken a number of times that grows with its
    depth, not with two to the depth."""
    source = "".join("    " * level + loop.format(level=level) + "\n" for level in range(depth)) + (
        "    " * depth + "held = subprocess\n"
    )
    budget = 20 * depth

    def counted(node: ast.AST, state: dict[str, frozenset[str]]) -> dict[str, frozenset[str]]:
        nonlocal budget
        budget -= 1
        assert budget > 0, "a flow takes each loop body a bounded number of times"
        if isinstance(node, ast.Assign):
            return decide_path_resolution.rebound(state, ["held"], frozenset({"subprocess"}))
        return state

    ended = decide_path_resolution.flow_bound(ast.parse(source).body, {}, counted)

    assert ended == {"held": frozenset({"subprocess"})}, "the loops' binding holds after them"


@pytest.mark.parametrize(
    "order",
    [
        pytest.param("reverse", id="a-chain-each-link-of-which-stands-before-the-link-it-reads"),
        pytest.param("forward", id="control-a-chain-in-the-order-it-binds"),
    ],
)
def test_a_chain_of_bindings_in_a_loop_costs_binder_calls_in_proportion_to_its_length(
    order: str,
) -> None:
    """A loop's earlier passes take a binding again only when a name it reads gains a value, so
    250 assignments in one loop body, each reading the next one's name, cost a number of binder
    calls in proportion to their count, in whatever order they stand, not that count times the
    passes the chain needs to reach its end."""
    length = 250
    links = [f"a{index} = a{index - 1}\n" for index in range(1, length + 1)]
    body = (
        ["a0 = subprocess\n", *links]
        if order == "forward"
        else [*reversed(links), "a0 = subprocess\n"]
    )
    source = "for item in items:\n" + "".join(f"    {line}" for line in body)
    budget = 4 * length

    def counted(node: ast.AST, state: dict[str, frozenset[str]]) -> dict[str, frozenset[str]]:
        nonlocal budget
        budget -= 1
        assert budget > 0, (
            "a loop's chain of bindings costs binder calls in proportion to its length"
        )
        return decide_path_scan._module_binding(node, state)

    ended = decide_path_resolution.flow_bound(ast.parse(source).body, {}, counted)

    assert ended == {f"a{index}": frozenset({"subprocess"}) for index in range(length + 1)}, (
        "each link of the chain may hold the module after the loop"
    )


@pytest.mark.parametrize(
    ("body", "reported"),
    [
        pytest.param("    held = lstat\n", ["lstat"], id="a-read-imported-by-its-name"),
        pytest.param(
            "    held = getattr(os, 'lstat')\n", ["getattr(os, 'lstat')"], id="a-read-taken-by-text"
        ),
        pytest.param(
            "    held = vars(os)['lstat']\n", ["vars(os)['lstat']"], id="a-namespaces-item"
        ),
        pytest.param("    found = taken(PATH)\n", ["taken"], id="a-module-alias-called"),
        pytest.param("    held = os.lstat\n", ["os.lstat"], id="control-an-attribute-of-a-module"),
    ],
)
def test_a_read_bound_to_a_name_in_a_class_body_is_held_there(
    body: str, reported: list[str]
) -> None:
    """A read a class body binds to a name is held where it is bound, since a call through the
    class's attribute is not followed, and a class body sees the names its module binds to a
    read (``taken = getattr(os, 'lstat')``, ``from os import lstat``)."""
    tree = ast.parse(
        f"import os\nfrom os import lstat\n\ntaken = getattr(os, 'lstat')\n\n\nclass C:\n{body}"
    )
    context = _helper_context(sources={"m.py": tree}, imports=decide_path_resolution.imported(tree))
    found = decide_path_scan.module_reads(context, tree)

    assert [call.call for call in found.raw.get("C", [])] == reported, (
        "the guard holds a read a class body binds to a name"
    )


@pytest.mark.parametrize(
    ("source", "reported"),
    [
        pytest.param(
            "class C:\n    import subprocess as sp\n    found = sp.run()\n",
            {"C": ["sp.run"]},
            id="a-module-a-class-body-imports",
        ),
        pytest.param(
            "import subprocess\n\n\nclass C:\n    held = (sp := subprocess)\n"
            + "    found = sp.run()\n",
            {"C": ["sp.run"]},
            id="a-module-a-class-body-binds-by-a-walrus",
        ),
        pytest.param(
            "class C:\n    from os import lstat as stat_of\n\n\n"
            + "def f(path):\n    return C.stat_of(path)\n",
            {"C": ["lstat as stat_of"]},
            id="a-read-a-class-body-imports",
        ),
        pytest.param(
            "class C:\n    from os import lstat\n    held = lstat\n",
            {"C": ["lstat", "lstat"]},
            id="a-read-a-class-body-imports-held-there",
        ),
        pytest.param(
            "class C:\n    from os import lstat as stat_of\n    found = stat_of(PATH)\n",
            {"C": ["lstat as stat_of", "stat_of"]},
            id="a-read-a-class-body-imports-called-there",
        ),
        pytest.param(
            "import os\n\n\nclass C:\n    held = getattr(os, 'lstat')\n    found = held(PATH)\n",
            {"C": ["getattr(os, 'lstat')", "held"]},
            id="a-read-a-class-body-takes-by-text-called-there",
        ),
        pytest.param(
            "def f(stat_of):\n    class C:\n        from os import lstat as stat_of\n"
            + "        held = stat_of\n    return C\n",
            {"f.<locals>.C": ["lstat as stat_of", "stat_of"]},
            id="a-name-a-class-body-binds-over-a-parameter-around-it",
        ),
        pytest.param(
            "class A:\n    from os import lstat\n\n    class B:\n        held = lstat\n",
            {"A": ["lstat"]},
            id="a-read-a-class-body-imports-is-none-of-a-class-in-it",
        ),
        pytest.param(
            "class C:\n    from os import lstat as stat_of\n"
            + "    start = staticmethod(lambda path: stat_of(path))\n",
            {"C": ["lstat as stat_of"]},
            id="a-read-a-class-body-imports-is-none-of-a-lambda-in-it",
        ),
        pytest.param(
            "class C:\n    from os import lstat as stat_of\n"
            + "    found = [stat_of(path) for path in paths]\n",
            {"C": ["lstat as stat_of"]},
            id="a-read-a-class-body-imports-is-none-of-a-comprehension-in-it",
        ),
        pytest.param(
            "import subprocess as sp\n\n\nclass C:\n    import json as sp\n"
            + "    found = [sp.run() for _ in items]\n",
            {"C": ["sp.run"]},
            id="a-list-comprehension-in-a-class-body-sees-the-modules-names",
        ),
        pytest.param(
            "import subprocess as sp\n\n\nclass C:\n    import json as sp\n"
            + "    found = {sp.run() for _ in items}\n",
            {"C": ["sp.run"]},
            id="a-set-comprehension-in-a-class-body-sees-the-modules-names",
        ),
        pytest.param(
            "import subprocess as sp\n\n\nclass C:\n    import json as sp\n"
            + "    found = {key: sp.run() for key in items}\n",
            {"C": ["sp.run"]},
            id="a-dict-comprehension-in-a-class-body-sees-the-modules-names",
        ),
        pytest.param(
            "import subprocess as sp\n\n\nclass A:\n    import json as sp\n\n"
            + "    class B:\n        found = sp.run()\n",
            {"A.B": ["sp.run"]},
            id="a-nested-class-body-sees-the-modules-names",
        ),
        pytest.param(
            "import json as sp\n\n\nclass C:\n    import subprocess as sp\n"
            + "    found = [item for item in sp.run()]\n",
            {"C": ["sp.run"]},
            id="control-a-comprehensions-first-iterable-sees-the-class-names",
        ),
        pytest.param(
            "import json as sp\n\n\nclass C:\n    import subprocess as sp\n"
            + "    start = staticmethod(lambda: sp.run())\n\n    def m(self):\n"
            + "        return sp.run()\n",
            {},
            id="control-a-lambda-or-a-method-in-a-class-body-sees-the-modules-names",
        ),
        pytest.param(
            "class C:\n    import subprocess as sp\n\n\nsp.run()\n",
            {},
            id="control-what-a-class-body-binds-stays-in-the-class",
        ),
    ],
)
def test_a_class_body_is_judged_by_what_it_binds(
    source: str, reported: dict[str, list[str]]
) -> None:
    """A class body runs where its ``class`` statement stands, in a namespace of its own: a use
    there sees what the body binds before it, by an import or a ``:=`` too, and a read it binds
    by an import is held there, as one it binds by ``=`` is. A lambda's body, a method's, a
    comprehension's parts but its first iterable and a nested class's body see the names of the
    module or the function around the outermost class instead, as Python gives them, and the
    code after the class none of the class's."""
    tree = ast.parse(source)
    context = _helper_context(sources={"m.py": tree}, imports=decide_path_resolution.imported(tree))
    found = decide_path_scan.module_reads(context, tree)

    assert {
        function: [call.call for call in calls] for function, calls in found.raw.items()
    } == reported, "the guard judges a class body by what it binds"


@pytest.mark.parametrize(
    ("top", "reported"),
    [
        pytest.param("x = lstat\n", {"<module>": ["lstat"]}, id="at-the-top"),
        pytest.param("if CHOICE:\n    x = lstat\n", {"<module>": ["lstat"]}, id="in-an-if"),
        pytest.param(
            "try:\n    x = lstat\nexcept ImportError:\n    pass\n",
            {"<module>": ["lstat"]},
            id="in-a-try",
        ),
    ],
)
def test_a_read_a_module_binds_at_its_top_to_a_name_is_held_there(
    top: str, reported: dict[str, list[str]]
) -> None:
    """A raw read a module binds at its top to another name, in any block there or none, is held
    where it is bound, as a function's alias holds it (``stat_of = lstat``); only a function of
    pivot so bound is followed through its alias instead (``decide_path_resolution.aliases``)."""
    tree = ast.parse(f"from os import lstat\n\n{top}")
    context = _helper_context(sources={"m.py": tree}, imports=decide_path_resolution.imported(tree))
    found = decide_path_scan.module_reads(context, tree)

    assert {
        function: [call.call for call in calls] for function, calls in found.raw.items()
    } == reported, "the guard holds a raw read where its module binds it at its top"


@pytest.mark.parametrize(
    ("body", "reported"),
    [
        pytest.param(
            "def f(queue: mp.Queue | None = None) -> mp.Process:\n"
            + "    held: mp.Queue = queue\n    return held\n",
            {},
            id="a-starter-class-named-in-annotations",
        ),
        pytest.param(
            "def f():\n    return mp.Process\n",
            {"f": ["mp.Process"]},
            id="a-starter-class-held-as-a-value",
        ),
        pytest.param(
            "class Model:\n    path: Annotated[str, AfterValidator(os.path.isfile)] = ''\n",
            {"Model": ["os.path.isfile"]},
            id="a-read-given-to-a-call-in-an-annotation",
        ),
        pytest.param(
            "X: (held := os.lstat) = None\n",
            {"<module>": ["os.lstat"]},
            id="a-read-bound-in-place-in-an-annotation",
        ),
        pytest.param(
            "def f(path: Annotated[str, AfterValidator(os.path.isfile)]) -> None:\n    pass\n",
            {"f": ["os.path.isfile"]},
            id="a-read-given-to-a-call-in-a-parameters-annotation",
        ),
        pytest.param(
            "def f() -> Annotated[str, AfterValidator(os.path.isfile)]:\n    pass\n",
            {"f": ["os.path.isfile"]},
            id="a-read-given-to-a-call-in-a-return-annotation",
        ),
        pytest.param(
            "def f():\n    path: Annotated[str, AfterValidator(os.path.isfile)] = ''\n"
            + "    return path\n",
            {},
            id="a-read-given-to-a-call-in-a-local-variables-annotation",
        ),
        pytest.param(
            "from multiprocessing import Queue\n\n\n"
            + "def f(queue: Queue[int]) -> Queue[int]:\n    return queue\n",
            {},
            id="a-starter-class-imported-by-name-in-a-signature",
        ),
    ],
)
def test_an_annotation_holds_a_read_only_where_python_evaluates_it(
    body: str, reported: dict[str, list[str]]
) -> None:
    """Python evaluates the annotations at a module's or a class's top and those of a function's
    parameters and return (as the ``def`` runs, or as code that reads ``__annotations__`` does),
    and never a local variable's, which it stores nowhere. A starter class its module lists by
    name (``multiprocessing.Process``) held as a value is a read, but named in an evaluated
    annotation that only names a type it is none (``engine.worker_pool.WorkerPool``'s
    ``_output_queue: mp.Queue[OutputMessage] | None``); a call or a ``:=`` in one runs, and what
    it holds is held as anywhere (a validator given ``os.path.isfile`` in an ``Annotated``)."""
    tree = ast.parse(f"import multiprocessing as mp\nimport os\n\n\n{body}")
    context = _helper_context(sources={"m.py": tree}, imports=decide_path_resolution.imported(tree))
    found = decide_path_scan.module_reads(context, tree)

    assert {
        function: [call.call for call in calls] for function, calls in found.raw.items()
    } == reported, "the guard reads an annotation only where Python evaluates it, past type names"


@pytest.mark.parametrize(
    ("top", "call", "reported"),
    [
        pytest.param(
            "_OWN = {'zipimporter._get_files': zipimport.zipimporter._get_files}\n",
            "_OWN['zipimporter._get_files'](archive)",
            ["_OWN['zipimporter._get_files']"],
            id="a-read-taken-from-a-dict-its-module-builds",
        ),
        pytest.param(
            "_OWN: dict[str, object] = {name: name for name in NAMES}\n",
            "_OWN.get('zipimporter._get_files')(archive)",
            ["_OWN.get('zipimporter._get_files')"],
            id="a-read-taken-by-get-from-a-comprehension-its-module-builds",
        ),
        pytest.param(
            "if True:\n    _OWN = {}\n",
            "_OWN['zipimporter._get_files'](archive)",
            ["_OWN['zipimporter._get_files']"],
            id="a-read-taken-from-a-dict-its-module-builds-in-a-block",
        ),
        pytest.param(
            "_OWN = {'_get_data': zipimport._get_data}\n",
            "_OWN['_get_data'](archive, toc_entry)",
            ["_OWN['_get_data']"],
            id="a-member-reader-taken-from-a-dict-its-module-builds",
        ),
        pytest.param(
            "_OWN = {'_read_directory': zipimport._read_directory}\n",
            "_OWN['_read_directory'](archive)",
            ["_OWN['_read_directory']"],
            id="a-directory-reader-taken-from-a-dict-its-module-builds",
        ),
        pytest.param(
            "_OWN = {'zipimporter.get_resource_reader': "
            + "zipimport.zipimporter.get_resource_reader}\n",
            "_OWN['zipimporter.get_resource_reader'](loader, fullname)",
            ["_OWN['zipimporter.get_resource_reader']"],
            id="a-resource-reader-taken-from-a-dict-its-module-builds",
        ),
        pytest.param(
            "_OWN = {}\n",
            "_OWN['zipimporter.get_filename'](archive)",
            [],
            id="control-an-item-of-a-dict-its-module-builds-that-names-no-read",
        ),
    ],
)
def test_a_read_taken_from_a_mapping_its_module_builds_is_a_read(
    top: str, call: str, reported: list[str]
) -> None:
    """A function its module keeps in a mapping it builds at its top (``restored_archive._OWN``)
    and takes out by a key as text is what the key's last dotted part names: a read where that
    names one (``_OWN['zipimporter._get_files'](archive)``, zipimport's own reader of an
    archive's file table, as ``zipimporter._get_files(archive)`` is)."""
    tree = ast.parse(f"import zipimport\n\n{top}\n\ndef f(archive):\n    return {call}\n")
    context = _helper_context(sources={"m.py": tree}, imports=decide_path_resolution.imported(tree))
    found = decide_path_scan.module_reads(context, tree)

    assert [read.call for read in found.raw.get("f", [])] == reported, (
        "the guard reads a function its module keeps in a mapping by the key it is taken by"
    )


@pytest.mark.parametrize(
    ("body", "reported"),
    [
        pytest.param(
            "    own = _OWN['_get_data']\n"
            + "    def reader(archive, entry):\n        return own(archive, entry)\n"
            + "    return reader\n",
            {"outer.<locals>.reader": ["own"]},
            id="a-member-reader-in-an-enclosing-function",
        ),
        pytest.param(
            "    own = _OWN['_get_data']\n"
            + "    def wrapped():\n        def reader(archive, entry):\n"
            + "            return own(archive, entry)\n        return reader\n"
            + "    return wrapped\n",
            {"outer.<locals>.wrapped.<locals>.reader": ["own"]},
            id="a-member-reader-two-functions-out",
        ),
        pytest.param(
            "    own = _OWN['_get_data']\n"
            + "    def reader(archives):\n        held = [None for own in archives]\n"
            + "        return map(own, archives)\n    return reader\n",
            {"outer.<locals>.reader": ["own"]},
            id="a-member-reader-held-as-a-value-past-a-comprehensions-own-variable",
        ),
        pytest.param(
            "    own = _OWN['_get_data']\n"
            + "    def reader(own, archive, entry):\n        return own(archive, entry)\n"
            + "    return reader\n",
            {},
            id="control-a-parameter-hides-the-enclosing-reader",
        ),
        pytest.param(
            "    own = _OWN['_get_data']\n"
            + "    def reader(archive, entry):\n        own = supplied\n"
            + "        return own(archive, entry)\n    return reader\n",
            {},
            id="control-a-local-binding-hides-the-enclosing-reader",
        ),
        pytest.param(
            "    own = _OWN['_get_data']\n"
            + "    def reader(archives, entry):\n"
            + "        return [own(archive, entry) for own, archive in archives]\n"
            + "    return reader\n",
            {},
            id="control-a-comprehensions-own-variable-hides-the-enclosing-reader",
        ),
        pytest.param(
            "    own = _OWN['_get_data']\n"
            + "    def reader(archives):\n"
            + "        return [map(own, held) for own, held in archives]\n"
            + "    return reader\n",
            {},
            id="control-a-comprehensions-own-variable-held-as-a-value-hides-the-enclosing-reader",
        ),
        pytest.param(
            "    def first():\n        own = _OWN['_get_data']\n"
            + "    def reader(archive, entry):\n        return own(archive, entry)\n"
            + "    return reader\n",
            {},
            id="control-a-siblings-reader-is-not-in-scope",
        ),
    ],
)
def test_an_archive_reader_alias_is_followed_from_its_enclosing_function(
    body: str, reported: dict[str, list[str]]
) -> None:
    """A nested archive reader calls a callable the enclosing function took from its module's
    table, or holds it as a value, past a comprehension of its own that binds the name; but its
    own parameter or binding hides that callable, and inside a comprehension so does the
    comprehension's loop variable."""
    tree = ast.parse(f"_OWN = {{}}\n\n\ndef outer():\n{body}")
    context = _helper_context(sources={"m.py": tree})
    found = decide_path_scan.module_reads(context, tree)

    assert {
        function: [call.call for call in calls] for function, calls in found.raw.items()
    } == reported, "a nested archive reader retains its enclosing callable alias"


@pytest.mark.parametrize(
    ("source", "reported"),
    [
        pytest.param(
            "import sys\n\n\ndef outer(entry):\n    for hook in sys.path_hooks:\n"
            + "        def made():\n            return hook(entry)\n        return made\n",
            {"outer.<locals>.made": ["hook"]},
            id="an-enclosing-functions-path-hook",
        ),
        pytest.param(
            "import sys\n\nfor hook in sys.path_hooks:\n    hook(ENTRY)\n",
            {"<module>": ["hook"]},
            id="a-path-hook-bound-and-called-at-the-modules-top",
        ),
        pytest.param(
            "import sys\n\nfor hook in sys.path_hooks:\n    pass\n\n\n"
            + "def f(entry):\n    return hook(entry)\n",
            {"f": ["hook"]},
            id="a-path-hook-the-modules-top-binds-called-in-a-function",
        ),
        pytest.param(
            "import sys\n\n\nclass C:\n    for hook in sys.path_hooks:\n"
            + "        found = hook(ENTRY)\n",
            {"C": ["hook"]},
            id="a-path-hook-a-class-body-binds",
        ),
        pytest.param(
            "import sys\n\n\nclass C:\n    found = [hook(ENTRY) for hook in sys.path_hooks]\n",
            {"C": ["hook"]},
            id="a-path-hook-a-comprehension-in-a-class-body-binds",
        ),
        pytest.param(
            "import sys\n\n\ndef outer(entry, other):\n    for hook in sys.path_hooks:\n"
            + "        def made():\n            names = [hook for hook in other]\n"
            + "            return hook(entry)\n        return made\n",
            {"outer.<locals>.made": ["hook"]},
            id="an-enclosing-functions-path-hook-past-a-comprehensions-own-variable",
        ),
        pytest.param(
            "import sys\n\n\ndef outer(entry, other):\n    for hook in sys.path_hooks:\n"
            + "        def made():\n            return [hook(entry) for hook in other]\n"
            + "        return made\n",
            {},
            id="control-a-comprehensions-own-variable-hides-an-enclosing-functions-path-hook",
        ),
        pytest.param(
            "import sys\n\n\ndef outer(entry, other):\n    for hook in sys.path_hooks:\n"
            + "        def made():\n            return list(hook(entry) for hook in other)\n"
            + "        return made\n",
            {},
            id="control-a-generator-expressions-own-variable-hides-an-enclosing-functions-hook",
        ),
        pytest.param(
            "import sys\n\n\ndef outer(entry, other):\n    for hook in sys.path_hooks:\n"
            + "        pass\n    return {hook(entry) for hook in other}\n",
            {},
            id="control-a-comprehensions-own-variable-hides-the-functions-path-hook",
        ),
        pytest.param(
            "import sys\n\n\ndef outer(entry):\n    for hook in sys.path_hooks:\n"
            + "        return [hook for hook in hook(entry)]\n",
            {"outer": ["hook"]},
            id="a-comprehensions-first-iterable-sees-the-functions-path-hook",
        ),
        pytest.param(
            "import sys\n\n\ndef f(entry, hook):\n"
            + "    return {hook: hook(entry) for hook in sys.path_hooks}\n",
            {"f": ["hook"]},
            id="a-path-hook-a-comprehension-binds-past-a-parameter-of-its-name",
        ),
        pytest.param(
            "import sys\n\n\ndef f(entry, other):\n    h = other\n"
            + "    found = [h is None for h in sys.path_hooks]\n    return h(entry)\n",
            {},
            id="control-a-comprehensions-path-hook-holds-only-inside-it",
        ),
        pytest.param(
            "import sys\n\nfound = [hook is None for hook in sys.path_hooks]\nhook(ENTRY)\n",
            {},
            id="control-a-comprehensions-path-hook-at-the-modules-top-holds-only-inside-it",
        ),
        pytest.param(
            "import sys\n\n\ndef outer(entry, other):\n    for hook in sys.path_hooks:\n"
            + "        return (lambda hook: hook(entry))(other)\n",
            {},
            id="control-a-lambdas-parameter-hides-the-functions-path-hook",
        ),
        pytest.param(
            "import sys\n\n\ndef outer(entry):\n    for hook in sys.path_hooks:\n"
            + "        def made(hook):\n            return hook(entry)\n        return made\n",
            {},
            id="control-a-parameter-hides-an-enclosing-functions-path-hook",
        ),
        pytest.param(
            "import sys\n\n\ndef outer(entry):\n    for hook in sys.path_hooks:\n"
            + "        return hook(entry)\n",
            {"outer": ["hook"]},
            id="control-a-functions-own-path-hook",
        ),
    ],
)
def test_a_path_hook_is_followed_wherever_its_name_is_seen(
    source: str, reported: dict[str, list[str]]
) -> None:
    """A name bound to an element of ``sys.path_hooks``, by a function's, a class body's or the
    module's top's loop, is a path hook, each call of which makes a search path entry's finder as
    the disk stands, where that code calls it and where a function in it does, unless a
    parameter or a binding of that function hides it, or a lambda's parameter of that name in
    the lambda's body. A comprehension's loop variable is its own in each part but its first
    iterable: a path hook there, and there alone, where the comprehension binds it to one, and
    otherwise no path hook of the code around."""
    tree = ast.parse(source)
    context = _helper_context(sources={"m.py": tree}, imports=decide_path_resolution.imported(tree))
    found = decide_path_scan.module_reads(context, tree)

    assert {
        function: [call.call for call in calls] for function, calls in found.raw.items()
    } == reported, "the guard follows a path hook wherever its name is seen"


@pytest.mark.parametrize(
    ("where", "returns", "expected"),
    [
        pytest.param("run", False, (list[str](), ["os.chmod"]), id="in-the-runs-branch"),
        pytest.param("other", False, (["os.chmod"], list[str]()), id="in-the-other-branch"),
        pytest.param(
            "after",
            True,
            (list[str](), ["os.chmod"]),
            id="after-a-switch-whose-other-branch-returns",
        ),
    ],
)
def test_a_write_is_a_foreseen_write_point_only_where_a_write_switch_gives_it_to_the_run(
    writes: dict[str, Writes],
    write_contexts: dict[str, WriteContext],
    where: Literal["run", "other", "after"],
    returns: bool,
    expected: tuple[list[str], list[str]],
) -> None:
    """A write added to a function in the run's branch of a write switch, or after a switch whose
    other branch ends in ``return`` or ``raise``, is a foreseen write point; one added to the
    other branch is not, and the guard names it."""
    module, function, index = _helper_switch(writes, returns=returns)
    changed = _helper_with_switched_write(
        write_contexts[module], function, index, where, "os.chmod(path, 0o644)"
    )

    before = writes[module]
    assert (
        _helper_added(before.raw.get(function, []), changed.raw.get(function, [])),
        _helper_added(before.foreseen.get(function, []), changed.foreseen.get(function, [])),
    ) == expected, (
        f"an os.chmod {where} the write switch of {module}: {function} is foreseen only where "
        + "the run alone reaches it"
    )


def test_a_stale_write_outside_entry_fails_the_guard(
    reads: dict[str, Reads],
    writes: dict[str, Writes],
    write_contexts: dict[str, WriteContext],
) -> None:
    """A write outside entry for a function the module does not define, and one for a function
    that makes no write: the guard names both."""
    module, function = _helper_deciding_function(reads, writes, write_contexts)
    outside = {listed: dict(entries) for listed, entries in WRITES_OUTSIDE.items()}
    outside.setdefault(module, {})[function] = RUN_ONLY
    outside[module]["_no_such_function"] = RUN_ONLY

    before = _helper_stale(writes, WRITES_OUTSIDE)
    after = _helper_stale(writes, outside)

    assert {key: after[key] for key in after.keys() - before.keys()} == {
        (module, function): _NO_WRITE,
        (module, "_no_such_function"): "no such function",
    }, "the guard names each write outside entry that no longer fits"


def test_a_run_only_function_is_called_only_where_the_run_alone_reaches(
    writes: dict[str, Writes],
) -> None:
    """Each call, outside the run's branch of a write switch, of a function ``WRITES_OUTSIDE``
    lists ``RUN_ONLY`` is made by a function listed ``RUN_ONLY`` itself or ``TURNED_OFF`` (which
    withholds what the call needs in a prediction): no prediction reaches a run-only function, so
    the exemption of its reads holds."""
    run_only = {
        (module, function)
        for module, entries in WRITES_OUTSIDE.items()
        for function, reason in entries.items()
        if reason == RUN_ONLY
    }
    misplaced = {
        (module, function): [f"line {call.line}: {call.call}" for call in calls]
        for module in MODULES
        for function, made in writes[module].raw.items()
        if WRITES_OUTSIDE.get(module, {}).get(function) not in {RUN_ONLY, TURNED_OFF}
        and (calls := [call for call in made if call.helper in run_only])
    }

    assert misplaced == {}, (
        "call these run-only functions only in the run's branch, or list the caller RUN_ONLY or "
        + f"TURNED_OFF where that holds: {_helper_lines(misplaced)}"
    )


def _helper_run_writes_made(found: Mapping[str, Writes]) -> dict[tuple[str, str], list[str]]:
    """Each making of the run's writes (a write ``Call.disk`` marks: ``settle.RunWrites(...)``)
    outside the run's branch of a write switch, by module and function, in a function
    ``WRITES_OUTSIDE`` does not list ``RUN_ONLY``."""
    return {
        (module, function): [call.call for call in made]
        for module, writes_of in found.items()
        for function, calls in writes_of.raw.items()
        if WRITES_OUTSIDE.get(module, {}).get(function) != RUN_ONLY
        and (made := [call for call in calls if call.disk])
    }


def test_the_runs_writes_are_made_only_where_no_prediction_reaches(
    writes: dict[str, Writes],
) -> None:
    """Each making of the run's writes (``settle.RunWrites(...)``), whose holder makes each write
    in a run's branch (``settle.StepWrites``), is in a function ``WRITES_OUTSIDE`` lists
    ``RUN_ONLY`` (``settle.settle_stage``), or in the run's branch of a write switch: a
    prediction's step gets no ``RunWrites``, so the branches the switch gives the run stay the
    run's."""
    misplaced = _helper_run_writes_made(writes)

    assert misplaced == {}, (
        "make the run's writes only in a function no prediction calls, listed RUN_ONLY: "
        + _helper_lines(misplaced)
    )


def test_no_foresight_parameter_defaults_to_none(
    reads: dict[str, Reads], read_contexts: dict[str, ReadContext]
) -> None:
    """No function of ``MODULES`` takes a foresight, or what the run's downloads publish, with a
    None default (``decide_path_scan.foresight_defaults``), and no class of them declares a field
    of either with a default that can be None (``decide_path_scan.foresight_fields``): each
    caller, or each maker of the record, gives the state, the run's None included, where it calls
    or makes it, and a None a prediction gives is a read where it is given."""
    definitions = read_contexts[MODULES[0]].resolution.definitions
    defaults = {
        (module, function): [f"{name}=None" for name, _ in found]
        for module in MODULES
        for function, node in reads[module].functions.items()
        if (found := decide_path_scan.foresight_defaults(node))
    } | {
        (module, record): [f"{name}={ast.unparse(default)}" for name, default in found]
        for (module, record), node in definitions.items()
        if module in MODULES
        and isinstance(node, ast.ClassDef)
        and (found := decide_path_scan.foresight_fields(node))
    }

    assert defaults == {}, (
        "give these foresight parameters and fields no default, so each caller and maker gives "
        + f"one: {_helper_lines(defaults)}"
    )


@pytest.mark.parametrize(
    ("given", "added"),
    [
        pytest.param("foresight=None", ["_WalkInputs"], id="the-plans-walk-given-no-foresight"),
        pytest.param("foresight=plan.foresight", [], id="the-plans-walk-given-its-foresight"),
    ],
)
def test_a_record_made_with_no_foresight_for_a_prediction_fails_the_guard(
    reads: dict[str, Reads], read_contexts: dict[str, ReadContext], given: str, added: list[str]
) -> None:
    """A prediction's walk whose inputs (``status._WalkInputs``, a ``NamedTuple``) are made with
    None for their foresight field reads as the run where it reads through that field: the guard
    names the making (``walk_plan``); made with the plan's foresight, as it is, it names none."""
    tree = _helper_mutated("status.py", "walk_plan", [("foresight=plan.foresight", given)])
    found = decide_path_scan.module_reads(read_contexts["status.py"], tree)

    assert (
        _helper_added(reads["status.py"].raw.get("walk_plan", []), found.raw.get("walk_plan", []))
        == added
    ), "a record made with no foresight for a prediction is a read where it is made"


def test_a_predictions_step_given_the_runs_writes_fails_the_guard(
    write_contexts: dict[str, WriteContext],
) -> None:
    """A prediction's settle (``settle.foresee_stage``, ``TURNED_OFF``) that gives its step the
    run's writes, which turns each run's branch of the step's writes on in the prediction: the
    guard names it with the making."""
    tree = _helper_mutated(
        "executor/settle.py",
        "foresee_stage",
        [
            (
                "StepWrites(run=None, published=foresight.published, foresight=foresight)",
                "StepWrites(run=RunWrites(cache_dir=None, project_root=None, "
                + "project_state_dir=None, run_id=None, stop=None, on_lock_status=None), "
                + "published=foresight.published, foresight=foresight)",
            )
        ],
    )
    found = decide_path_scan.module_writes(write_contexts["executor/settle.py"], tree)

    assert _helper_run_writes_made({"executor/settle.py": found}) == {
        ("executor/settle.py", "foresee_stage"): ["RunWrites"]
    }, "the run's writes made in a prediction's settle fail the guard there"


@pytest.mark.parametrize(
    ("caller", "raw"),
    [
        pytest.param("def f(d):\n    return RunWrites(d)\n", [("RunWrites", True)], id="made"),
        pytest.param(
            "def f(d):\n    return held(d)\n",
            [("held", True)],
            id="returned-by-a-function-annotated-with-it",
        ),
        pytest.param(
            "def f(d, foresee: ForeseenStores | None):\n"
            + "    if foresee is None:\n        return RunWrites(d)\n    return None\n",
            [],
            id="made-in-the-runs-branch",
        ),
        pytest.param("def f(d):\n    return Other(d)\n", [], id="another-record-made"),
        pytest.param(
            "def f(d):\n    return RunWrites._make([d])\n",
            [("RunWrites._make", True)],
            id="made-from-an-iterable",
        ),
        pytest.param(
            "def f(run: RunWrites, d):\n    return run._replace(cache_dir=d)\n",
            [("run._replace", True)],
            id="made-from-another",
        ),
        pytest.param(
            "def f(other: Other, d):\n    return other._replace(cache_dir=d)\n",
            [],
            id="another-record-made-from-another",
        ),
    ],
)
def test_a_making_of_the_runs_writes_is_a_write(caller: str, raw: list[tuple[str, bool]]) -> None:
    """A call that makes the run's writes (``RunWrites``, ``RunWrites._make``, ``_replace`` of
    an instance), or gets them from a function whose return annotation names them, is a write the
    scan marks (``Call.disk``), but in the run's branch of a write switch; another record made is
    none."""
    tree = ast.parse(
        "class RunWrites(NamedTuple):\n    cache_dir: str\n\n\n"
        + "class Other(NamedTuple):\n    cache_dir: str\n\n\n"
        + "def held(d) -> RunWrites:\n    return RunWrites(d)\n\n\n"
        + caller
    )
    found = decide_path_scan.module_writes(_helper_write_context(tree), tree)

    assert [(call.call, call.disk) for call in found.raw.get("f", [])] == raw, (
        "the run's writes made are a write"
    )


@pytest.mark.parametrize(
    ("module", "function", "statements", "added"),
    [
        pytest.param(
            "explain.py",
            "dependency_hashes",
            "locks = {0: lock.StageLock('s', d)}\nlocks[0].read(foresee=None)",
            ["locks[0].read"],
            id="a-receiver-of-no-annotated-type",
        ),
        pytest.param(
            "explain.py",
            "dependency_hashes",
            "nothing = None\nlock.StageLock('s', d).read(foresee=nothing)",
            ["lock.StageLock('s', d).read"],
            id="none-through-a-variable",
        ),
        pytest.param(
            "explain.py",
            "dependency_hashes",
            "lock.StageLock('s', d).read(foresee=None if d else d)",
            ["lock.StageLock('s', d).read"],
            id="RC-none-chosen-by-a-conditional",
        ),
    ],
)
def test_a_none_foresight_by_an_untraced_route_fails_the_read_guard(
    reads: dict[str, Reads],
    read_contexts: dict[str, ReadContext],
    module: str,
    function: str,
    statements: str,
    added: list[str],
) -> None:
    """A required foresight given None through a variable bound to None, by a conditional that can
    choose None, or by keyword to a method whose receiver's class the scan cannot tell: the guard
    names the function."""
    found = decide_path_scan.module_reads(
        read_contexts[module], _helper_with_call(module, function, statements)
    )

    assert (
        _helper_added(reads[module].raw.get(function, []), found.raw.get(function, [])) == added
    ), f"the guard names {module}: {function} with {added}"


def test_a_module_constant_holding_the_disk_fails_the_read_guard_where_it_is_used(
    reads: dict[str, Reads], read_contexts: dict[str, ReadContext]
) -> None:
    """A module-level name bound to ``DISK``, used as the view in a decide-path function, is a
    read of the disk at that use."""
    tree = _helper_with_call("explain.py", "dependency_hashes", "listing.read(view=_RUN_VIEW)")
    tree.body.insert(0, ast.parse("_RUN_VIEW = disk.DISK").body[0])
    found = decide_path_scan.module_reads(read_contexts["explain.py"], tree)

    assert _helper_added(
        reads["explain.py"].raw.get("dependency_hashes", []),
        found.raw.get("dependency_hashes", []),
    ) == ["_RUN_VIEW"], "a module constant that holds the disk is a read where it is used"


@pytest.mark.parametrize(
    ("module", "function", "write", "added"),
    [
        pytest.param(
            "engine/graph.py",
            "validate_dependency_sources",
            "store.remove_outputs([])",
            ["store.remove_outputs"],
            id="a-run-only-method-of-a-parameter",
        ),
        pytest.param(
            "explain.py",
            "dependency_hashes",
            "lock.StageLock('s', d).write(x)",
            ["lock.StageLock('s', d).write"],
            id="a-run-only-method-of-an-instance-made",
        ),
        pytest.param(
            "decision_inputs.py",
            "Observer.restart_refusal",
            "self.store.remove_outputs([])",
            ["self.store.remove_outputs"],
            id="WA-a-run-only-method-of-an-attribute",
        ),
        pytest.param(
            "explain.py",
            "dependency_hashes",
            "locks = {0: lock.StageLock('s', d)}\nlocks[0].write(x)",
            ["locks[0].write"],
            id="WC-a-run-only-method-of-a-container-element",
        ),
        pytest.param(
            "explain.py",
            "dependency_hashes",
            "invalidate = getattr(importlib, 'invalidate_caches')\ninvalidate()",
            ["invalidate"],
            id="the-import-caches-dropped-through-getattr",
        ),
        pytest.param(
            "explain.py",
            "dependency_hashes",
            "locks = {n: lock.StageLock(n, d) for n in names}\nlocks[0].write(x)",
            ["locks[0].write"],
            id="a-run-only-method-of-a-comprehension-element",
        ),
        pytest.param(
            "explain.py",
            "dependency_hashes",
            "for held in [lock.StageLock('s', d)]:\n    held.write(x)",
            ["held.write"],
            id="a-run-only-method-of-a-loop-target",
        ),
        pytest.param(
            "storage/store.py",
            "WorkspaceStore.hash_artifact",
            "savers = {n: loaders.Text() for n in names}\nsavers[0].save(x, p)",
            ["savers[0].save"],
            id="a-write-helper-no-entry-lists-of-a-comprehension-element",
        ),
        pytest.param(
            "storage/store.py",
            "WorkspaceStore.hash_artifact",
            "for held in [loaders.Text()]:\n    held.save(x, p)",
            ["held.save"],
            id="a-write-helper-no-entry-lists-of-a-loop-target",
        ),
        pytest.param(
            "explain.py",
            "dependency_hashes",
            "held = locks_of(d)\nheld.write(x)",
            ["held.write"],
            id="a-run-only-write-on-a-receiver-of-no-class-the-scan-can-tell",
        ),
    ],
)
def test_a_run_only_method_called_through_an_instance_fails_the_write_guard(
    writes: dict[str, Writes],
    write_contexts: dict[str, WriteContext],
    module: str,
    function: str,
    write: str,
    added: list[str],
) -> None:
    """A ``RUN_ONLY`` method called, in a decide-path function, through an instance whose class
    the scan can tell (a parameter, an instance made, an attribute of ``self``, an element of a
    literal container or a comprehension, the target of a loop over one), on a receiver of no
    class it can tell by the method's name (``write``), or a write called through a name
    ``getattr`` binds: the write guard names the function with that call. ``write`` is found
    by its name too, so a write helper no entry lists (``loaders.Text.save``), whose name no
    fallback holds, is the case that only the class of an element of a comprehension or of a
    loop's target finds."""
    found = decide_path_scan.module_writes(
        write_contexts[module], _helper_with_call(module, function, write)
    )

    assert (
        _helper_added(writes[module].raw.get(function, []), found.raw.get(function, [])) == added
    ), f"the write guard names {module}: {function} with {added}"


def _helper_mutated(module: str, function: str, changes: Iterable[tuple[str, str]]) -> ast.Module:
    """``module``, parsed from pivot's source, with each ``(before, after)`` of ``changes`` made
    at the first place ``function``'s source, as ``ast.unparse`` writes it, holds ``before``.

    A ``before`` the function no longer holds means the code the case mutates has changed: the
    case stops with that, apart from any finding of the guard, so its text is written again for
    the code there; a second place that holds it changes nothing."""
    tree = decide_path_resolution.parse(module)
    node = _helper_function(tree, function)
    text = ast.unparse(node)
    for before, after in changes:
        if before not in text:
            pytest.fail(
                f"the mutation's anchor {before!r} is gone from {module}: {function}; write the "
                + "case again for the code there",
                pytrace=False,
            )
        text = text.replace(before, after, 1)
    mutated = ast.parse(text).body[0]
    assert isinstance(mutated, ast.FunctionDef | ast.AsyncFunctionDef)
    node.args = mutated.args
    node.body = mutated.body
    return tree


@pytest.mark.parametrize(
    ("module", "function", "changes"),
    [
        pytest.param(
            "storage/cache.py",
            "_sweep_lock_free",
            [("view.untouched(lock_path)", "True")],
            id="the-sweep-opens-the-lock-wherever-the-run-touched-it",
        ),
        pytest.param(
            "storage/artifact_lock.py",
            "exclusive_try",
            [("os.O_RDWR | os.O_NONBLOCK", "os.O_RDWR | os.O_NONBLOCK | os.O_CREAT")],
            id="the-lock-probe-makes-the-lock-it-tries",
        ),
        pytest.param(
            "storage/cache.py",
            "_checkout_problem",
            [
                (
                    "if checkout.held else None",
                    "if checkout.held and os.path.lexists(get_cache_path(cache_dir, key)) else None",
                )
            ],
            id="a-disk-only-presence-test-of-a-cache-object",
        ),
        pytest.param(
            "storage/cache.py",
            "Published.holds",
            [("content_hash in self.objects and ", "")],
            id="presence-without-what-the-downloads-publish",
        ),
        pytest.param(
            "storage/cache.py",
            "Published.file_bytes",
            [
                (
                    "    if key in self.listings:\n        return listing.encode(self.listings[key])\n",
                    "",
                )
            ],
            id="bytes-without-the-listings-a-lock-read-stores",
        ),
        pytest.param(
            "storage/ownership.py",
            "_current_hash",
            [
                (
                    "    if (restored := view.restored(path)) is not None:\n"
                    + "        record = restored.file()\n"
                    + "        return None if record is None else record['hash']\n",
                    "",
                ),
                (
                    "cache.hash_file_record(path, published=published, view=view)['hash']",
                    "cache.hash_file(path)[0]",
                ),
            ],
            id="a-restored-path-hashed-on-the-disk",
        ),
        pytest.param(
            "storage/workspace.py",
            "Foreseen._listed",
            [
                (
                    "restored = self._restored_at(form) if self._restores else None",
                    "restored = None",
                )
            ],
            id="a-restored-directory-walked-on-the-disk",
        ),
    ],
)
def test_a_listed_read_that_loses_its_check_fails_the_guard(
    reads: dict[str, Reads],
    read_contexts: dict[str, ReadContext],
    view_classes: frozenset[tuple[str, str]],
    module: str,
    function: str,
    changes: list[tuple[str, str]],
) -> None:
    """A listed function's view or download-model check dropped before a read, or a raw read
    added beside it, fails the read guard there. A new call is unlisted; a missing check leaves
    the function short of ``CHECKS``."""
    found = decide_path_scan.module_reads(
        read_contexts[module], _helper_mutated(module, function, changes)
    )

    before = _helper_read_findings({module: reads[module]}, view_classes)
    after = _helper_read_findings({module: found}, view_classes)

    assert {key for key in after if after[key] != before.get(key)} == {(module, function)}, (
        f"the mutation of {module}: {function} fails the guard there alone"
    )


@pytest.mark.parametrize(
    ("module", "function", "changes", "findings"),
    [
        pytest.param(
            "fingerprint.py",
            "_resolved_text",
            [("view.realpath(filename)", "os.path.realpath(filename)")],
            ["unlisted: os.path.realpath(filename)"],
            id="a-code-file-resolved-on-the-disk",
        ),
        pytest.param(
            "fingerprint.py",
            "_part_spec",
            [
                (
                    "spec = view_finder.path_spec(name, path, foresee, observe=observe)",
                    "spec = importlib.machinery.PathFinder.find_spec(name, path)",
                )
            ],
            ["unlisted: importlib.machinery.PathFinder.find_spec(name, path)"],
            id="a-module-located-by-name-on-the-disk",
        ),
        pytest.param(
            "fingerprint.py",
            "_by_name_origins",
            [
                (
                    "origin = loaded_source.worker_origin(name)",
                    "origin = loaded_source.find_worker_spec(name, None).origin",
                )
            ],
            ["unlisted: loaded_source.find_worker_spec(name, None)"],
            id="a-manifest-cache-hit-checked-on-the-disk",
        ),
        pytest.param(
            "fingerprint.py",
            "_source_digest",
            [
                (
                    "found = located(('digest', file))",
                    "found = xxhash.xxh64(open(file, 'rb').read()).hexdigest()",
                )
            ],
            ["unlisted: open(file, 'rb')"],
            id="an-unloaded-file-digested-on-the-disk",
        ),
        pytest.param(
            "loaded_source.py",
            "check_worker_imports",
            [
                (
                    "view_finder.overlay_records(foresee, scratch)",
                    "view_finder.overlay_records(None, scratch)",
                )
            ],
            ["unlisted: view_finder.overlay_records(None, scratch)"],
            id="the-confirming-interpreter-given-none-of-the-changes-the-view-records",
        ),
    ],
)
def test_a_fingerprint_read_taken_back_to_the_disk_fails_the_guard(
    reads: dict[str, Reads],
    read_contexts: dict[str, ReadContext],
    view_classes: frozenset[tuple[str, str]],
    module: str,
    function: str,
    changes: list[tuple[str, str]],
    findings: list[str],
) -> None:
    """Each workspace read a fingerprint makes through the stage's view, made on the disk again
    as before it went through the view, fails the read guard at that function: a code file's
    resolution (``_resolved_text``), a module located by name (``_part_spec``), where a
    manifest-cache hit finds a module named by name (``_by_name_origins``, asked with no
    foresight), the digest of a file this process did not load (``_source_digest``), and the
    confirming interpreter, which reads the disk where no record covers a path, given none of
    the changes the stage's view records (``check_worker_imports``' ``overlay_records`` of no
    foresight)."""
    found = decide_path_scan.module_reads(
        read_contexts[module], _helper_mutated(module, function, changes)
    )

    before = _helper_read_findings({module: reads[module]}, view_classes)
    after = _helper_read_findings({module: found}, view_classes)

    assert {key: after[key] for key in after if after[key] != before.get(key)} == {
        (module, function): findings
    }, f"{module}: {function} taken back to the disk fails the guard there alone"


@pytest.mark.parametrize(
    ("module", "function", "changes", "findings"),
    [
        pytest.param(
            "storage/cache.py",
            "_checkout_problem",
            [("    cached_isexec = ", "    os.stat(checkout.link)\n    cached_isexec = ")],
            ["unlisted: os.stat(checkout.link)"],
            id="a-workspace-path-read-by-a-listed-callee",
        ),
        pytest.param(
            "storage/cache.py",
            "_checkout_problem",
            [
                (
                    "if checkout.held else None",
                    "if checkout.held and os.stat(get_cache_path(cache_dir, key)) else None",
                )
            ],
            ["unlisted: os.stat(get_cache_path(cache_dir, key))"],
            id="a-disk-only-presence-test-by-a-listed-callee",
        ),
        pytest.param(
            "view_finder.py",
            "ViewBackend.read_bytes",
            [("restored = self._restored(path)", "restored = None")],
            [
                "asks ('self.foresee.published.file_bytes',), where CHECKS gives "
                + "('self._restored', 'self.foresee.published.file_bytes')"
            ],
            id="the-disks-bytes-read-for-a-file-the-run-restores",
        ),
        pytest.param(
            "fingerprint.py",
            "_part_spec",
            [
                (
                    "    loaded = sys.modules.get(name)\n",
                    "    origin = functools.cache(import_origin.of_module)(name)\n"
                    + "    loaded = sys.modules.get(name)\n",
                )
            ],
            ["unlisted: import_origin.of_module"],
            id="a-module-located-on-the-disk-by-a-reader-given-as-a-value",
        ),
        pytest.param(
            "decision_inputs.py",
            "Observer.restart_refusal",
            [
                (
                    "    return lock.current_lock_restart_reason(",
                    "    self.store.restore_problem(ref, expected)\n"
                    + "    return lock.current_lock_restart_reason(",
                )
            ],
            ["unlisted: self.store.restore_problem(ref, expected)"],
            id="RA-a-reader-of-an-attribute-called-with-no-view",
        ),
        pytest.param(
            "storage/cache.py",
            "_hardlink_problem",
            [
                (
                    "_nearest_existing(checkout.target, disk.DISK)",
                    "_nearest_existing(checkout.link, disk.DISK)",
                )
            ],
            [
                "unlisted: disk.DISK in _nearest_existing(checkout.link, " + "disk.DISK)",
                f"{_NO_READ} of disk.DISK in _nearest_existing(checkout.target, " + "disk.DISK)",
            ],
            id="the-disk-given-for-another-path",
        ),
        pytest.param(
            "storage/cache.py",
            "_hardlink_problem",
            [
                (
                    "    try:\n        target_dev",
                    "    _nearest_existing(checkout.link, disk.DISK)\n"
                    + "    try:\n        target_dev",
                )
            ],
            ["unlisted: disk.DISK in _nearest_existing(checkout.link, disk.DISK)"],
            id="the-disk-given-to-another-call",
        ),
        pytest.param(
            "storage/ownership.py",
            "_cached_listing",
            [
                (
                    "        return listing.read(",
                    "        listing.read(None, output_hash, files_dir, view=disk.DISK, "
                    + "published=published)\n        return listing.read(",
                )
            ],
            [
                "unlisted: disk.DISK in listing.read(None, output_hash, files_dir, "
                + "view=disk.DISK, published=published) #2"
            ],
            id="the-same-disk-read-made-twice",
        ),
        pytest.param(
            "engine/start.py",
            "_Planning.foreseen",
            [
                (
                    "    if self.foresight is None:",
                    "    if self.cache_dir is None:\n        return None\n"
                    + "    if self.foresight is None:",
                )
            ],
            ["unlisted: return None #2"],
            id="a-second-none-returned-for-a-foresight",
        ),
        pytest.param(
            "fingerprint.py",
            "_part_spec",
            [
                (
                    "        spec = view_finder.path_spec(name, path, foresee, observe=observe)\n",
                    "        for stores in (foresee, None):\n"
                    + "            spec = view_finder.path_spec(name, path, stores, observe=observe)\n",
                )
            ],
            ["unlisted: view_finder.path_spec(name, path, stores, observe=observe)"],
            id="none-given-through-a-loop-over-a-tuple",
        ),
        pytest.param(
            "fingerprint.py",
            "_part_spec",
            [
                (
                    "view_finder.path_spec(name, path, foresee, observe=observe)",
                    "view_finder.path_spec(name, path, foresee and None, observe=observe)",
                )
            ],
            ["unlisted: view_finder.path_spec(name, path, foresee and None, observe=observe)"],
            id="none-given-through-an-and",
        ),
        pytest.param(
            "status.py",
            "_walk",
            [
                (
                    "            view = workspace_mod.Foreseen.empty()\n",
                    "            view = disk.DISK\n",
                )
            ],
            [
                "unlisted: disk.DISK in view = disk.DISK",
                f"{_NO_READ} of workspace_mod.Foreseen.empty() in view = "
                + "workspace_mod.Foreseen.empty()",
            ],
            id="the-disk-in-a-branch-only-a-prediction-takes",
        ),
        pytest.param(
            "status.py",
            "_walk",
            [
                (
                    "            view = workspace_mod.Foreseen.empty()\n",
                    "            os.stat(store.cache_dir)\n"
                    + "            view = workspace_mod.Foreseen.empty()\n",
                )
            ],
            ["unlisted: os.stat(store.cache_dir)"],
            id="a-read-in-a-branch-only-a-prediction-takes",
        ),
        pytest.param(
            "engine/start.py",
            "_Planning.foreseen",
            [
                (
                    "        _, cache_dir = self.located()\n",
                    "        _, cache_dir = self.located()\n        os.stat(cache_dir)\n",
                )
            ],
            ["unlisted: os.stat(cache_dir)"],
            id="a-read-in-a-lazy-setup-only-a-prediction-reaches",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay._route",
            [
                (
                    "            made: Any = hook(entry)\n",
                    "            hook(entry)\n            made: Any = hook(entry)\n",
                )
            ],
            ["unlisted: hook(entry) #2"],
            id="a-second-path-hook-call",
        ),
        pytest.param(
            "engine/worker_pool.py",
            "refuse_hidden_dependencies",
            [
                (
                    "    admission.refuse_hidden_dependencies(",
                    "    foresee = None if loader_modules else foresee\n"
                    + "    admission.refuse_hidden_dependencies(",
                )
            ],
            [
                "unlisted: admission.refuse_hidden_dependencies(discovery.import_session_root(), "
                + "loader_modules, executor_core.POOL_CHILDREN, foresee)"
            ],
            id="a-foresight-parameter-rebound-in-its-function",
        ),
        pytest.param(
            "fingerprint.py",
            "_view_digest",
            [
                (
                    "    view = lock.view_of(foresee)\n",
                    "    foresee = stores(file)\n    view = lock.view_of(foresee)\n",
                )
            ],
            ["unlisted: workspace.read_bytes(view, file, published)"],
            id="a-foresight-parameter-rebound-to-another-value",
        ),
        pytest.param(
            "cli/helpers.py",
            "refuse_as_the_pool_start",
            [
                (
                    "registry.loader_modules(pipeline), at_pool_start.stores)",
                    "registry.loader_modules(pipeline), None)",
                )
            ],
            [
                "unlisted: worker_pool.refuse_hidden_dependencies(registry.loader_modules("
                + "pipeline), None)"
            ],
            id="the-pool-check-of-a-prediction-given-no-foresight",
        ),
        pytest.param(
            "restored_records.py",
            "RecordsBackend.read_bytes",
            [("projected = self._projection(path)", "projected = None")],
            ["asks ('self._asked',), where CHECKS gives ('self._asked', 'self._projection')"],
            id="a-childs-bytes-read-on-the-disk-for-a-file-the-run-restores",
        ),
        pytest.param(
            "restored_records.py",
            "RecordsBackend.entry",
            [("projected = self._projection(path)", "projected = None")],
            ["asks (), where CHECKS gives ('self._projection',)"],
            id="a-childs-entry-read-on-the-disk-for-a-path-the-run-changes",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay._route",
            [
                (
                    "    if is_zipimporter(finder):\n",
                    "    finder.find_spec(name)\n    if is_zipimporter(finder):\n",
                )
            ],
            ["unlisted: finder.find_spec(name)"],
            id="an-entrys-finder-asked-before-the-overlay-models-its-lookup",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay._route",
            [
                (
                    "    if is_zipimporter(finder):\n",
                    "    finder._get_files()\n    if is_zipimporter(finder):\n",
                )
            ],
            ["unlisted: finder._get_files()"],
            id="an-archives-directory-read-by-its-finder-not-through-the-backend",
        ),
        pytest.param(
            "fingerprint.py",
            "_ask",
            [
                (
                    "            return tuple(loaded_source.worker_path())\n",
                    "            for hook in sys.path_hooks:\n"
                    + "                hook(argument)\n"
                    + "            return tuple(loaded_source.worker_path())\n",
                )
            ],
            ["unlisted: hook(argument)"],
            id="an-entrys-finder-made-as-the-disk-stands-by-a-new-caller",
        ),
        pytest.param(
            "executor/settle.py",
            "foresee_stage",
            [
                (
                    "StepWrites(run=None, published=foresight.published, foresight=foresight)",
                    "StepWrites(run=None, published=foresight.published, foresight=None)",
                )
            ],
            ["unlisted: StepWrites(run=None, published=foresight.published, foresight=None)"],
            id="a-predictions-step-given-no-foresight",
        ),
        pytest.param(
            "status.py",
            "_Walk._remove_orphans",
            [
                (
                    "orphans_mod.RemovalWrites(self.store, foresight=self.foresight)",
                    "orphans_mod.RemovalWrites(self.store, foresight=None)",
                )
            ],
            ["unlisted: orphans_mod.RemovalWrites(self.store, foresight=None)"],
            id="a-predictions-removal-given-no-foresight",
        ),
        pytest.param(
            "status.py",
            "_Walk._removal",
            [
                (
                    "orphans_mod.RemovalWrites(self.store, foresight=self.foresight)",
                    "orphans_mod.RemovalWrites(self.store, foresight=None)",
                )
            ],
            ["unlisted: orphans_mod.RemovalWrites(self.store, foresight=None)"],
            id="a-predictions-removal-of-an-instance-given-no-foresight",
        ),
        pytest.param(
            "fingerprint.py",
            "_answer",
            [("    answer = _ask(read, foresee, seen)\n", "    answer = _ask(read, None, seen)\n")],
            ["unlisted: _ask(read, None, seen)"],
            id="none-handed-by-a-prediction-to-a-function-that-passes-it-on",
        ),
        pytest.param(
            "fingerprint.py",
            "_answer",
            [
                (
                    "    if foresee is None or read[0] in _LOOKUP_FACTS:\n",
                    "    foresee = None if read[0] == 'path' else foresee\n"
                    + "    if foresee is None or read[0] in _LOOKUP_FACTS:\n",
                )
            ],
            [
                "unlisted: _ask(read, foresee, observe), lock.kept_answers(foresee), "
                + "_ask(read, foresee, seen)"
            ],
            id="none-passed-on-through-a-rebound-foresight-parameter",
        ),
    ],
)
def test_a_read_held_only_by_its_call_or_its_checks_fails_the_guard(
    reads: dict[str, Reads],
    read_contexts: dict[str, ReadContext],
    view_classes: frozenset[tuple[str, str]],
    module: str,
    function: str,
    changes: list[tuple[str, str]],
    findings: list[str],
) -> None:
    """A raw read of a callee the function's entry lists for another call (``os.stat`` of a
    workspace path beside ``os.stat`` of a cache object), the view check a listed read rests on
    dropped (``View.restored`` before the import overlay reads a file's bytes on the disk), a
    reader given as a value, a reader called on an attribute with no view
    (``self.store.restore_problem``); the disk given to another call, or for another path, than
    the one its entry lists; a read made once more than its entry lists; a None given for a
    foresight through a loop or an ``and``; a foresight parameter rebound in its own function,
    to None or to another value; a read in a branch only a prediction takes (a test of a field a
    record's maker fills, ``status._WalkInputs.foresight``, or a class fills at a prediction's
    first need, ``_Planning.foresight``); a path hook called once more; the pool check of a
    prediction given no foresight in ``cli/helpers.py``; a child's records passed over for the
    disk; an entry's finder asked, or its archive's directory read by its finder, ahead of the
    overlay's backend, or a path hook called by a new caller; and a prediction's step or removal
    made with no foresight (``settle.StepWrites``, ``orphans.RemovalWrites``): each fails the
    read guard at that function, with those findings alone."""
    found = decide_path_scan.module_reads(
        read_contexts[module], _helper_mutated(module, function, changes)
    )

    before = _helper_read_findings({module: reads[module]}, view_classes)
    after = _helper_read_findings({module: found}, view_classes)

    assert {key: after[key] for key in after if after[key] != before.get(key)} == {
        (module, function): findings
    }, f"the mutation of {module}: {function} fails the guard there alone"


_SIDECARS = "    root_prefix = os.path.join(root, '')\n"
"""The first statement of ``ownership._find_sidecars``, after which a mutation reads."""

_STARTERS = (
    ("_posixsubprocess", "fork_exec"),
    ("asyncio", "create_subprocess_exec"),
    ("asyncio", "create_subprocess_shell"),
    ("asyncio", "subprocess_exec"),
    ("asyncio", "subprocess_shell"),
    ("asyncio.subprocess", "create_subprocess_exec"),
    ("asyncio.subprocess", "create_subprocess_shell"),
    ("concurrent.futures", "ProcessPoolExecutor"),
    ("concurrent.futures.process", "ProcessPoolExecutor"),
    ("loky", "ProcessPoolExecutor"),
    ("loky", "get_reusable_executor"),
    ("loky.backend.fork_exec", "fork_exec"),
    *(
        ("loky.backend.resource_tracker", name)
        for name in (
            "ensure_running",
            "getfd",
            "maybe_unlink",
            "register",
            "spawnv_passfds",
            "unregister",
        )
    ),
    ("loky.process_executor", "ProcessPoolExecutor"),
    ("loky.reusable_executor", "get_reusable_executor"),
    *(
        ("multiprocessing", name)
        for name in (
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
        )
    ),
    *(
        ("multiprocessing.context", name)
        for name in ("ForkProcess", "ForkServerProcess", "Process", "SpawnProcess")
    ),
    ("multiprocessing.forkserver", "connect_to_new_process"),
    ("multiprocessing.forkserver", "ensure_running"),
    ("multiprocessing.managers", "BaseManager"),
    ("multiprocessing.managers", "SharedMemoryManager"),
    ("multiprocessing.managers", "SyncManager"),
    ("multiprocessing.pool", "Pool"),
    ("multiprocessing", "Array"),
    ("multiprocessing", "Value"),
    ("multiprocessing.popen_fork", "Popen"),
    ("multiprocessing.popen_forkserver", "Popen"),
    ("multiprocessing.popen_spawn_posix", "Popen"),
    *(
        ("multiprocessing.resource_tracker", name)
        for name in ("ensure_running", "getfd", "register", "unregister")
    ),
    ("multiprocessing.shared_memory", "ShareableList"),
    ("multiprocessing.shared_memory", "SharedMemory"),
    ("multiprocessing.util", "spawnv_passfds"),
    *(
        ("os", name)
        for name in (
            "execl",
            "execle",
            "execlp",
            "execlpe",
            "execv",
            "execve",
            "execvp",
            "execvpe",
            "fork",
            "forkpty",
            "popen",
            "posix_spawn",
            "posix_spawnp",
            "spawnl",
            "spawnle",
            "spawnlp",
            "spawnlpe",
            "spawnv",
            "spawnve",
            "spawnvp",
            "spawnvpe",
            "system",
        )
    ),
    *(
        ("posix", name)
        for name in ("execv", "execve", "fork", "forkpty", "posix_spawn", "posix_spawnp", "system")
    ),
    ("pty", "fork"),
    ("pty", "spawn"),
    ("subprocess", "Popen"),
    ("subprocess", "run"),
)
"""Each function, by its module, that starts a process, written out here apart from the scan's
table (``decide_path_scan.MODULE_READS``), so a starter dropped from that table fails its row."""

_ENTRY = "    projected = self._projection(path)\n"
"""The first statement of ``restored_records.RecordsBackend.entry``, after which a mutation
reads, in a module that binds the import system's own ``os`` as ``_os``."""

_HELD_ORIGIN = "    reads = overlay(foresee, observe)\n"
"""A statement of ``view_finder.held_origin``, a prediction's lookup of a module's origin, after
which a mutation calls."""


@pytest.mark.parametrize(
    ("module", "function", "changes", "reported"),
    [
        pytest.param(
            "storage/artifact_lock.py",
            "flock_refused",
            [("landing = view.resolve(path)", "landing = path")],
            True,
            id="a-flock-probe-of-a-path-the-view-did-not-resolve",
        ),
        pytest.param(
            "storage/artifact_lock.py",
            "flock_refused",
            [("landing = view.resolve(path)", "landing = view.resolve(pathlib.Path(path))")],
            False,
            id="control-a-flock-probe-of-a-path-the-view-resolved",
        ),
        pytest.param(
            "storage/artifact_lock.py",
            "flock_refused",
            [
                (
                    "entry.is_file(follow_symlinks=False) and view.standing(candidate)",
                    "entry.is_file(follow_symlinks=False)",
                )
            ],
            True,
            id="a-flock-probe-of-an-entry-the-view-did-not-find-standing",
        ),
        pytest.param(
            "storage/artifact_lock.py",
            "flock_refused",
            [("view.standing(candidate)", "view.standing(directory / entry.name)")],
            False,
            id="control-a-flock-probe-of-an-entry-the-view-found-standing",
        ),
        pytest.param(
            "status.py",
            "_Walk.expand",
            [
                (
                    "foresee=self.foresight.lock_stores().copy()",
                    "foresee=lock.ForeseenStores.empty(files_dir)",
                )
            ],
            True,
            id="a-waiting-mapped-stages-paths-read-in-empty-stores",
        ),
        pytest.param(
            "status.py",
            "_Walk.expand",
            [
                (
                    "foresee=self.foresight.lock_stores().copy()",
                    "foresee=self.foresight.lock_stores()",
                )
            ],
            False,
            id="control-a-waiting-mapped-stages-paths-read-in-the-walks-stores",
        ),
        pytest.param(
            "status.py",
            "_Walk.expand",
            [
                (
                    "checks=self.checks, foresee=self.foresight.lock_stores()",
                    "checks=self.checks, foresee=lock.ForeseenStores.empty(self.store.cache_dir)",
                )
            ],
            True,
            id="an-expansion-planned-in-empty-stores",
        ),
        pytest.param(
            "status.py",
            "_Walk.expand",
            [
                (
                    "foresee=self.foresight.lock_stores().copy()",
                    "foresee=lock.ForeseenStores(cache.Published(files_dir), "
                    + "self.foresight.workspace.copy())",
                )
            ],
            True,
            id="the-walks-view-with-nothing-published",
        ),
        pytest.param(
            "status.py",
            "_Walk.expand",
            [
                (
                    "foresee=self.foresight.lock_stores().copy()",
                    "foresee=lock.ForeseenStores(self.foresight.published, "
                    + "self.foresight.workspace.copy())",
                )
            ],
            False,
            id="control-the-walks-view-with-what-the-walk-publishes",
        ),
        pytest.param(
            "executor/settle.py",
            "foresee_stage",
            [
                (
                    "StepWrites(run=None, published=foresight.published, foresight=foresight)",
                    "StepWrites(run=None, published=foresight.published, foresight=Foresight("
                    + "foresight.published, foresight.restores._replace("
                    + "workspace=workspace_mod.Foreseen.empty())))",
                )
            ],
            True,
            id="a-predictions-settle-given-an-empty-view",
        ),
        pytest.param(
            "executor/settle.py",
            "foresee_stage",
            [
                (
                    "StepWrites(run=None, published=foresight.published, foresight=foresight)",
                    "StepWrites(run=None, published=foresight.published, "
                    + "foresight=Foresight(foresight.published, foresight.restores))",
                )
            ],
            False,
            id="control-a-predictions-settle-given-the-walks-view",
        ),
        pytest.param(
            "storage/stage_files.py",
            "hash_output",
            [
                (
                    "pending=pending, published=published, view=view)",
                    "pending=pending, published=None, view=view)",
                )
            ],
            True,
            id="an-output-hashed-with-nothing-published",
        ),
        pytest.param(
            "storage/stage_files.py",
            "hash_output",
            [
                (
                    "pending=pending, published=published, view=view)",
                    "pending=pending, view=view, published=published)",
                )
            ],
            False,
            id="control-an-output-hashed-with-what-the-walk-publishes",
        ),
        pytest.param(
            "storage/store.py",
            "WorkspaceStore.hash_artifact",
            [
                (
                    "pending=pending, published=published, view=view)",
                    "pending=pending, published=None, view=view)",
                )
            ],
            True,
            id="an-artifact-hashed-with-nothing-published",
        ),
        pytest.param(
            "decision_inputs.py",
            "Observer.outputs",
            [
                (
                    "    return stage_files.restore_outputs_to_hashes(",
                    "    stage_files.restore_outputs_to_hashes(self.store, stage.outs, "
                    + "lock_data['output_hashes'], self.state_db, published=self.published, "
                    + "through=self.view)\n    return stage_files.restore_outputs_to_hashes(",
                )
            ],
            True,
            id="a-second-call-of-a-reader-its-callers-checks-cover",
        ),
        pytest.param(
            "decision_inputs.py",
            "Observer.outputs",
            [
                (
                    "    return stage_files.restore_outputs_to_hashes(",
                    "    len(stage.outs)\n    return stage_files.restore_outputs_to_hashes(",
                )
            ],
            False,
            id="control-another-call-in-the-same-place",
        ),
        pytest.param(
            "decision_inputs.py",
            "Observer.restart_refusal",
            [
                (
                    "    return lock.current_lock_restart_reason(",
                    "    stage_files.restore_outputs_to_hashes(self.store, outs, "
                    + "lock_data['output_hashes'], self.state_db, published=self.published, "
                    + "through=self.view)\n    return lock.current_lock_restart_reason(",
                )
            ],
            True,
            id="a-new-caller-of-a-reader-whose-callers-check-given-the-view",
        ),
        pytest.param(
            "decision_inputs.py",
            "Observer.restart_refusal",
            [
                (
                    "    return lock.current_lock_restart_reason(",
                    "    len(outs)\n    return lock.current_lock_restart_reason(",
                )
            ],
            False,
            id="control-a-new-call-of-no-reader",
        ),
        pytest.param(
            "storage/ownership.py",
            "_find_sidecars",
            [(_SIDECARS, _SIDECARS + "    list(filter(os.path.isfile, [output_path]))\n")],
            True,
            id="a-read-given-as-a-value",
        ),
        pytest.param(
            "storage/ownership.py",
            "_find_sidecars",
            [(_SIDECARS, _SIDECARS + "    list(filter(None, [output_path]))\n")],
            False,
            id="control-another-value-given",
        ),
        pytest.param(
            "storage/ownership.py",
            "_find_sidecars",
            [(_SIDECARS, _SIDECARS + "    sorted([output_path], key=os.path.getmtime)\n")],
            True,
            id="a-read-given-as-a-key",
        ),
        pytest.param(
            "storage/ownership.py",
            "_find_sidecars",
            [(_SIDECARS, _SIDECARS + "    sorted([output_path], key=str)\n")],
            False,
            id="control-another-key-given",
        ),
        pytest.param(
            "storage/ownership.py",
            "_find_sidecars",
            [(_SIDECARS, _SIDECARS + "    stat_of = os.lstat\n    stat_of(output_path)\n")],
            True,
            id="a-read-bound-to-a-new-name",
        ),
        pytest.param(
            "storage/ownership.py",
            "_find_sidecars",
            [(_SIDECARS, _SIDECARS + "    stat_of = len\n    stat_of(output_path)\n")],
            False,
            id="control-another-function-bound-to-that-name",
        ),
        pytest.param(
            "storage/ownership.py",
            "_find_sidecars",
            [
                (
                    _SIDECARS,
                    _SIDECARS + "    from os import lstat as stat_of\n    stat_of(output_path)\n",
                )
            ],
            True,
            id="a-read-imported-under-a-new-name",
        ),
        pytest.param(
            "storage/ownership.py",
            "_find_sidecars",
            [
                (
                    _SIDECARS,
                    _SIDECARS + "    from os import fspath as stat_of\n    stat_of(output_path)\n",
                )
            ],
            False,
            id="control-another-function-imported-under-that-name",
        ),
        pytest.param(
            "storage/ownership.py",
            "_find_sidecars",
            [(_SIDECARS, _SIDECARS + "    os.path.isfile(output_path)\n")],
            True,
            id="a-read-called",
        ),
        *[
            pytest.param("storage/cache.py", "_sweep_lock_free", [change], reported, id=name)
            for change, reported, name in (
                (
                    ("landing = view.landing(lock_path)", "landing = lock_path"),
                    True,
                    "an-exclusive-try-of-a-lock-the-view-did-not-land",
                ),
                (
                    ("view.landing(lock_path)", "view.landing(pathlib.Path(lock_path))"),
                    False,
                    "control-an-exclusive-try-of-a-lock-the-view-landed",
                ),
            )
        ],
        *[
            pytest.param(module, function, [change], reported, id=name)
            for module, function, change, reported, name in (
                (
                    "storage/lock.py",
                    "ForeseenStores.copy",
                    (
                        "return ForeseenStores(self.published.copy(), self.view.copy())",
                        "return ForeseenStores.empty(self.published.cache_dir)",
                    ),
                    True,
                    "a-stores-copy-replaced-by-empty-stores",
                ),
                (
                    "storage/lock.py",
                    "ForeseenStores.copy",
                    (
                        "return ForeseenStores(self.published.copy(), self.view.copy())",
                        "return ForeseenStores(self.published.copy(), self.view)",
                    ),
                    False,
                    "a-stores-copy-retaining-the-walks-view-control",
                ),
                (
                    "storage/lock.py",
                    "ForeseenStores.copy",
                    (
                        "return ForeseenStores(self.published.copy(), self.view.copy())",
                        "return self.empty(self.published.cache_dir)",
                    ),
                    True,
                    "a-stores-copy-replaced-by-empty-stores-made-through-an-instance",
                ),
                (
                    "storage/lock.py",
                    "ForeseenStores.copy",
                    (
                        "return ForeseenStores(self.published.copy(), self.view.copy())",
                        "return type(self).empty(self.published.cache_dir)",
                    ),
                    True,
                    "a-stores-copy-replaced-by-empty-stores-made-through-its-type",
                ),
                (
                    "storage/lock.py",
                    "ForeseenStores.copy",
                    (
                        "return ForeseenStores(self.published.copy(), self.view.copy())",
                        "return ForeseenStores(self.published.copy(), self.view.empty())",
                    ),
                    True,
                    "a-stores-copy-given-an-empty-view-made-through-the-walks-view",
                ),
                (
                    "storage/lock.py",
                    "ForeseenStores.copy",
                    (
                        "return ForeseenStores(self.published.copy(), self.view.copy())",
                        "return self.__class__.empty(self.published.cache_dir)",
                    ),
                    True,
                    "a-stores-copy-replaced-by-empty-stores-made-through-its-class-attribute",
                ),
                (
                    "storage/lock.py",
                    "ForeseenStores.copy",
                    (
                        "return ForeseenStores(self.published.copy(), self.view.copy())",
                        "return ForeseenStores(self.published.copy(), type(self.view).empty())",
                    ),
                    True,
                    "a-stores-copy-given-an-empty-view-made-through-the-walks-views-type",
                ),
                (
                    "storage/lock.py",
                    "ForeseenStores.copy",
                    (
                        "return ForeseenStores(self.published.copy(), self.view.copy())",
                        "return functools.partial(ForeseenStores.empty, "
                        + "self.published.cache_dir)()",
                    ),
                    True,
                    "a-stores-copy-replaced-by-empty-stores-made-through-a-partial",
                ),
                (
                    "storage/lock.py",
                    "ForeseenStores.copy",
                    (
                        "return ForeseenStores(self.published.copy(), self.view.copy())",
                        "return functools.partial(ForeseenStores, "
                        + "self.published.copy())(self.view.copy())",
                    ),
                    False,
                    "a-stores-copy-made-through-a-partial-of-the-class-control",
                ),
                (
                    "executor/settle.py",
                    "Foresight.lock_stores",
                    (
                        "lock.ForeseenStores(self.published, self.workspace)",
                        "lock.ForeseenStores(self.published, workspace_mod.Foreseen.empty())",
                    ),
                    True,
                    "a-steps-lock-stores-made-with-an-empty-view",
                ),
                (
                    "executor/settle.py",
                    "Foresight.lock_stores",
                    (
                        "lock.ForeseenStores(self.published, self.workspace)",
                        "lock.ForeseenStores(cache.Published(self.published.cache_dir), self.workspace)",
                    ),
                    True,
                    "a-steps-lock-stores-made-with-a-fresh-cache-model",
                ),
                (
                    "executor/settle.py",
                    "Foresight.lock_stores",
                    (
                        "lock.ForeseenStores(self.published, self.workspace)",
                        "lock.ForeseenStores(self.published, self.workspace.copy())",
                    ),
                    False,
                    "a-steps-lock-stores-retaining-the-walks-state-control",
                ),
                (
                    "status.py",
                    "_Walk.expand",
                    (
                        "foresee=self.foresight.lock_stores().copy()",
                        "foresee=lock.ForeseenStores(self.foresight.published, workspace_mod.Foreseen.with_bits(()))",
                    ),
                    True,
                    "an-expansion-given-a-fresh-view-with-only-bits",
                ),
            )
        ],
        *[
            pytest.param(
                "storage/ownership.py",
                "_find_sidecars",
                [(_SIDECARS, _SIDECARS + "    " + call + "\n")],
                reported,
                id=name,
            )
            for call, reported, name in (
                (
                    "listing.read_bytes(None, {}, None, view=view)",
                    True,
                    "a-view-given-to-a-run-only-reader",
                ),
                (
                    "track.discover_pvt_files(pathlib.Path(root), view=view, published=published)",
                    True,
                    "a-view-given-to-a-start-only-reader",
                ),
                (
                    "resolution.disk_entry(str(output_path))",
                    True,
                    "a-view-helper-called-outside-the-views-own-code",
                ),
                (
                    "functools.partial(listing.read_bytes, view=view)(None, {}, None)",
                    True,
                    "a-view-given-to-a-run-only-reader-through-a-partial",
                ),
                (
                    "functools.partial(cache._sweep_lock_free, output_path)(None)",
                    True,
                    "a-reader-given-no-view-through-a-partial",
                ),
                (
                    "from pivot import import_origin\n"
                    + "    functools.partial(import_origin.of_module, None)()",
                    True,
                    "a-reader-given-no-view-through-a-partial-of-it",
                ),
                (
                    "from pivot import import_origin\n"
                    + "    functools.partial(\n"
                    + "        import_origin.of_module, realpath=lambda path: view.realpath(path)\n"
                    + "    )(None)",
                    False,
                    "control-a-view-given-to-a-reader-through-a-partial",
                ),
                ("getattr(os, 'lstat')(output_path)", True, "a-read-taken-by-getattr"),
                ("getattr(output_path, 'is_file')()", True, "a-paths-read-taken-by-getattr"),
                (
                    "os.__getattribute__('lstat')(output_path)",
                    True,
                    "a-read-taken-by-getattribute",
                ),
                (
                    "object.__getattribute__(os, 'lstat')(output_path)",
                    True,
                    "a-read-taken-by-the-getattribute-of-object",
                ),
                (
                    "operator.attrgetter('lstat')(os)(output_path)",
                    True,
                    "a-read-taken-by-an-attribute-getter",
                ),
                (
                    "operator.attrgetter('path.isfile')(os)(output_path)",
                    True,
                    "a-read-taken-by-a-dotted-attribute-getter",
                ),
                (
                    "list(map(getattr(os, 'lstat'), [output_path]))",
                    True,
                    "a-read-taken-by-getattr-and-held-as-a-value",
                ),
                (
                    "stat_of = object.__getattribute__(os, 'lstat')\n    stat_of(output_path)",
                    True,
                    "a-read-taken-by-its-name-bound-to-a-new-name",
                ),
                (
                    "object.__getattribute__(os, 'fspath')(output_path)",
                    False,
                    "control-another-function-taken-by-the-getattribute-of-object",
                ),
                (
                    "operator.attrgetter('fspath')(os)(output_path)",
                    False,
                    "control-another-function-taken-by-an-attribute-getter",
                ),
                (
                    "list(map(getattr(os, 'fspath'), [output_path]))",
                    False,
                    "control-another-function-taken-by-getattr-and-held-as-a-value",
                ),
                (
                    "getattr(os, 'lstat', None) is None",
                    False,
                    "control-a-read-taken-by-getattr-only-compared",
                ),
                (
                    "os.posix_spawn('/bin/true', ['true'], {})",
                    True,
                    "a-process-started-by-posix-spawn",
                ),
                (
                    "os.posix_spawnp('true', ['true'], {})",
                    True,
                    "a-process-started-by-posix-spawnp",
                ),
                ("os.fork()", True, "a-copy-of-the-process-forked"),
                ("os.execv('/bin/true', ['true'])", True, "the-process-replaced-by-exec"),
                ("os.spawnlp(os.P_WAIT, 'true', 'true')", True, "a-process-started-by-spawn"),
                ("subprocess.run(['true'])", True, "a-process-started-by-subprocess"),
                (
                    "list(map(os.fork, []))",
                    True,
                    "a-process-start-held-as-a-value",
                ),
                (
                    "from os import posix_spawn as start\n    start('/bin/true', ['true'], {})",
                    True,
                    "a-process-start-imported-under-a-new-name",
                ),
                ("os.getpid()", False, "control-another-function-of-os"),
                (
                    "import os as o\n    o.fork()",
                    True,
                    "a-process-started-through-os-imported-under-another-name",
                ),
                (
                    "import subprocess as sp\n    sp.run(['true'])",
                    True,
                    "a-process-started-through-subprocess-imported-under-another-name",
                ),
                (
                    "runner = subprocess\n    runner.run(['true'])",
                    True,
                    "a-process-started-through-subprocess-bound-to-another-name",
                ),
                ("__import__('os').fork()", True, "a-process-started-through-os-imported-by-name"),
                (
                    "importlib.import_module('subprocess').run(['true'])",
                    True,
                    "a-process-started-through-subprocess-loaded-by-name",
                ),
                (
                    "sys.modules['os'].posix_spawn('/bin/true', ['true'], {})",
                    True,
                    "a-process-started-through-os-looked-up-by-name",
                ),
                ("getattr(os, 'fork')()", True, "a-process-start-taken-by-getattr"),
                ("vars(subprocess)['run'](['true'])", True, "a-process-start-taken-from-vars"),
                (
                    "operator.methodcaller('fork')(os)",
                    True,
                    "a-process-start-made-by-a-method-caller",
                ),
                (
                    "getattr(inspect, 'getsource')(root)",
                    True,
                    "a-module-read-taken-by-getattr",
                ),
                ("pty.fork()", True, "a-process-started-by-pty"),
                (
                    "multiprocessing.Process(target=len).start()",
                    True,
                    "a-process-started-by-multiprocessing",
                ),
                (
                    "concurrent.futures.ProcessPoolExecutor()",
                    True,
                    "a-process-pool-started-by-concurrent-futures",
                ),
                (
                    "asyncio.create_subprocess_exec('true')",
                    True,
                    "a-process-started-by-asyncio",
                ),
                ("loky.get_reusable_executor()", True, "a-process-pool-started-by-loky"),
                (
                    "import os as o\n    o.getpid()",
                    False,
                    "control-another-function-of-os-imported-under-another-name",
                ),
                ("getattr(os, 'getpid')()", False, "control-another-function-of-os-by-getattr"),
                (
                    "importlib.import_module('os').getpid()",
                    False,
                    "control-another-function-of-os-loaded-by-name",
                ),
                (
                    "multiprocessing.cpu_count()",
                    False,
                    "control-another-function-of-multiprocessing",
                ),
                ("posix.fork()", True, "a-process-started-through-posix"),
                (
                    "sys.modules.get('os').fork()",
                    True,
                    "a-process-started-through-os-got-by-name",
                ),
                (
                    "o = sys.modules['os']\n    o.fork()",
                    True,
                    "a-process-started-through-os-looked-up-and-bound",
                ),
                (
                    "ctx = multiprocessing.get_context('spawn')\n    ctx.Process(target=len).start()",
                    True,
                    "a-process-started-through-a-bound-multiprocessing-context",
                ),
                (
                    "multiprocessing.get_context('spawn').Pool()",
                    True,
                    "a-pool-started-through-a-multiprocessing-context",
                ),
                (
                    "from multiprocessing import managers\n    managers.SyncManager().start()",
                    True,
                    "a-manager-process-started",
                ),
                (
                    "importlib.__import__('os').fork()",
                    True,
                    "a-process-started-through-os-imported-by-importlib",
                ),
                (
                    "builtins.__import__('os').fork()",
                    True,
                    "a-process-started-through-os-imported-by-builtins",
                ),
                (
                    "globals()['os'].fork()",
                    True,
                    "a-process-started-through-os-from-the-modules-namespace",
                ),
                (
                    "vars()['os'].fork()",
                    True,
                    "a-process-started-through-os-from-the-scopes-namespace",
                ),
                (
                    "locals()['os'].fork()",
                    True,
                    "a-process-started-through-os-from-the-functions-namespace",
                ),
                (
                    "o: object = os\n    o.fork()",
                    True,
                    "a-process-started-through-os-bound-by-an-annotated-assignment",
                ),
                ("(o := os)\n    o.fork()", True, "a-process-started-through-os-bound-by-a-walrus"),
                ("(o := os).fork()", True, "a-process-started-through-os-bound-in-place"),
                (
                    "o = sys.modules['os']\n    p = o\n    p.fork()",
                    True,
                    "a-process-started-through-a-name-bound-to-a-name-bound-to-os",
                ),
                (
                    "from multiprocessing import get_context\n"
                    + "    get_context('spawn').Process(target=len).start()",
                    True,
                    "a-process-started-through-get-context-imported-by-name",
                ),
                (
                    "loky.backend.context.get_context('loky').Process(target=len).start()",
                    True,
                    "a-process-started-through-the-loky-context-module",
                ),
                (
                    "loky.backend.get_context('loky').Process(target=len).start()",
                    True,
                    "a-process-started-through-the-loky-backend",
                ),
                (
                    "asyncio.get_running_loop().subprocess_exec(None, 'true')",
                    True,
                    "a-process-started-through-the-running-event-loop",
                ),
                (
                    "asyncio.get_event_loop().subprocess_shell(None, 'true')",
                    True,
                    "a-process-started-through-the-event-loop",
                ),
                (
                    "loop = asyncio.new_event_loop()\n    loop.subprocess_exec(None, 'true')",
                    True,
                    "a-process-started-through-a-new-event-loop",
                ),
                (
                    "asyncio.get_running_loop().time()",
                    False,
                    "control-another-method-of-an-event-loop",
                ),
                (
                    "multiprocessing.resource_tracker._resource_tracker.ensure_running()",
                    True,
                    "a-tracker-started-through-the-multiprocessing-tracker",
                ),
                (
                    "loky.backend.resource_tracker._resource_tracker.getfd()",
                    True,
                    "a-tracker-started-through-the-loky-tracker",
                ),
                (
                    "from multiprocessing.resource_tracker import _resource_tracker\n"
                    + "    _resource_tracker.register('n', 'semaphore')",
                    True,
                    "a-tracker-started-through-the-tracker-imported-by-name",
                ),
                (
                    "multiprocessing.resource_tracker.ResourceTracker().ensure_running()",
                    True,
                    "a-tracker-started-through-a-new-multiprocessing-tracker",
                ),
                (
                    "loky.backend.resource_tracker.ResourceTracker().register('n', 'semaphore')",
                    True,
                    "a-tracker-started-through-a-new-loky-tracker",
                ),
                (
                    "multiprocessing.resource_tracker.ResourceTracker()",
                    False,
                    "control-a-tracker-made-and-not-started",
                ),
                (
                    "multiprocessing.context._default_context.Process(target=len).start()",
                    True,
                    "a-process-started-through-the-default-context",
                ),
                (
                    "multiprocessing.context.SpawnContext().Process(target=len).start()",
                    True,
                    "a-process-started-through-a-context-made-by-its-class",
                ),
                (
                    "multiprocessing.forkserver._forkserver.connect_to_new_process([])",
                    True,
                    "a-fork-server-started-through-its-object",
                ),
                (
                    "multiprocessing.forkserver.ForkServer().ensure_running()",
                    True,
                    "a-fork-server-started-through-a-new-one",
                ),
                (
                    "multiprocessing.get_context('spawn').Lock()",
                    True,
                    "a-tracker-started-by-a-spawn-contexts-lock",
                ),
                (
                    "vars(os).get('lstat')(output_path)",
                    True,
                    "a-read-taken-from-vars-by-get",
                ),
                (
                    "os.__dict__.get('lstat')(output_path)",
                    True,
                    "a-read-taken-from-a-modules-dict-by-get",
                ),
                (
                    "globals().get('lstat')(output_path)",
                    True,
                    "a-read-taken-from-the-modules-namespace-by-get",
                ),
                (
                    "vars(os).get('fspath')(output_path)",
                    False,
                    "control-another-name-taken-from-vars-by-get",
                ),
                (
                    "getattr(vars(os), 'get')('lstat')(output_path)",
                    True,
                    "a-read-taken-by-a-namespaces-get-taken-by-getattr",
                ),
                (
                    "getattr(vars(os), 'get', None)('lstat')(output_path)",
                    True,
                    "a-read-taken-by-a-namespaces-get-taken-by-getattr-with-a-default",
                ),
                (
                    "operator.getitem(vars(os), 'lstat')(output_path)",
                    True,
                    "a-read-taken-by-getitem-of-a-namespace",
                ),
                (
                    "operator.itemgetter('lstat')(vars(os))(output_path)",
                    True,
                    "a-read-taken-by-an-item-getter-of-a-namespace",
                ),
                (
                    "vars(os).__getitem__('lstat')(output_path)",
                    True,
                    "a-read-taken-by-a-namespaces-getitem",
                ),
                (
                    "vars(os).setdefault('lstat')(output_path)",
                    True,
                    "a-read-taken-by-a-namespaces-setdefault",
                ),
                (
                    "from functools import reduce as fold\n"
                    + "    fold(getattr, ['path', 'realpath'], os)(output_path)",
                    True,
                    "a-read-taken-by-reducing-getattr-imported-under-another-name",
                ),
                (
                    "from operator import methodcaller as call_method\n"
                    + "    call_method('fork')(os)()",
                    True,
                    "a-process-start-made-by-a-method-caller-imported-under-another-name",
                ),
                (
                    "operator.methodcaller('get', 'lstat')(vars(os))(output_path)",
                    True,
                    "a-read-taken-by-a-method-caller-of-a-namespaces-get",
                ),
                (
                    "dict.get(vars(os), 'lstat')(output_path)",
                    True,
                    "a-read-taken-by-the-get-of-dict-on-a-namespace",
                ),
                (
                    "functools.reduce(getattr, ['path', 'realpath'], os)(output_path)",
                    True,
                    "a-read-taken-by-reducing-getattr-over-its-dotted-name",
                ),
                (
                    "functools.partial(subprocess.Popen, ['true'])()",
                    True,
                    "a-process-start-held-in-a-partial",
                ),
                (
                    "list(map(multiprocessing.Process, []))",
                    True,
                    "a-starter-class-held-as-a-value",
                ),
                (
                    "list(map(subprocess.CompletedProcess, []))",
                    False,
                    "control-a-class-of-subprocess-that-starts-none-held-as-a-value",
                ),
                (
                    "globals().get('os').fork()",
                    True,
                    "a-process-started-through-os-got-from-the-modules-namespace",
                ),
                (
                    "start = multiprocessing.get_context\n"
                    + "    start('spawn').Process(target=len).start()",
                    True,
                    "a-process-started-through-a-name-bound-to-the-context-maker",
                ),
                (
                    "multiprocessing.context.DefaultContext(None).Process(target=len).start()",
                    True,
                    "a-process-started-through-a-default-context-made-by-its-class",
                ),
                (
                    "multiprocessing.context.ForkContext().Process(target=len).start()",
                    True,
                    "a-process-started-through-a-fork-context-made-by-its-class",
                ),
                (
                    "multiprocessing.context.ForkServerContext().Process(target=len).start()",
                    True,
                    "a-process-started-through-a-fork-server-context-made-by-its-class",
                ),
                ("vars()['lstat'](output_path)", True, "a-read-taken-from-the-scopes-namespace"),
                (
                    "globals()['lstat'](output_path)",
                    True,
                    "a-read-taken-from-the-modules-namespace",
                ),
                (
                    "locals()['lstat'](output_path)",
                    True,
                    "a-read-taken-from-the-functions-namespace",
                ),
                (
                    "multiprocessing.get_context('spawn').cpu_count()",
                    False,
                    "control-another-function-of-a-multiprocessing-context",
                ),
                (
                    "vars()['fspath'](output_path)",
                    False,
                    "control-another-name-from-the-scopes-namespace",
                ),
                (
                    "getattr(os, 'fspath')(output_path)",
                    False,
                    "control-another-function-taken-by-getattr",
                ),
                ("view.listdir(output_path)", False, "a-listing-through-the-view-control"),
                ("len(root)", False, "a-call-of-no-reader-control"),
            )
        ],
        *[
            pytest.param(
                "storage/ownership.py",
                "_find_sidecars",
                [(_SIDECARS, f"{_SIDECARS}    {module}.{name}()\n")],
                True,
                id=f"a-process-started-by-{module}-{name}".replace(".", "-").replace("_", "-"),
            )
            for module, name in _STARTERS
        ],
        *[
            pytest.param(
                "restored_records.py",
                "RecordsBackend.entry",
                [(_ENTRY, _ENTRY + "    " + call + "\n")],
                reported,
                id=name,
            )
            for call, reported, name in (
                ("_os.fork()", True, "a-process-started-through-the-import-systems-os"),
                (
                    "_os.posix_spawn('/bin/true', ['true'], {})",
                    True,
                    "a-process-spawned-through-the-import-systems-os",
                ),
                (
                    "o = _os\n    o.fork()",
                    True,
                    "a-process-started-through-the-import-systems-os-bound-again",
                ),
                ("_os.getpid()", False, "control-another-function-of-the-import-systems-os"),
            )
        ],
        *[
            pytest.param(
                "view_finder.py",
                "held_origin",
                [(_HELD_ORIGIN, _HELD_ORIGIN + "    " + call + "\n")],
                reported,
                id=name,
            )
            for call, reported, name in (
                (
                    "from pivot import origin_processes\n    origin_processes.forked(0.0, str)",
                    True,
                    "a-prediction-that-forks-as-the-confirming-interpreter-does",
                ),
                (
                    "from pivot import origin_processes\n    origin_processes.spawned(b'', {}, 0.0)",
                    True,
                    "a-prediction-that-spawns-as-the-confirming-interpreter-does",
                ),
                (
                    "from pivot import origin_processes\n    origin_processes.forked(0.0, str, foresee)",
                    True,
                    "a-prediction-that-forks-given-its-view-as-the-confirming-interpreter-does",
                ),
                (
                    "from pivot import origin_processes\n"
                    + "    origin_processes.spawned(0, b'', {}, 0.0, foresee)",
                    True,
                    "a-prediction-that-spawns-given-its-view-as-the-confirming-interpreter-does",
                ),
                (
                    "import_origin.report_worker_origins(0, None, None, None, None, None, foresee)",
                    True,
                    "a-prediction-that-runs-the-confirming-program-given-its-view",
                ),
                (
                    "import_origin.describe(('file', ''))",
                    False,
                    "control-another-function-of-the-confirming-interpreters-module",
                ),
            )
        ],
        *[
            pytest.param(
                "restored_load.py",
                "Overlay._untouched",
                [change],
                reported,
                id=name,
            )
            for change, reported, name in (
                (
                    ("self.backend.digest(found.path) is None", "True"),
                    True,
                    "native-zipimport-without-the-backends-digest",
                ),
                (
                    ("found.reached and (not found.touched) and ", "found.reached and "),
                    True,
                    "native-zipimport-without-the-touched-path-check",
                ),
                (
                    ("found.reached and (not found.touched) and ", "(not found.touched) and "),
                    True,
                    "native-zipimport-without-the-reached-path-check",
                ),
                (
                    (
                        "self.backend.digest(found.path) is None",
                        "None is self.backend.digest(found.path)",
                    ),
                    False,
                    "native-zipimports-backend-check-control",
                ),
            )
        ],
        pytest.param(
            "remote/terminal.py",
            "_opened",
            [("_open('/dev/tty')", "_open('dvc.lock')")],
            True,
            id="the-terminals-opener-given-a-workspace-path",
        ),
        pytest.param(
            "remote/terminal.py",
            "read_code_at_stdin",
            [("_open('/dev/tty')", "_open('.pivot/cache/files/ab/cdef')")],
            True,
            id="the-terminal-test-given-a-cache-path",
        ),
        pytest.param(
            "remote/terminal.py",
            "_at_stdin",
            [("_open(os.ttyname(stdin))", "_open('dvc.lock')")],
            True,
            id="stdins-terminal-opened-at-a-workspace-path",
        ),
        pytest.param(
            "remote/terminal.py",
            "_at_stdin",
            [
                (
                    "    try:\n        opened = _open(os.ttyname(stdin))",
                    "    name = 'dvc.lock'\n    try:\n        opened = _open(name)",
                )
            ],
            True,
            id="stdins-terminal-path-bound-apart-from-its-open",
        ),
        pytest.param(
            "remote/terminal.py",
            "_at_stdin",
            [("_open(None)", "_open('dvc.lock')")],
            True,
            id="stdins-terminal-without-a-name-opened-at-a-workspace-path",
        ),
        pytest.param(
            "remote/terminal.py",
            "_on_terminal",
            [_ON_TERMINAL_OPENS],
            True,
            id="another-function-of-the-terminal-opens-a-path",
        ),
        pytest.param(
            "view_finder.py",
            "_held_finder",
            [
                (
                    "    if not os.path.isabs(entry):",
                    "    from pivot.remote import terminal\n"
                    + "    with terminal._open(entry) as held:\n"
                    + "        os.read(held, 10)\n"
                    + "    if not os.path.isabs(entry):",
                )
            ],
            True,
            id="a-decide-path-module-opens-a-path-through-the-terminals-opener",
        ),
        pytest.param(
            "remote/terminal.py",
            "_opened",
            [("getpreferredencoding(False)", "getpreferredencoding(True)")],
            False,
            id="control-the-terminals-opener-given-the-terminal",
        ),
    ],
)
def test_a_changed_read_is_reported_and_its_control_is_not(
    reads: dict[str, Reads],
    read_contexts: dict[str, ReadContext],
    view_classes: frozenset[tuple[str, str]],
    module: str,
    function: str,
    changes: list[tuple[str, str]],
    reported: bool,
) -> None:
    """Each mutation changes a read the guard holds; its control keeps that read. A flock probe's
    path must be resolved and standing through the view. Fresh walk state cannot replace the
    walk's own state, however its factory is reached; callers answer for a reader's place or view
    checks, and a partial that gives a reader the view reads through it; native zipimport
    requires the archive's resolution and backend digest; reads held as values, or taken by their
    name as text, still count; a process started reads the disk itself, by each starter of
    ``_STARTERS``, its module named as written, through a name an import, an assignment (an
    annotated one, ``:=``, one of a name so bound, one in a function of a name its module binds)
    or a namespace (``globals()['os']``) binds to it, taken by its name as a literal
    (``sys.modules.get('os')``, ``importlib.__import__('os')``), or through an object whose
    methods are its starters (a ``multiprocessing`` or loky context, an event loop, a resource
    tracker); and a prediction that starts one as the confirming interpreter does, or runs that
    interpreter's program, answers for it, a view given included. Each mutation fails the guard at
    its function, and each control fails it nowhere."""
    found = decide_path_scan.module_reads(
        read_contexts[module], _helper_mutated(module, function, changes)
    )

    before = _helper_read_findings({module: reads[module]}, view_classes)
    after = _helper_read_findings({module: found}, view_classes)

    assert [key for key in sorted(after) if after[key] != before.get(key)] == (
        [(module, function)] * reported
    ), f"the mutation of {module}: {function} fails the guard there, and its control nowhere"


def _helper_viewed_outside(
    reads: Mapping[str, Reads], contexts: Mapping[str, ReadContext], guarded: Iterable[str]
) -> dict[tuple[str, str], list[str]]:
    """Each call, in a module of ``guarded``, that gives the view to a function of a module
    outside ``guarded`` that reads outside the view itself (one of the readers, ``decide_path_scan
    .readers``), by module and function."""
    inside = frozenset(guarded)
    found = dict[tuple[str, str], list[str]]()
    for module in inside:
        held = contexts[module].readers or frozenset()
        for function, calls in reads[module].viewed.items():
            given = [
                call.call
                for call in calls
                if call.helper is not None and call.helper[0] not in inside and call.helper in held
            ]
            if given:
                found[module, function] = given
    return found


def test_no_reader_outside_the_guarded_modules_is_given_the_view(
    reads: dict[str, Reads], read_contexts: dict[str, ReadContext]
) -> None:
    """A call that gives the view to a function of a module outside ``MODULES`` that reads
    outside the view itself would trust that function with the view unchecked: none does. Such a
    module joins ``MODULES``, so its reads are held, or its function reads through the view."""
    found = _helper_viewed_outside(reads, read_contexts, MODULES)

    assert found == {}, (
        "add these callees' modules to MODULES, or read through the view there: "
        + _helper_lines(found)
    )


def test_a_view_given_to_a_reader_outside_the_guarded_modules_is_named() -> None:
    """A view given to a function outside the guarded modules that reads outside the view: the
    check names the caller, with that call."""
    tree = ast.parse("def f(path, view: View):\n    return located.find(path, view)\n")
    context = _helper_context(
        readers={("project.py", "find")},
        imports=decide_path_resolution.Imports({"located": "project.py"}, {}),
    )
    found = decide_path_scan.module_reads(context, tree)

    assert _helper_viewed_outside({"m.py": found}, {"m.py": context}, ["m.py"]) == {
        ("m.py", "f"): ["located.find"]
    }, "a view given to a reader outside the guarded modules is named"


_HOLDERS = (
    "class Holder:\n    view: View\n\n\n"
    + "class Timer:\n    view: int\n\n\n"
    + "class Derived(Holder):\n    pass\n\n\n"
    + "class Kept:\n    def __init__(self, view: View):\n        self.view = view\n\n"
    + "    def f(self, path):\n        return listing.read(path, view=self.view)\n\n\n"
    + "class Walk:\n    foresight: Foresight\n\n\n"
    + "class MaybeWalk:\n    foresight: Foresight | None\n\n\n"
    + "class Bound:\n    view: View\n\n"
    + "    def f(self, path):\n        held = self\n\n"
    + "        def read(at):\n            return listing.read(at, view=held.view)\n\n"
    + "        return read(path)\n\n\n"
)


@pytest.mark.parametrize(
    ("caller", "raw"),
    [
        pytest.param(
            "def f(held: Holder, path):\n    return listing.read(path, view=held.view)\n",
            [],
            id="the-field-of-a-class-that-declares-it-a-view",
        ),
        pytest.param(
            "def f(held: Derived, path):\n    return listing.read(path, view=held.view)\n",
            [],
            id="a-field-a-base-declares",
        ),
        pytest.param(
            "def f(held: Timer, path):\n    return listing.read(path, view=held.view)\n",
            ["listing.read"],
            id="the-same-name-on-a-class-that-declares-no-view",
        ),
        pytest.param(
            "def f(path):\n    held = list[tuple[str, Holder]]()\n"
            + "    for name, one in held:\n        return listing.read(path, view=one.view)\n",
            [],
            id="a-part-of-a-tuple-of-a-list-made-typed",
        ),
        pytest.param(
            "def f(path, held: list[tuple[str, Holder]]):\n"
            + "    for name, one in held:\n        return listing.read(path, view=one.view)\n",
            [],
            id="a-part-of-a-tuple-of-a-parameter-annotated-a-list-of-them",
        ),
        pytest.param(
            "def f(path):\n    held = list[tuple[str, Timer]]()\n"
            + "    for name, one in held:\n        return listing.read(path, view=one.view)\n",
            ["listing.read"],
            id="a-part-of-a-tuple-whose-class-declares-no-view",
        ),
        pytest.param(
            "def f(held, path):\n    return listing.read(path, view=held.view)\n",
            ["listing.read"],
            id="a-receiver-of-no-class-the-scan-can-tell",
        ),
        pytest.param(
            "def f(held: Walk, path):\n    return listing.read(path, held.foresight)\n",
            [],
            id="a-field-a-class-declares-with-a-foresight-its-holder-reads-through",
        ),
        pytest.param(
            "def f(held: MaybeWalk, path):\n    return listing.read(path, held.foresight)\n",
            ["listing.read"],
            id="a-field-that-can-hold-no-foresight",
        ),
        pytest.param(
            "def f(one: Holder, path):\n    held = one\n"
            + "    return listing.read(path, view=held.view)\n",
            [],
            id="a-name-bound-to-an-instance-of-a-class-that-declares-it",
        ),
        pytest.param(
            "def f(one, path):\n    held = one\n    return listing.read(path, view=held.view)\n",
            ["listing.read"],
            id="a-name-bound-to-a-value-of-no-class-the-scan-can-tell",
        ),
    ],
)
def test_an_attribute_is_a_view_only_where_its_receivers_class_declares_one(
    caller: str, raw: list[str]
) -> None:
    """An attribute is a view where the class of its receiver, or a base of it, declares it one
    (a field, a property, or a ``self`` attribute assigned a view parameter), and gives the view
    where that class declares it with a foresight its holder reads through alone, never None
    (``status._Walk.foresight``): the same name on a receiver of another class, or of no class
    the scan can tell, is no view, nor is a field that can hold None. A name bound to ``self``
    or to another instance (``overlay = self``) is of its class, in a function inside too."""
    tree = ast.parse(_HOLDERS + caller)
    context = _helper_context(
        readers={("storage/listing.py", "read")},
        sources={"m.py": tree},
        imports=decide_path_resolution.Imports({"listing": "storage/listing.py"}, {}),
    )
    found = decide_path_scan.module_reads(context, tree)

    assert [call.call for call in found.raw.get("f", [])] == raw, (
        "an attribute is a view only where its receiver's class declares one"
    )
    assert "Kept.f" not in found.raw, "a self attribute assigned a view parameter is a view"
    assert "Bound.f.<locals>.read" not in found.raw, "a name bound to self is of its class"


@pytest.mark.parametrize(
    ("caller", "guarded", "raw"),
    [
        pytest.param(
            "def f(capacities):\n    return helper.resolve(capacities)\n",
            frozenset[str](),
            [],
            id="a-function-of-a-module-of-pivot-named-like-a-read",
        ),
        pytest.param(
            "def f(capacities):\n    return helper.resolve(capacities)\n",
            frozenset({"m.py"}),
            ["helper.resolve"],
            id="a-function-of-a-module-the-guard-holds-named-like-a-read",
        ),
        pytest.param(
            "def f(path):\n    return path.resolve()\n",
            frozenset[str](),
            ["path.resolve"],
            id="a-paths-own-resolve",
        ),
        pytest.param(
            "def f(path):\n    return elsewhere.resolve(path)\n",
            frozenset[str](),
            ["elsewhere.resolve"],
            id="the-same-name-on-a-module-pivot-does-not-hold",
        ),
    ],
)
def test_a_function_of_pivot_named_like_a_read_is_its_code(
    caller: str, guarded: frozenset[str], raw: list[str]
) -> None:
    """A call of a function of a module of pivot the guard does not hold, by the module's name
    (``resources.resolve``), is code of pivot, whose reads the scan finds where it is defined,
    not a read by its name; one of a module the guard holds (``state_dir.effective_access``), a
    path's own ``resolve``, or one on a name no import of pivot binds, is one."""
    tree = ast.parse("def resolve(capacities):\n    return capacities\n\n\n" + caller)
    context = _helper_context(
        sources={"m.py": tree},
        imports=decide_path_resolution.Imports({"helper": "m.py"}, {}),
    )._replace(guarded=guarded)
    found = decide_path_scan.module_reads(context, tree)

    assert [call.call for call in found.raw.get("f", [])] == raw, (
        "a function of pivot outside the guard named like a read is its code, not a read"
    )


_SWITCH_HOLDERS = (
    "class Writes:\n    def __init__(self, foresee: ForeseenStores | None):\n"
    + "        self.foresee: ForeseenStores | None = foresee\n\n\n"
    + "class Derived(Writes):\n    pass\n\n\n"
    + "class Other:\n    def __init__(self, foresee):\n        self.foresee = foresee\n\n\n"
    + "class Record(NamedTuple):\n    foresee: ForeseenStores | None\n\n\n"
    + "class Lazy:\n    def __init__(self):\n"
    + "        self.foresee: ForeseenStores | None = None\n\n"
    + "    def fill(self, made):\n        self.foresee = made\n\n\n"
    + "class Dropped:\n    def __init__(self, foresee: ForeseenStores | None):\n"
    + "        self.foresee: ForeseenStores | None = foresee\n\n"
    + "    def drop(self):\n        self.foresee = None\n\n\n"
    + "class Steps:\n    def __init__(self, foresight: Foresight | None = None):\n"
    + "        self.foresee: Foresight | None = foresight\n\n\n"
)
"""A class that sets a foresight attribute itself, a class derived from it, a class with an
attribute of that name of no type, a record whose field of that name its maker fills, two
classes that set it to None themselves (at their start, to fill it at a first need, and in a
method after it), and a class that sets it from a parameter whose None default its maker
answers for."""


@pytest.mark.parametrize(
    ("holder", "raw"),
    [
        pytest.param("Writes", [], id="an-attribute-its-class-sets-itself"),
        pytest.param("Derived", [], id="an-attribute-a-base-sets"),
        pytest.param("Other", ["os.stat"], id="the-same-name-on-another-class"),
        pytest.param("Record", ["os.stat"], id="a-field-a-records-maker-fills"),
        pytest.param("", ["os.stat"], id="a-receiver-of-no-class-the-scan-can-tell"),
        pytest.param("Lazy", ["os.stat"], id="an-attribute-its-class-sets-to-none-itself"),
        pytest.param("Dropped", ["os.stat"], id="an-attribute-a-method-sets-to-none-again"),
        pytest.param("Steps", [], id="a-foresight-attribute-set-from-a-defaulted-parameter"),
    ],
)
def test_a_write_switch_is_an_attribute_its_receivers_class_sets_itself(
    holder: str, raw: list[str]
) -> None:
    """A test of an attribute is a write switch where the class of its receiver, or a base of
    it, sets it itself, annotated with a foresight (a ``self`` attribute, a property), and sets
    it to None nowhere itself: the same name on a receiver of another class, of no class the scan
    can tell, of a record whose maker fills the field (a ``NamedTuple``'s, a dataclass's, which a
    prediction can make with None), or of a class that sets it to None (to fill it at a
    prediction's first need), is no switch, so the read in its None branch is a prediction's.
    One set from a parameter with a None default is a switch: its maker answers for that None
    (``foresight=None``)."""
    annotation = f": {holder}" if holder else ""
    tree = ast.parse(
        _SWITCH_HOLDERS
        + f"def f(held{annotation}, path):\n"
        + "    if held.foresee is None:\n        return os.stat(path)\n    return None\n"
    )
    context = _helper_context(sources={"m.py": tree})
    context = context._replace(
        resolution=context.resolution._replace(
            switches=decide_path_resolution.switch_attributes({"m.py": tree})
        )
    )
    found = decide_path_scan.module_reads(context, tree)

    assert [call.call for call in found.raw.get("f", [])] == raw, (
        "a write switch is an attribute its receiver's class sets itself"
    )


def test_a_read_made_more_times_than_its_entry_lists_is_unlisted() -> None:
    """Each read a function makes counts: an entry that lists a read's key once leaves its
    second making unlisted (``key #2``), and an entry that lists a third making the function no
    longer makes is stale."""
    tree = ast.parse("def f(path):\n    os.stat(path)\n    os.stat(path)\n")
    found = {"m.py": decide_path_scan.module_reads(_helper_context(sources={"m.py": tree}), tree)}
    once = {"m.py": {"f": {"os.stat(path)": NOT_PREDICTED}}}
    twice = {"m.py": {"f": {**once["m.py"]["f"], "os.stat(path) #2": NOT_PREDICTED}}}
    thrice = {"m.py": {"f": {**twice["m.py"]["f"], "os.stat(path) #3": NOT_PREDICTED}}}

    assert (
        {
            key: [read for read, _ in calls]
            for key, calls in _helper_unlisted_reads(found, once).items()
        },
        _helper_unlisted_reads(found, twice),
        _helper_stale_reads(found, thrice),
    ) == (
        {("m.py", "f"): ["os.stat(path) #2"]},
        {},
        {("m.py", "f"): f"{_NO_READ} of os.stat(path) #3"},
    ), "a read made once more than its entry lists is unlisted, and one made once less is stale"


_OVERLAY = (
    "from pivot import path_walk\n\n\n"
    + "class Overlay:\n    def __init__(self, backend: Backend):\n"
    + "        self.backend: Backend = backend\n\n"
    + "    def resolution(self, path) -> path_walk.PathResolution:\n"
    + "        return path_walk.resolve_path(path)\n\n"
    + "    def entry_spec(self, finder, name, path):\n"
    + "        found = self.resolution(path)\n"
    + "        if found.reached and not found.touched and self.backend.payload(found.path) is None:\n"
    + "            return finder.find_spec(name)\n"
    + "        return None\n\n\n"
    + "class RecordsBackend:\n"
    + "    def payload(self, path):\n        return self.records.get(path)\n\n"
    + "    def read_bytes(self, path):\n        payload = self.payload(path)\n"
    + "        if payload is None:\n            return open(path, 'rb').read()\n"
    + "        return payload\n\n"
    + "    def entry(self, path):\n        projected = self._projection(path)\n"
    + "        if projected is not None:\n            return projected\n"
    + "        return os.lstat(path)\n\n"
    + "".join(
        f"    def {method}(self, path):\n        return self.payload(path)\n\n"
        for method in sorted(_BACKEND_METHODS - {"entry", "read_bytes"})
    )
)
"""The shared import overlay's zipimport test over its backend and its resolution of the
archive's path, and a child's backend over its records, which implements the overlay's
``Backend`` (``restored_load.Overlay``, ``restored_records.RecordsBackend``)."""


@pytest.mark.parametrize(
    ("function", "change", "checks", "left"),
    [
        pytest.param(
            "Overlay.entry_spec",
            (
                "found.reached and not found.touched and self.backend.payload(found.path) is None",
                "found.reached",
            ),
            ["found.path", "found.reached", "found.touched", "self.backend.payload"],
            ["found.reached"],
            id="zipimport-asked-of-an-archive-a-restore-writes",
        ),
        pytest.param(
            "Overlay.entry_spec",
            ("found.reached and not found.touched and ", "found.reached and "),
            ["found.path", "found.reached", "found.touched", "self.backend.payload"],
            ["found.path", "found.reached", "self.backend.payload"],
            id="zipimport-asked-of-an-archive-reached-through-a-path-the-run-changes",
        ),
        pytest.param(
            "RecordsBackend.read_bytes",
            ("payload = self.payload(path)", "payload = None"),
            ["self.payload"],
            [],
            id="a-childs-bytes-read-for-a-file-the-run-restores",
        ),
        pytest.param(
            "RecordsBackend.entry",
            ("projected = self._projection(path)", "projected = None"),
            ["self._projection"],
            [],
            id="a-childs-entry-read-for-a-path-the-run-changes",
        ),
    ],
)
def test_the_overlays_checks_of_its_backend_are_its_checks_of_the_view(
    function: str, change: tuple[str, str], checks: list[str], left: list[str]
) -> None:
    """The shared import overlay's backend is its view (``restored_load.Backend``, which
    ``view_finder.ViewBackend`` over a prediction's view and ``restored_records.RecordsBackend``
    over a child's records implement), so a call of a method of it, ``self`` in a backend's own
    methods included, is a check (``Reads.checks``), and so is each attribute of a path's
    resolution through it (``path_walk.PathResolution``: ``found.reached``, ``found.touched``),
    which ``CHECKS`` pins for each function listed for ``VIEW``: a check
    dropped leaves the function asking the rest alone."""
    module = "restored_records.py"
    sources = {"path_walk.py": decide_path_resolution.parse("path_walk.py")}
    before, after = (
        decide_path_scan.module_reads(
            _helper_context(
                module,
                sources={**sources, module: tree},
                imports=decide_path_resolution.imported(tree),
            ),
            tree,
        )
        for tree in (ast.parse(_OVERLAY), ast.parse(_OVERLAY.replace(*change, 1)))
    )

    assert (
        sorted(call.call for call in before.checks.get(function, [])),
        sorted(call.call for call in after.checks.get(function, [])),
    ) == (checks, left), f"{function} asks its backend, and the guard holds what it asks"


_BACKENDS = "".join(
    f"class {name}:\n"
    + "".join(
        f"    def {method}(self, path):\n        return path\n\n" for method in sorted(methods)
    )
    + "\n"
    for name, methods in (
        ("RecordsBackend", _BACKEND_METHODS),
        ("Full", _BACKEND_METHODS),
        ("Partial", _BACKEND_METHODS - {"extension"}),
    )
)
"""Classes of ``restored_records.py`` that define each method the overlay's backend protocol
declares, under the name ``VIEW_CLASSES`` gives a child's backend and under another, and one that
lacks one of them (``extension``)."""


@pytest.mark.parametrize(
    ("annotation", "raw"),
    [
        pytest.param("View", [], id="the-views-protocol"),
        pytest.param("Backend", [], id="the-overlays-backend-protocol"),
        pytest.param("RecordsBackend", [], id="a-class-the-guard-names"),
        pytest.param(
            "Full", ["os.lstat"], id="a-class-that-implements-a-protocol-the-guard-does-not-name"
        ),
        pytest.param("Partial", ["os.lstat"], id="a-class-that-implements-part-of-one"),
        pytest.param("int", ["os.lstat"], id="no-view-type"),
    ],
)
def test_a_view_type_is_a_protocol_a_read_goes_through_or_a_class_the_guard_names(
    annotation: str, raw: list[str]
) -> None:
    """The view types are the protocols a read goes through (``state_dir.View``,
    ``restored_load.Backend``) and the classes that implement one the guard names
    (``decide_path_resolution.VIEW_CLASSES``: ``workspace.Foreseen``, ``view_finder.ViewBackend``):
    a class that defines each method of a protocol under another name is no view type until it is
    named (``test_the_view_classes_are_the_classes_that_implement_a_protocol``), nor is one that
    lacks one."""
    module = "restored_records.py"
    tree = ast.parse(
        _BACKENDS + f"def f(path, held: {annotation}):\n    return os.lstat(path, held)\n"
    )
    found = decide_path_scan.module_reads(_helper_context(module, sources={module: tree}), tree)

    assert [call.call for call in found.raw.get("f", [])] == raw, (
        "a view type is a protocol a read goes through or a class the guard names"
    )


def test_the_view_classes_are_the_classes_that_implement_a_protocol(
    sources: dict[str, ast.Module],
) -> None:
    """The classes of pivot that define each method a protocol of ``VIEW_PROTOCOLS`` declares are
    the view types the guard names (``VIEW_CLASSES``): a class that comes to define them fails
    here, where the scans hold reads through it as reads
    (``test_a_view_type_is_a_protocol_a_read_goes_through_or_a_class_the_guard_names``)."""
    derived = decide_path_resolution.implementing_classes(
        decide_path_resolution.definitions(sources)
    )

    assert sorted(derived) == sorted(decide_path_resolution.VIEW_CLASSES), (
        "name a new view type in decide_path_resolution.VIEW_CLASSES, or give its class another "
        + "set of methods than a view protocol's"
    )
