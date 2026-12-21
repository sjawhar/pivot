"""The guard on the reads and writes that decide a stage: in each module whose workspace reads
decide a stage in a prediction (``MODULES``), every read of a path goes through the view
(``state_dir.View``: ``workspace.DISK`` in the run, the walk's ``workspace.Foreseen`` in a
prediction), or the function that makes it is on the outside list (``OUTSIDE``) with the one
reason (``REASONS``) that fits it; and every write is a foreseen write point, or the function
that makes it is on the outside list of writes (``WRITES_OUTSIDE``) with the one reason
(``WRITE_REASONS``) that fits it.

``tests/decide_path_scan.py`` finds the reads and the writes, and says what each is, what goes
through the view, and what a foreseen write point is, on the names, types and walk of
``tests/decide_path_resolution.py``. The lists here give it the read and write names, the
functions listed with a reason that holds only where they are called (``CALLER_REASONS``), so
each new caller answers for that reason; and the functions no prediction calls, listed
``RUN_ONLY`` on the writes' outside list, whose reads are the run's.

``pr_body`` prints the module list and both outside lists as the guard comment on the pull
request gives them."""

from __future__ import annotations

import ast
import collections
from typing import TYPE_CHECKING, Literal

import pytest

from tests import decide_path_resolution, decide_path_scan

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from tests.decide_path_resolution import Call, Imports, Resolution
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
    "parameters.py",
    "ignore.py",
    "storage/member_skip.py",
    "fingerprint.py",
    "loaded_source.py",
    "import_origin.py",
    "installed_distributions.py",
    "source_provenance.py",
    "view_finder.py",
    "storage/run_writes.py",
    "executor/admission.py",
    "engine/worker_pool.py",
    "cli/helpers.py",
    "restored_load.py",
    "restored_records.py",
    "path_walk.py",
    "restored_archive.py",
)
"""Each module, by its path in the ``pivot`` package, whose workspace reads decide a stage in a
prediction, or how a prediction ends (the pool's start check, ``executor/admission.py``, which
``cli/helpers.py`` gives a prediction's foresight)."""
NAMES = frozenset(
    {
        "_get_files",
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
        "restored_in",
        "rglob",
        "samefile",
        "scandir",
        "stat",
        "statvfs",
        "walk",
    }
)
"""The name of each call that reads a path, a finder's own reads among them (``_get_files``,
zipimport's directory of an archive; ``find_loader``, a finder with no ``find_spec``), and a
loader's (``path_stats``, a source file's status; ``create_module`` and ``_imp.create_dynamic``,
which load an extension module's file)."""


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
    + "it neither writes nor makes: a property of the filesystem that no write of the run "
    + "changes, never a workspace path's presence or bytes."
)
VIEW = (
    "It is the view (``state_dir.View``), or a rule only the view reads by: ``workspace.Disk``, "
    + "the run's, reads the disk itself; ``workspace.Foreseen``, a prediction's, resolves a path "
    + "one entry at a time through its record of the run's earlier writes, in their order "
    + "(``path_walk.resolve_path``, given ``workspace.resolution_entry`` and "
    + "``resolution_searchable``): an entry the record removes is absent, an entry or directory "
    + "a restore writes is answered from the restore's record, never read on the disk, and a "
    + "write bit under a directory a read through the view found standing is the one kept "
    + "(``_reached``). Only where that resolution meets nothing the record holds does it make "
    + "the run's own call on the disk (``os.lstat`` and the like): the run's earlier writes "
    + "touched nothing on that path, so the disk answers as the run's read does. An interpreter "
    + "Pivot starts for a prediction reads by the same rule through the records of that view's "
    + "final entries it is given (``restored_records.RecordsBackend``, of "
    + "``view_finder.overlay_records``), and where a restore's symlink names a cache path, the "
    + "cache's own entry there answers where it stands, as the run reads it through that link."
)
NAMED_READ = (
    "It is itself a read of ``NAMES`` (``state_dir.effective_access``, the one access read): the "
    + "guard holds each call of it, through the view or outside it, where the call is made."
)
KERNEL = (
    "It reads what the kernel says of the system, never a workspace path's presence or bytes: a "
    + "setting under ``/proc/sys`` (``fs/protected_hardlinks``), when this process started "
    + "(``/proc/self/stat``), the longest path the root's filesystem takes (``os.pathconf``), "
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
RESOLVED_TO_DISK = (
    "It reads on the disk only a path a read through the view, in the function or in each "
    + "caller, resolved to the disk: the view's record of the run's earlier writes holds nothing "
    + "at the path or on its way there (``View.restored`` None, ``View.removed`` False, through "
    + "the view's own resolution of each link, ``Foreseen._form``; ``View.untouched``), or the "
    + "view is ``DISK``, the run's, so the disk holds what the run reads there: a file's bytes, "
    + "a link's own text, a file's status, or the entries under a directory so resolved, each "
    + "entry the record removes or a restore writes there left out of the walk "
    + "(``cache.walk_artifact_members``' filter, ``View.skipped``, ``View.restored_in``)."
)
VIEW_HELPER = (
    "It is a function of the view's own code that reads the disk where the view's record holds "
    + "nothing for a path (``workspace.scandir_entries``, ``disk_entry``, ``_mount_read_only``, "
    + "``state_dir.writable``): only the view's methods call it, so each new caller answers for "
    + "giving it a path the view resolved to the disk."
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
MODULE_FINDER = (
    "It is a search path entry's finder's own answer (``find_spec``, ``find_loader`` of a finder "
    + "with no ``find_spec``, zipimport's directory of its archive, ``_get_files``), which the "
    + "shared import overlay (``restored_load.Overlay.entry_spec``, over a prediction's view or "
    + "the records an interpreter Pivot starts is given) asks only where it does not model the "
    + "lookup itself. Python's filesystem finder it never asks: it lists the entry's directory "
    + "through the overlay and tries the finder's own suffixes there (``directory_spec``). "
    + "Zipimport it asks only of an archive the overlay's resolution reaches touching nothing the "
    + "run's earlier writes change and that no restore writes (``found.reached``, "
    + "``found.touched``, ``Backend.digest``), so it meets what the run's zipimport meets; a "
    + "changed archive is read from the bytes the overlay gives (``_archive``). Any other finder "
    + "(a third-party path hook's, a subclass of Python's with a ``find_spec`` of its own) is "
    + "asked as the disk stands before the run: a listed difference (``docs/concepts/caching.md``). "
    + "The finder is the one the entry's path hooks make as the disk stands, kept nowhere "
    + "(``import_origin.entry_finder``, a path hook called), or, for an entry no hook took on the "
    + "disk, the one a new worker's hooks make once the run's writes ran "
    + "(``Overlay._hooked_spec``), or in an interpreter Pivot starts the one that interpreter's "
    + "import system holds. A function that asks no finder itself reaches one: it asks the "
    + "overlay's lookup (``Overlay.entry_spec``, ``path_spec``, ``editable_spec``, "
    + "``extend_path``), gives it its finders (``import_origin.entry_finder`` as its importer), "
    + "or installs it in an interpreter Pivot starts (``Overlay.install``, ``pkgutil``'s "
    + "``extend_path``), so each new caller answers for the finder it gives and the lookup it "
    + "asks."
)
THIRD_PARTY_FINDER = (
    "It asks a finder of ``sys.meta_path`` other than Python's own finder as that finder stands "
    + "(``find_spec``), which the shared import overlay (``restored_load.Overlay.finder_spec``, "
    + "over a prediction's view or the records an interpreter Pivot starts is given) does only "
    + "for a finder Pivot does not resolve through it: setuptools' editable finder is resolved "
    + "through the overlay where Pivot reads its table (``restored_load.editable_mapping``); "
    + "``editables``' finder answers from its in-memory table and checks no file; any other "
    + "finder (one that wraps Python's own finder ahead of it included, and setuptools' finder "
    + "with a table Pivot does not recognise) is asked as the disk stands before the run: a "
    + "listed difference (``docs/concepts/caching.md``)."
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
    "It starts the probe interpreters of the pool's start check, which import through the "
    + "shared overlay (``restored_load.Overlay`` over ``RecordsBackend``) given every change the "
    + "run's earlier writes make, as those writes and the run's downloads leave each path "
    + "(``view_finder.overlay_records``): each import lookup there reads a changed path as they "
    + "leave it, and the disk where no record covers the path, which is the view's answer there; "
    + "a finder whose lookup Pivot does not model, and a file that code a probe runs reads "
    + "itself, outside the import system, read the disk as it stands before the run: a listed "
    + "difference (``docs/concepts/caching.md``)."
)
INTERPRETER = (
    "It asks the interpreter for a built-in or frozen module by name (``BuiltinImporter``, "
    + "``FrozenImporter``), which no file holds: it reads no path."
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
    "It only compares a view with ``DISK`` (``view is workspace.DISK``), to tell the disk's "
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
    + "covers a path; a module that interpreter's startup imported keeps that origin, as in a "
    + "worker. A kept report is reused only under the same changes and the place this process "
    + "finds the module on the disk itself (``_disk_origin``), while every read that interpreter "
    + "observed answers the same (``fingerprint.import_read``) and at the same generation of the "
    + "run's writes (``run_writes.disk_writes``). A file that code it runs reads itself, outside "
    + "the import system, is read as the disk stands before the run: a listed difference "
    + "(``docs/concepts/caching.md``)."
)
CONFIRMED_ORIGIN = (
    "It takes, for every suspect module, the answer of the interpreter that confirms where a "
    + "worker would import it, which it gives every change the run's earlier writes make through "
    + "the stage's foresight (``view_finder.overlay_records`` of ``fingerprint.scope_foresee``): "
    + "that interpreter imports each package above the module as a worker does after those "
    + "writes, and reads the disk only where no record covers a path, a module its startup "
    + "imported keeping that origin as in a worker; a file that code it runs reads itself, "
    + "outside the import system, is read as the disk stands before the run: a listed difference "
    + "(``docs/concepts/caching.md``). The first confirmation of a session also asks about every "
    + "held module this process places elsewhere on the disk itself (``_held_suspects``)."
)
START_REFUSAL = (
    "It gives no foresight (None, which its holder reads as the disk) only to the run's start, "
    + "whose steps read the disk itself (``_Planning.writes``), and to a decision plan that keeps "
    + "a refusal of the run's start (``_Planning.refusal``), which the walk gives every stage of "
    + "the order as its decision: a read through that None decides no stage."
)
NO_POOL_START = (
    "It makes a walk's record whose view at the start of the worker pool is None where the walk "
    + "sends no stage to a worker (``WalkResult.pool_start``): its one holder, the pool's start "
    + "check (``cli.helpers.refuse_as_the_pool_start``), tests it first and then checks nothing, "
    + "as a run that starts no worker makes no such check; nothing reads through that None."
)
SPELLED_OUTSIDE = (
    "It reads only the project root's resolution, and the resolution of each ancestor of a path "
    + "that lies outside the project by its spelling, to place such a path where it lands (a path "
    + "typed under a link to the project root): a path under the root by its spelling, as each "
    + "path the walk makes is (``project.normalize_path``), is placed with no read."
)

REASONS: tuple[str, ...] = (
    NOT_PREDICTED,
    CACHE_OBJECTS,
    CACHE_TREES,
    START,
    CONTROL_PATHS,
    PAST_VIEW,
    RESOLVED_TO_DISK,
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
    MODULE_FINDER,
    THIRD_PARTY_FINDER,
    MEMORY_FILE,
    VIEW_CALLABLE,
    PROBE_DISK,
    INTERPRETER,
    MANIFEST_ROW,
    FINGERPRINT_SCOPE,
    DISK_FINGERPRINT,
    DISK_IDENTITY,
    DISK_DEFAULT,
    WORKER_CONFIRM,
    CONFIRMED_ORIGIN,
    START_REFUSAL,
    NO_POOL_START,
)
"""Each reason a function may make reads outside the view for. A reason answers for the reads
a prediction makes in the function: those of a workspace path, or, where it reads none, the
paths it reads."""

CALLER_REASONS = frozenset(
    {
        NOT_PREDICTED,
        START,
        PAST_VIEW,
        RESOLVED_TO_DISK,
        VIEW_HELPER,
        RECORD_END,
        PVT_SIDECAR,
        DISK_DEFAULT,
        WORKER_CONFIRM,
        MODULE_FINDER,
    }
)
"""The reasons whose claim holds only where the function is called: no prediction calls it, it
runs at the start or the record's end, a read through the view in its caller came first, its
caller gives what it reads by in place of the disk, its caller gives the finder it asks or asks
it where the shared import overlay does not model the lookup (``MODULE_FINDER``), or its caller
gives the interpreter that confirms a worker's imports the changes its view records. A call of a
function listed with one, or of a function of a module outside ``MODULES`` that reads, that
passes it no view, is a read outside the view in the caller too (``decide_path_scan.readers``)."""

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
            "workspace.DISK in self._output_target(self._resolve_output_path(ref), ref.identity.producer, claims, returned, cache.Published(self._cache_dir), workspace.DISK)": NOT_PREDICTED
        },
        "WorkspaceStore.exists": {"path.exists()": NOT_PREDICTED},
        "WorkspaceStore.restore_problem": {
            "cache.restore_problem(checked.path, output_hash, self._cache_dir, foreseen, published=published, members=checked.members, checkout_modes=self._checkout_modes, before_swap=functools.partial(ownership.refuse_swap, self._project_root, checked.target), stale_cleanup=stale_cleanup)": PAST_VIEW
        },
        "WorkspaceStore.refuse_output_replacement_at_write": {
            "self._write_target(ref, claims, returned)": NOT_PREDICTED
        },
        "WorkspaceStore.refuse_output_replacements": {
            "workspace.DISK in ownership.refuse_output_replacements(self._project_root, replacements, lambda path: ownership.stage_members(path, claims, returned=written.get(path)), published=cache.Published(self._cache_dir), view=workspace.DISK)": NOT_PREDICTED
        },
        "WorkspaceStore.input_member_filter": {
            "self._ignore_filter.member_filter(os.path.normpath(self._input_binding(identity)))": NOT_PREDICTED
        },
    },
    "explain.py": {
        "<module>": {
            "workspace.DISK in TrackedFiles(allow_missing=False, files=None, trie=None, start=workspace.DISK)": NOT_PREDICTED
        },
        "read_locks": {
            "stage_lock.read(cache_dir=cache_dir, foresee=None)": NOT_PREDICTED,
            "stage_lock.read(cache_dir=cache_dir, foresee=None) #2": NOT_PREDICTED,
        },
    },
    "storage/ownership.py": {
        "_cached_listing": {
            "workspace.DISK in listing.read(None, output_hash, files_dir, view=workspace.DISK, published=published)": CACHE_OBJECTS
        },
        "_current_hash": {
            # Only past View.restored None and View.removed False here, once hash_file_record
            # failed
            "path.is_file()": RESOLVED_TO_DISK,
        },
        "_metadata_controls": {
            "(root / '.pivot').resolve()": CONTROL_PATHS,
            "control.resolve()": CONTROL_PATHS,
            "state_root.resolve()": CONTROL_PATHS,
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
        "is_stage_member": {
            "workspace.DISK in _is_member(pvt_path, data, members, located, cache.Published(cache_dir), workspace.DISK)": START
        },
        "paths_overlap": {"_same_location(path_a, path_b)": NOT_PREDICTED},
        "read_sidecar": {
            # Only past View.restored None and View.removed False here
            "path.is_symlink()": RESOLVED_TO_DISK,
            "track.read_pvt_file(path)": PAST_VIEW,
        },
        "read_stage_claims": {
            "workspace.DISK in stage_claims(project_root, locked, _no_commit_record(stage_name, state_dir), cache_dir=cache_dir, recorder=recorder, listing_readers=listing_readers, published=cache.Published(cache_dir), view=workspace.DISK)": NOT_PREDICTED
        },
    },
    "orphans.py": {
        "current_keys": {
            "expansion.stage_lock(producer, default_state_dir).read(cache_dir=cache_dir, foresee=None)": NOT_PREDICTED,
            "workspace.DISK in expansion.read_keys(source, producer, expansion.stage_lock(producer, default_state_dir).read(cache_dir=cache_dir, foresee=None), default_state_dir=default_state_dir, cache_dir=cache_dir, published=cache.Published(cache_dir), view=workspace.DISK)": NOT_PREDICTED,
        },
    },
    "storage/cache.py": {
        "Published._download_publishes": {
            "os.path.lexists(get_cache_path(cache_dir, key))": CACHE_OBJECTS
        },
        "Published.holds": {
            "os.path.lexists(get_cache_path(cache_dir, content_hash))": CACHE_OBJECTS
        },
        "Published.file_bytes": {"path.read_bytes()": CACHE_OBJECTS},
        "Published.file_size": {"path.stat()": CACHE_OBJECTS},
        "_checkouts_problem": {
            "os.path.realpath(checkout.target)": CACHE_OBJECTS,
            "os.path.realpath(complete)": CACHE_OBJECTS,
        },
        "_cache_object_isexec": {"cache_path.stat()": NOT_PREDICTED},
        "_checkout_problem": {
            "os.stat(checkout.target)": CACHE_OBJECTS,
            "regular_file.open_regular_file(checkout.target)": CACHE_OBJECTS,
        },
        "_cleanup_problem": {
            "_fresh_restore_orphans(path, token)": PAST_VIEW,
            "restore_staging_path(path, token)": PAST_VIEW,
        },
        "_directory_restore_mismatch": {
            "entry.is_dir(follow_symlinks=False)": NOT_PREDICTED,
            "hash_file(member)": NOT_PREDICTED,
            "member.stat()": NOT_PREDICTED,
            "os.scandir(pending.pop())": NOT_PREDICTED,
        },
        "_empty_dir_path": {"root.resolve()": NOT_PREDICTED, "target.resolve()": NOT_PREDICTED},
        "_ensure_tree_complete": {
            "hash_directory(cache_dir_path, view=workspace_mod.DISK, cache_dir=cache_dir)": CACHE_TREES,
            "workspace_mod.DISK in hash_directory(cache_dir_path, view=workspace_mod.DISK, cache_dir=cache_dir)": CACHE_TREES,
        },
        "_fresh_restore_orphans": {
            # restore_problem -> _cleanup_problem, only where View.untouched(path.parent)
            "os.scandir(path.parent)": RESOLVED_TO_DISK,
        },
        "_fstat_staged": {"os.open(path, os.O_RDONLY)": NOT_PREDICTED},
        "_get_lock_path": {"_restore_target_token(target_path)": NOT_PREDICTED},
        "_get_symlink_cache_hash": {
            "path.is_symlink()": NOT_PREDICTED,
            "workspace_mod.DISK in _symlink_cache_key(path, cache_root, workspace_mod.DISK)": NOT_PREDICTED,
            "workspace_mod.DISK in _symlink_cache_key(path, other_root, workspace_mod.DISK)": NOT_PREDICTED,
        },
        "_hardlink_problem": {
            "os.stat(source)": CACHE_OBJECTS,
            "state_dir_mod.effective_access(checkout.target, os.R_OK | os.W_OK)": CACHE_OBJECTS,
            "workspace_mod.DISK in _nearest_existing(checkout.target, workspace_mod.DISK)": CACHE_OBJECTS,
        },
        "_hash_contents": {
            # hash_file past its path.stat() (below); hash_directory for each file
            # walk_artifact_members lists there
            "open(regular_file.open_regular_file(path), 'rb', buffering=0)": RESOLVED_TO_DISK,
            "regular_file.open_regular_file(path)": PAST_VIEW,
        },
        "_is_cache_object_path": {"os.lstat(path)": CACHE_OBJECTS},
        "_is_real_object_path": {
            "os.path.islink(object_path)": CACHE_OBJECTS,
            "os.path.islink(os.path.dirname(object_path))": CACHE_OBJECTS,
        },
        "_is_same_file": {"cache_path.stat()": CACHE_OBJECTS},
        "_links_to_object": {
            "cache_path.resolve()": NOT_PREDICTED,
            "link.resolve()": NOT_PREDICTED,
            "os.readlink(link)": NOT_PREDICTED,
        },
        "_listed_tree_path": {"target.resolve()": CACHE_TREES},
        "_object_realpath": {"os.path.realpath(cache_path)": CACHE_OBJECTS},
        "_opens_object": {"os.stat(cache_path)": CACHE_OBJECTS},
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
        "_resolve_link": {
            # View.removed False here; reached by _symlink_cache_key from hash_file_record and
            # ownership.read_sidecar past View.restored None, or for a walk_artifact_members link
            "os.readlink(link)": RESOLVED_TO_DISK,
        },
        "_restore_target_token": {
            "workspace_mod.DISK in _target_token(target_path, workspace_mod.DISK)": NOT_PREDICTED
        },
        "_scan_entries.<locals>._walk": {
            "entry.is_dir()": CACHE_TREES,
            "entry.is_file()": CACHE_TREES,
            "entry.is_symlink()": CACHE_TREES,
            "os.scandir(directory)": CACHE_TREES,
        },
        "_sweep_lock_free": {
            # _sweep_lock_taken calls it only where View.untouched(lock_path)
            "os.open(lock_path, os.O_RDONLY | os.O_NONBLOCK)": RESOLVED_TO_DISK,
            "os.open(lock_path, os.O_RDWR | os.O_NONBLOCK)": RESOLVED_TO_DISK,
        },
        "_sweep_lock_taken": {"_sweep_lock_free(lock_path)": PAST_VIEW},
        "_tree_file_holds": {"hash_file(path)": CACHE_TREES},
        "_tree_file_stats": {"(tree / entry['relpath']).stat()": CACHE_TREES},
        "_tree_matches": {
            "cache_dir_path.resolve()": CACHE_TREES,
            "os.lstat(tree_file)": CACHE_TREES,
        },
        "_tree_object_mode": {"os.lstat(cache_object)": NOT_PREDICTED},
        "allow_links_from": {"os.path.realpath(root)": NOT_PREDICTED},
        "cached_listing": {
            "workspace_mod.DISK in listing.read(None, record, cache_dir, view=workspace_mod.DISK, recorded_by=recorded_by)": CACHE_OBJECTS,
            "workspace_mod.DISK in listing.read(None, record, other_files_dir, view=workspace_mod.DISK, recorded_by=recorded_by)": CACHE_OBJECTS,
        },
        "hash_directory": {
            "_hash_contents(entry.path, file_stat.st_size)": PAST_VIEW,
            # Each file walk_artifact_members lists under path, past View.restored None and
            # View.removed False here
            "entry.is_symlink()": RESOLVED_TO_DISK,
            "entry.stat()": RESOLVED_TO_DISK,
        },
        "hash_file": {
            "_hash_contents(path, file_stat.st_size)": PAST_VIEW,
            # hash_file_record (View.restored None, View.removed False), code_files._hashed
            # (code_file_hashes' View.restored None, then View.stat); else at the start or the run
            "path.stat()": RESOLVED_TO_DISK,
        },
        "hash_file_record": {"hash_file(path, state_db, pending=pending)": PAST_VIEW},
        "is_artifact_member_content": {
            # hash_directory, for a file walk_artifact_members lists there
            "path.is_symlink()": RESOLVED_TO_DISK,
        },
        "known_file_hashes": {"file_path.stat()": NOT_PREDICTED},
        "link_refusal": {"os.path.realpath(target)": CACHE_OBJECTS},
        "links_refused": {"os.path.realpath(target)": CACHE_OBJECTS},
        "resolve_cache_root": {"os.path.realpath(cache_dir)": CONTROL_PATHS},
        "restore_preflight_problem": {
            "state_dir_mod.effective_access(cache_path, os.R_OK)": CACHE_OBJECTS,
        },
        "restore_problem": {
            "_cleanup_problem(path, output_hash, before_swap, foreseen)": PAST_VIEW
        },
        "restore_staging_path": {"_restore_target_token(path)": NOT_PREDICTED},
        "unregistered_roots": {"os.path.realpath(root)": CONTROL_PATHS},
        "validate_restore_members": {
            "_empty_dir_path(path, relpath)": NOT_PREDICTED,
            "file_path.parent.resolve()": NOT_PREDICTED,
            "path.resolve()": NOT_PREDICTED,
        },
        "walk_artifact_members": {
            # hash_directory, under a path View.restored None and View.removed False, with a
            # filter that leaves out each entry the view's restores replace or removals delete
            "entry.is_dir()": RESOLVED_TO_DISK,
            "entry.is_file()": RESOLVED_TO_DISK,
            "entry.is_symlink()": RESOLVED_TO_DISK,
            "os.scandir(directory)": RESOLVED_TO_DISK,
        },
    },
    "storage/lock.py": {
        "RecordedDirectory.read_listing": {
            "workspace.DISK in listing.read(listing.output_listing_path(self.stages_dir, self.record.identity), self.record.output_hash, cache_dir, view=workspace.DISK, on_stale=listing.OnStale.QUIET)": START
        },
        "_current_held": {"os.stat(data_file)": CONTROL_PATHS},
        "_directory_records": {
            "workspace.DISK in _lock_identity(choice.path, workspace.DISK)": START,
            "workspace.DISK in _LockFile(choice.path, identity, workspace.DISK, None)": START,
        },
        "_find_stale_locks": {
            "os.walk(other_stages_dir)": RECORD_END,
            "workspace.DISK in _lock_identity(primary_path, workspace.DISK)": RECORD_END,
            "workspace.DISK in _lock_identity(other_path, workspace.DISK)": RECORD_END,
            "workspace.DISK in _LockFile(primary_path, primary_identity, workspace.DISK, None)": RECORD_END,
            "workspace.DISK in _LockFile(other_path, other_identity, workspace.DISK, None)": RECORD_END,
        },
        "_hashed_directory": {
            "listing.read_bytes(None, record, cache_dir, view=workspace.DISK, recorded_by=recorded_by)": NOT_PREDICTED,
            "listing.read_bytes(target, record, cache_dir, view=workspace.DISK, recorded_by=recorded_by)": NOT_PREDICTED,
            "workspace.DISK in listing.read_bytes(None, record, cache_dir, view=workspace.DISK, recorded_by=recorded_by)": NOT_PREDICTED,
            "workspace.DISK in listing.read_bytes(target, record, cache_dir, view=workspace.DISK, recorded_by=recorded_by)": NOT_PREDICTED,
            "workspace.DISK in listing.read_bytes_if_matching(path, record, cache_dir, view=workspace.DISK, recorded_by=recorded_by)": NOT_PREDICTED,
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
        "_read_text": {
            # Only where view is workspace.DISK, the run's
            "open(path, 'rb')": RESOLVED_TO_DISK,
            "workspace.DISK in view is workspace.DISK": DISK_IDENTITY,
        },
        "recorded_directories": {
            "_directory_records(stage_name, choice, kept)": START,
            "workspace.DISK in _choose_stage_lock(stages_dir, stage_name, other_dir, workspace.DISK, None)": START,
            "workspace.DISK in stage_lock_files(other_dir, workspace.DISK)": START,
            "workspace.DISK in stage_lock_files(stages_dir, workspace.DISK)": START,
        },
        "stages_rel_path": {
            "(state_dir / 'stages').resolve()": NOT_PREDICTED,
            "root.resolve()": NOT_PREDICTED,
        },
        "_end_lock_ordering": {"_find_stale_locks": RECORD_END},
        "<module>": {"_end_lock_ordering": RECORD_END},
    },
    "storage/artifact_lock.py": {
        "exclusive_refused": {
            "os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)": FLOCK_SUPPORT,
            "os.open(path, os.O_RDWR | os.O_NONBLOCK | os.O_CLOEXEC)": FLOCK_SUPPORT,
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
    "executor/settle.py": {
        "StepWrites.restore": {
            "stage_files.restore_outputs_to_hashes(store, outs, output_hashes, state_db, listing_lock=listing_lock, restore=False, claims=claims, published=self.published, through=self.foresight.restores)": FORESIGHT_GIVEN
        },
    },
    "expansion.py": {
        "expand_current": {
            "workspace_mod.DISK in source_keys(source, pipeline.get_stage(producer), locks[producer], default_state_dir=default_state_dir, cache_dir=cache_dir, published=cache.Published(cache_dir), resolved=resolved, workspace=None, view=workspace_mod.DISK)": START
        },
    },
    "executor/tracked_restore.py": {
        "_occupied": {"track.occupant(path)": START},
        "check_tracked": {
            "_occupied(path)": START,
            "foresee_restore(path, source.hash, source.members, cache_dir, checkout_modes, foreseen=foreseen, published=published, project_root=project_root)": START,
        },
        "foresee_restore": {
            "cache.restore_problem(path, record, cache_dir, trial, published=published, members=members, checkout_modes=checkout_modes, before_swap=functools.partial(ownership.refuse_swap, project_root, target), held_only=True)": START
        },
    },
    "storage/listing.py": {
        "_holds": {"existing_path.read_bytes()": CACHE_OBJECTS},
        "_read_cached": {
            "workspace.DISK in _unreadable_reason(cached, e, workspace.DISK)": CACHE_OBJECTS,
            "cached.read_bytes()": CACHE_OBJECTS,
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
            "workspace.DISK in _write_refusal(lmdb_path, workspace.DISK)": CONTROL_PATHS,
        },
        "has_database": {"os.path.exists(os.path.join(state_dir, 'state.lmdb'))": CONTROL_PATHS},
        "open_readonly": {
            "(state_dir / 'state.lmdb').exists()": CONTROL_PATHS,
            "os.statvfs(lmdb_path)": CONTROL_PATHS,
        },
        "database_refusal": {
            "workspace.DISK in write_lock_refused(_lmdb_path(state_dir) / _WRITE_LOCK, workspace.DISK, named=True)": CONTROL_PATHS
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
    "remote/run_cache.py": {
        "_members": {
            "workspace.DISK in listing.read(None, record, published.cache_dir, view=workspace.DISK, recorded_by=listing.RUN_CACHE_ROW_RECORDS, published=published)": CACHE_OBJECTS
        },
        "_unreadable_lock": {"open(path)": NOT_PREDICTED},
    },
    "status.py": {
        "_row_listings": {
            "workspace_mod.DISK in listing.read(None, record, published.cache_dir, view=workspace_mod.DISK, recorded_by=listing.RUN_CACHE_ROW_RECORDS, published=published)": CACHE_OBJECTS
        },
        "_walk": {
            "WalkResult(dict(known.explanations), dict(known.restored_locks), dict(known.listings), dict(known.misses), dict(known.hits), dict(known.locks), expansion.empty_expansion(), [], dict(known.errors), set(known.unprepared), dict(known.effects), remote_reads, dict(known.removed), lock.ForeseenStores.empty(None), set[str](), workspace_mod.Foreseen.empty(), None)": NO_POOL_START,
            "_WalkRows(remote_reads, store.cache_dir, jobs=jobs, listings=result.listings, effects=result.effects, published=published, prediction=view if foresee_downloads else None)": ROWS_UNFORESEEN,
            "naming.register_refuses_links(lambda: (default_state_dir, config.locate_cache_dir()), project.get_project_root(), config.get_checkout_mode_order())": CONTROL_PATHS,
        },
        "no_walk": {
            "WalkResult({}, {}, {}, {}, {}, {}, expansion.empty_expansion(), [], {}, set[str](), {}, None, {}, lock.ForeseenStores.empty(None), set[str](), workspace_mod.Foreseen.empty(), None)": NO_POOL_START
        },
        "expand_current": {
            "expansion.expand_current(pipeline, locks, waiting, default_state_dir=config.locate_state_dir(), cache_dir=config.locate_cache_dir() / 'files', fetched={**{directory_hash: members for name in locks if name in walked.effects for directory_hash, members in walked.effects[name].listings.items()}, **(fetched or {})}, resolved=walked.resolved_listing, listing_errors=listing_errors, unfingerprinted=unfingerprinted)": START,
            "walk_run_cache(order, all_stages, pipeline, remote, stage_dag=stage_graph, force=force, known=known, jobs=jobs, restorable=restorable, writes=writes)": START,
        },
        "get_import_status": {
            "_check_imports_batch(import_pvts, project_root)": START,
            "track.discover_import_pvt_files(project_root, skip=skip)": START,
        },
        "get_remote_status": {"transfer.get_local_cache_hashes(cache_dir)": CACHE_OBJECTS},
        "get_tracked_files_status": {
            "track.discover_pvt_files(project_root, skip=skip)": START,
            "track.hash_tracked(path, state_db, cache_dir=cache_dir, pending=pending)": START,
        },
        "walk_run_cache": {
            "_WalkInputs(stages=all_stages, templates=set[str](), graph=engine_graph.build_graph({}), stage_dag=stage_dag, overrides=parameters.load_params_yaml(pipeline, validate_values=False, foresee=None), checks=None, no_commit=False, removes=False, tracked=None, foresight=None, restorable=restorable, refusal=None, links_refused=None, old_instances={})": START,
            "parameters.load_params_yaml(pipeline, validate_values=False, foresee=None)": START,
        },
        "_check_imports_batch": {"import_artifact.check_for_update(pvt_path, pvt_data)": START},
    },
    "storage/track.py": {
        "_followed_mode": {"os.stat(path)": START},
        "_list_directory": {
            "entry.is_dir(follow_symlinks=False)": START,
            "os.scandir(path)": START,
        },
        "_load_pvt": {
            # read_pvt_file <- ownership.read_sidecar (View.restored None, View.removed False);
            # tracked_members (View.removed False, and no restore writes a .pvt); else the start
            "open(pvt_path)": RESOLVED_TO_DISK,
        },
        "_memo_root": {"root.resolve()": CONTROL_PATHS},
        "_open_memo": {
            "os.open(path, (os.O_RDWR if write else os.O_RDONLY) | _MEMO_OPEN)": CONTROL_PATHS
        },
        "_parsed_pvt": {"listing.tracked_listing_path(pvt_path).exists()": NOTICE},
        "_read_pvt_files": {
            "_load_pvt(pvt_path)": START,
            "data_path_for(pvt_path)": START,
            "pvt_path.is_file()": START,
            "restore_target(pvt_path, data['path'], root)": START,
        },
        "_walk": {
            "_list_directory(path)": START,
            "os.lstat(child)": START,
            "os.path.realpath(root)": START,
            "os.stat(root)": START,
        },
        "data_path_for": {"get_pvt_path(path).lstat()": START},
        "discover_import_pvt_files": {"discover_pvt_files(root, skip=other_or_skipped)": START},
        "discover_pvt_files": {
            "_read_pvt_files(candidates, root, skip, unreadable)": START,
            "_walk(root, _trusted_listings(memo, root), mount_table, record=False)": START,
        },
        "hash_tracked": {
            "cache.hash_directory(path, state_db, cache_dir=cache_dir, pending=pending, view=workspace.DISK)": START,
            "cache.hash_file_record(path, state_db, pending=pending, view=workspace.DISK)": START,
            "present_kind(path)": START,
            "workspace.DISK in cache.hash_directory(path, state_db, cache_dir=cache_dir, pending=pending, view=workspace.DISK)": START,
            "workspace.DISK in cache.hash_file_record(path, state_db, pending=pending, view=workspace.DISK)": START,
        },
        "occupant": {"_followed_mode(path)": START, "os.path.islink(path)": START},
        "present_kind": {"_followed_mode(path)": START},
        "read_pvt_file": {"_load_pvt(pvt_path)": PVT_SIDECAR},
        "refuse_unreadable_pvt_files": {
            "path.open()": START,
            "tracked_members(directory, data, cache_dir, published=cache.Published(cache_dir), view=workspace.DISK)": START,
            "workspace.DISK in tracked_members(directory, data, cache_dir, published=cache.Published(cache_dir), view=workspace.DISK)": START,
        },
        "restore_target": {
            "project.real_location_outside(data_path.parent, resolved_root)": START,
            "root.resolve()": START,
        },
        "tracked_members": {"_load_pvt(pvt_path)": PVT_SIDECAR},
    },
    "storage/workspace.py": {
        "Disk.access": {"state_dir_mod.effective_access(path, mode)": VIEW},
        "Disk.lexists": {"os.path.lexists(path)": VIEW},
        "Disk.listdir": {"os.scandir(directory)": VIEW},
        "Disk.lstat": {"os.lstat(path)": VIEW},
        "Disk.readlink": {"os.readlink(path)": VIEW},
        "Disk.realpath": {"os.path.realpath(path)": VIEW},
        "Disk.stat": {"os.stat(path)": VIEW},
        "Disk.standing": {"os.path.lexists(path)": VIEW},
        "Foreseen.access": {
            "state_dir_mod.effective_access(linked, mode)": CACHE_OBJECTS,
            "state_dir_mod.effective_access(path, mode)": VIEW,
            "state_dir_mod.effective_access(path, mode) #2": VIEW,
            "state_dir_mod.effective_access(resolved.path, mode)": VIEW,
        },
        "Foreseen._copied_after": {"os.stat(checkout.target)": CACHE_OBJECTS},
        "Foreseen.lexists": {"os.path.lexists(path)": VIEW, "os.path.lexists(path) #2": VIEW},
        "Foreseen._lstat": {"os.lstat(path)": VIEW},
        "Foreseen._stat": {
            "os.stat(path)": VIEW,
            "os.stat(path) #2": VIEW,
            "os.stat(resolved.path)": VIEW,
        },
        "Foreseen.standing": {
            "os.path.lexists(at)": VIEW,
            "os.path.lexists(path)": VIEW,
            "os.path.lexists(path) #2": VIEW,
        },
        "Foreseen._recorded_lstat": {"os.lstat(at)": VIEW},
        "Foreseen.readlink": {"os.readlink(path)": VIEW},
        "Disk.entries": {"scandir_entries(directory)": VIEW_HELPER},
        "Disk.read_only": {"_mount_read_only(path)": VIEW_HELPER},
        "Disk.writable": {"state_dir_mod.writable(directory, _no_bit)": VIEW_HELPER},
        "Foreseen.bit_kept": {"_reached(directory)": VIEW_HELPER},
        "Foreseen.entries": {
            "scandir_entries(directory)": VIEW_HELPER,
            "scandir_entries(form if walked.touched else directory)": VIEW_HELPER,
        },
        "Foreseen.import_entry": {
            "resolution_entry(path, self._entries, self._restores)": VIEW_HELPER
        },
        "Foreseen.import_searchable": {
            "resolution_searchable(path, self._entries, self._restores)": VIEW_HELPER
        },
        "Foreseen.keep_write_bit": {"_reached(directory)": VIEW_HELPER},
        "Foreseen.read_only": {
            "_mount_read_only(path)": VIEW_HELPER,
            "_mount_read_only(resolved.path)": VIEW_HELPER,
        },
        "Foreseen.writable": {
            "self.bit_kept": VIEW_HELPER,
            "self.bit_kept #2": VIEW_HELPER,
            "self.bit_kept #3": VIEW_HELPER,
            "state_dir_mod.writable(directory, self.bit_kept)": VIEW_HELPER,
            "state_dir_mod.writable(directory, self.bit_kept) #2": VIEW_HELPER,
            "state_dir_mod.writable(resolved.path, self.bit_kept)": VIEW_HELPER,
        },
        "_reached": {"os.path.realpath(directory)": VIEW_HELPER},
        "_resolution.<locals>.entry": {
            "disk_entry(candidate)": VIEW_HELPER,
            "resolution_entry(pathlib.Path(candidate), entries, restores)": VIEW_HELPER,
        },
        "_resolution.<locals>.searchable": {
            "resolution_searchable(pathlib.Path(candidate), entries, restores)": VIEW_HELPER
        },
        "_resolution.<locals>.link": {"os.readlink(at)": VIEW},
        "_entry_kind": {
            "entry.is_dir(follow_symlinks=False)": VIEW_HELPER,
            "entry.is_file(follow_symlinks=False)": VIEW_HELPER,
            "entry.is_symlink()": VIEW_HELPER,
        },
        "_mount_read_only": {"os.statvfs(path)": VIEW_HELPER},
        "disk_entry": {"os.lstat(path)": VIEW_HELPER},
        "read_bytes": {"held.read_bytes()": CACHE_OBJECTS, "path.read_bytes()": PAST_VIEW},
        "resolution_entry": {"os.lstat(path)": VIEW_HELPER},
        "resolution_searchable": {"state_dir_mod.effective_access(path, os.X_OK)": VIEW_HELPER},
        "scandir_entries": {
            "_entry_kind(entry)": VIEW_HELPER,
            "os.scandir(directory if isinstance(directory, int) else os.fspath(directory))": VIEW_HELPER,
        },
    },
    "storage/restore_record.py": {
        "Projected.status": {"os.stat(parent)": VIEW},
        "Restores.link_target": {"os.readlink(path)": VIEW},
        "Restores.mode": {"os.path.lexists(path)": VIEW, "os.stat(linked)": CACHE_OBJECTS},
        "_stands": {"os.lstat(path)": CACHE_OBJECTS},
    },
    "registry.py": {
        "_fingerprint_and_hashed": {
            "_fingerprint_through_view(stage_name, info, use_manifest_cache=use_manifest_cache, foresee=None)": DISK_FINGERPRINT
        },
    },
    "code_files.py": {
        "_hashed": {"cache.hash_file(resolved)": PAST_VIEW},
        "code_file_errors": {
            "workspace.DISK in _placed_code_files(func, code_deps, root, stage_name, workspace.DISK)": START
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
        "real_location_outside": {"path.resolve()": START},
        "relative_within": {
            "ancestor.resolve()": SPELLED_OUTSIDE,
            "base.resolve()": SPELLED_OUTSIDE,
        },
        "resolve_path": {"(get_project_root() / p).resolve()": START, "p.resolve()": START},
        "resolve_path_for_comparison": {"resolve_path(path)": START},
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
            "naming.register_refuses_links(lambda: (config.locate_state_dir(), configured), self.project_root, config.get_checkout_mode_order())": START
        },
        "_Planning.foreseen": {"return None": START_REFUSAL},
        "_loaded_state": {"discovery.require_current_source_files(pipeline, **remedy)": START},
        "_registration": {
            "naming.check_use(cache_dir, planning.project_root, state_dir)": START,
            "naming.register_refuses_links(planning.located, planning.project_root, config.get_checkout_mode_order())": START,
            "naming.register_use(cache_dir, planning.project_root, state_dir)": START,
        },
        "_resources": {
            "resources.resolve([planning.all_stages[name] for name in planning.stage_order], planning.cpu_capacity, planning.resource_capacity, templates=[planning.templates[name]['info'] for name in planning.run_templates])": START
        },
        "_tracked_files": {
            "executor_core.verify_tracked_files(project_root, writes=planning.writes, checkout_missing=planning.checkout_missing, skip=member_skip.own_member_skip(project_root, planning.all_stages, state_dir, cache_dir / 'files', foresee=foresee), tolerate_missing=planning.tolerate_missing or not refuses, tolerate_failed_restore=planning.leave_out, outputs=planning.outputs if refuses else {}, warn=planning.warn, links_refused=planning.tracked_links_refused(), published=planning.tracked_published())": START,
            "member_skip.own_member_skip(project_root, planning.all_stages, state_dir, cache_dir / 'files', foresee=foresee)": START,
            "member_skip.own_member_skip(project_root, planning.all_stages, state_dir, cache_dir / 'files', foresee=foresee) #2": START,
            "planning.tracked_links_refused()": START,
            "track.discover_pvt_files(project_root, skip=skip)": START,
        },
        "params_error": {
            "parameters.load_params_yaml(pipeline, validate_values=False, foresee=None)": START
        },
        "snapshot_errors": {"params_error(pipeline)": START},
        "_snapshot": {"snapshot_errors(planning.pipeline, planning.fingerprinting)": START},
        "<module>": {
            "_loaded_state": START,
            "_registration": START,
            "_resources": START,
            "_snapshot": START,
            "_tracked_files": START,
        },
    },
    "parameters.py": {
        "_open_no_follow": {
            "os.open(path, flags | os.O_NOFOLLOW | os.O_CLOEXEC, 420)": CONTROL_PATHS
        },
        "_params_file": {
            # load_params_yaml opens it only past View.restored None and state_dir.exists
            "open(path)": RESOLVED_TO_DISK,
        },
    },
    "ignore.py": {
        "IgnoreFilter._detect_is_dir": {"path_obj.lstat()": NOT_PREDICTED},
        "IgnoreFilter._is_stale": {
            # _snapshot <- _patterns_through past View.restored None and View.removed False of
            # .pivotignore; the other callers decide no stage
            "project_path.stat()": RESOLVED_TO_DISK,
        },
        "_load_ignore_file": {
            # _reload <- _snapshot, as IgnoreFilter._is_stale is reached
            "open(path, 'rb')": RESOLVED_TO_DISK,
        },
        "IgnoreFilter._reload": {
            "_load_ignore_file(self._project_root / '.pivotignore', '.pivotignore')": PAST_VIEW
        },
        "IgnoreFilter._snapshot": {"self._is_stale()": PAST_VIEW, "self._reload()": PAST_VIEW},
        "IgnoreFilter._patterns_through": {
            "self._snapshot()": PAST_VIEW,
            "self._snapshot() #2": PAST_VIEW,
        },
        "IgnoreFilter.check_ignore": {
            "self._detect_is_dir(path)": NOT_PREDICTED,
            "self._snapshot()": NOT_PREDICTED,
        },
        "IgnoreFilter.is_ignored": {
            "self._detect_is_dir(path)": NOT_PREDICTED,
            "self._snapshot()": NOT_PREDICTED,
        },
        "IgnoreFilter.member_filter": {"self._snapshot()": NOT_PREDICTED},
    },
    "storage/member_skip.py": {
        "_recorded": {
            "lock.recorded_directories(stages_dir, declared)": START,
            "ownership.members_reader(project_root, locked, cache_dir, foresee=None, attribute_listing_errors=attribute_listing_errors)": START,
        },
        "own_member_skip.<locals>.skip": {
            "cache.hash_file(path)": START,
            "ownership.is_stage_member(path, data, members_of(output), path, cache_dir)": START,
            "ownership.is_stage_member(path, data, other.members_of(output), path, cache_dir)": START,
            "path.is_file()": START,
        },
        "orphaned_member.<locals>.claim": {
            "project_root.resolve()": NOT_PREDICTED,
            "pvt.parent.resolve()": NOT_PREDICTED,
        },
        "orphaned_member": {"_recorded": START},
        "own_member_skip": {"_recorded": START},
    },
    "fingerprint.py": {
        "<module>": {"pathlib.Path(__file__).resolve()": LIBRARY_CODE},
        "SourceEvidence.reusable": {"self.holds_through(None)": DISK_FINGERPRINT},
        "_cached_stage_manifest": {
            "workspace.DISK in state_dir = None if _unsafe_capture_warning.get() or refused or _active_evidence_invalid() or (scope_view() is not workspace.DISK) else _producing_state_dir()": DISK_IDENTITY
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
        "_view_digest": {
            # Past View.restored None and View.removed False here, of _ask's lock.view_of(foresee)
            "open(file, 'rb')": RESOLVED_TO_DISK,
        },
        "is_library_file": {"pathlib.Path(filename).resolve()": LIBRARY_CODE},
        "scope_foresee": {"return None if scope is None else scope['foresee']": FINGERPRINT_SCOPE},
        "with_real_directory": {"os.path.realpath(os.path.dirname(absolute))": LIBRARY_CODE},
    },
    "loaded_source.py": {
        "_bytecode_reason": {
            "open(cached, 'rb')": LOADED_SOURCE,
            "os.stat(os.path.dirname(cached))": LOADED_SOURCE,
        },
        "_claim_object": {"os.path.realpath(filename)": LOADED_SOURCE},
        "_confirm": {
            "subprocess.run([sys.executable, '-c', _CONFIRM_PROGRAM, import_origin.__file__, str(report.fileno()), restored_load.__file__, restored_records.__file__, path_walk.__file__, restored_archive.__file__], input=os.fsencode(payload), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, pass_fds=(report.fileno(), *changes.fds, *(ask or ())), timeout=_CONFIRM_TIMEOUT_S, check=False)": WORKER_CONFIRM,
        },
        "_disk_origin": {"find_worker_spec(name, None)": WORKER_CONFIRM},
        "_library_code": {
            "os.path.realpath(code.co_filename)": LOADED_SOURCE,
            "os.path.realpath(source_file)": LOADED_SOURCE,
        },
        "_process_start_ns": {"open('/proc/self/stat')": KERNEL},
        "_record_initial_source": {"os.path.realpath(filename)": LOADED_SOURCE},
        "_regular_file_bytes": {
            "open(filename, 'rb', opener=lambda name, _flags: regular_file.open_regular_file(name))": START,
            "regular_file.open_regular_file(name)": START,
        },
        "_source_witness": {
            "os.path.realpath(filename)": LOADED_SOURCE,
            "os.path.realpath(source_file)": LOADED_SOURCE,
        },
        "_verified_file": {
            "open(filename, 'rb')": LOADED_SOURCE,
            "os.lstat(filename)": LOADED_SOURCE,
        },
        "changed_files": {
            "_regular_file_bytes(filename)": START,
            "os.path.realpath(filename)": START,
        },
        "changed_on_disk": {"_regular_file_bytes(filename)": START},
        "check_worker_imports": {
            "_confirm(to_confirm, view_finder.overlay_records(foresee, scratch), foresee)": CONFIRMED_ORIGIN,
            "_held_suspects(held_modules, by_value)": CONFIRMED_ORIGIN,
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
        "_held_suspects": {
            "_disk_origin": WORKER_CONFIRM,
            "_disk_origin #2": WORKER_CONFIRM,
            "_suspect_origin(name, held_modules, by_value, _disk_origin, None)": WORKER_CONFIRM,
            "_suspect_origin(top, held_modules, by_value, _disk_origin, None)": WORKER_CONFIRM,
        },
    },
    "import_origin.py": {
        "find_one": {
            "importlib.machinery.BuiltinImporter.find_spec(fullname)": INTERPRETER,
            "importlib.machinery.FrozenImporter.find_spec(fullname)": INTERPRETER,
        },
        "_namespace": {"os.path.realpath": DISK_DEFAULT},
        "of_module": {"_namespace(path, realpath)": DISK_DEFAULT, "os.path.realpath": DISK_DEFAULT},
        "of_spec": {
            "_namespace(spec.submodule_search_locations, realpath)": DISK_DEFAULT,
            "os.path.realpath": DISK_DEFAULT,
        },
        "report_worker_origins": {
            "find_spec(name, path, path_finder=changed.path_spec, package_path=loaded_path)": WORKER_CONFIRM,
            "of_module(module)": WORKER_CONFIRM,
            "of_spec(spec, realpath=changed.realpath)": WORKER_CONFIRM,
        },
        "ask_finder": {"find(fullname, search)": THIRD_PARTY_FINDER},
        "entry_finder": {"hook(entry)": MODULE_FINDER},
    },
    "installed_distributions.py": {
        "<module>": {
            "os.pathconf('/', 'PC_PATH_MAX')": KERNEL,
            "pathlib.Path(prefix).resolve()": LIBRARY_CODE,
        },
        "_file_digest": {"os.open(path, os.O_RDONLY | os.O_NONBLOCK)": LIBRARY_CODE},
        "_files_under": {"os.walk(directory)": LIBRARY_CODE},
        "_is_metadata_directory": {"child.is_dir()": LIBRARY_CODE},
        "_read": {"open(path, 'rb')": LIBRARY_CODE},
        "_real_child": {
            "os.path.islink(joined)": LIBRARY_CODE,
            "os.path.realpath(path)": LIBRARY_CODE,
        },
        "_real_dir": {"os.path.realpath(head)": LIBRARY_CODE},
        "_real_path": {"os.path.realpath(path)": LIBRARY_CODE},
        "_resolved": {"os.path.realpath(located)": LIBRARY_CODE},
        "_scan": {
            "os.path.realpath(entry or '.')": LIBRARY_CODE,
            "os.scandir(entry or '.')": LIBRARY_CODE,
        },
        "link_chain": {
            "os.path.realpath(os.path.dirname(joined))": LIBRARY_CODE,
            "os.readlink(chain[-1])": LIBRARY_CODE,
        },
    },
    "source_provenance.py": {
        "code_witness": {"os.path.realpath(filename)": LOADED_SOURCE},
        "unknown": {"os.path.realpath(filename)": LOADED_SOURCE},
    },
    "view_finder.py": {
        "ViewBackend.read_bytes": {"open(path, 'rb')": PAST_VIEW},
        "_Extensions.place": {"open(fd, 'wb', closefd=False)": MEMORY_FILE},
        "_LookupFacts.entry_finder": {
            "import_origin.entry_finder(entry, self._hook)": MODULE_FINDER
        },
        "_overlay": {
            "facts.entry_finder": MODULE_FINDER,
            "import_origin.entry_finder": MODULE_FINDER,
        },
        "find_spec": {
            "import_origin.find_spec(name, path, path_finder=reads.path_spec, ask=reads.finder_spec, package_path=package_path, seen=None if facts is None else facts.meta_path)": VIEW_CALLABLE,
            "reads.finder_spec": MODULE_FINDER,
            "reads.path_spec": MODULE_FINDER,
        },
        "lookup_fact": {"import_origin.entry_finder(key)": MODULE_FINDER},
        "meta_path_spec": {"_overlay(foresee, facts).finder_spec": MODULE_FINDER},
        "path_spec": {"overlay(foresee, observe).path_spec(name, path)": MODULE_FINDER},
        "held_origin": {
            "import_origin.of_module(module, realpath=reads.realpath)": VIEW_CALLABLE,
            "import_origin.of_spec(namespace_spec(spec.name, parent, foresee, observe=observe), realpath=reads.realpath)": VIEW_CALLABLE,
        },
    },
    "executor/admission.py": {
        "_native_environment": {
            "importlib.machinery.BuiltinImporter.find_spec('posix')": INTERPRETER
        },
        "_probe_child": {
            "subprocess.run([*command, str(report.fileno()), restored_load.__file__, restored_records.__file__, path_walk.__file__, restored_archive.__file__], input=os.fsencode('\\x00'.join(fields)), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, pass_fds=(report.fileno(), *changes.fds, *(ask or ())), env=environment, timeout=loaded_source._CONFIRM_TIMEOUT_S, check=False)": PROBE_DISK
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
        "WorkerPool._replace_executor": {
            "executor_core.create_executor(self._max_workers, idle_timeout_s=idle_timeout_s)": NOT_PREDICTED,
            "executor_core.create_fresh_executor(self._max_workers, idle_timeout_s=idle_timeout_s)": NOT_PREDICTED,
            "executor_core.restart_workers(self._max_workers, warm_workers=warm_workers, idle_timeout_s=idle_timeout_s)": NOT_PREDICTED,
        },
        "WorkerPool._has_stale_user_code": {"_file_stamp(path)": NOT_PREDICTED},
        "WorkerPool._restamp_user_code_files": {"_file_stamp(path)": NOT_PREDICTED},
        "WorkerPool._stamp_coordinator_user_code": {
            "_file_stamp(path)": NOT_PREDICTED,
            "worker.user_code_files()": NOT_PREDICTED,
        },
        "WorkerPool.restart": {
            # The run's reload, before its next run starts any worker
            "refuse_hidden_dependencies(loader_modules, None)": NOT_PREDICTED,
            "self._replace_executor(self._idle_timeout_s, warm_workers=max_workers)": NOT_PREDICTED,
            "self._restamp_user_code_files()": NOT_PREDICTED,
        },
        "WorkerPool.start": {
            "executor_core.create_executor(self._max_workers, idle_timeout_s=idle_timeout_s)": NOT_PREDICTED,
            "self._has_stale_user_code()": NOT_PREDICTED,
            "self._replace_executor(idle_timeout_s)": NOT_PREDICTED,
            "self._replace_executor(idle_timeout_s) #2": NOT_PREDICTED,
            "self._restamp_user_code_files()": NOT_PREDICTED,
            "self._stamp_coordinator_user_code()": NOT_PREDICTED,
        },
        "_file_stamp": {
            "os.stat(path)": NOT_PREDICTED,
            "pathlib.Path(path).read_bytes()": NOT_PREDICTED,
        },
    },
    "cli/helpers.py": {
        "expand_mapped_stages": {
            "status_mod.expand_current(get_pipeline(), remote, force=force, fetched=fetched, known=known, jobs=batch.DEFAULT_CONCURRENCY if jobs is None else jobs, pullable=pullable, restorable=restorable, listing_errors=listing_errors, writes=writes)": START
        },
        "refuse_as_the_tui_starts": {
            # repro and run call it before their start, and so before any write of the run
            "admission.refuse_hidden_dependencies(discovery.import_session_root(), (), executor_core.TRACKER_CHILDREN, None)": START
        },
        "resolve_run_targets": {"expand_mapped_stages(writes=False)": START},
        "restorable_tracked_files": {
            "naming.register_refuses_links(lambda: (state_dir(), cache_dir.parent), project_root, checkout_modes)": CONTROL_PATHS,
            "pathlib.Path(path).exists()": START,
            "track_mod.tracked_members(pathlib.Path(path), data, cache_dir, published=published, view=workspace.DISK)": START,
            "workspace.DISK in track_mod.tracked_members(pathlib.Path(path), data, cache_dir, published=published, view=workspace.DISK)": START,
            "tracked_restore.foresee_restore(pathlib.Path(path), record, members, cache_dir, checkout_modes, foreseen=foreseen, published=published, project_root=project_root)": START,
        },
    },
    "restored_load.py": {
        "Overlay._dispatch": {"self._returned(code, frame, value[0])": MODULE_FINDER},
        "Overlay._extension": {
            # Overlay.install's created asks it only where Overlay._changed(spec.origin); here of
            # the backend's resolution of the origin where no restore writes it (Backend.digest
            # None), else of the backend's private copy (Backend.extension)
            "_imp.create_dynamic(made)": RESOLVED_TO_DISK,
        },
        "Overlay._hooked_spec": {
            "finder.find_spec(name, target)": MODULE_FINDER,
            "hook(entry)": MODULE_FINDER,
            "self.entry_spec(entry, name, finder, target)": MODULE_FINDER,
        },
        "Overlay._install_observer": {
            "self._dispatch": MODULE_FINDER,
            "self._dispatch #2": MODULE_FINDER,
            "self._patch_pkgutil()": MODULE_FINDER,
        },
        "Overlay._install_observer.<locals>.loaded": {"self._patch_pkgutil()": MODULE_FINDER},
        "Overlay._patch_pkgutil": {
            "self.extend_path": MODULE_FINDER,
            "self.extend_path #2": MODULE_FINDER,
        },
        "Overlay._returned": {"self._patch_pkgutil()": MODULE_FINDER},
        "Overlay.editable_spec": {"self.path_spec(fullname, [mapping[parent]])": MODULE_FINDER},
        "Overlay.entry_spec": {
            "finder._get_files()": MODULE_FINDER,
            "finder.find_spec(name, target)": MODULE_FINDER,
            "finder.find_spec(name, target) #2": MODULE_FINDER,
            "self._hooked_spec(entry, name, target)": MODULE_FINDER,
            "self._hooked_spec(entry, name, target) #2": MODULE_FINDER,
        },
        "Overlay.extend_path": {
            "finder.find_loader(final)": MODULE_FINDER,
            "self.entry_spec(entry, final, finder)": MODULE_FINDER,
        },
        "Overlay.finder_spec": {
            "finder.find_spec(name, search)": THIRD_PARTY_FINDER,
            "self.editable_spec(mapping, name)": MODULE_FINDER,
        },
        "Overlay.install": {"self._install_observer(tool, started)": MODULE_FINDER},
        "Overlay.install.<locals>.created": {
            # Only where Overlay._changed(spec.origin) is False: the backend's resolution of the
            # file meets nothing the run's earlier writes leave
            "create_module(loader, spec)": RESOLVED_TO_DISK,
        },
        "Overlay.install.<locals>.stats": {
            # Only where Overlay._changed(path) is False, as created
            "path_stats(loader, path)": RESOLVED_TO_DISK,
        },
        "Overlay.path_spec": {"self.entry_spec(entry, name, self._importer(entry))": MODULE_FINDER},
        "_EditableFind.__call__": {
            "self.overlay.editable_spec(self.mapping, fullname)": MODULE_FINDER
        },
        "_EntryFinder.find_spec": {
            "self.overlay.entry_spec(self.entry, fullname, self.finder, target)": MODULE_FINDER
        },
    },
    "restored_records.py": {
        "RecordsBackend._projection": {"_os.lstat(path)": VIEW, "_os.lstat(path) #2": VIEW},
        "RecordsBackend.entry": {"_os.lstat(path)": VIEW},
        "RecordsBackend.link": {"_os.readlink(path)": VIEW},
        "RecordsBackend.listdir": {"_os.listdir(path)": VIEW},
        "RecordsBackend.read_bytes": {"open(held, 'rb')": VIEW, "open(path, 'rb')": VIEW},
        "RecordsBackend.searchable": {"_os.access(path, 1, effective_ids=True)": VIEW},
    },
}
"""Each read outside the view, by module, the qualified name of the function that makes it, and
the read as written (``Call.key``: a call with its arguments, a use of the disk with the call or
statement it stands in), with its reason. Each making of a read counts: one its function makes
again is listed again, the ``n``-th as ``key #n`` (``decide_path_scan.keyed``). A read added to
a listed function, made once more, or whose arguments change, is unlisted until its own entry
is added."""

CHECKED_REASONS = frozenset(
    {PAST_VIEW, CACHE_OBJECTS, MODULE_FINDER, VIEW, RESOLVED_TO_DISK, VIEW_HELPER}
)
"""The reasons whose claim rests on what the view or the run's downloads answer: a read through
the view found an entry standing or resolved a path to the disk, what the run's downloads
publish (``cache.Published``) holds a cache object, the shared import overlay asks a finder only
where its backend found the entry untouched by the run's earlier writes, or the view itself
reads the disk only where its record of those writes holds nothing for the path (the overlay's
backend asking its records first)."""

WORKSPACE_REASONS = frozenset({PAST_VIEW, PVT_SIDECAR, VIEW, VIEW_HELPER})
"""The reasons a raw filesystem call on a workspace path rests on: what a read through the view
found standing, a sidecar the view found standing, and the view's own reads. Only a view's own
code makes such a call (``_helper_view_code``); a function anywhere else asks the view, which
reads the disk only where the run's earlier writes touch nothing on the path."""

VIEW_RECORD = frozenset(
    {
        ("storage/restore_record.py", "Projected.status"),
        ("storage/restore_record.py", "Restores.link_target"),
        ("storage/restore_record.py", "Restores.mode"),
        ("state_dir.py", "writable"),
    }
)
"""The functions of the view's own record of the run's restores (``restore_record.Restores``,
which ``workspace.Foreseen`` answers from) and of its write-bit check (``state_dir.writable``,
which only ``Disk.writable`` and ``Foreseen.writable`` call): a view's own code."""

CHECKS: dict[str, dict[str, tuple[str, ...]]] = {
    "storage/store.py": {
        "WorkspaceStore.restore_problem": ("foreseen.workspace.restore",),
    },
    "storage/ownership.py": {
        "_current_hash": (
            "cache.hash_file_record",
            "view.removed",
            "view.restored",
        ),
        "read_sidecar": (
            "published.file_bytes",
            "published.linked_bytes",
            "published.linked_bytes",
            "view.removed",
            "view.restored",
        ),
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
        "_checkouts_problem": (
            "_checkout_problem",
            "_link_place",
            "_write_problem",
            "_write_problem",
            "foreseen.workspace.writable",
            "removal.swap_problem",
            "state_dir_mod.is_dir",
        ),
        "_checkout_problem": (
            "_already_checked_out",
            "removal.swap_problem",
            "workspace.keep_write_bit",
        ),
        "_cleanup_problem": (
            "_target_token",
            "foreseen.workspace.remove",
            "foreseen.workspace.untouched",
            "removal.clear_problem",
            "state_dir_mod.is_dir",
        ),
        "_resolve_link": (
            "view.removed",
            "view.resolve",
        ),
        "_sweep_lock_taken": (
            "artifact_lock.flock_refused",
            "view.landing",
            "view.untouched",
        ),
        "hash_directory": (
            "published.sizes_of",
            "view.removed",
            "view.restored",
            "view.restored_in",
            "view.skipped",
            "walk_artifact_members",
        ),
        "hash_file_record": (
            "published.link_key",
            "published.link_key",
            "view.removed",
            "view.restored",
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
            "published.file_size",
            "published.file_size",
            "removal.swap_problem",
            "state_dir_mod.is_dir",
            "view.access",
            "view.apply",
            "view.remove",
        ),
        "walk_artifact_members": (
            "_cache_object_key",
            "published.link_key",
            "published.link_key",
            "walk_artifact_members",
        ),
        "is_artifact_member_content": ("_cache_object_key",),
    },
    "storage/lock.py": {
        "_read_text": ("workspace.read_bytes",),
    },
    "remote/run_cache.py": {
        "_members": ("published.cache_dir",),
    },
    "status.py": {
        "_row_listings": ("published.cache_dir",),
    },
    "code_files.py": {
        "_hashed": ("view.stat",),
    },
    "parameters.py": {
        "_params_file": ("foresee.published.file_bytes",),
    },
    "ignore.py": {
        "IgnoreFilter._patterns_through": (
            "published.file_bytes",
            "view.removed",
            "view.restored",
        ),
    },
    "fingerprint.py": {
        "_view_digest": (
            "view.removed",
            "view.restored",
        ),
    },
    "storage/stage_files.py": {
        "restore_outputs_to_hashes": ("_checked_hash", "_record_changed"),
    },
    "storage/workspace.py": {
        "Foreseen.access": (
            "self._walk",
            "self.removed",
            "self.removed",
        ),
        "Foreseen._lstat": ("self._recorded_lstat",),
        "Foreseen._recorded_lstat": ("self._deletes_entry", "self._walk"),
        "Foreseen.entries": (
            "self._gone",
            "self._restored_at",
            "self._walk",
            "self.removed",
        ),
        "Foreseen.keep_write_bit": ("self._add_bit",),
        "Foreseen.read_only": ("DISK.read_only", "self._walk"),
        "Foreseen.writable": ("self._walk", "self.access", "self.removed"),
        "Foreseen._stat": ("self._walk",),
        "Foreseen.lexists": ("self._recorded_lstat",),
        "Foreseen.readlink": ("self._lstat", "self._walk"),
        "Foreseen.standing": (
            "self._walk",
            "self.removed",
        ),
        "read_bytes": (
            "published.file_bytes",
            "view.removed",
            "view.restored",
        ),
    },
    "view_finder.py": {
        "ViewBackend.read_bytes": ("self.foresee.published.file_bytes", "self.view.restored"),
    },
    "restored_load.py": {
        "Overlay._extension": ("self.backend.extension",),
        "Overlay.entry_spec": (
            "found.path",
            "found.reached",
            "found.touched",
            "self.backend.digest",
        ),
    },
    "restored_records.py": {
        "RecordsBackend.entry": ("self._projection",),
        "RecordsBackend.link": ("self._projection",),
        "RecordsBackend.listdir": ("self._projection",),
        "RecordsBackend.read_bytes": ("self._asked", "self._projection"),
        "RecordsBackend.searchable": ("self._projection",),
    },
}
"""Each function with a read ``OUTSIDE`` lists for one of ``CHECKED_REASONS``, by module and
qualified name, with what it asks the view and the run's downloads (``Reads.checks``): each call
of a method of a view, each call that gives the view to a function of pivot that asks it itself
(``ReadContext.checkers``), and each attribute of a ``cache.Published`` it uses, as written,
sorted. The guard holds each function to exactly these, so a check dropped from it (or one added)
fails until its reasons are read again; it holds only that each check is made, not that it comes
before the read it guards. A function that asks neither, as its callers ask for it, has none."""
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
    + "file); saves the database's best-effort caches (file hashes, fingerprints), each entry of "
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
    + "directory or in memory: the anonymous file the interpreter writes its report to "
    + "(``tempfile.TemporaryFile``, unlinked as it is made: the one confirming where a worker "
    + "would import a module, ``loaded_source._confirm``; a probe of the pool's start check, "
    + "``admission._probe_child``), or a private copy of an extension module a restore of the "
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

WRITE_REASONS: tuple[str, ...] = (
    RUN_ONLY,
    TURNED_OFF,
    FLOCK_PROBE,
    CONTROL_WRITES,
    TEMPORARY_FILES,
    CHILD_CACHES,
    DATABASE_WRITE,
    HANDLE_RELEASE,
)
"""Each reason a function may make writes outside a foreseen write point for."""

WRITE_CALLER_REASONS = frozenset({RUN_ONLY, TURNED_OFF, DATABASE_WRITE})
"""The write reasons whose claim holds only where the function is called: no prediction calls it,
each caller withholds what its writes need, or each caller decides what it writes. A call of a
function listed with one is a write in the caller too; a function listed with any other write
reason (``FLOCK_PROBE``, ``CONTROL_WRITES``, ``TEMPORARY_FILES``, ``CHILD_CACHES``,
``HANDLE_RELEASE``) holds it wherever it is called, so its callers answer for nothing
(``decide_path_scan.write_helpers``)."""

WRITES_OUTSIDE: dict[str, dict[str, str]] = {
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
        "_sweep_lock_free": FLOCK_PROBE,
        "_writable_directories": RUN_ONLY,
        "atomic_write_file": RUN_ONLY,
        "copy_to_cache": RUN_ONLY,
        "linked_tree": RUN_ONLY,
        "missing_cache_objects": RUN_ONLY,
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
        "_write_restart_proof": RUN_ONLY,
        "_write_serialized": RUN_ONLY,
        "remove_stage_files": RUN_ONLY,
    },
    "storage/artifact_lock.py": {
        "LocalFlockLockService._lock_one": RUN_ONLY,
        "LocalFlockLockService.acquire_many": RUN_ONLY,
        "LockHandle.release": HANDLE_RELEASE,
        "exclusive_refused": FLOCK_PROBE,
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
    "loaded_source.py": {
        "_confirm": TEMPORARY_FILES,
    },
    "executor/admission.py": {
        "_probe_child": TEMPORARY_FILES,
    },
    "view_finder.py": {
        "_Extensions.place": TEMPORARY_FILES,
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
        WRITE_NAMES,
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


def _helper_checks(found: Mapping[str, Reads]) -> dict[tuple[str, str], tuple[str, ...]]:
    """What each function with a read ``OUTSIDE`` lists for one of ``CHECKED_REASONS`` asks the
    view and the run's downloads (``Reads.checks``), sorted, by module and function, where it
    asks anything."""
    found_checks = {
        (module, function): tuple(
            sorted(call.call for call in found[module].checks.get(function, []))
        )
        for module in found
        for function, given in OUTSIDE.get(module, {}).items()
        if CHECKED_REASONS & set(given.values())
    }
    return {key: checks for key, checks in found_checks.items() if checks}


def _helper_unchecked(found: Mapping[str, Reads]) -> dict[tuple[str, str], str]:
    """Each function, by module and function, whose checks (``_helper_checks``) are not those
    ``CHECKS`` gives it."""
    asked = _helper_checks(found)
    pinned = {
        (module, function): checks
        for module in found
        for function, checks in CHECKS.get(module, {}).items()
    }
    return {
        key: f"asks {asked.get(key, ())}, where CHECKS gives {pinned.get(key, ())}"
        for key in sorted(asked.keys() | pinned.keys())
        if asked.get(key, ()) != pinned.get(key, ())
    }


def _helper_read_findings(found: Mapping[str, Reads]) -> dict[tuple[str, str], list[str]]:
    """What the read guard holds against ``found``, by module and function: each read outside
    the view ``OUTSIDE`` does not list, each entry of it for these modules that no longer fits,
    and each function whose checks are not those ``CHECKS`` gives."""
    findings = collections.defaultdict[tuple[str, str], list[str]](list)
    for key, calls in _helper_unlisted_reads(found, OUTSIDE).items():
        findings[key].append("unlisted: " + ", ".join(read for read, _ in calls))
    entries = {module: OUTSIDE[module] for module in found if module in OUTSIDE}
    for key, why in _helper_stale_reads(found, entries).items():
        findings[key].append(why)
    for key, why in _helper_unchecked(found).items():
        findings[key].append(why)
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


def _helper_with_call(module: str, function: str, call: str) -> ast.Module:
    """``module``, parsed from pivot's source, with ``function`` making the call ``call`` first."""
    tree = decide_path_resolution.parse(module)
    functions = decide_path_scan.module_reads(_helper_context(module), tree).functions
    functions[function].body[:0] = ast.parse(call).body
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
        + "function with the callees it reads as written. Each function with a read listed "
        + "for a reason that rests on what the view or the run's downloads answer makes "
        + "exactly the checks of them that `CHECKS` gives it.",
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
def read_contexts(sources: dict[str, ast.Module]) -> dict[str, ReadContext]:
    return decide_path_scan.read_contexts(
        sources,
        MODULES,
        _helper_listed(),
        {module: _helper_run_alone(module) for module in MODULES},
        NAMES,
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
def write_contexts(sources: dict[str, ast.Module]) -> dict[str, WriteContext]:
    return decide_path_scan.write_contexts(
        sources, MODULES, WRITE_NAMES, _helper_write_stops(), _helper_write_fallback()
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
    reads: dict[str, Reads],
) -> None:
    """Each function with a read ``OUTSIDE`` lists for one of ``CHECKED_REASONS`` asks the view
    and the run's downloads exactly what ``CHECKS`` gives it (``Reads.checks``): a check dropped
    from it, or one added, fails until its reasons are read again."""
    unchecked = _helper_unchecked(reads)

    assert unchecked == {}, (
        "read these functions' listed reasons again, then give CHECKS what each asks the view "
        + f"and the run's downloads: {_helper_lines(unchecked)}"
    )


def _helper_view_code(module: str, function: str, view_classes: frozenset[tuple[str, str]]) -> bool:
    """Whether ``function`` of ``module`` is a view's own code: in the view's own module
    (``storage/workspace.py``), a method of a view type (``decide_path_resolution
    .view_classes``: ``view_finder.ViewBackend``, a child's ``restored_records.RecordsBackend``),
    or part of the view's own record (``VIEW_RECORD``)."""
    return (
        module == decide_path_resolution.VIEW_MODULE
        or (module, function.partition(".")[0]) in view_classes
        or (module, function) in VIEW_RECORD
    )


def _helper_bypasses(
    found: Mapping[str, Reads],
    view_classes: frozenset[tuple[str, str]],
    outside: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> dict[tuple[str, str], list[str]]:
    """Each raw filesystem call (a read that is neither a call of a function of pivot nor a use
    of the disk) that ``outside`` lists for one of ``WORKSPACE_REASONS``, by module and function,
    outside a view's own code (``_helper_view_code``)."""
    bypasses = {
        (module, function): [
            key
            for key, call in decide_path_scan.keyed(calls)
            if call.helper is None
            and not call.disk
            and outside.get(module, {}).get(function, {}).get(key) in WORKSPACE_REASONS
        ]
        for module, reads_of in found.items()
        for function, calls in reads_of.raw.items()
        if not _helper_view_code(module, function, view_classes)
    }
    return {key: calls for key, calls in bypasses.items() if calls}


def test_only_a_views_own_code_reads_a_workspace_path_on_the_disk(
    reads: dict[str, Reads], read_contexts: dict[str, ReadContext]
) -> None:
    """No raw filesystem call reads a workspace path on a prediction's way outside a view's own
    code (``storage/workspace.py``, a view type's methods): an entry of ``OUTSIDE`` for one of
    ``WORKSPACE_REASONS`` elsewhere (a ``statvfs``, an ``rglob``, a ``scandir`` past a check
    through the view) is a read the view has a call for, or gains one for."""
    view_classes = read_contexts["storage/workspace.py"].resolution.classes.view_classes
    bypasses = _helper_bypasses(reads, view_classes, OUTSIDE)

    assert bypasses == {}, (
        "read these workspace paths through the view, not on the disk past it: "
        + _helper_lines(bypasses)
    )


_BACKEND = (
    "class Records:\n"
    + "".join(
        f"    def {method}(self, path):\n        return path\n\n"
        for method in ("entry", "link", "searchable", "listdir", "digest", "read_bytes")
    )
    + "    def extension(self, path):\n        return os.statvfs(path)\n\n\n"
)
"""A class that implements the shared import overlay's backend (``restored_load.Backend``): a
view type, as a child's ``restored_records.RecordsBackend`` is."""


@pytest.mark.parametrize(
    ("module", "source", "function", "listed", "bypasses"),
    [
        pytest.param(
            "state_dir.py",
            "def on_read_only(path, view: View):\n"
            + "    if view.removed(path):\n        return None\n    return os.statvfs(path)\n",
            "on_read_only",
            {"os.statvfs(path)": PAST_VIEW},
            {("state_dir.py", "on_read_only"): ["os.statvfs(path)"]},
            id="a-statvfs-past-a-check-through-the-view",
        ),
        pytest.param(
            "storage/lock.py",
            "def find(stages_dir, view: View):\n"
            + "    return [p for p in stages_dir.rglob('*.lock') if not view.removed(p)]\n",
            "find",
            {"stages_dir.rglob('*.lock')": PAST_VIEW},
            {("storage/lock.py", "find"): ["stages_dir.rglob('*.lock')"]},
            id="an-rglob-past-a-check-through-the-view",
        ),
        pytest.param(
            "storage/ownership.py",
            "def walk(top, view: View):\n"
            + "    return [e for e in os.scandir(top) if view.skipped(top) is None]\n",
            "walk",
            {"os.scandir(top)": PAST_VIEW},
            {("storage/ownership.py", "walk"): ["os.scandir(top)"]},
            id="a-scandir-past-the-views-entries",
        ),
        pytest.param(
            "storage/workspace.py",
            "def on_read_only(path):\n    return os.statvfs(path)\n",
            "on_read_only",
            {"os.statvfs(path)": VIEW},
            {},
            id="the-views-own-module",
        ),
        pytest.param(
            "restored_records.py",
            _BACKEND,
            "Records.extension",
            {"os.statvfs(path)": VIEW},
            {},
            id="a-view-types-own-method",
        ),
        pytest.param(
            "storage/cache.py",
            "def object_device(cache_path):\n    return os.statvfs(cache_path)\n",
            "object_device",
            {"os.statvfs(cache_path)": CACHE_OBJECTS},
            {},
            id="a-cache-object",
        ),
    ],
)
def test_a_listed_workspace_read_outside_a_views_code_fails_the_guard(
    module: str,
    source: str,
    function: str,
    listed: dict[str, str],
    bypasses: dict[tuple[str, str], list[str]],
) -> None:
    """A raw filesystem call on a workspace path that ``OUTSIDE`` lists, so the list checks pass,
    fails the guard where it is outside a view's own code (an ``os.statvfs`` as
    ``state_dir.on_read_only`` made one, an ``rglob`` as ``lock.find_orphaned_locks`` made one, a
    ``scandir`` past the view's entries), and passes in the view's own module or a view type's
    method, or where its reason is no workspace read's (a cache object's)."""
    tree = ast.parse(source)
    context = _helper_context(module, sources={module: tree})
    found = {module: decide_path_scan.module_reads(context, tree)}
    outside = {module: {function: listed}}
    view_classes = context.resolution.classes.view_classes

    assert (
        _helper_unlisted_reads(found, outside),
        _helper_bypasses(found, view_classes, outside),
    ) == ({}, bypasses), "a listed workspace read outside a view's own code fails the guard"


@pytest.mark.parametrize(
    ("read", "calls"),
    [
        pytest.param("os.path.realpath(path)", ["os.path.realpath"], id="realpath"),
        pytest.param("path.resolve()", ["path.resolve"], id="resolve"),
        pytest.param("os.walk(path)", ["os.walk"], id="walk"),
        pytest.param("os.lstat(path)", ["os.lstat"], id="lstat"),
        pytest.param("open(path)", ["open"], id="open"),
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
            "path_forms.forms(workspace.DISK, path)",
            ["path_forms.forms", "workspace.DISK"],
            id="a-read-of-the-disk",
        ),
        pytest.param(
            "listing.read(None, record, cache_dir, view=workspace.DISK)",
            ["workspace.DISK"],
            id="the-disk-given-as-the-view",
        ),
        pytest.param(
            "disk = workspace.DISK\nlisting.read(None, record, cache_dir, view=disk)",
            ["workspace.DISK"],
            id="a-variable-bound-to-the-disk",
        ),
        pytest.param(
            "listing.read(None, record, cache_dir, view=workspace.Disk())",
            ["workspace.Disk()"],
            id="a-disk-made",
        ),
        pytest.param(
            "if (find := getattr(finder, 'find_spec', None)) is not None:\n    find(name)",
            ["find"],
            id="H5b-a-read-bound-by-a-walrus",
        ),
        pytest.param("for hook in sys.path_hooks:\n    hook(path)", ["hook"], id="H8b-a-path-hook"),
        pytest.param("finder._get_files()", ["finder._get_files"], id="H8-an-archives-directory"),
        pytest.param(
            "finder.find_loader(name)", ["finder.find_loader"], id="H-a-legacy-finders-loader"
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
            "class Records:\n"
            + "".join(
                f"    def {method}(self, path):\n        return path\n\n"
                for method in (
                    "entry",
                    "link",
                    "searchable",
                    "listdir",
                    "digest",
                    "read_bytes",
                    "extension",
                )
            )
            + "    def skipped(self, directory):\n        return self.resolve(directory)\n",
            frozenset[str](),
            {},
            id="self-of-a-view-type",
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
            "def f(path):\n    return listing.read(path, view=workspace.DISK)\n",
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
            "def f(path):\n    return listing.read(path, view=workspace.DISK)\n",
            frozenset[str](),
            {"f": ["workspace.DISK"]},
            id="the-disk-given-as-the-view-elsewhere",
        ),
        pytest.param(
            "def f(path):\n    return path_forms.forms(workspace.DISK, path)\n",
            frozenset[str](),
            {"f": ["path_forms.forms", "workspace.DISK"]},
            id="a-read-of-the-disk-elsewhere",
        ),
        pytest.param(
            "def f(path):\n    view = workspace.DISK\n    return view.lstat(path)\n",
            frozenset[str](),
            {"f": ["workspace.DISK", "view.lstat"]},
            id="a-name-bound-to-the-disk-elsewhere",
        ),
        pytest.param(
            "def f(path):\n    disk = workspace.DISK\n    return listing.read(path, view=disk)\n",
            frozenset[str](),
            {"f": ["workspace.DISK"]},
            id="a-variable-bound-to-the-disk-given-as-the-view",
        ),
        pytest.param(
            "def f(path):\n    return listing.read(path, view=workspace.Disk())\n",
            frozenset[str](),
            {"f": ["workspace.Disk()"]},
            id="a-disk-made-given-as-the-view",
        ),
        pytest.param(
            "def f(path, view: state_dir.View | None):\n"
            + "    return listing.read(path, view=view if view is not None else workspace.DISK)\n",
            frozenset[str](),
            {"f": ["workspace.DISK"]},
            id="a-conditional-choosing-the-disk",
        ),
        pytest.param(
            "def f(path, view: state_dir.View = workspace.DISK):\n"
            + "    return listing.read(path, view=view)\n",
            frozenset[str](),
            {"f": ["workspace.DISK"]},
            id="the-disk-as-a-default",
        ),
        pytest.param(
            "def f(path):\n    return listing.read(path, view=workspace.Foreseen.empty())\n",
            frozenset[str](),
            {},
            id="a-foreseen-made-in-place",
        ),
        pytest.param(
            "def f(path, view: View, foresee: ForeseenStores | None):\n"
            + "    if foresee is None:\n"
            + "        return listing.read(path, view=workspace.DISK)\n"
            + "    return listing.read(path, view=view)\n",
            frozenset[str](),
            {},
            id="the-disk-in-the-runs-branch-of-a-write-switch",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    if foresee is not None:\n"
            + "        return listing.read(path, view=workspace.DISK)\n"
            + "    return None\n",
            frozenset[str](),
            {"f": ["workspace.DISK"]},
            id="the-disk-in-a-predictions-branch",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    if foresee is not None:\n"
            + "        return None\n"
            + "    return listing.read(path, view=workspace.DISK)\n",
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
    ],
)
def test_a_read_goes_through_the_view_only_where_the_guard_finds_a_view(
    source: str, run_alone: frozenset[str] | None, outside: dict[str, list[str]]
) -> None:
    """A read is through the view where the view is the receiver or any argument, or ``self`` in
    a method of a view type; each use of the disk is a read at its line, whatever takes it (a
    variable, a conditional, a parameter's default), but in the view's own module (``run_alone``
    None), in a function of the run alone (of ``run_alone``) and in the run's branch of a write
    switch; a plain name a function takes as a parameter is the callable passed, not a read; and
    a regex match's ``group`` is no read, where a path's ``owner`` and ``group`` are."""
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
            "def f(path, key=str.lower):\n    return key(path)\n",
            [],
            id="a-default-that-names-no-read",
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
            id="H5b-a-name-bound-to-a-read-by-a-walrus",
        ),
        pytest.param(
            "def f(entry):\n    for hook in sys.path_hooks:\n        return hook(entry)\n",
            ["hook"],
            id="H8b-a-path-hook-called",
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
            "def f(finder):\n    return finder._get_files()\n",
            ["finder._get_files"],
            id="H8-an-archives-directory-read-by-its-finder",
        ),
        pytest.param(
            "def f(finder, name):\n    return finder.find_loader(name)\n",
            ["finder.find_loader"],
            id="H-a-legacy-finders-loader-asked",
        ),
    ],
)
def test_a_read_no_name_holds_on_its_own_is_one(source: str, outside: list[str]) -> None:
    """A call of a function of the standard library that reads files under a name ``NAMES``
    cannot hold on any receiver (``decide_path_scan.MODULE_READS``), a process started, a name
    bound to a read by ``getattr`` (by ``=`` or ``:=``), a path hook called (a name bound to an
    element of ``sys.path_hooks``) and a parameter's default that names a read are reads; a
    function of ``ast``, another callable called, and ``owner`` on an instance of a class of
    pivot (a value a mapping it declares gives included), are not; a call that returns a view, a
    callable made around the view and a lambda that reads through it each give a read the
    view."""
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
            id="H6-an-element-of-a-comprehension",
        ),
        pytest.param(
            "def h(rows):\n    for held in [Store()]:\n        held.remove(rows)\n",
            "h",
            "Store.remove",
            True,
            id="H6b-the-target-of-a-loop-over-a-literal-container",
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
            id="G-a-listed-write-on-an-untyped-receiver",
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
            "def f(text):\n    sys.stderr.write(text)\n", [], id="a-write-on-a-standard-stream"
        ),
        pytest.param(
            "def f(fd, data):\n    os.write(fd, data)\n", [], id="a-write-on-a-descriptor"
        ),
        pytest.param(
            "def f(held, paths):\n    held.other(paths)\n", [], id="a-name-no-entry-lists"
        ),
        pytest.param(
            "def f():\n    invalidate = getattr(importlib, 'invalidate_caches')\n"
            + "    invalidate()\n",
            ["invalidate"],
            id="I2-a-name-bound-to-a-write-by-getattr",
        ),
        pytest.param(
            "def f():\n"
            + "    if (invalidate := getattr(importlib, 'invalidate_caches', None)) is not None:\n"
            + "        invalidate()\n",
            ["invalidate"],
            id="H5a-a-name-bound-to-a-write-by-a-walrus",
        ),
    ],
)
def test_a_write_no_class_tells_is_held_by_its_name(source: str, writes: list[str]) -> None:
    """A method call on a receiver whose class the scan cannot tell is a write where a method of
    that name is listed as writing where it is called (``WriteContext.fallback``, as the guard
    gives it, ``_helper_write_fallback``), ``write`` included, but a file's own ``write`` (on a
    file the function opens, a standard stream, or a descriptor through ``os.write``), which is
    the open's; a call of a name bound to a write by ``getattr`` (by ``=`` or ``:=``) is that
    write."""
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
            "def f():\n    d = workspace.DISK\n",
            2,
            "workspace.DISK",
            "workspace.DISK in d = workspace.DISK",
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
            "def f(view):\n    return view if view is not None else workspace.DISK\n",
            2,
            "workspace.DISK",
            "workspace.DISK in return view if view is not None else workspace.DISK",
            id="conditional",
        ),
        pytest.param(
            "def f(view=workspace.DISK):\n    return view\n",
            1,
            "workspace.DISK",
            "view=workspace.DISK",
            id="default",
        ),
        pytest.param(
            "def f():\n    return listing.read(view=workspace.DISK)\n",
            2,
            "workspace.DISK",
            "workspace.DISK in listing.read(view=workspace.DISK)",
            id="argument",
        ),
        pytest.param(
            "def f(view):\n    if view is workspace.DISK:\n        return None\n",
            2,
            "workspace.DISK",
            "workspace.DISK in view is workspace.DISK",
            id="tested-in-an-if",
        ),
        pytest.param(
            "def f(path):\n    try:\n        return path\n"
            + "    except workspace.DISK.Error:\n        return None\n",
            4,
            "workspace.DISK",
            "workspace.DISK in workspace.DISK.Error",
            id="named-in-an-except-clause",
        ),
        pytest.param(
            "def f(path):\n    return listing.read(path, view=lambda: workspace.DISK)\n",
            2,
            "workspace.DISK",
            "workspace.DISK in listing.read(path, view=lambda: workspace.DISK)",
            id="in-a-lambda-given-to-a-call",
        ),
        pytest.param(
            "def f():\n    from pivot.storage.workspace import DISK as disk\n    return disk\n",
            3,
            "disk",
            "disk in return disk",
            id="an-imported-disk-alias",
        ),
        pytest.param(
            "def f():\n    from pivot.storage.workspace import Disk as RuntimeDisk\n    return RuntimeDisk()\n",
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
    + "class Lock:\n    def read(self, *, foresee: ForeseenStores | None):\n        return None\n\n\n"
    + "def make_lock() -> Lock:\n    return Lock()\n\n\n"
    + "class Inputs(NamedTuple):\n    path: str\n    foresight: ForeseenStores | None\n\n\n"
    + "@dataclasses.dataclass\nclass Held:\n    foresee: ForeseenStores | None\n\n\n"
)
"""Functions with a required foresight parameter (``g``, ``Lock.read``), one whose foresight has
a default (``h``), and records with a foresight field (``Inputs``, ``Held``)."""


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
            id="N-none-passed-on-through-a-parameter-counted-where-given",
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
            id="H2b-none-through-a-loop-over-a-tuple",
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
            id="H2c-none-chosen-by-an-and",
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
    ],
)
def test_a_none_given_for_a_foresight_reads_the_disk(caller: str, outside: list[str]) -> None:
    """A call that gives None for a foresight parameter of the function or method it calls, with
    a default or without (the constant, a name each binding of which can be None, a conditional
    either branch of which can be, an ``and`` any of whose values can be, an ``or`` whose last
    value can be, or the target of a loop over a literal tuple, list or set an element of which
    can be), through an instance where the scan can tell the receiver's class, or by keyword to a
    method whose receiver's class it cannot tell where a method of pivot by that name takes that
    parameter as a foresight, reads the disk at its line, as that function's run's branch does;
    a None a foresight parameter passes on is counted where its caller gives it; a foresight
    given, and a call in the run's branch, are no such read."""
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
            id="H9-a-foresight-parameter-rebound-in-its-function",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    def drop():\n        nonlocal foresee\n        foresee = None\n\n"
            + "    drop()\n    return listing.read(path, foresee)\n",
            ["listing.read(path, foresee)"],
            id="S2-a-foresight-parameter-rebound-by-a-nested-functions-nonlocal",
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
    view, but where its function, or a function in it by ``nonlocal``, binds that parameter anew;
    the None any foresight defaults to (a view, foreseen restores included) is a read of the disk
    at the default, keyed ``foresee=None``, as a ``view=DISK`` default is; and a None that a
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


def test_a_function_that_calls_a_reader_without_the_view_is_one() -> None:
    """In a module outside the guarded ones, a function that reads outside the view, or calls a
    reader without giving it a view, through any number of calls, is a reader, and so is a name
    bound to one; in a guarded module only a function listed with a reason that holds where it is
    called is one, so its callers answer for that reason, and one listed with any other reason
    is not."""
    sources = {
        "project.py": ast.parse(
            "def real_location_outside(path, root):\n    return os.path.realpath(path)\n\n\n"
            + "def located(path, root):\n    return real_location_outside(path, root)\n\n\n"
            + "def plain(path):\n    return path\n\n\n"
            + "def given(view: View, path):\n    return real_location_outside(view, path)\n\n\n"
            + "outside = located\n"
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
        if call.disk or call.call.rpartition(".")[2] in {"restored", "restored_in"}
    ]
    viewed = [
        call
        for call in reads[module].viewed.get(function, [])
        if call.call.rpartition(".")[2] == "restored"
    ]

    assert outside == []
    assert len(viewed) == 1


@pytest.mark.parametrize("receiver", ["workspace.DISK", "workspace.Disk()", "disk_alias"])
@pytest.mark.parametrize(
    ("module", "function"),
    [("code_files.py", "file_entries"), ("storage/cache.py", "hash_file_record")],
)
def test_a_restored_content_read_replaced_with_the_disk_is_rejected(
    read_contexts: dict[str, ReadContext], module: str, function: str, receiver: str
) -> None:
    """Replacing a real restored read's receiver with the disk creates a raw disk finding."""
    tree = decide_path_resolution.parse(module)
    before = decide_path_scan.module_reads(read_contexts[module], tree)
    definition = before.functions[function]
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
        definition.body.insert(0, ast.parse("disk_alias = workspace.DISK").body[0])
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
    one, and ``callers`` call it with one."""
    tree = decide_path_resolution.parse(module)
    track = read_contexts["storage/track.py"]
    context = track._replace(
        resolution=track.resolution._replace(
            module=module, imports=decide_path_resolution.imported(tree)
        ),
        run_alone=_helper_run_alone(module),
    )
    found = decide_path_scan.module_reads(context, tree)
    members = ("storage/track.py", "tracked_members")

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
            id="H5a-the-import-caches-dropped-through-a-walrus",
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


def test_a_function_that_calls_a_write_helper_is_one_at_any_depth() -> None:
    """A function whose only write is a call of a function that writes, through any number of
    calls, is a write helper, and so is a name bound to one; a function that makes that call only
    in the run's branch of a write switch, or makes none, is not."""
    tree = ast.parse(
        "def write(path):\n    os.unlink(path)\n\n\n"
        + "def middle(path):\n    write(path)\n\n\n"
        + "def top(path):\n    middle(path)\n\n\n"
        + "def foreseen(path, foresee: Foreseen | None):\n"
        + "    if foresee is None:\n        top(path)\n\n\n"
        + "def reads(path):\n    return len(path)\n\n\n"
        + "remove = top\n"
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
            "def f(path, flags):\n    return os.open(path, flags)\n",
            {"f": ["os.open"]},
            id="flags-not-written-out",
        ),
    ],
)
def test_an_os_open_writes_by_the_flags_its_module_binds(
    source: str, writes: dict[str, list[str]]
) -> None:
    """An ``os.open`` whose flags are a name its module binds at its top writes by the flags that
    name binds, and one whose flags are not written out counts as writing."""
    tree = ast.parse(source)
    found = decide_path_scan.module_writes(_helper_write_context(tree), tree)

    assert {function: [write.call for write in calls] for function, calls in found.raw.items()} == (
        writes
    ), "the guard reads an os.open's flags through the names its module binds"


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


def test_no_foresight_parameter_defaults_to_none(reads: dict[str, Reads]) -> None:
    """No function of ``MODULES`` takes a foresight with a None default
    (``decide_path_scan.foresight_defaults``): each caller gives the foresight, the run's None
    included, where it calls, and a None a prediction gives is a read where it is given."""
    defaults = {
        (module, function): [f"{name}=None" for name, _ in found]
        for module in MODULES
        for function, node in reads[module].functions.items()
        if (found := decide_path_scan.foresight_defaults(node))
    }

    assert defaults == {}, (
        "give these foresight parameters no default, so each caller gives one: "
        + _helper_lines(defaults)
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
    """H13d: a prediction's settle (``settle.foresee_stage``, ``TURNED_OFF``) that gives its step
    the run's writes, which turns each run's branch of the step's writes on in the prediction:
    the guard names it with the making."""
    tree = _helper_mutated(
        "executor/settle.py",
        "foresee_stage",
        [
            (
                "StepWrites(None, foresight.published, foresight)",
                "StepWrites(RunWrites(cache_dir=None, project_root=None, project_state_dir=None, "
                + "run_id=None, stop=None, on_lock_status=None), foresight.published, foresight)",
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
    ],
)
def test_a_making_of_the_runs_writes_is_a_write(caller: str, raw: list[tuple[str, bool]]) -> None:
    """A call that makes the run's writes (``RunWrites``), or gets them from a function whose
    return annotation names them, is a write the scan marks (``Call.disk``), but in the run's
    branch of a write switch; another record made is none."""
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
            id="R1-a-receiver-of-no-annotated-type",
        ),
        pytest.param(
            "explain.py",
            "dependency_hashes",
            "nothing = None\nlock.StageLock('s', d).read(foresee=nothing)",
            ["lock.StageLock('s', d).read"],
            id="R2-none-through-a-variable",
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
    """M4: a module-level name bound to ``DISK``, used as the view in a decide-path function, is a
    read of the disk at that use."""
    tree = _helper_with_call("explain.py", "dependency_hashes", "listing.read(view=_RUN_VIEW)")
    tree.body.insert(0, ast.parse("_RUN_VIEW = workspace.DISK").body[0])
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
            id="W1-a-run-only-method-of-a-parameter",
        ),
        pytest.param(
            "explain.py",
            "dependency_hashes",
            "lock.StageLock('s', d).write(x)",
            ["lock.StageLock('s', d).write"],
            id="W2-a-run-only-method-of-an-instance-made",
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
            id="I2-the-import-caches-dropped-through-getattr",
        ),
        pytest.param(
            "explain.py",
            "dependency_hashes",
            "locks = {n: lock.StageLock(n, d) for n in names}\nlocks[0].write(x)",
            ["locks[0].write"],
            id="H6-a-run-only-method-of-a-comprehension-element",
        ),
        pytest.param(
            "explain.py",
            "dependency_hashes",
            "for held in [lock.StageLock('s', d)]:\n    held.write(x)",
            ["held.write"],
            id="H6b-a-run-only-method-of-a-loop-target",
        ),
        pytest.param(
            "storage/store.py",
            "WorkspaceStore.hash_artifact",
            "savers = {n: loaders.Text() for n in names}\nsavers[0].save(x, p)",
            ["savers[0].save"],
            id="H6c-a-write-helper-no-entry-lists-of-a-comprehension-element",
        ),
        pytest.param(
            "storage/store.py",
            "WorkspaceStore.hash_artifact",
            "for held in [loaders.Text()]:\n    held.save(x, p)",
            ["held.save"],
            id="H6d-a-write-helper-no-entry-lists-of-a-loop-target",
        ),
        pytest.param(
            "explain.py",
            "dependency_hashes",
            "held = locks_of(d)\nheld.write(x)",
            ["held.write"],
            id="G-a-run-only-write-on-a-receiver-of-no-class-the-scan-can-tell",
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
    node = decide_path_scan.module_reads(_helper_context(module), tree).functions[function]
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
    node.body = mutated.body
    return tree


@pytest.mark.parametrize(
    ("module", "function", "changes"),
    [
        pytest.param(
            "storage/cache.py",
            "_sweep_lock_taken",
            [("view.untouched(lock_path)", "True")],
            id="M1-the-sweep-opens-the-lock-wherever-the-run-touched-it",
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
            id="M2-a-disk-only-presence-test-of-a-cache-object",
        ),
        pytest.param(
            "storage/cache.py",
            "Published.holds",
            [("content_hash in self.objects and ", "")],
            id="M2b-presence-without-what-the-downloads-publish",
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
            id="M2c-bytes-without-the-listings-a-lock-read-stores",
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
            id="M3-a-restored-path-hashed-on-the-disk",
        ),
        pytest.param(
            "storage/workspace.py",
            "Foreseen.entries",
            [
                (
                    "restored = self._restored_at(form) if self._restores else None",
                    "restored = None",
                )
            ],
            id="M3d-a-restored-directory-walked-on-the-disk",
        ),
        pytest.param(
            "storage/ownership.py",
            "read_sidecar",
            [("    if view.removed(path):\n        return None\n", "")],
            id="M3e-a-sidecar-read-past-a-removal",
        ),
    ],
)
def test_a_listed_read_that_loses_its_check_fails_the_guard(
    reads: dict[str, Reads],
    read_contexts: dict[str, ReadContext],
    module: str,
    function: str,
    changes: list[tuple[str, str]],
) -> None:
    """Each mutation the guard's review ran against a listed function (a check through the view,
    or of what the run's downloads publish, dropped before a read outside the view, or a raw read
    added beside it) fails the read guard at that function: a new callee is unlisted, and a check
    dropped leaves the function's checks short of ``CHECKS``."""
    found = decide_path_scan.module_reads(
        read_contexts[module], _helper_mutated(module, function, changes)
    )

    before = _helper_read_findings({module: reads[module]})
    after = _helper_read_findings({module: found})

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
            [
                "unlisted: _confirm(to_confirm, view_finder.overlay_records(None, scratch), "
                + "foresee), view_finder.overlay_records(None, scratch)",
                f"{_NO_READ} of _confirm(to_confirm, view_finder.overlay_records(foresee, "
                + "scratch), foresee)",
            ],
            id="the-confirming-interpreter-given-none-of-the-changes-the-view-records",
        ),
    ],
)
def test_a_fingerprint_read_taken_back_to_the_disk_fails_the_guard(
    reads: dict[str, Reads],
    read_contexts: dict[str, ReadContext],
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

    before = _helper_read_findings({module: reads[module]})
    after = _helper_read_findings({module: found})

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
            id="A2-a-workspace-path-read-by-a-listed-callee",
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
            id="M2s-a-disk-only-presence-test-by-a-listed-callee",
        ),
        pytest.param(
            "view_finder.py",
            "ViewBackend.read_bytes",
            [("restored = self.view.restored(pathlib.Path(path))", "restored = None")],
            [
                "asks ('self.foresee.published.file_bytes',), where CHECKS gives "
                + "('self.foresee.published.file_bytes', 'self.view.restored')"
            ],
            id="V1-the-disks-bytes-read-for-a-file-the-run-restores",
        ),
        pytest.param(
            "fingerprint.py",
            "_part_spec",
            [
                (
                    "    loaded = sys.modules.get(name)\n",
                    "    origin = functools.cache(loaded_source._disk_origin)(name)\n"
                    + "    loaded = sys.modules.get(name)\n",
                )
            ],
            ["unlisted: loaded_source._disk_origin"],
            id="V2b-a-module-located-on-the-disk-by-a-reader-given-as-a-value",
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
                    "_nearest_existing(checkout.target, workspace_mod.DISK)",
                    "_nearest_existing(checkout.link, workspace_mod.DISK)",
                )
            ],
            [
                "unlisted: workspace_mod.DISK in _nearest_existing(checkout.link, "
                + "workspace_mod.DISK)",
                f"{_NO_READ} of workspace_mod.DISK in _nearest_existing(checkout.target, "
                + "workspace_mod.DISK)",
            ],
            id="H1b-the-disk-given-for-another-path",
        ),
        pytest.param(
            "storage/cache.py",
            "_hardlink_problem",
            [
                (
                    "    try:\n        target_dev",
                    "    _nearest_existing(checkout.link, workspace_mod.DISK)\n"
                    + "    try:\n        target_dev",
                )
            ],
            [
                "unlisted: workspace_mod.DISK in _nearest_existing(checkout.link, workspace_mod.DISK)"
            ],
            id="H1d-the-disk-given-to-another-call",
        ),
        pytest.param(
            "storage/ownership.py",
            "_cached_listing",
            [
                (
                    "        return listing.read(",
                    "        listing.read(None, output_hash, files_dir, view=workspace.DISK, "
                    + "published=published)\n        return listing.read(",
                )
            ],
            [
                "unlisted: workspace.DISK in listing.read(None, output_hash, files_dir, "
                + "view=workspace.DISK, published=published) #2"
            ],
            id="H1e-the-same-disk-read-made-twice",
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
            id="H1g-a-second-none-returned-for-a-foresight",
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
            id="H2b-none-given-through-a-loop-over-a-tuple",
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
            id="H2c-none-given-through-an-and",
        ),
        pytest.param(
            "status.py",
            "_walk",
            [
                (
                    "            view = workspace_mod.Foreseen.empty()\n",
                    "            view = workspace_mod.DISK\n",
                )
            ],
            ["unlisted: workspace_mod.DISK in view = workspace_mod.DISK"],
            id="H7a-the-disk-in-a-branch-only-a-prediction-takes",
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
            id="H7b-a-read-in-a-branch-only-a-prediction-takes",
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
            id="H7c-a-read-in-a-lazy-setup-only-a-prediction-reaches",
        ),
        pytest.param(
            "import_origin.py",
            "entry_finder",
            [
                (
                    "        try:\n            return hook(entry)",
                    "        hook(entry)\n        try:\n            return hook(entry)",
                )
            ],
            ["unlisted: hook(entry) #2"],
            id="H8b-a-second-path-hook-call",
        ),
        pytest.param(
            "engine/worker_pool.py",
            "refuse_hidden_dependencies",
            [
                (
                    "    executor_core._ensure_deterministic_environment()",
                    "    foresee = None if loader_modules else foresee\n"
                    + "    executor_core._ensure_deterministic_environment()",
                )
            ],
            [
                "unlisted: admission.refuse_hidden_dependencies(discovery.import_session_root(), "
                + "loader_modules, executor_core.POOL_CHILDREN, foresee)"
            ],
            id="H9a-a-foresight-parameter-rebound-in-its-function",
        ),
        pytest.param(
            "fingerprint.py",
            "_ask",
            [
                (
                    "    kind, argument = read\n",
                    "    kind, argument = read\n    foresee = stores(read)\n",
                )
            ],
            ["unlisted: view_finder.lookup_fact(kind, argument, foresee)"],
            id="H9b-a-foresight-parameter-rebound-to-another-value",
        ),
        pytest.param(
            "cli/helpers.py",
            "refuse_as_the_pool_start",
            [
                (
                    "registry.loader_modules(pipeline), "
                    + "lock.ForeseenStores(walked.stores.published, walked.pool_start))",
                    "registry.loader_modules(pipeline), None)",
                )
            ],
            [
                "unlisted: worker_pool.refuse_hidden_dependencies(registry.loader_modules("
                + "pipeline), None)"
            ],
            id="I-the-pool-check-of-a-prediction-given-no-foresight",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay.entry_spec",
            [
                (
                    "if not found.reached or found.touched or "
                    + "self.backend.digest(found.path) is not None:",
                    "if not found.reached:",
                )
            ],
            [
                "asks ('found.reached',), where CHECKS gives ('found.path', 'found.reached', "
                + "'found.touched', 'self.backend.digest')"
            ],
            id="H3-zipimport-asked-of-an-archive-a-restore-writes",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay.entry_spec",
            [("if not found.reached or found.touched or ", "if not found.reached or ")],
            [
                "asks ('found.path', 'found.reached', 'self.backend.digest'), where CHECKS gives "
                + "('found.path', 'found.reached', 'found.touched', 'self.backend.digest')"
            ],
            id="H3t-zipimport-asked-of-an-archive-reached-through-a-path-the-run-changes",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay.entry_spec",
            [
                (
                    "if not found.reached or found.touched or "
                    + "self.backend.digest(found.path) is not None:",
                    "if self.backend.digest(found.path) is not None:",
                )
            ],
            [
                "asks ('found.path', 'self.backend.digest'), where CHECKS gives "
                + "('found.path', 'found.reached', 'found.touched', 'self.backend.digest')"
            ],
            id="H3r-zipimport-asked-with-no-test-of-the-archives-resolution",
        ),
        pytest.param(
            "restored_records.py",
            "RecordsBackend.read_bytes",
            [("projected = self._projection(path)", "projected = None")],
            ["asks ('self._asked',), where CHECKS gives ('self._asked', 'self._projection')"],
            id="H3b-a-childs-bytes-read-on-the-disk-for-a-file-the-run-restores",
        ),
        pytest.param(
            "restored_records.py",
            "RecordsBackend.entry",
            [("projected = self._projection(path)", "projected = None")],
            ["asks (), where CHECKS gives ('self._projection',)"],
            id="H3c-a-childs-entry-read-on-the-disk-for-a-path-the-run-changes",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay.entry_spec",
            [
                (
                    "    if finder is None:\n",
                    "    finder.find_spec(name, target)\n    if finder is None:\n",
                )
            ],
            ["unlisted: finder.find_spec(name, target) #3"],
            id="H4-an-entrys-finder-asked-before-the-overlay-models-its-lookup",
        ),
        pytest.param(
            "restored_load.py",
            "Overlay.entry_spec",
            [
                (
                    "        found = self.resolution(archive)\n",
                    "        finder._get_files()\n        found = self.resolution(archive)\n",
                )
            ],
            ["unlisted: finder._get_files() #2"],
            id="H8-an-archives-directory-read-before-the-overlays-check",
        ),
        pytest.param(
            "view_finder.py",
            "lookup_fact",
            [("import_origin.entry_finder(key)", "import_origin.entry_finder(key + '/sub')")],
            [
                "unlisted: import_origin.entry_finder(key + '/sub')",
                f"{_NO_READ} of import_origin.entry_finder(key)",
            ],
            id="H11-an-entrys-finder-made-for-another-entry",
        ),
        pytest.param(
            "fingerprint.py",
            "_ask",
            [
                (
                    "            return tuple(loaded_source.worker_path())\n",
                    "            import_origin.entry_finder(argument)\n"
                    + "            return tuple(loaded_source.worker_path())\n",
                )
            ],
            ["unlisted: import_origin.entry_finder(argument)"],
            id="H12-an-entrys-finder-made-as-the-disk-stands-by-a-new-caller",
        ),
        pytest.param(
            "executor/settle.py",
            "foresee_stage",
            [
                (
                    "StepWrites(None, foresight.published, foresight)",
                    "StepWrites(None, foresight.published, None)",
                )
            ],
            ["unlisted: StepWrites(None, foresight.published, None)"],
            id="H13a-a-predictions-step-given-no-foresight",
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
            id="H13b-a-predictions-removal-given-no-foresight",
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
            id="H13c-a-predictions-removal-of-an-instance-given-no-foresight",
        ),
        pytest.param(
            "fingerprint.py",
            "_answer",
            [("    answer = _ask(read, foresee, seen)\n", "    answer = _ask(read, None, seen)\n")],
            ["unlisted: _ask(read, None, seen)"],
            id="N1-none-handed-by-a-prediction-to-a-function-that-passes-it-on",
        ),
        pytest.param(
            "fingerprint.py",
            "_answer",
            [
                (
                    "    published = foresee.published\n",
                    "    foresee = None if read[0] == 'path' else foresee\n"
                    + "    published = foresee.published\n",
                )
            ],
            ["unlisted: _ask(read, foresee, observe), _ask(read, foresee, seen)"],
            id="N2-none-passed-on-through-a-rebound-foresight-parameter",
        ),
    ],
)
def test_a_read_held_only_by_its_call_or_its_checks_fails_the_guard(
    reads: dict[str, Reads],
    read_contexts: dict[str, ReadContext],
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
    prediction given no foresight in ``cli/helpers.py``; the shared import overlay's check of its
    backend, or of the archive's resolution, dropped (zipimport asked of an archive a restore
    writes, or reached through a path the run's writes change, a child's records passed over for
    the disk); an entry's finder asked, or its archive's directory read, once more, or made for
    another entry or by a new caller (``import_origin.entry_finder``); and a prediction's step or
    removal made with no foresight (``settle.StepWrites``, ``orphans.RemovalWrites``): each fails
    the read guard at that function, with those findings alone."""
    found = decide_path_scan.module_reads(
        read_contexts[module], _helper_mutated(module, function, changes)
    )

    before = _helper_read_findings({module: reads[module]})
    after = _helper_read_findings({module: found})

    assert {key: after[key] for key in after if after[key] != before.get(key)} == {
        (module, function): findings
    }, f"the mutation of {module}: {function} fails the guard there alone"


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
    ],
)
def test_an_attribute_is_a_view_only_where_its_receivers_class_declares_one(
    caller: str, raw: list[str]
) -> None:
    """An attribute is a view where the class of its receiver, or a base of it, declares it one
    (a field, a property, or a ``self`` attribute assigned a view parameter), and gives the view
    where that class declares it with a foresight its holder reads through alone, never None
    (``status._Walk.foresight``): the same name on a receiver of another class, or of no class
    the scan can tell, is no view, nor is a field that can hold None."""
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
        pytest.param("Record", ["os.stat"], id="H7-a-field-a-records-maker-fills"),
        pytest.param("", ["os.stat"], id="a-receiver-of-no-class-the-scan-can-tell"),
        pytest.param("Lazy", ["os.stat"], id="S1-an-attribute-its-class-sets-to-none-itself"),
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
        for method in ("link", "searchable", "listdir", "digest", "extension")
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
            id="H3-zipimport-asked-of-an-archive-a-restore-writes",
        ),
        pytest.param(
            "Overlay.entry_spec",
            ("found.reached and not found.touched and ", "found.reached and "),
            ["found.path", "found.reached", "found.touched", "self.backend.payload"],
            ["found.path", "found.reached", "self.backend.payload"],
            id="H3t-zipimport-asked-of-an-archive-reached-through-a-path-the-run-changes",
        ),
        pytest.param(
            "RecordsBackend.read_bytes",
            ("payload = self.payload(path)", "payload = None"),
            ["self.payload"],
            [],
            id="H3b-a-childs-bytes-read-for-a-file-the-run-restores",
        ),
        pytest.param(
            "RecordsBackend.entry",
            ("projected = self._projection(path)", "projected = None"),
            ["self._projection"],
            [],
            id="H3c-a-childs-entry-read-for-a-path-the-run-changes",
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
    which ``CHECKS`` pins for each function listed for ``MODULE_FINDER`` or ``VIEW``: a check
    dropped leaves the function asking the rest alone."""
    sources = {"path_walk.py": decide_path_resolution.parse("path_walk.py")}
    before, after = (
        decide_path_scan.module_reads(
            _helper_context(
                sources={**sources, "m.py": tree}, imports=decide_path_resolution.imported(tree)
            ),
            tree,
        )
        for tree in (ast.parse(_OVERLAY), ast.parse(_OVERLAY.replace(*change, 1)))
    )

    assert (
        sorted(call.call for call in before.checks.get(function, [])),
        sorted(call.call for call in after.checks.get(function, [])),
    ) == (checks, left), f"{function} asks its backend, and the guard holds what it asks"


_BACKENDS = (
    "class Full:\n"
    + "".join(
        f"    def {method}(self, path):\n        return path\n\n"
        for method in ("entry", "link", "searchable", "listdir", "digest", "read_bytes")
    )
    + "    def extension(self, path):\n        return path\n\n\n"
    + "class Partial:\n"
    + "".join(
        f"    def {method}(self, path):\n        return path\n\n"
        for method in ("entry", "link", "searchable", "listdir", "digest", "read_bytes")
    )
    + "\n"
)
"""A class that defines each method the overlay's backend protocol declares, and one that lacks
one of them (``extension``)."""


@pytest.mark.parametrize(
    ("annotation", "raw"),
    [
        pytest.param("View", [], id="the-views-protocol"),
        pytest.param("Backend", [], id="the-overlays-backend-protocol"),
        pytest.param("Full", [], id="a-class-that-implements-a-protocol"),
        pytest.param("Partial", ["os.lstat"], id="a-class-that-implements-part-of-one"),
        pytest.param("int", ["os.lstat"], id="no-view-type"),
    ],
)
def test_a_view_type_is_a_protocol_a_read_goes_through_or_a_class_that_implements_one(
    annotation: str, raw: list[str]
) -> None:
    """The view types come from the code (``decide_path_resolution.view_classes``): the protocols a
    read goes through (``state_dir.View``, ``restored_load.Backend``), and each class that
    defines each method one of them declares, as ``workspace.Foreseen`` and
    ``view_finder.ViewBackend`` do; a class that lacks one is no view type."""
    tree = ast.parse(
        _BACKENDS + f"def f(path, held: {annotation}):\n    return os.lstat(path, held)\n"
    )
    found = decide_path_scan.module_reads(_helper_context(sources={"m.py": tree}), tree)

    assert [call.call for call in found.raw.get("f", [])] == raw, (
        "a view type is a protocol a read goes through or a class that implements one"
    )
