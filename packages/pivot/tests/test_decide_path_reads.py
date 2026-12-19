"""The guard on the reads and writes that decide a stage: in each module whose workspace reads
decide a stage in a prediction (``MODULES``), every read of a path goes through the view
(``state_dir.View``: ``workspace.DISK`` in the run, the walk's ``workspace.Foreseen`` in a
prediction), or the function that makes it is on the outside list (``OUTSIDE``) with the one
reason (``REASONS``) that fits it; and every write is a foreseen write point, or the function
that makes it is on the outside list of writes (``WRITES_OUTSIDE``) with the one reason
(``WRITE_REASONS``) that fits it.

A read is a call of one of ``NAMES``, a method of a path, a directory entry or a module, or the
builtin ``open``: ``realpath``, ``resolve``, ``walk``, ``fwalk``, ``scandir``, ``stat``,
``lstat``, ``statvfs``, ``getsize``, ``getmtime``, ``exists``, ``is_file``, ``is_dir``,
``lexists``, ``open``, ``read_bytes``, ``read_text``, ``readlink``, ``iterdir``, ``glob``,
``iglob``, ``rglob``, ``listdir``, ``access``, ``isdir``, ``isfile``, ``islink``,
``is_symlink``, ``samefile``, ``effective_access`` (``state_dir.effective_access``, the one
access read), and ``forms``, ``forms_trie`` and ``resolved``, which take a path's resolved form
(``path_forms.forms``). A plain name that the function around it, or a function around that
one, takes as a parameter is the callable passed there, not a read (``resolved`` in
``expansion.source_keys``). A call that gives ``DISK`` (as its receiver or as any argument) where
``DISK`` is not the view reads the disk, whatever it calls
(``listing.read(path, record, cache_dir, view=workspace.DISK)``). And a call of a reader is a
read: a function ``OUTSIDE`` lists with a reason that holds only where it is called
(``CALLER_REASONS``), or a function of a module outside ``MODULES`` that reads, or calls a
reader, without the view, so each new caller answers for the reader's reason. A read goes
through the view when it is a call on a view (``view.lstat(path)``), or a call that gives the
view as any argument (``state_dir.is_dir(view, path)``, ``path_forms.forms(view, path)``,
``listing.read_bytes(path, record, cache_dir, view=view)``). An
expression is a view when it is:

- a name that the function around it, or a function around that one, binds to a view: a parameter
  or a variable annotated with a view type (``View``, ``Foreseen`` or ``Disk``, under any module
  prefix, also in a union with None), the first parameter of a method of a view type (``self``
  in ``workspace.Foreseen``), or a variable assigned a view (each branch of a conditional a view
  or None);
- an attribute, or a subscript by a string, whose name a module of ``MODULES`` declares as a view:
  a class field (a ``NamedTuple``, dataclass or ``TypedDict`` field) or a ``self`` attribute
  annotated with a view type, or a property whose return annotation is one
  (``cache.ForeseenRestores.workspace``, ``settle.Foresight.workspace``,
  ``ownership.ForcedRestore["view"]``);
- a ``Foreseen`` made in place (``workspace.Foreseen.empty()``, ``Foreseen.with_bits(bits)``):
  the view of a walk that removes nothing before the read;
- ``workspace.DISK``, the disk itself, only in ``storage/workspace.py``.

A read in the run's branch of a write switch (below), or in a function ``WRITES_OUTSIDE`` names
the run's alone (``RUN_ONLY``), is the run's, which reads the disk itself: the guard holds none
there.

Each read and each write is keyed by its module and the qualified name of the function around it
(``StageLock._load``, ``outer.<locals>.inner``; ``<module>`` outside every function); a lambda or
a comprehension counts as the function it is in.

A write is a call that changes a path or takes a lock on one:

- a call of one of ``WRITE_NAMES``, on any receiver (``os.chmod``, ``path.unlink()``,
  ``fcntl.flock``); ``os.link``, ``os.remove``, ``os.replace``, ``os.truncate`` and a ``replace``
  with one argument (``Path.replace``); ``shutil.copy`` and ``shutil.move``;
- an ``open`` for writing: the builtin or ``io.open`` with a mode that holds ``w``, ``a``, ``x``
  or ``+``, a path's ``open`` with such a mode, or ``os.open`` with ``O_WRONLY``, ``O_RDWR``,
  ``O_CREAT``, ``O_TRUNC`` or ``O_APPEND``, where a name its module binds at its top stands for
  the flags it binds (``regular_file._READ_FLAGS``); a mode or flags not written out count as
  writing;
- a call of a write helper: a function of pivot whose body makes a call of any of these kinds
  outside a foreseen write point (``cache.atomic_write_file``, ``removal.clear_path``, and each
  function that calls one of them there), called by its module and name, by its name in its own
  module, or through ``self`` or ``cls`` in its class, or a name its module binds to such a
  function; so a write moved into a function of its own still counts where that function is
  called.

A write through a file or a descriptor already open (``write``, ``os.fdopen``) is the open's. A
call on a view, or with a view as its first argument, is the view's (``view.remove(paths)``).

A write is a foreseen write point where it is in the run's branch of a write switch in its own
function. A write switch is an ``if``, or a conditional expression, that tests whether a
prediction's foresight or the run's writes is None: a parameter with no default, or an attribute
a module of ``MODULES`` declares, annotated ``Foreseen``, ``ForeseenRestores`` or
``ForeseenStores`` (a foresight) or ``RunWrites`` (the run's writes). Its run's branch is the one
taken where the foresight is None (``if foresee is None:``) or the run's writes are given
(``if self.run is not None:``), and, where the other branch ends in ``return`` or ``raise``, the
rest of the block after the ``if``.
A caller that gives a foresight foresees the writes and makes none (a prediction, or a plan made
before the run writes), and a prediction gives one; it gives no ``RunWrites``
(``settle.StepWrites``, ``orphans.RemovalWrites``, ``cache._ensure_tree_complete``).

``pr_body`` prints the module list and both outside lists as the pull request body gives them."""

from __future__ import annotations

import ast
import collections
import pathlib
from typing import TYPE_CHECKING, Literal, NamedTuple, cast

import pytest

import pivot

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping

_SOURCE = pathlib.Path(pivot.__file__).parent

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
    "registry.py",
    "code_files.py",
    "engine/graph.py",
    "project.py",
    "read_warnings.py",
    "storage/mounts.py",
    "config_files.py",
)
"""Each module, by its path in the ``pivot`` package, whose workspace reads decide a stage in a
prediction."""

NAMES = frozenset(
    {
        "access",
        "effective_access",
        "exists",
        "forms",
        "forms_trie",
        "fwalk",
        "getmtime",
        "getsize",
        "glob",
        "iglob",
        "is_dir",
        "is_file",
        "is_symlink",
        "isdir",
        "isfile",
        "islink",
        "iterdir",
        "lexists",
        "listdir",
        "lstat",
        "open",
        "read_bytes",
        "read_text",
        "readlink",
        "realpath",
        "resolve",
        "resolved",
        "rglob",
        "samefile",
        "scandir",
        "stat",
        "statvfs",
        "walk",
    }
)
"""The name of each call that reads a path."""

_VIEW_TYPES = frozenset({"View", "Foreseen", "Disk"})

NOT_PREDICTED = (
    "No prediction makes these reads: only the run's own writes, and commands that decide no "
    + "stage, reach them."
)
CACHE_OBJECTS = (
    "It reads paths of objects inside the cache, whose presence once the run's downloads ran the "
    + "walk models on its own (``cache.Published``), never a workspace path."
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
TRACKED_RESTORE = (
    "It reads the disk only for a replacement that is not a stage output's "
    + "(``ownership.ReplacementKind``): a tracked path's restore, which a prediction foresees "
    + "only at the start, before any write of the run (``tracked_restore.check_tracked``); for "
    + "a stage output's restore, which it checks at the stage's turn, it reads through the view "
    + "alone."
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
    + "``View.lexists`` or ``View.lstat`` before one of the entry itself), and it leaves out of "
    + "each listing it makes each entry the view removes (``View.skipped``), or reads each entry "
    + "through the view next: the view has no call for a listing, a link's own text or a file's "
    + "bytes."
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
    + "the run's, reads the disk itself; ``workspace.Foreseen``, a prediction's, reads an entry "
    + "on the disk only once its record finds nothing removed at it or on the way to it "
    + "(``deletes_entry`` before a read of the entry, ``removed`` before one that follows a "
    + "link), resolves a path one entry at a time with each entry its record removes absent "
    + "(``_resolution``), and keeps a write bit under the disk's resolution of a directory that "
    + "a read through the view found standing (``_reached``)."
)
NAMED_READ = (
    "It is itself a read of ``NAMES`` (``state_dir.effective_access``, the one access read): the "
    + "guard holds each call of it, through the view or outside it, where the call is made."
)
KERNEL = (
    "It reads what the kernel says of the system, never a workspace path's presence or bytes: a "
    + "setting under ``/proc/sys`` (``fs/protected_hardlinks``), the mount table "
    + "(``/proc/self/mountinfo``), and the mount that holds a path its caller gives "
    + "(``storage.mounts``): a cache object, a control path, a path the view resolved, one the "
    + "start's discovery reached, or a file the hash cache asks of, where the answer only decides "
    + "whether a file's identity is trusted, which changes no hash."
)
SAME_FILE = (
    "It reads only whether another path still names the file a caller hashes (its device, inode "
    + "and change time), to take that path's cached hash (``StateDB.get_many``): the cached hash "
    + "is of that file's bytes whichever path names it, so no write of the run changes the hash "
    + "it gives."
)
PVT_SIDECAR = (
    "It reads a ``.pvt`` sidecar, or the stale listing file beside it, only where the disk holds "
    + "it as the start's step 4 finds it: in the discovery of the tracked files (``START``), "
    + "through the view a caller gives ``track.tracked_members`` after it found the sidecar "
    + "standing there (``View.removed``: the start's own view after step 4, "
    + "``start.Start.tracked_view``, the plan's restores' view, ``tracked_restore._source``, or "
    + "an empty ``Foreseen`` where the walk plans no restore), or after a read through the view "
    + "in each caller found the sidecar standing (``ownership.read_sidecar``)."
)
NOTICE = (
    "It reads only the change time of a file it warns about (``read_warnings.mtime_ns``), to give "
    + "that warning once while the file is unchanged: it decides no stage."
)
FINGERPRINT_TIME = (
    "fingerprint time: the decision takes each module's bytes from the record made at load; the "
    + "reads verify that record and locate the module, and a file the start removes after load "
    + "changes no decision (traced one-shot)"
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
    TRACKED_RESTORE,
    CONTROL_PATHS,
    PAST_VIEW,
    RECORD_END,
    FLOCK_SUPPORT,
    VIEW,
    NAMED_READ,
    KERNEL,
    SAME_FILE,
    PVT_SIDECAR,
    NOTICE,
    SPELLED_OUTSIDE,
    FINGERPRINT_TIME,
)
"""Each reason a function may make reads outside the view for. A reason answers for the reads
a prediction makes in the function: those of a workspace path, or, where it reads none, the
paths it reads."""

CALLER_REASONS = frozenset(
    {NOT_PREDICTED, START, TRACKED_RESTORE, PAST_VIEW, RECORD_END, PVT_SIDECAR}
)
"""The reasons whose claim holds only where the function is called: no prediction calls it, it
runs at the start or the record's end, or a read through the view in its caller came first. A
call of a function listed with one, or of a function of a module outside ``MODULES`` that reads,
that passes it no view, is a read outside the view in the caller too (``_helper_readers``)."""

OUTSIDE: dict[str, dict[str, str]] = {
    "storage/stage_files.py": {
        "hash_output": PAST_VIEW,
        "lock_output_paths": CONTROL_PATHS,
    },
    "storage/store.py": {
        "WorkspaceStore.__init__": CONTROL_PATHS,
        "WorkspaceStore._restore_target": PAST_VIEW,
        "WorkspaceStore._write_target": NOT_PREDICTED,
        "WorkspaceStore.exists": NOT_PREDICTED,
        "WorkspaceStore.restore_problem": PAST_VIEW,
        "WorkspaceStore.hash_artifact": PAST_VIEW,
        "WorkspaceStore.refuse_output_replacement_at_write": NOT_PREDICTED,
        "WorkspaceStore.refuse_output_replacements": NOT_PREDICTED,
    },
    "storage/ownership.py": {
        "_cached_listing": CACHE_OBJECTS,
        "_current_hash": PAST_VIEW,
        "_find_in_tree": PAST_VIEW,
        "_find_sidecars": PAST_VIEW,
        "_members_on_disk": START,
        "_metadata_controls": CONTROL_PATHS,
        "_replaced_control_directory": START,
        "_same_location": NOT_PREDICTED,
        "control_path_refusal": TRACKED_RESTORE,
        "find_declared_overlap": NOT_PREDICTED,
        "is_stage_member": START,
        "members_reader.<locals>.members_of": START,
        "paths_overlap": NOT_PREDICTED,
        "read_sidecar": PAST_VIEW,
        "read_stage_claims": START,
    },
    "storage/cache.py": {
        "Published._download_publishes": CACHE_OBJECTS,
        "Published.holds": CACHE_OBJECTS,
        "_cache_object_isexec": NOT_PREDICTED,
        "_checkout_problem": CACHE_OBJECTS,
        "_cleanup_problem": PAST_VIEW,
        "_directory_restore_mismatch": NOT_PREDICTED,
        "_empty_dir_path": NOT_PREDICTED,
        "_ensure_tree_complete": CACHE_TREES,
        "_fresh_restore_orphans": PAST_VIEW,
        "_fstat_staged": NOT_PREDICTED,
        "_get_lock_path": NOT_PREDICTED,
        "_get_symlink_cache_hash": NOT_PREDICTED,
        "_hardlink_problem": CACHE_OBJECTS,
        "_hash_contents": PAST_VIEW,
        "_is_cache_object_path": CACHE_OBJECTS,
        "_is_real_object_path": CACHE_OBJECTS,
        "_is_same_file": CACHE_OBJECTS,
        "_links_to_object": NOT_PREDICTED,
        "_listed_tree_path": CACHE_TREES,
        "_object_realpath": CACHE_OBJECTS,
        "_opens_object": CACHE_OBJECTS,
        "_protected_hardlinks": KERNEL,
        "_read_tree_marker": CACHE_TREES,
        "_refuse_unstored_special_files": NOT_PREDICTED,
        "_resolve_link": PAST_VIEW,
        "_restore_target_token": NOT_PREDICTED,
        "_scan_entries.<locals>._walk": CACHE_TREES,
        "_stale_cleanup_foreseen": PAST_VIEW,
        "_stale_restore_temps": PAST_VIEW,
        "_staging_in_problem": PAST_VIEW,
        "_sweep_lock_free": PAST_VIEW,
        "_sweep_writable": PAST_VIEW,
        "_tree_file_holds": CACHE_TREES,
        "_tree_file_stats": CACHE_TREES,
        "_tree_matches": CACHE_TREES,
        "_tree_object_mode": NOT_PREDICTED,
        "allow_links_from": NOT_PREDICTED,
        "cached_listing": CACHE_OBJECTS,
        "hash_directory": PAST_VIEW,
        "hash_file": PAST_VIEW,
        "hash_file_record": PAST_VIEW,
        "is_artifact_member_content": PAST_VIEW,
        "known_file_hashes": NOT_PREDICTED,
        "link_refusal": CACHE_OBJECTS,
        "links_refused": CACHE_OBJECTS,
        "resolve_cache_root": CONTROL_PATHS,
        "restore_preflight_problem": CACHE_OBJECTS,
        "restore_problem": PAST_VIEW,
        "restore_staging_path": NOT_PREDICTED,
        "unregistered_roots": CONTROL_PATHS,
        "validate_restore_members": NOT_PREDICTED,
        "walk_artifact_members": PAST_VIEW,
    },
    "storage/lock.py": {
        "RecordedDirectory.read_listing": START,
        "StageLock._load": PAST_VIEW,
        "_LockFile.committed": PAST_VIEW,
        "_LockFile.output_hashes_and_bits": PAST_VIEW,
        "_LockFile.valid_document": PAST_VIEW,
        "_current_held": CONTROL_PATHS,
        "_directory_records": START,
        "_find_stale_locks": RECORD_END,
        "_hashed_directory": NOT_PREDICTED,
        "_held_database": CONTROL_PATHS,
        "_listed_file": PAST_VIEW,
        "_order_with": CONTROL_PATHS,
        "_ordering_databases": CONTROL_PATHS,
        "find_orphaned_locks": PAST_VIEW,
        "instance_files": PAST_VIEW,
        "recorded_directories": START,
        "stage_lock_files": PAST_VIEW,
        "stages_rel_path": NOT_PREDICTED,
    },
    "storage/artifact_lock.py": {
        "flock_refused": FLOCK_SUPPORT,
    },
    "storage/removal.py": {
        "_Removal.make_writable": PAST_VIEW,
        "_retried_problem": PAST_VIEW,
        "_rmtree_problem": PAST_VIEW,
        "_unlink_problem": PAST_VIEW,
        "chmod_makes_writable": PAST_VIEW,
        "clear_problem": PAST_VIEW,
        "is_real_dir": PAST_VIEW,
        "plain_unlink_problem": PAST_VIEW,
        "rename_problem": PAST_VIEW,
    },
    "storage/listing.py": {
        "_holds": CACHE_OBJECTS,
        "_read_cached": CACHE_OBJECTS,
        "_read_located": PAST_VIEW,
        "_unreadable_reason": PAST_VIEW,
        "read_bytes_if_matching": PAST_VIEW,
    },
    "storage/state.py": {
        "StateDB._check_capacity_warning": CONTROL_PATHS,
        "StateDB._write_transaction": CONTROL_PATHS,
        "_env_identity": CONTROL_PATHS,
        "_lmdb_path": CONTROL_PATHS,
        "_names_inode": SAME_FILE,
        "_open_env": CONTROL_PATHS,
        "has_database": CONTROL_PATHS,
        "open_readonly": CONTROL_PATHS,
    },
    "state_dir.py": {
        "_has_runtime_state": NOT_PREDICTED,
        "_nearest_existing": CONTROL_PATHS,
        "_ran_in_052": CONTROL_PATHS,
        "_refuse_dangling_component": NOT_PREDICTED,
        "create_gitignore_if_absent": CONTROL_PATHS,
        "database_creation_problem": CONTROL_PATHS,
        "database_write_problem": CONTROL_PATHS,
        "effective_access": NAMED_READ,
        "ensure_state_dir": CONTROL_PATHS,
        "nearest_entry_problem": CONTROL_PATHS,
        "on_read_only": PAST_VIEW,
        "report_legacy_state_dir": CONTROL_PATHS,
        "resolve_state_dir_value": CONTROL_PATHS,
        "validate_state_dir_target": NOT_PREDICTED,
        "writable": VIEW,
    },
    "remote/run_cache.py": {
        "_members": CACHE_OBJECTS,
        "_unreadable_lock": NOT_PREDICTED,
    },
    "status.py": {
        "_row_listings": CACHE_OBJECTS,
        "_walk": CONTROL_PATHS,
        "get_import_status": START,
        "get_remote_status": CACHE_OBJECTS,
        "get_tracked_files_status": START,
    },
    "storage/track.py": {
        "_followed_mode": START,
        "_list_directory": START,
        "_load_pvt": PVT_SIDECAR,
        "_memo_root": CONTROL_PATHS,
        "_open_memo": CONTROL_PATHS,
        "_parsed_pvt": PVT_SIDECAR,
        "_read_pvt_files": START,
        "_walk": START,
        "data_path_for": START,
        "discover_import_pvt_files": START,
        "discover_pvt_files": START,
        "hash_tracked": START,
        "occupant": START,
        "present_kind": START,
        "read_pvt_bytes": PVT_SIDECAR,
        "read_pvt_file": PVT_SIDECAR,
        "refuse_unreadable_pvt_files": START,
        "restore_target": START,
        "tracked_members": PVT_SIDECAR,
    },
    "storage/workspace.py": {
        "Disk.access": VIEW,
        "Disk.lexists": VIEW,
        "Disk.lstat": VIEW,
        "Disk.resolve": VIEW,
        "Disk.stat": VIEW,
        "Foreseen.access": VIEW,
        "Foreseen.lexists": VIEW,
        "Foreseen.lstat": VIEW,
        "Foreseen.stat": VIEW,
        "_reached": VIEW,
        "_resolution": VIEW,
    },
    "code_files.py": {
        "_hashed": PAST_VIEW,
        "code_file_errors": START,
        "code_files": NOT_PREDICTED,
        "file_entries": FINGERPRINT_TIME,
    },
    "decision_inputs.py": {
        "<module>": NOT_PREDICTED,
        "used_modules": FINGERPRINT_TIME,
    },
    "executor/tracked_restore.py": {
        "_occupied": START,
        "check_tracked": START,
        "foresee_restore": START,
    },
    "expansion.py": {
        "expand_current": NOT_PREDICTED,
    },
    "orphans.py": {
        "current_keys": NOT_PREDICTED,
    },
    "registry.py": {
        "StageRegistry.ensure_fingerprint": FINGERPRINT_TIME,
        "_compute_stage_fingerprint": FINGERPRINT_TIME,
        "compute_fingerprint": FINGERPRINT_TIME,
        "fingerprint_through": FINGERPRINT_TIME,
    },
    "project.py": {
        "bound_root": CONTROL_PATHS,
        "contains_symlink_in_path": NOT_PREDICTED,
        "find_project_root": CONTROL_PATHS,
        "real_location_outside": START,
        "relative_within": SPELLED_OUTSIDE,
        "resolve_path": START,
        "resolve_path_for_comparison": START,
    },
    "read_warnings.py": {
        "mtime_ns": NOTICE,
    },
    "storage/mounts.py": {
        "_read_mountinfo": KERNEL,
        "_watch_mount_table": KERNEL,
        "device_allowed": KERNEL,
        "mount_point": KERNEL,
        "read_mount_table": KERNEL,
    },
    "config_files.py": {
        "_opened": CONTROL_PATHS,
    },
}
"""Each function, by module and qualified name, whose reads stay outside the view, with its
reason."""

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
"""The name of each call that writes a path or takes a lock on one, on any receiver."""

_OS_WRITES = frozenset({"link", "remove", "replace", "truncate"})
"""Names that write as functions of ``os``, where other receivers' (``list.remove``,
``str.replace``) do not; a ``replace`` with one argument is ``Path.replace``."""

_SHUTIL_WRITES = frozenset({"copy", "move"})

_OPEN_WRITE_FLAGS = frozenset({"O_APPEND", "O_CREAT", "O_RDWR", "O_TRUNC", "O_WRONLY"})

_FORESIGHT_TYPES = frozenset({"Foreseen", "ForeseenRestores", "ForeseenStores"})
"""The types of a foresight, which a caller that makes the writes gives as None."""

_RUN_TYPES = frozenset({"RunWrites"})
"""The type of the run's writes, which a prediction gives as None."""

RUN_ONLY = (
    "No prediction makes these writes: only the run's own writes, and commands that decide no "
    + "stage, reach them."
)
TURNED_OFF = (
    "A prediction calls it, but none of its writes runs there: each needs what only the run "
    + "gives (no foresight, ``repair=True``, ``write=True``, a lock it took), which the function "
    + "tests in another form than a write switch, or passes on to the callee that tests it."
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
    + "reach (``ownership.control_path_refusal``): the state directory, with the state database "
    + "and the ignore files in it, the ``.pivot`` directory's ignore file and the cache root's. "
    + "Where a prediction reaches it, it makes the state directory or the database where none "
    + "is, as the run makes them before any stage; opens the database (LMDB writes its own lock "
    + "file); saves the database's best-effort caches (file hashes, fingerprints), each entry of "
    + "which its reader checks before it trusts one; or corrects the remote's index to the "
    + "remote's own listing (``status --remote``), as the next run reads it: never a workspace "
    + "path a stage reads or writes."
)

TEMPORARY_REPORT = (
    "It writes only an anonymous temporary file (``tempfile.TemporaryFile``), in the system's "
    + "temporary directory and named by no path, that the interpreter a fingerprint starts to "
    + "confirm which module a worker would import writes its report to "
    + "(``loaded_source.check_worker_imports``): never a workspace path a stage reads or writes."
)

WRITE_REASONS: tuple[str, ...] = (
    RUN_ONLY,
    TURNED_OFF,
    FLOCK_PROBE,
    CONTROL_WRITES,
    TEMPORARY_REPORT,
)
"""Each reason a function may make writes outside a foreseen write point for."""

WRITES_OUTSIDE: dict[str, dict[str, str]] = {
    "storage/store.py": {
        "WorkspaceStore._remove_checked": RUN_ONLY,
        "WorkspaceStore._restore_target": TURNED_OFF,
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
        "_foresee_mark": FLOCK_PROBE,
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
        "_staging_in_problem": FLOCK_PROBE,
        "_store_directory": RUN_ONLY,
        "_store_file": RUN_ONLY,
        "_swap_in": RUN_ONLY,
        "_sweep_cache_temps": RUN_ONLY,
        "_sweep_lock_free": FLOCK_PROBE,
        "_writable_directories": RUN_ONLY,
        "atomic_write_file": RUN_ONLY,
        "copy_to_cache": RUN_ONLY,
        "linked_tree": TURNED_OFF,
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
        "staging_problem": FLOCK_PROBE,
        "store_hashed_output": RUN_ONLY,
        "take_flock": RUN_ONLY,
        "unprotect": RUN_ONLY,
    },
    "storage/lock.py": {
        "StageLock._clear_other_instance_of": RUN_ONLY,
        "StageLock._write_instance_of": RUN_ONLY,
        "StageLock.read": FLOCK_PROBE,
        "StageLock.record_instance_of": RUN_ONLY,
        "StageLock.write": RUN_ONLY,
        "_foresee_store": FLOCK_PROBE,
        "_write_restart_proof": RUN_ONLY,
        "_write_serialized": RUN_ONLY,
        "remove_stage_files": RUN_ONLY,
    },
    "storage/artifact_lock.py": {
        "LocalFlockLockService._lock_one": RUN_ONLY,
        "LocalFlockLockService.acquire_many": RUN_ONLY,
        "LockHandle.__exit__": TURNED_OFF,
        "LockHandle.release": TURNED_OFF,
        "acquire_problem": FLOCK_PROBE,
        "flock_refused": FLOCK_PROBE,
        "try_flock": FLOCK_PROBE,
    },
    "storage/removal.py": {
        "_make_writable_and_retry": RUN_ONLY,
        "clear_path": RUN_ONLY,
        "make_parent_writable": RUN_ONLY,
        "unlink": RUN_ONLY,
    },
    "executor/settle.py": {
        "StepWrites.lock": FLOCK_PROBE,
    },
    "orphans.py": {
        "RemovalWrites.hold": FLOCK_PROBE,
    },
    "executor/tracked_restore.py": {
        "_linked_tree": TURNED_OFF,
        "check_tracked": TURNED_OFF,
        "foresee_restore": TURNED_OFF,
        "restore_tracked": RUN_ONLY,
    },
    "storage/listing.py": {
        "store_object": RUN_ONLY,
        "write": RUN_ONLY,
    },
    "storage/state.py": {
        "StateDB.__init__": CONTROL_WRITES,
        "StateDB._env": CONTROL_WRITES,
        "StateDB._write_transaction": CONTROL_WRITES,
        "StateDB.add_no_commit_pvt_members": RUN_ONLY,
        "StateDB.apply_deferred_writes": RUN_ONLY,
        "StateDB.clear_fingerprint_caches": RUN_ONLY,
        "StateDB.delete_raw_many": CONTROL_WRITES,
        "StateDB.prune_run_cache": RUN_ONLY,
        "StateDB.prune_runs": RUN_ONLY,
        "StateDB.put_raw": RUN_ONLY,
        "StateDB.put_raw_many": CONTROL_WRITES,
        "StateDB.remote_hashes_add": CONTROL_WRITES,
        "StateDB.remote_hashes_remove": CONTROL_WRITES,
        "StateDB.remote_index_clear": CONTROL_WRITES,
        "StateDB.remote_set_url": CONTROL_WRITES,
        "StateDB.save": CONTROL_WRITES,
        "StateDB.save_ast_hash_many": CONTROL_WRITES,
        "StateDB.save_file_hash_entries": CONTROL_WRITES,
        "StateDB.save_many": CONTROL_WRITES,
        "StateDB.save_many_best_effort": CONTROL_WRITES,
        "StateDB.set_no_commit_instance_of": RUN_ONLY,
        "StateDB.write_problem": FLOCK_PROBE,
        "StateDB.write_run": RUN_ONLY,
        "_acquire_shared_env": CONTROL_WRITES,
        "_open_env": CONTROL_WRITES,
        "database_refusal": FLOCK_PROBE,
        "open_state_database": FLOCK_PROBE,
        "write_lock_refused": FLOCK_PROBE,
    },
    "state_dir.py": {
        "create_gitignore_if_absent": CONTROL_WRITES,
        "ensure_state_dir": CONTROL_WRITES,
        "ensure_state_dir_or_default": CONTROL_WRITES,
        "make_state_dir": CONTROL_WRITES,
        "transition_local_state_dir": RUN_ONLY,
    },
    "remote/run_cache.py": {
        "_read_row_listings": FLOCK_PROBE,
        "_staged": FLOCK_PROBE,
        "lookup_row": FLOCK_PROBE,
        "stage_row": RUN_ONLY,
    },
    "status.py": {
        "_WalkRows._fetch": FLOCK_PROBE,
        "_walk": TURNED_OFF,
        "expand_current": RUN_ONLY,
        "get_import_status": TURNED_OFF,
        "get_tracked_files_status": TURNED_OFF,
        "stage_decisions": TURNED_OFF,
        "walk_decisions": TURNED_OFF,
        "walk_plan": TURNED_OFF,
        "walk_run_cache": RUN_ONLY,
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
    "registry.py": {
        "_compute_stage_fingerprint": TEMPORARY_REPORT,
    },
}
"""Each function, by module and qualified name, whose writes are not foreseen write points, with
its reason."""


class _Call(NamedTuple):
    """One read or write: its line, the callee as written, for a call of a reader or a write
    helper that function by module and qualified name, and whether the call reads through
    ``DISK`` where ``DISK`` is not the view."""

    line: int
    call: str
    helper: tuple[str, str] | None = None
    disk: bool = False


class _Reads(NamedTuple):
    """One module's reads, by the qualified name of the function around each."""

    raw: dict[str, list[_Call]]
    """Each read not through the view."""
    viewed: dict[str, list[_Call]]
    """Each read through the view."""
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
    """Each function the module defines."""


class _ReadContext(NamedTuple):
    """What the reads of the module ``module`` are found by beside its source."""

    module: str
    imported: Mapping[str, str]
    """Each module of pivot it imports, by the name it binds the module to."""
    readers: frozenset[tuple[str, str]] | None
    """Each reader, by module and qualified name; None for the scan that finds them, where each
    call of a function the scan can tell is kept (``_helper_scan``)."""
    views: frozenset[str]
    """The attribute names declared as a view."""
    disk: frozenset[str] | None
    """None where ``DISK`` is the view in every function (``storage/workspace.py``); else the
    functions, by qualified name, of the run alone (``RUN_ONLY``), whose reads are the run's."""
    switches: Mapping[str, bool]
    """The attribute names declared as a write switch, as ``_WriteContext.switches`` gives
    them."""


class _Scope(NamedTuple):
    """Where a node of the scan is: the qualified name around it, whether that is a function's,
    the class whose methods ``self`` and ``cls`` reach, the names bound to a view there, the names
    a function around it takes as a parameter, whether ``DISK`` is the view there, the names bound
    there to a write switch (as ``_WriteScope.switches``), and whether the run alone reads there:
    in the run's branch of a write switch, or in a function of the run alone."""

    qualname: str
    in_function: bool
    owner: str | None
    views: frozenset[str]
    parameters: frozenset[str]
    disk: bool
    switches: Mapping[str, bool]
    run: bool


class _Switch(NamedTuple):
    """A write switch: the ``if`` ``node`` at ``block[position]``, and whether the run takes its
    body (else its other branch)."""

    block: list[ast.stmt]
    position: int
    node: ast.If
    body_is_run: bool

    @property
    def run_branch(self) -> list[ast.stmt]:
        """The branch the run takes."""
        return self.node.body if self.body_is_run else self.node.orelse

    @property
    def other_branch(self) -> list[ast.stmt]:
        """The branch a caller that gives a foresight, or no ``RunWrites``, takes."""
        return self.node.orelse if self.body_is_run else self.node.body


class _Writes(NamedTuple):
    """One module's writes, by the qualified name of the function around each."""

    raw: dict[str, list[_Call]]
    """Each write that is not a foreseen write point."""
    foreseen: dict[str, list[_Call]]
    """Each write at a foreseen write point."""
    switches: dict[str, list[_Switch]]
    """Each write switch."""
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
    """Each function the module defines."""


class _WriteContext(NamedTuple):
    """What the writes of the module ``module`` are found by beside its source."""

    module: str
    imported: Mapping[str, str]
    """Each module of pivot it imports, by the name it binds the module to."""
    helpers: frozenset[tuple[str, str]] | None
    """Each write helper, by module and qualified name; None for the scan that finds them, where
    each call of a function the scan can tell is kept (``_helper_write``)."""
    views: frozenset[str]
    """The attribute names declared as a view."""
    switches: Mapping[str, bool]
    """The attribute names declared as a write switch, each with whether the run gives it as None
    (a foresight) or not (the run's writes)."""
    constants: Mapping[str, ast.expr]
    """Each name the module binds at its top, with the expression it binds (the flags of an
    ``os.open``)."""


class _WriteScope(NamedTuple):
    """Where a node of the write scan is: the qualified name around it, whether that is a
    function's, the class whose methods ``self`` and ``cls`` reach, the names bound there to a
    view and to a write switch (as ``_WriteContext.switches`` gives them), and whether it is in
    the run's branch of a write switch."""

    qualname: str
    in_function: bool
    owner: str | None
    views: frozenset[str]
    switches: Mapping[str, bool]
    run: bool


def _helper_is_type(annotation: ast.expr | None, types: frozenset[str]) -> bool:
    """Whether ``annotation`` names one of ``types``, alone, in a union or as a string."""
    match annotation:
        case ast.Constant(value=str(text)):
            return _helper_is_type(ast.parse(text, mode="eval").body, types)
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            return _helper_is_type(left, types) or _helper_is_type(right, types)
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name in types
        case _:
            return False


def _helper_is_disk(node: ast.expr) -> bool:
    """Whether ``node`` is ``DISK``, by any module prefix."""
    match node:
        case ast.Name(id="DISK") | ast.Attribute(attr="DISK"):
            return True
        case _:
            return False


def _helper_is_view(
    node: ast.expr, names: frozenset[str], attributes: frozenset[str], disk: bool
) -> bool:
    """Whether ``node`` is a view, where ``names`` are the names bound to one, ``attributes`` the
    attribute names declared as one, and ``disk`` whether ``DISK`` is one there; a ``Foreseen``
    made there (``workspace.Foreseen.empty()``, ``Foreseen.with_bits(bits)``) is one."""
    if _helper_is_disk(node):
        return disk
    match node:
        case ast.Name(id=name):
            return name in names
        case ast.Attribute(attr=attr):
            return attr in attributes
        case ast.Subscript(slice=ast.Constant(value=str(key))):
            return key in attributes
        case ast.Call(
            func=ast.Name(id="Foreseen")
            | ast.Attribute(attr="Foreseen")
            | ast.Attribute(value=ast.Name(id="Foreseen") | ast.Attribute(attr="Foreseen"))
        ):
            return True
        case ast.IfExp(body=body, orelse=orelse):
            branches = [
                branch
                for branch in (body, orelse)
                if not (isinstance(branch, ast.Constant) and branch.value is None)
            ]
            return bool(branches) and all(
                _helper_is_view(branch, names, attributes, disk) for branch in branches
            )
        case _:
            return False


def _helper_is_property(decorator: ast.expr) -> bool:
    """Whether ``decorator`` makes a property (``property``, ``functools.cached_property``)."""
    match decorator:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name.endswith("property")
        case _:
            return False


def _helper_view_attributes(trees: Iterable[ast.Module]) -> frozenset[str]:
    """Each attribute name ``trees`` declare as a view."""
    return _helper_typed_attributes(trees, _VIEW_TYPES)


def _helper_typed_attributes(trees: Iterable[ast.Module], types: frozenset[str]) -> frozenset[str]:
    """Each attribute name ``trees`` declare as one of ``types``: a class field or a ``self``
    attribute annotated with one, or a property whose return annotation is one."""
    names = set[str]()
    for tree in trees:
        for node in ast.walk(tree):
            match node:
                case ast.ClassDef(body=body):
                    for statement in body:
                        match statement:
                            case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation):
                                if _helper_is_type(annotation, types):
                                    names.add(name)
                            case ast.FunctionDef(name=name, returns=returns):
                                if _helper_is_type(returns, types) and any(
                                    _helper_is_property(decorator)
                                    for decorator in statement.decorator_list
                                ):
                                    names.add(name)
                            case _:
                                pass
                case ast.AnnAssign(
                    target=ast.Attribute(value=ast.Name(id="self"), attr=name),
                    annotation=annotation,
                ):
                    if _helper_is_type(annotation, types):
                        names.add(name)
                case _:
                    pass
    return frozenset(names)


def _helper_own_nodes(function: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[ast.AST]:
    """Each node of ``function``'s body outside the functions, lambdas and classes in it."""
    stack = list[ast.AST](function.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda):
            stack.extend(ast.iter_child_nodes(node))


def _helper_parameters(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    """Each parameter of ``function``."""
    arguments = function.args
    return [
        *arguments.posonlyargs,
        *arguments.args,
        *arguments.kwonlyargs,
        *(argument for argument in (arguments.vararg, arguments.kwarg) if argument is not None),
    ]


def _helper_inner_qualname(qualname: str, in_function: bool, name: str) -> str:
    """The qualified name of ``name`` defined where the qualified name is ``qualname``, a
    function's where ``in_function``."""
    if not qualname:
        return name
    if in_function:
        return f"{qualname}.<locals>.{name}"
    return f"{qualname}.{name}"


def _helper_bound_views(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    outer: frozenset[str],
    attributes: frozenset[str],
    owner: str | None,
    disk: bool,
) -> frozenset[str]:
    """The names bound to a view inside ``function``, a method of the class ``owner`` where
    given, around which ``outer`` are: its own, the first parameter of a method of a view type
    (``self`` in ``Foreseen``), and those of ``outer`` it does not take as a parameter of another
    type; ``DISK`` is a view there where ``disk``."""
    parameters = _helper_parameters(function)
    names = {
        parameter.arg
        for parameter in parameters
        if _helper_is_type(parameter.annotation, _VIEW_TYPES)
    }
    positional = [*function.args.posonlyargs, *function.args.args]
    if owner is not None and owner.rpartition(".")[2] in _VIEW_TYPES and positional:
        names.add(positional[0].arg)
    names.update(outer - {parameter.arg for parameter in parameters})
    assignments = [
        node
        for node in _helper_own_nodes(function)
        if isinstance(node, ast.Assign | ast.AnnAssign | ast.NamedExpr)
    ]
    # A variable assigned another variable that holds a view is one too, in any order of lines
    while True:
        known = frozenset(names)
        for node in assignments:
            match node:
                case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation):
                    if _helper_is_type(annotation, _VIEW_TYPES):
                        names.add(name)
                case ast.Assign(targets=targets, value=value):
                    if _helper_is_view(value, known, attributes, disk):
                        names.update(
                            target.id for target in targets if isinstance(target, ast.Name)
                        )
                case ast.NamedExpr(target=ast.Name(id=name), value=value):
                    if _helper_is_view(value, known, attributes, disk):
                        names.add(name)
                case _:
                    pass
        if len(names) == len(known):
            return known


def _helper_scan(node: ast.AST, scope: _Scope, context: _ReadContext, reads: _Reads) -> None:
    """Add to ``reads`` each read under ``node``, which is in ``scope``: a call of one of
    ``NAMES``, through the view or not; a call that passes ``DISK`` (as its receiver or as any
    argument) where ``DISK`` is not the view; and a call of a reader of
    ``context``, through the view or not."""
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
            for outer in _helper_evaluated_outside(node):
                _helper_scan(outer, scope, context, reads)
            qualname = _helper_inner_qualname(scope.qualname, scope.in_function, node.name)
            if isinstance(node, ast.ClassDef):
                inner = scope._replace(
                    qualname=qualname, in_function=False, owner=qualname, run=False
                )
            else:
                reads.functions[qualname] = node
                run = scope.run or (context.disk is not None and qualname in context.disk)
                inner = scope._replace(
                    qualname=qualname,
                    in_function=True,
                    views=_helper_bound_views(
                        node,
                        scope.views,
                        context.views,
                        None if scope.in_function else scope.owner,
                        scope.disk,
                    ),
                    parameters=scope.parameters
                    | {parameter.arg for parameter in _helper_parameters(node)},
                    switches=_helper_bound_switches(node, scope.switches),
                    run=run,
                )
            _helper_scan_reads_block(node.body, inner, context, reads)
            return
        case ast.Call(
            func=ast.Name(id=name) | ast.Attribute(attr=name) as func, args=args, keywords=keywords
        ):
            receiver = func.value if isinstance(func, ast.Attribute) else None
            given = [
                *([] if receiver is None else [receiver]),
                *args,
                *(keyword.value for keyword in keywords),
            ]
            if scope.run:
                return
            disk = scope.disk
            shadowed = receiver is None and name in scope.parameters
            callee = (
                None
                if shadowed
                else _helper_callee(receiver, name, scope.owner, context.module, context.imported)
            )
            call: _Call | None = None
            if not disk and any(_helper_is_disk(value) for value in given):
                call = _Call(node.lineno, ast.unparse(func), disk=True)
            elif name in NAMES and not shadowed:
                call = _Call(node.lineno, ast.unparse(func))
            elif callee is not None and (context.readers is None or callee in context.readers):
                call = _Call(node.lineno, ast.unparse(func), callee)
            if call is not None:
                through_view = not call.disk and any(
                    _helper_is_view(value, scope.views, context.views, disk) for value in given
                )
                found = reads.viewed if through_view else reads.raw
                found.setdefault(scope.qualname or "<module>", []).append(call)
        case ast.IfExp(test=test, body=body, orelse=orelse):
            branch = _helper_run_branch(test, scope.switches, context.switches)
            _helper_scan(test, scope, context, reads)
            _helper_scan(body, scope._replace(run=scope.run or branch is True), context, reads)
            _helper_scan(orelse, scope._replace(run=scope.run or branch is False), context, reads)
            return
        case _:
            pass
    for _, value in ast.iter_fields(node):
        if isinstance(value, list) and value and all(isinstance(item, ast.stmt) for item in value):
            _helper_scan_reads_block(cast("list[ast.stmt]", value), scope, context, reads)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, ast.AST):
                    _helper_scan(item, scope, context, reads)
        elif isinstance(value, ast.AST):
            _helper_scan(value, scope, context, reads)


def _helper_scan_reads_block(
    block: list[ast.stmt], scope: _Scope, context: _ReadContext, reads: _Reads
) -> None:
    """Add to ``reads`` each read in the statements of ``block``, which is in ``scope``: the run's
    branch of a write switch, and the rest of the block after a switch whose other branch than the
    run's ends in ``return`` or ``raise``, are the run's alone (``_helper_scan_block`` for the
    writes)."""
    run = scope.run
    for statement in block:
        here = scope._replace(run=run)
        if not isinstance(statement, ast.If):
            _helper_scan(statement, here, context, reads)
            continue
        branch = _helper_run_branch(statement.test, here.switches, context.switches)
        _helper_scan(statement.test, here, context, reads)
        _helper_scan_reads_block(
            statement.body, here._replace(run=run or branch is True), context, reads
        )
        _helper_scan_reads_block(
            statement.orelse, here._replace(run=run or branch is False), context, reads
        )
        other = statement.orelse if branch is True else statement.body
        if branch is not None and other and isinstance(other[-1], ast.Return | ast.Raise):
            run = True


def _helper_evaluated_outside(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> list[ast.expr]:
    """The parts of a definition evaluated in the scope around it: its decorators, and a
    function's defaults or a class's bases and keywords."""
    if isinstance(node, ast.ClassDef):
        return [
            *node.decorator_list,
            *node.bases,
            *(keyword.value for keyword in node.keywords),
        ]
    return [
        *node.decorator_list,
        *node.args.defaults,
        *(default for default in node.args.kw_defaults if default is not None),
    ]


def _helper_parse(module: str) -> ast.Module:
    """``module``, by its path in the ``pivot`` package, parsed from pivot's source."""
    return ast.parse((_SOURCE / module).read_text(encoding="utf-8"), filename=module)


def _helper_trees() -> dict[str, ast.Module]:
    """Each module of ``MODULES``, parsed from pivot's source."""
    return {module: _helper_parse(module) for module in MODULES}


def _helper_module_reads(context: _ReadContext, tree: ast.Module) -> _Reads:
    """The reads of ``tree``, the module of ``context``."""
    reads = _Reads(
        dict[str, list[_Call]](),
        dict[str, list[_Call]](),
        dict[str, ast.FunctionDef | ast.AsyncFunctionDef](),
    )
    scope = _Scope(
        "", False, None, frozenset(), frozenset(), context.disk is None, dict[str, bool](), False
    )
    _helper_scan(tree, scope, context, reads)
    return reads


def _helper_disk_functions(module: str) -> frozenset[str] | None:
    """None for ``storage/workspace.py``, where ``DISK`` is the view in every function; else the
    functions of ``module`` that ``WRITES_OUTSIDE`` names the run's alone (``RUN_ONLY``)."""
    if module == "storage/workspace.py":
        return None
    return frozenset(
        function
        for function, reason in WRITES_OUTSIDE.get(module, {}).items()
        if reason == RUN_ONLY
    )


def _helper_reaching(
    calls: Mapping[tuple[str, str], list[_Call]],
    aliases: Mapping[tuple[str, str], tuple[str, str]],
    stops: frozenset[tuple[str, str]],
) -> frozenset[tuple[str, str]]:
    """Each function of ``calls``, but those of ``stops``, that makes a call it holds of no
    function (a read or a write itself), or of a function this gives, and each name of
    ``aliases`` bound to one."""
    found = {
        key
        for key, made in calls.items()
        if key not in stops and any(call.helper is None for call in made)
    }
    while True:
        known = frozenset(found)
        found.update(alias for alias, target in aliases.items() if target in known)
        found.update(
            key
            for key, made in calls.items()
            if key not in stops and any(call.helper in known for call in made)
        )
        if len(found) == len(known):
            return known


def _helper_aliases(sources: Mapping[str, ast.Module]) -> dict[tuple[str, str], tuple[str, str]]:
    """Each name a module of ``sources`` binds at its top to another name of it, with that name,
    each by module."""
    return {
        (module, name): (module, value.id)
        for module, tree in sources.items()
        for name, value in _helper_constants(tree).items()
        if isinstance(value, ast.Name)
    }


def _helper_readers(
    contexts: Mapping[str, _ReadContext],
    sources: Mapping[str, ast.Module],
    outside: Mapping[str, Mapping[str, str]],
    guarded: Collection[str],
) -> frozenset[tuple[str, str]]:
    """The readers of ``sources``, each module scanned with its context of ``contexts``, which
    gives no readers: in a module of ``guarded``, each function ``outside`` gives a reason that
    holds only where it is called (``CALLER_REASONS``); in any other module, each function that
    makes a read outside the view, a call of a reader that passes it no view included; and each
    name a module binds to one at its top."""
    calls = {
        (module, function): made
        for module, tree in sources.items()
        for function, made in _helper_module_reads(contexts[module], tree).raw.items()
    }
    listed = {
        (module, function)
        for module, entries in outside.items()
        for function, reason in entries.items()
        if reason in CALLER_REASONS
    }
    stops = frozenset(key for key in calls if key[0] in guarded and key not in listed)
    return _helper_reaching(calls, _helper_aliases(sources), stops)


def _helper_switch_attributes(guarded: Iterable[ast.Module]) -> dict[str, bool]:
    """Each attribute name ``guarded`` declares as a write switch, with whether the run gives it
    as None (a foresight) or not (the run's writes)."""
    trees = list(guarded)
    return {
        **dict.fromkeys(_helper_typed_attributes(trees, _RUN_TYPES), False),
        **dict.fromkeys(_helper_typed_attributes(trees, _FORESIGHT_TYPES), True),
    }


def _helper_read_contexts(sources: Mapping[str, ast.Module]) -> dict[str, _ReadContext]:
    """What the reads of each module of ``MODULES`` are found by, where ``sources`` holds each of
    them and each module of pivot they import, where the readers are (``_helper_readers`` of
    ``OUTSIDE``)."""
    guarded = [sources[module] for module in MODULES]
    views = _helper_view_attributes(guarded)
    switches = _helper_switch_attributes(guarded)
    contexts = {
        module: _ReadContext(
            module, _helper_imported(tree), None, views, _helper_disk_functions(module), switches
        )
        for module, tree in sources.items()
    }
    readers = _helper_readers(contexts, sources, OUTSIDE, MODULES)
    return {module: contexts[module]._replace(readers=readers) for module in MODULES}


def _helper_reads(
    contexts: Mapping[str, _ReadContext], sources: Mapping[str, ast.Module]
) -> dict[str, _Reads]:
    """Each module's reads, by module of ``MODULES``."""
    return {module: _helper_module_reads(contexts[module], sources[module]) for module in MODULES}


def _helper_module_path(parts: list[str]) -> str | None:
    """The path in the ``pivot`` package of the module ``pivot.<parts>``, where pivot's source
    has one."""
    for candidate in (
        pathlib.PurePosixPath(*parts[:-1], f"{parts[-1]}.py"),
        pathlib.PurePosixPath(*parts, "__init__.py"),
    ):
        if (_SOURCE / candidate).is_file():
            return candidate.as_posix()
    return None


def _helper_imported(tree: ast.Module) -> dict[str, str]:
    """Each module of pivot that ``tree`` imports at its top, by its path in the ``pivot``
    package, under the name the import binds it to."""
    imported = dict[str, str]()
    for statement in tree.body:
        match statement:
            case ast.ImportFrom(module=str(package), names=names, level=0):
                parts = package.split(".")
                for alias in names if parts[0] == "pivot" else []:
                    path = _helper_module_path([*parts[1:], alias.name])
                    if path is not None:
                        imported[alias.asname or alias.name] = path
            case ast.Import(names=names):
                for alias in names:
                    parts = alias.name.split(".")
                    if alias.asname is None or parts[0] != "pivot" or len(parts) == 1:
                        continue
                    path = _helper_module_path(parts[1:])
                    if path is not None:
                        imported[alias.asname] = path
            case _:
                pass
    return imported


def _helper_sources(trees: Mapping[str, ast.Module]) -> dict[str, ast.Module]:
    """``trees``, each module of ``MODULES``, and each module of pivot they import at their top,
    directly or through one another, parsed from pivot's source: where the write helpers a module
    of ``MODULES`` calls are, and the functions those call."""
    sources = dict(trees)
    pending = list(trees.values())
    while pending:
        for module in _helper_imported(pending.pop()).values():
            if module not in sources:
                sources[module] = _helper_parse(module)
                pending.append(sources[module])
    return sources


def _helper_keyword(call: ast.Call, name: str) -> ast.expr | None:
    """The value ``call`` passes as the keyword argument ``name``, if any."""
    return next((keyword.value for keyword in call.keywords if keyword.arg == name), None)


def _helper_flag_names(flags: ast.expr | None, constants: Mapping[str, ast.expr]) -> set[str]:
    """Each name and attribute name in ``flags``, where a name its module binds at its top
    (``constants``) stands for the names of the expression it binds."""
    named = set[str]()
    pending = list[ast.expr]() if flags is None else [flags]
    expanded = set[str]()
    while pending:
        for node in ast.walk(pending.pop()):
            match node:
                case ast.Name(id=name) if name in constants:
                    if name not in expanded:
                        expanded.add(name)
                        pending.append(constants[name])
                case ast.Name(id=name) | ast.Attribute(attr=name):
                    named.add(name)
                case _:
                    pass
    return named


def _helper_writes_path(
    call: ast.Call, name: str, receiver: ast.expr | None, constants: Mapping[str, ast.expr]
) -> bool:
    """Whether ``call``, of ``name`` on ``receiver`` (None for a plain name), writes a path or
    takes a lock on one by itself, where ``constants`` are the names its module binds at its
    top."""
    module = receiver.id if isinstance(receiver, ast.Name) else None
    if name in WRITE_NAMES:
        return True
    if name in _OS_WRITES:
        return module == "os" or (name == "replace" and len(call.args) == 1 and not call.keywords)
    if name in _SHUTIL_WRITES:
        return module == "shutil"
    if name != "open":
        return False
    if module == "os":
        flags = call.args[1] if len(call.args) > 1 else _helper_keyword(call, "flags")
        named = _helper_flag_names(flags, constants)
        return bool(named & _OPEN_WRITE_FLAGS) or not any(flag.startswith("O_") for flag in named)
    position = 1 if receiver is None or module == "io" else 0
    mode = call.args[position] if len(call.args) > position else _helper_keyword(call, "mode")
    match mode:
        case None:
            return False
        case ast.Constant(value=str(text)):
            return any(letter in text for letter in "wax+")
        case _:
            return True


def _helper_callee(
    receiver: ast.expr | None,
    name: str,
    owner: str | None,
    module: str,
    imported: Mapping[str, str],
) -> tuple[str, str] | None:
    """The function of pivot, by module and qualified name, that a call of ``name`` on
    ``receiver`` (None for a plain name) in ``module``, which imports ``imported``, calls, where
    the scan can tell: a function of this module by its name, a function of a module it imports
    by that module, or a method of the class ``owner`` around through ``self`` or ``cls``."""
    match receiver:
        case None:
            return (module, name)
        case ast.Name(id=alias) if alias in imported:
            return (imported[alias], name)
        case ast.Name(id="self" | "cls") if owner is not None:
            return (module, f"{owner}.{name}")
        case _:
            return None


def _helper_write(call: ast.Call, scope: _WriteScope, context: _WriteContext) -> _Call | None:
    """``call``, where it is a write, else None; where ``context`` gives no write helpers, a call
    of each function the scan can tell (``_helper_callee``) counts as one of a write helper."""
    match call.func:
        case ast.Name(id=name):
            receiver = None
        case ast.Attribute(value=value, attr=name):
            receiver = value
        case _:
            return None
    if (receiver is not None and _helper_is_view(receiver, scope.views, context.views, True)) or (
        bool(call.args) and _helper_is_view(call.args[0], scope.views, context.views, True)
    ):
        return None
    if _helper_writes_path(call, name, receiver, context.constants):
        return _Call(call.lineno, ast.unparse(call.func))
    callee = _helper_callee(receiver, name, scope.owner, context.module, context.imported)
    if callee is not None and (context.helpers is None or callee in context.helpers):
        return _Call(call.lineno, ast.unparse(call.func), callee)
    return None


def _helper_run_branch(
    test: ast.expr, names: Mapping[str, bool], attributes: Mapping[str, bool]
) -> bool | None:
    """Which branch of a test the run takes, where the test is a write switch (a name of
    ``names`` or an attribute of ``attributes``, each with whether the run gives it as None):
    True for the body, False for the other; None where ``test`` is not one."""
    match test:
        case ast.Compare(
            left=ast.Name(id=key) | ast.Attribute(attr=key) as left,
            ops=[ast.Is() | ast.IsNot() as op],
            comparators=[ast.Constant(value=None)],
        ):
            known = names if isinstance(left, ast.Name) else attributes
            if key in known:
                return known[key] == isinstance(op, ast.Is)
            return None
        case _:
            return None


def _helper_bound_switches(
    function: ast.FunctionDef | ast.AsyncFunctionDef, outer: Mapping[str, bool]
) -> dict[str, bool]:
    """The names bound to a write switch inside ``function``, around which ``outer`` are: each
    parameter with no default annotated with a foresight (True: the run gives it as None) or with
    the run's writes (False), and those of ``outer`` it does not take as a parameter. Every
    caller passes such a parameter itself; one with a default None, or a variable, is None also in
    a prediction that gives no foresight (``stage_files.restore_outputs_to_hashes`` under
    ``decision_inputs.Observer.outputs``)."""
    arguments = function.args
    positional = [*arguments.posonlyargs, *arguments.args]
    required = [
        *positional[: len(positional) - len(arguments.defaults)],
        *(
            parameter
            for parameter, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)
            if default is None
        ),
    ]
    taken = {parameter.arg for parameter in _helper_parameters(function)}
    switches = {name: given for name, given in outer.items() if name not in taken}
    for parameter in required:
        if _helper_is_type(parameter.annotation, _FORESIGHT_TYPES):
            switches[parameter.arg] = True
        elif _helper_is_type(parameter.annotation, _RUN_TYPES):
            switches[parameter.arg] = False
    return switches


def _helper_scan_writes(
    node: ast.AST, scope: _WriteScope, context: _WriteContext, writes: _Writes
) -> None:
    """Add to ``writes`` each write under ``node``, which is in ``scope``."""
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
            for outer in _helper_evaluated_outside(node):
                _helper_scan_writes(outer, scope, context, writes)
            qualname = _helper_inner_qualname(scope.qualname, scope.in_function, node.name)
            if isinstance(node, ast.ClassDef):
                inner = scope._replace(
                    qualname=qualname, in_function=False, owner=qualname, run=False
                )
            else:
                writes.functions[qualname] = node
                inner = scope._replace(
                    qualname=qualname,
                    in_function=True,
                    views=_helper_bound_views(
                        node,
                        scope.views,
                        context.views,
                        None if scope.in_function else scope.owner,
                        True,
                    ),
                    switches=_helper_bound_switches(node, scope.switches),
                    run=False,
                )
            _helper_scan_block(node.body, inner, context, writes)
            return
        case ast.Call():
            call = _helper_write(node, scope, context)
            if call is not None:
                found = writes.foreseen if scope.run else writes.raw
                found.setdefault(scope.qualname or "<module>", []).append(call)
        case ast.IfExp(test=test, body=body, orelse=orelse):
            branch = _helper_run_branch(test, scope.switches, context.switches)
            _helper_scan_writes(test, scope, context, writes)
            _helper_scan_writes(
                body, scope._replace(run=scope.run or branch is True), context, writes
            )
            _helper_scan_writes(
                orelse, scope._replace(run=scope.run or branch is False), context, writes
            )
            return
        case _:
            pass
    for _, value in ast.iter_fields(node):
        if isinstance(value, list) and value and all(isinstance(item, ast.stmt) for item in value):
            _helper_scan_block(cast("list[ast.stmt]", value), scope, context, writes)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, ast.AST):
                    _helper_scan_writes(item, scope, context, writes)
        elif isinstance(value, ast.AST):
            _helper_scan_writes(value, scope, context, writes)


def _helper_scan_block(
    block: list[ast.stmt], scope: _WriteScope, context: _WriteContext, writes: _Writes
) -> None:
    """Add to ``writes`` each write in the statements of ``block``, which is in ``scope``: after a
    write switch whose other branch than the run's ends in ``return`` or ``raise``, the rest of
    ``block`` is in the run's branch."""
    run = scope.run
    for index, statement in enumerate(block):
        here = scope._replace(run=run)
        if not isinstance(statement, ast.If):
            _helper_scan_writes(statement, here, context, writes)
            continue
        branch = _helper_run_branch(statement.test, here.switches, context.switches)
        _helper_scan_writes(statement.test, here, context, writes)
        _helper_scan_block(
            statement.body, here._replace(run=run or branch is True), context, writes
        )
        _helper_scan_block(
            statement.orelse, here._replace(run=run or branch is False), context, writes
        )
        if branch is None:
            continue
        switch = _Switch(block, index, statement, branch)
        writes.switches.setdefault(scope.qualname or "<module>", []).append(switch)
        if switch.other_branch and isinstance(switch.other_branch[-1], ast.Return | ast.Raise):
            run = True


def _helper_module_writes(context: _WriteContext, tree: ast.Module) -> _Writes:
    """The writes of ``tree``, the module of ``context``."""
    writes = _Writes(
        dict[str, list[_Call]](),
        dict[str, list[_Call]](),
        dict[str, list[_Switch]](),
        dict[str, ast.FunctionDef | ast.AsyncFunctionDef](),
    )
    scope = _WriteScope("", False, None, frozenset(), dict[str, bool](), False)
    _helper_scan_block(tree.body, scope, context, writes)
    return writes


def _helper_constants(tree: ast.Module) -> dict[str, ast.expr]:
    """Each name ``tree`` binds at its top, with the expression it binds."""
    return {
        target.id: statement.value
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        for target in statement.targets
        if isinstance(target, ast.Name)
    }


def _helper_write_helpers(
    contexts: Mapping[str, _WriteContext], sources: Mapping[str, ast.Module]
) -> frozenset[tuple[str, str]]:
    """The write helpers of ``sources``, each module scanned with its context of ``contexts``,
    which gives no write helpers: each function whose body makes a write outside a foreseen
    write point, a call of a write helper included, and each name a module binds to one at its
    top (``open_cache_lock = _open_cache_lock``)."""
    calls = {
        (module, function): found
        for module, tree in sources.items()
        for function, found in _helper_module_writes(contexts[module], tree).raw.items()
    }
    return _helper_reaching(calls, _helper_aliases(sources), frozenset())


def _helper_write_contexts(sources: Mapping[str, ast.Module]) -> dict[str, _WriteContext]:
    """What the writes of each module of ``MODULES`` are found by, where ``sources`` holds each of
    them and each module of pivot they import, where the write helpers are
    (``_helper_write_helpers``)."""
    guarded = [sources[module] for module in MODULES]
    views = _helper_view_attributes(guarded)
    switches = _helper_switch_attributes(guarded)
    contexts = {
        module: _WriteContext(
            module, _helper_imported(tree), None, views, switches, _helper_constants(tree)
        )
        for module, tree in sources.items()
    }
    helpers = _helper_write_helpers(contexts, sources)
    return {module: contexts[module]._replace(helpers=helpers) for module in MODULES}


def _helper_unlisted(
    found: Mapping[str, _Reads | _Writes], outside: Mapping[str, Mapping[str, str]]
) -> dict[tuple[str, str], list[_Call]]:
    """Each function's calls the guard holds (reads outside the view, or writes that are not
    foreseen write points), by module and function, where ``outside`` does not name it."""
    return {
        (module, function): calls
        for module, calls_of in found.items()
        for function, calls in calls_of.raw.items()
        if function not in outside.get(module, {})
    }


_NO_READ = "no read outside the view"
_NO_WRITE = "no write outside a foreseen write point"


def _helper_stale(
    found: Mapping[str, _Reads | _Writes], outside: Mapping[str, Mapping[str, str]], none: str
) -> dict[tuple[str, str], str]:
    """What each entry of ``outside`` names that keeps it from fitting, by module and function:
    a module outside ``MODULES``, a function the module does not define, or ``none``, where it
    makes no call the guard holds."""
    stale = dict[tuple[str, str], str]()
    for module, entries in outside.items():
        for function in entries:
            if module not in found:
                stale[module, function] = "not a module of MODULES"
            elif function != "<module>" and function not in found[module].functions:
                stale[module, function] = "no such function"
            elif function not in found[module].raw:
                stale[module, function] = none
    return stale


def _helper_viewing_function(reads: Mapping[str, _Reads]) -> tuple[str, str]:
    """The first function, in the order of ``MODULES`` and then by name, that reads through the
    view, makes no read outside it and is not outside: a decide-path read the guard holds."""
    return next(
        (module, function)
        for module in MODULES
        for function in sorted(reads[module].viewed)
        if function not in reads[module].raw and function not in OUTSIDE.get(module, {})
    )


def _helper_deciding_function(
    reads: Mapping[str, _Reads],
    writes: Mapping[str, _Writes],
    contexts: Mapping[str, _WriteContext],
) -> tuple[str, str]:
    """The first function, in the order of ``MODULES`` and then by name, of a module that imports
    ``storage/cache.py`` as ``cache``, that reads through the view, makes no read outside it and
    no write, and is on neither outside list: a decide-path function the guard holds."""
    return next(
        (module, function)
        for module in MODULES
        if contexts[module].imported.get("cache") == "storage/cache.py"
        for function in sorted(reads[module].viewed)
        if function not in reads[module].raw
        and function not in OUTSIDE.get(module, {})
        and function not in writes[module].raw
        and function not in writes[module].foreseen
        and function not in WRITES_OUTSIDE.get(module, {})
    )


def _helper_switch(writes: Mapping[str, _Writes], *, returns: bool) -> tuple[str, str, int]:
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
    context: _WriteContext,
    function: str,
    index: int,
    where: Literal["run", "other", "after"],
    write: str,
) -> _Writes:
    """The writes of the module of ``context``, parsed from pivot's source, with ``write`` made
    first in the run's or the other branch of the ``index``-th write switch of ``function``, or
    right after it."""
    tree = _helper_parse(context.module)
    switch = _helper_module_writes(context, tree).switches[function][index]
    statement = ast.parse(write).body[0]
    match where:
        case "run":
            switch.run_branch.insert(0, statement)
        case "other":
            switch.other_branch.insert(0, statement)
        case "after":
            switch.block.insert(switch.position + 1, statement)
    return _helper_module_writes(context, tree)


def _helper_added(before: Iterable[_Call], after: Iterable[_Call]) -> list[str]:
    """The callees of ``after`` beyond those of ``before``."""
    added = collections.Counter(found.call for found in after) - collections.Counter(
        found.call for found in before
    )
    return sorted(added.elements())


def _helper_with_call(module: str, function: str, call: str) -> ast.Module:
    """``module``, parsed from pivot's source, with ``function`` making the call ``call`` first."""
    tree = _helper_parse(module)
    functions = _helper_module_writes(
        _WriteContext(module, {}, frozenset(), frozenset(), {}, {}), tree
    ).functions
    functions[function].body.insert(0, ast.parse(call).body[0])
    return tree


def _helper_lines(found: Mapping[tuple[str, str], object]) -> str:
    """``found``, one ``module: function: value`` line each."""
    return "".join(
        f"\n  {module}: {function}: {value}" for (module, function), value in sorted(found.items())
    )


def _helper_by_reason(
    outside: Mapping[str, Mapping[str, str]], reasons: Iterable[str]
) -> list[str]:
    """One line for each of ``reasons``: the reason, then the functions ``outside`` gives it for,
    by module."""
    lines = list[str]()
    for reason in reasons:
        named = [
            f"`{module}`: "
            + ", ".join(
                f"`{function}`"
                for function, given in sorted(outside.get(module, {}).items())
                if given == reason
            )
            for module in MODULES
            if reason in outside.get(module, {}).values()
        ]
        lines.append(f"- {reason} " + "; ".join(named) + ".")
    return lines


def pr_body() -> str:
    """The module list and both outside lists, as the pull request body prints them: for each
    list, each reason, then the functions it holds, by module."""
    return "\n".join(
        [
            "The guard's modules (`tests/test_decide_path_reads.py`, `MODULES`): "
            + ", ".join(f"`{module}`" for module in MODULES)
            + ".",
            "",
            "Left outside the view, each function with its one reason (`OUTSIDE`):",
            *_helper_by_reason(OUTSIDE, REASONS),
            "",
            "Writes outside a foreseen write point (the branch of a test on a write switch that "
            + "the run alone takes: a foresight that is None, or `RunWrites` given), each "
            + "function with its one reason (`WRITES_OUTSIDE`):",
            *_helper_by_reason(WRITES_OUTSIDE, WRITE_REASONS),
        ]
    )


@pytest.fixture(scope="module")
def trees() -> dict[str, ast.Module]:
    return _helper_trees()


@pytest.fixture(scope="module")
def sources(trees: dict[str, ast.Module]) -> dict[str, ast.Module]:
    return _helper_sources(trees)


@pytest.fixture(scope="module")
def read_contexts(sources: dict[str, ast.Module]) -> dict[str, _ReadContext]:
    return _helper_read_contexts(sources)


@pytest.fixture(scope="module")
def reads(
    sources: dict[str, ast.Module], read_contexts: dict[str, _ReadContext]
) -> dict[str, _Reads]:
    return _helper_reads(read_contexts, sources)


@pytest.fixture(scope="module")
def write_contexts(sources: dict[str, ast.Module]) -> dict[str, _WriteContext]:
    return _helper_write_contexts(sources)


@pytest.fixture(scope="module")
def writes(
    sources: dict[str, ast.Module], write_contexts: dict[str, _WriteContext]
) -> dict[str, _Writes]:
    return {
        module: _helper_module_writes(write_contexts[module], sources[module]) for module in MODULES
    }


def test_decide_path_modules_are_pivot_sources() -> None:
    """``MODULES``, the module list the pull request body prints (``pr_body``), names each module
    once, each a source file of pivot; each entry of either outside list is in one of them, and
    gives one of its reasons (``REASONS``, ``WRITE_REASONS``), each of which some entry gives."""
    assert [module for module in MODULES if not (_SOURCE / module).is_file()] == [], (
        f"MODULES names a module pivot's source ({_SOURCE}) lacks"
    )
    assert len(set(MODULES)) == len(MODULES), f"MODULES names a module twice: {MODULES}"
    assert sorted(set(OUTSIDE) - set(MODULES)) == [], "OUTSIDE names a module outside MODULES"
    given = {reason for entries in OUTSIDE.values() for reason in entries.values()}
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


def test_every_read_outside_the_view_is_on_the_outside_list(reads: dict[str, _Reads]) -> None:
    """Each read, in a module of ``MODULES``, that is not through the view, by module and
    function, whose function ``OUTSIDE`` does not name: none."""
    unlisted = {
        key: ", ".join(f"line {found.line}: {found.call}" for found in calls)
        for key, calls in _helper_unlisted(reads, OUTSIDE).items()
    }

    assert unlisted == {}, (
        "read through the view (state_dir.View) in these functions, or put the function on "
        + f"OUTSIDE with the reason that fits it: {_helper_lines(unlisted)}"
    )


def test_every_outside_entry_still_reads_outside_the_view(reads: dict[str, _Reads]) -> None:
    """Each entry of ``OUTSIDE`` that names a function that does not exist, or that makes no read
    outside the view: none."""
    stale = _helper_stale(reads, OUTSIDE, _NO_READ)

    assert stale == {}, f"remove these entries from OUTSIDE: {_helper_lines(stale)}"


@pytest.mark.parametrize(
    ("read", "call"),
    [
        pytest.param("os.path.realpath(path)", "os.path.realpath", id="realpath"),
        pytest.param("path.resolve()", "path.resolve", id="resolve"),
        pytest.param("os.walk(path)", "os.walk", id="walk"),
        pytest.param("os.lstat(path)", "os.lstat", id="lstat"),
        pytest.param("open(path)", "open", id="open"),
        pytest.param("path.read_bytes()", "path.read_bytes", id="read_bytes"),
        pytest.param("path.read_text()", "path.read_text", id="read_text"),
        pytest.param("os.statvfs(path)", "os.statvfs", id="statvfs"),
        pytest.param("path_forms.forms(path)", "path_forms.forms", id="forms"),
        pytest.param("path_forms.forms_trie(paths)", "path_forms.forms_trie", id="forms_trie"),
        pytest.param("path_forms.resolved(path)", "path_forms.resolved", id="resolved"),
        pytest.param("glob.iglob(pattern)", "glob.iglob", id="iglob"),
        pytest.param("os.path.getsize(path)", "os.path.getsize", id="getsize"),
        pytest.param("os.path.getmtime(path)", "os.path.getmtime", id="getmtime"),
        pytest.param("os.fwalk(path)", "os.fwalk", id="fwalk"),
        pytest.param(
            "path_forms.forms(workspace.DISK, path)", "path_forms.forms", id="a-read-of-the-disk"
        ),
        pytest.param(
            "listing.read(None, record, cache_dir, view=workspace.DISK)",
            "listing.read",
            id="the-disk-given-as-the-view",
        ),
    ],
)
def test_a_read_outside_the_view_added_to_a_decide_path_function_fails_the_guard(
    reads: dict[str, _Reads], read_contexts: dict[str, _ReadContext], read: str, call: str
) -> None:
    """A read outside the view added to a function that reads through the view and is not
    outside, ``DISK`` given as the view included: the guard names that function, with that read
    alone."""
    module, function = _helper_viewing_function(reads)
    changed = {
        **reads,
        module: _helper_module_reads(
            read_contexts[module], _helper_with_call(module, function, read)
        ),
    }

    before = _helper_unlisted(reads, OUTSIDE)
    after = _helper_unlisted(changed, OUTSIDE)

    added = {key: [found.call for found in after[key]] for key in after.keys() - before.keys()}
    assert added == {(module, function): [call]}, (
        f"a {call} added to {module}: {function} fails the guard there alone"
    )


def test_a_call_of_a_listed_reader_added_to_a_decide_path_function_fails_the_guard(
    reads: dict[str, _Reads], read_contexts: dict[str, _ReadContext]
) -> None:
    """A call, with no view, of a function of the same module that ``OUTSIDE`` lists with a
    reason that holds only where it is called (``CALLER_REASONS``), added to a function that
    reads through the view and is not outside: the guard names that function, with that call
    alone, so the new caller answers for that reason."""
    module, function = _helper_viewing_function(reads)
    reader = next(
        listed
        for listed, reason in sorted(OUTSIDE[module].items())
        if reason in CALLER_REASONS and "." not in listed
    )
    changed = {
        **reads,
        module: _helper_module_reads(
            read_contexts[module], _helper_with_call(module, function, f"{reader}(path)")
        ),
    }

    before = _helper_unlisted(reads, OUTSIDE)
    after = _helper_unlisted(changed, OUTSIDE)

    added = {key: [found.call for found in after[key]] for key in after.keys() - before.keys()}
    assert added == {(module, function): [reader]}, (
        f"a call of {reader} added to {module}: {function} fails the guard there alone"
    )


@pytest.mark.parametrize(
    ("source", "disk", "outside"),
    [
        pytest.param(
            "def f(view: workspace.Foreseen, path):\n    return path_forms.forms(view, path)\n",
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
            "class Foreseen:\n    def skipped(self, directory):\n        return self.resolve(directory)\n",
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
            "def f(path):\n    return listing.read(path, view=workspace.DISK)\n",
            frozenset({"f"}),
            {},
            id="the-disk-in-a-function-of-the-run-alone",
        ),
        pytest.param(
            "def f(path):\n    return listing.read(path, view=workspace.DISK)\n",
            frozenset[str](),
            {"f": ["listing.read"]},
            id="the-disk-given-as-the-view-elsewhere",
        ),
        pytest.param(
            "def f(path):\n    return path_forms.forms(workspace.DISK, path)\n",
            frozenset[str](),
            {"f": ["path_forms.forms"]},
            id="a-read-of-the-disk-elsewhere",
        ),
        pytest.param(
            "def f(path):\n    view = workspace.DISK\n    return view.lstat(path)\n",
            frozenset[str](),
            {"f": ["view.lstat"]},
            id="a-name-bound-to-the-disk-elsewhere",
        ),
        pytest.param(
            "def f(path):\n    return listing.read(path, view=workspace.Foreseen.empty())\n",
            frozenset[str](),
            {},
            id="a-foreseen-made-in-place",
        ),
        pytest.param(
            "def f(path, view: Foreseen, foresee: ForeseenStores | None):\n"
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
            {"f": ["listing.read"]},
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
    ],
)
def test_a_read_goes_through_the_view_only_where_the_guard_finds_a_view(
    source: str, disk: frozenset[str] | None, outside: dict[str, list[str]]
) -> None:
    """A read is through the view where the view is the receiver, the first argument or a keyword
    argument, or ``self`` in a method of a view type; ``DISK`` is the view only in the view's
    own module (``disk`` None), in a function of the run alone (of ``disk``) and in the run's
    branch of a write switch, and a call that gives it elsewhere reads the disk outside the view;
    a plain name a function takes as a parameter is the callable passed, not a read."""
    found = _helper_module_reads(
        _ReadContext("m.py", {}, frozenset(), frozenset(), disk, {}), ast.parse(source)
    )

    assert {function: [read.call for read in calls] for function, calls in found.raw.items()} == (
        outside
    ), "the guard holds exactly the reads that are not through a view"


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
            + "def given(view: Foreseen, path):\n    return real_location_outside(view, path)\n\n\n"
            + "outside = located\n"
        ),
        "m.py": ast.parse(
            "def after_a_view_read(path):\n    return os.lstat(path)\n\n\n"
            + "def control(path):\n    return os.path.realpath(path)\n\n\n"
            + "def unlisted(path):\n    return os.stat(path)\n"
        ),
    }
    contexts = {
        module: _ReadContext(module, {}, None, frozenset(), frozenset(), {}) for module in sources
    }
    outside = {"m.py": {"after_a_view_read": PAST_VIEW, "control": CONTROL_PATHS}}

    assert _helper_readers(contexts, sources, outside, {"m.py"}) == {
        ("project.py", "real_location_outside"),
        ("project.py", "located"),
        ("project.py", "outside"),
        ("m.py", "after_a_view_read"),
    }, "the readers are the functions whose callers answer for their reads"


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
    reads: dict[str, _Reads], module: str, function: str, through: list[str]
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
    reads: dict[str, _Reads],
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
    read_contexts: dict[str, _ReadContext], module: str, callers: list[str]
) -> None:
    """Each call a prediction reaches of ``track.tracked_members`` (the walk's tracked hashes in
    ``explain``, and ``pivot verify``'s checks after its walk) gives it the view, so it reads the
    ``.pvt`` and the listing as the run finds them: no function of the module calls it without
    one, and ``callers`` call it with one."""
    tree = _helper_parse(module)
    context = read_contexts["storage/track.py"]._replace(
        module=module, imported=_helper_imported(tree), disk=_helper_disk_functions(module)
    )
    found = _helper_module_reads(context, tree)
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


def test_a_stale_outside_entry_fails_the_guard(reads: dict[str, _Reads]) -> None:
    """An outside entry for a function the module does not define, and one for a function that
    makes no read outside the view: the guard names both."""
    module, function = _helper_viewing_function(reads)
    outside = {listed: dict(entries) for listed, entries in OUTSIDE.items()}
    outside.setdefault(module, {})[function] = NOT_PREDICTED
    outside[module]["_no_such_function"] = NOT_PREDICTED

    before = _helper_stale(reads, OUTSIDE, _NO_READ)
    after = _helper_stale(reads, outside, _NO_READ)

    assert {key: after[key] for key in after.keys() - before.keys()} == {
        (module, function): _NO_READ,
        (module, "_no_such_function"): "no such function",
    }, "the guard names each outside entry that no longer fits"


def test_every_write_outside_a_foreseen_write_point_is_on_the_outside_list(
    writes: dict[str, _Writes],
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
    writes: dict[str, _Writes],
) -> None:
    """Each entry of ``WRITES_OUTSIDE`` that names a function that does not exist, or that makes
    no write outside a foreseen write point: none."""
    stale = _helper_stale(writes, WRITES_OUTSIDE, _NO_WRITE)

    assert stale == {}, f"remove these entries from WRITES_OUTSIDE: {_helper_lines(stale)}"


@pytest.mark.parametrize(
    ("write", "call"),
    [
        pytest.param("os.chmod(path, 0o644)", "os.chmod", id="chmod"),
        pytest.param("os.unlink(path)", "os.unlink", id="unlink"),
        pytest.param("os.utime(path)", "os.utime", id="utime"),
        pytest.param("open(path, 'w')", "open", id="open-for-writing"),
        pytest.param(
            "cache.atomic_write_file(path, print)",
            "cache.atomic_write_file",
            id="atomic_write_file",
        ),
        pytest.param(
            "cache.staging_problem(path, view)",
            "cache.staging_problem",
            id="a-write-two-calls-down",
        ),
    ],
)
def test_a_write_added_to_a_decide_path_function_fails_the_guard(
    reads: dict[str, _Reads],
    writes: dict[str, _Writes],
    write_contexts: dict[str, _WriteContext],
    write: str,
    call: str,
) -> None:
    """A write added to a function that reads through the view, makes no write and is on neither
    outside list: the guard names that function, with that write alone."""
    module, function = _helper_deciding_function(reads, writes, write_contexts)
    changed = {
        **writes,
        module: _helper_module_writes(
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
    context = _WriteContext("m.py", {}, None, frozenset(), {}, _helper_constants(tree))

    assert _helper_write_helpers({"m.py": context}, {"m.py": tree}) == {
        ("m.py", "write"),
        ("m.py", "middle"),
        ("m.py", "top"),
        ("m.py", "remove"),
    }, "each function whose call reaches a write outside a foreseen write point is a write helper"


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
    found = _helper_module_writes(
        _WriteContext("m.py", {}, frozenset(), frozenset(), {}, _helper_constants(tree)), tree
    )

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
    writes: dict[str, _Writes],
    write_contexts: dict[str, _WriteContext],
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
    reads: dict[str, _Reads],
    writes: dict[str, _Writes],
    write_contexts: dict[str, _WriteContext],
) -> None:
    """A write outside entry for a function the module does not define, and one for a function
    that makes no write: the guard names both."""
    module, function = _helper_deciding_function(reads, writes, write_contexts)
    outside = {listed: dict(entries) for listed, entries in WRITES_OUTSIDE.items()}
    outside.setdefault(module, {})[function] = RUN_ONLY
    outside[module]["_no_such_function"] = RUN_ONLY

    before = _helper_stale(writes, WRITES_OUTSIDE, _NO_WRITE)
    after = _helper_stale(writes, outside, _NO_WRITE)

    assert {key: after[key] for key in after.keys() - before.keys()} == {
        (module, function): _NO_WRITE,
        (module, "_no_such_function"): "no such function",
    }, "the guard names each write outside entry that no longer fits"
