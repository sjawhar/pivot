"""The guard on the reads and writes that decide a stage: in each module whose workspace reads
decide a stage in a prediction (``MODULES``), every read of a path goes through the view
(``state_dir.View``: ``workspace.DISK`` in the run, the walk's ``workspace.Foreseen`` in a
prediction), or the function that makes it is on the outside list (``OUTSIDE``) with the one
reason (``REASONS``) that fits it; and every write is a foreseen write point, or the function
that makes it is on the outside list of writes (``WRITES_OUTSIDE``) with the one reason
(``WRITE_REASONS``) that fits it.

``tests/decide_path_scan.py`` finds the reads and the writes, and says what each is, what goes
through the view, and what a foreseen write point is. The lists here give it the read and write
names, the functions listed with a reason that holds only where they are called
(``CALLER_REASONS``), so each new caller answers for that reason; and the functions no prediction
calls, listed ``RUN_ONLY`` on the writes' outside list, whose reads are the run's.

``pr_body`` prints the module list and both outside lists as the pull request body gives them."""

from __future__ import annotations

import ast
import collections
from typing import TYPE_CHECKING, Literal

import pytest

from tests import decide_path_scan

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from tests.decide_path_scan import Call, ReadContext, Reads, WriteContext, Writes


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
        "getatime",
        "getctime",
        "getmtime",
        "getsize",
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
        "lstat",
        "open",
        "owner",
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
"""The name of each call that reads a path."""


NOT_PREDICTED = (
    "No prediction makes these reads: only the run's own writes, and commands that decide no "
    + "stage, reach them."
)
CACHE_OBJECTS = (
    "It reads paths inside the cache: objects, whose presence once the run's downloads ran the "
    + "walk models on its own (``cache.Published``), or the real path of a whole-directory tree a "
    + "restore links, never a workspace path."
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
    + "the run's, reads the disk itself; ``workspace.Foreseen``, a prediction's, resolves a path "
    + "one entry at a time through its record of the run's earlier writes, in their order "
    + "(``_resolution``): an entry the record removes is absent, an entry or directory a restore "
    + "writes is answered from the restore's record, never read on the disk, and a write bit "
    + "under a directory a read through the view found standing is the one kept (``_reached``). "
    + "Only where that resolution meets nothing the record holds does it make the run's own call "
    + "on the disk (``os.lstat`` and the like): the run's earlier writes touched nothing on that "
    + "path, so the disk answers as the run's read does."
)
VIEWED_WALK = (
    "It walks the disk under a directory for a listing, which the view has no call for, with "
    + "each entry the run's earlier writes touch taken out before the walk reads past it: an "
    + "entry the record removes is left out and never entered (``View.skipped``), an entry a "
    + "restore writes is left out and given from the restore's record instead "
    + "(``View.restored_in``), no directory a restore writes is walked at all "
    + "(``View.restored``), a link whose resolution meets a removed entry is listed as the "
    + "dangling file the run's walk finds, and an error at an entry the record removes is "
    + "dropped, as the run's walk never meets it. Everything else it lists, the run's earlier "
    + "writes left as the disk holds it, so the walk lists what the run's walk lists."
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
    "fingerprint time: the reads verify a loaded module's record (its file's bytes, change times "
    + "and bytecode) and locate a module by name; the decision takes the module's bytes from "
    + "that record, made at load, so no workspace path the run's start changes enters it"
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
    VIEWED_WALK,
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
that passes it no view, is a read outside the view in the caller too
(``decide_path_scan.readers``)."""

OUTSIDE: dict[str, dict[str, str]] = {
    "storage/stage_files.py": {
        "lock_output_paths": CONTROL_PATHS,
        "restore_outputs_to_hashes": PAST_VIEW,
    },
    "storage/store.py": {
        "WorkspaceStore.__init__": CONTROL_PATHS,
        "WorkspaceStore._restore_target": PAST_VIEW,
        "WorkspaceStore._write_target": NOT_PREDICTED,
        "WorkspaceStore.exists": NOT_PREDICTED,
        "WorkspaceStore.restore_problem": PAST_VIEW,
        "WorkspaceStore.refuse_output_replacement_at_write": NOT_PREDICTED,
        "WorkspaceStore.refuse_output_replacements": NOT_PREDICTED,
    },
    "explain.py": {
        "<module>": NOT_PREDICTED,
        "read_locks": NOT_PREDICTED,
    },
    "storage/ownership.py": {
        "_cached_listing": CACHE_OBJECTS,
        "_current_hash": PAST_VIEW,
        "_metadata_controls": CONTROL_PATHS,
        "_walk_viewed": VIEWED_WALK,
        "_same_location": NOT_PREDICTED,
        "control_path_refusal": TRACKED_RESTORE,
        "find_declared_overlap": NOT_PREDICTED,
        "is_stage_member": START,
        "paths_overlap": NOT_PREDICTED,
        "read_sidecar": PAST_VIEW,
        "read_stage_claims": NOT_PREDICTED,
    },
    "storage/cache.py": {
        "Published._download_publishes": CACHE_OBJECTS,
        "Published.holds": CACHE_OBJECTS,
        "Published.file_bytes": CACHE_OBJECTS,
        "Published.file_size": CACHE_OBJECTS,
        "_checkouts_problem": CACHE_OBJECTS,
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
        "_answer": PAST_VIEW,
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
        "database_refusal": CONTROL_PATHS,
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
        "expand_current": START,
        "get_import_status": START,
        "get_remote_status": CACHE_OBJECTS,
        "get_tracked_files_status": START,
        "walk_run_cache": START,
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
        "Disk.standing": VIEW,
        "Foreseen.standing": VIEW,
        "_link_target": VIEW,
        "Foreseen._recorded_lstat": VIEW,
        "_reached": VIEW,
        "_resolution": VIEW,
        "_projected_stat": VIEW,
        "_restored_mode": VIEW,
    },
    "code_files.py": {
        "_hashed": PAST_VIEW,
        "code_file_errors": START,
    },
    "executor/settle.py": {
        "StepWrites.restore": PAST_VIEW,
    },
    "executor/tracked_restore.py": {
        "_occupied": START,
        "check_tracked": START,
        "foresee_restore": START,
    },
    "expansion.py": {
        "expand_current": START,
    },
    "orphans.py": {
        "current_keys": NOT_PREDICTED,
    },
    "registry.py": {
        "_compute_stage_fingerprint": FINGERPRINT_TIME,
        "_fingerprint_and_hashed": FINGERPRINT_TIME,
        "refresh_fingerprint": FINGERPRINT_TIME,
        "fingerprint_through": FINGERPRINT_TIME,
    },
    "stage_code.py": {
        "_fingerprint": FINGERPRINT_TIME,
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
    "storage/member_skip.py": {
        "_recorded": START,
        "own_member_skip.<locals>.skip": START,
        "orphaned_member.<locals>.claim": NOT_PREDICTED,
    },
    "engine/start.py": {
        "_Planning.tracked_links_refused": START,
        "_loaded_state": START,
        "_registration": START,
        "_resources": START,
        "_tracked_files": START,
        "params_error": START,
        "snapshot_errors": START,
        "_params": START,
        "_snapshot": START,
    },
    "parameters.py": {
        "_open_no_follow": CONTROL_PATHS,
        "_params_file": PAST_VIEW,
        "load_params_yaml": PAST_VIEW,
    },
    "ignore.py": {
        "IgnoreFilter._detect_is_dir": NOT_PREDICTED,
        "IgnoreFilter._is_stale": PAST_VIEW,
        "_load_ignore_file": PAST_VIEW,
        "IgnoreFilter._reload": PAST_VIEW,
        "IgnoreFilter._snapshot": PAST_VIEW,
        "IgnoreFilter._patterns_through": PAST_VIEW,
        "IgnoreFilter.check_ignore": NOT_PREDICTED,
        "IgnoreFilter.is_ignored": NOT_PREDICTED,
        "IgnoreFilter.member_filter": NOT_PREDICTED,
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
    + "reach (``ownership.control_path_refusal``): the state directory, with the state database, "
    + "secret-digest key and ignore files in it, the ``.pivot`` directory's ignore file and the "
    + "cache root's. Where a prediction reaches it, it makes the state directory or database where none "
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
        "WorkspaceStore.remove_outputs_problem": FLOCK_PROBE,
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
        "_restore_lock_problem": FLOCK_PROBE,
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
        "remove_output_problem": FLOCK_PROBE,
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
    "registry.py": {
        "_compute_stage_fingerprint": TEMPORARY_REPORT,
    },
    "engine/start.py": {
        "_Planning.tracked_links_refused": TURNED_OFF,
        "_mapped_targets": TURNED_OFF,
        "_registration": TURNED_OFF,
        "_tracked_files": TURNED_OFF,
    },
    "parameters.py": {
        "_create_secret_key": CONTROL_WRITES,
        "_secret_key": CONTROL_WRITES,
        "encode_params.<locals>.digest": CONTROL_WRITES,
        "secret_digest": CONTROL_WRITES,
    },
}
"""Each function, by module and qualified name, whose writes are not foreseen write points, with
its reason."""


def _helper_listed() -> frozenset[tuple[str, str]]:
    """Each function ``OUTSIDE`` lists with a reason that holds only where it is called
    (``CALLER_REASONS``): the readers of the guarded modules."""
    return frozenset(
        (module, function)
        for module, entries in OUTSIDE.items()
        for function, reason in entries.items()
        if reason in CALLER_REASONS
    )


def _helper_run_alone(module: str) -> frozenset[str]:
    """The functions of ``module`` that no prediction calls: those ``WRITES_OUTSIDE`` lists
    ``RUN_ONLY``."""
    return frozenset(
        function
        for function, reason in WRITES_OUTSIDE.get(module, {}).items()
        if reason == RUN_ONLY
    )


def _helper_context(
    module: str = "m.py",
    *,
    readers: Iterable[tuple[str, str]] = (),
    disk: bool = False,
    run_alone: Iterable[str] = (),
    sources: Mapping[str, ast.Module] | None = None,
) -> ReadContext:
    """The context of a module scanned alone, which imports nothing at its top and declares no
    view or write switch."""
    known = decide_path_scan.definitions({} if sources is None else sources)
    return decide_path_scan.ReadContext(
        module,
        decide_path_scan.Imports({}, {}),
        frozenset(readers),
        frozenset(),
        disk,
        frozenset(run_alone),
        {},
        known,
        NAMES,
        decide_path_scan.factory_classes({} if sources is None else sources, known),
    )


def _helper_write_context(tree: ast.Module) -> WriteContext:
    """The context of the writes of ``tree``, the module ``m.py`` scanned alone, which imports
    nothing at its top, declares no view or write switch, and calls no write helper."""
    return decide_path_scan.WriteContext(
        "m.py",
        decide_path_scan.Imports({}, {}),
        frozenset(),
        frozenset(),
        {},
        decide_path_scan.constants(tree),
        WRITE_NAMES,
    )


def _helper_unlisted(
    found: Mapping[str, Reads | Writes], outside: Mapping[str, Mapping[str, str]]
) -> dict[tuple[str, str], list[Call]]:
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
    found: Mapping[str, Reads | Writes], outside: Mapping[str, Mapping[str, str]], none: str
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
        if contexts[module].imports.modules.get("cache") == "storage/cache.py"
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
    tree = decide_path_scan.parse(context.module)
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
    tree = decide_path_scan.parse(module)
    functions = decide_path_scan.module_reads(_helper_context(module), tree).functions
    functions[function].body[:0] = ast.parse(call).body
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
            + "function with its one reason (`WRITES_OUTSIDE`). "
            + decide_path_scan.WRITE_SCAN,
            *_helper_by_reason(WRITES_OUTSIDE, WRITE_REASONS),
        ]
    )


@pytest.fixture(scope="module")
def sources() -> dict[str, ast.Module]:
    return decide_path_scan.sources({module: decide_path_scan.parse(module) for module in MODULES})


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
    return decide_path_scan.write_contexts(sources, MODULES, WRITE_NAMES)


@pytest.fixture(scope="module")
def writes(
    sources: dict[str, ast.Module], write_contexts: dict[str, WriteContext]
) -> dict[str, Writes]:
    return {
        module: decide_path_scan.module_writes(write_contexts[module], sources[module])
        for module in MODULES
    }


def test_decide_path_modules_are_pivot_sources() -> None:
    """``MODULES``, the module list the pull request body prints (``pr_body``), names each module
    once, each a source file of pivot; each entry of either outside list is in one of them, and
    gives one of its reasons (``REASONS``, ``WRITE_REASONS``), each of which some entry gives."""
    missing = [module for module in MODULES if not (decide_path_scan.SOURCE / module).is_file()]
    assert missing == [], f"MODULES names a module pivot's source ({decide_path_scan.SOURCE}) lacks"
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


def test_every_read_outside_the_view_is_on_the_outside_list(reads: dict[str, Reads]) -> None:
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


def test_every_outside_entry_still_reads_outside_the_view(reads: dict[str, Reads]) -> None:
    """Each entry of ``OUTSIDE`` that names a function that does not exist, or that makes no read
    outside the view: none."""
    stale = _helper_stale(reads, OUTSIDE, _NO_READ)

    assert stale == {}, f"remove these entries from OUTSIDE: {_helper_lines(stale)}"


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

    before = _helper_unlisted(reads, OUTSIDE)
    after = _helper_unlisted(changed, OUTSIDE)

    added = {key: [found.call for found in after[key]] for key in after.keys() - before.keys()}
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
        for listed, reason in sorted(OUTSIDE.get(module, {}).items())
        if reason in CALLER_REASONS and "." not in listed
    )
    changed = {
        **reads,
        module: decide_path_scan.module_reads(
            read_contexts[module], _helper_with_call(module, function, f"{reader}(path)")
        ),
    }

    before = _helper_unlisted(reads, OUTSIDE)
    after = _helper_unlisted(changed, OUTSIDE)

    added = {key: [found.call for found in after[key]] for key in after.keys() - before.keys()}
    assert added == {(module, function): [reader]}, (
        f"a call of {reader} added to {module}: {function} fails the guard there alone"
    )


@pytest.mark.parametrize("function", ["expand_current", "walk_run_cache"])
def test_prediction_target_resolution_keeps_its_read_checks(
    reads: dict[str, Reads], read_contexts: dict[str, ReadContext], function: str
) -> None:
    """Dry-run target resolution reaches both helpers before the start; a write exemption must
    not hide a raw read added to either helper."""
    found = decide_path_scan.module_reads(
        read_contexts["status.py"], _helper_with_call("status.py", function, "path.stat()")
    )

    assert _helper_added(reads["status.py"].raw.get(function, []), found.raw[function]) == [
        "path.stat"
    ]


@pytest.mark.parametrize(
    ("source", "run_alone", "outside"),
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


@pytest.mark.parametrize(
    ("source", "line", "expression"),
    [
        pytest.param("def f():\n    d = workspace.DISK\n", 2, "workspace.DISK", id="bound"),
        pytest.param("def f():\n    return listing.read(view=Disk())\n", 2, "Disk()", id="made"),
        pytest.param(
            "def f(view):\n    return view if view is not None else workspace.DISK\n",
            2,
            "workspace.DISK",
            id="conditional",
        ),
        pytest.param(
            "def f(view=workspace.DISK):\n    return view\n",
            1,
            "workspace.DISK",
            id="default",
        ),
        pytest.param(
            "def f():\n    return listing.read(view=workspace.DISK)\n",
            2,
            "workspace.DISK",
            id="argument",
        ),
        pytest.param(
            "def f():\n    from pivot.storage.workspace import DISK as disk\n    return disk\n",
            3,
            "disk",
            id="an-imported-disk-alias",
        ),
        pytest.param(
            "def f():\n    from pivot.storage.workspace import Disk as RuntimeDisk\n    return RuntimeDisk()\n",
            3,
            "RuntimeDisk()",
            id="an-imported-disk-constructor-alias",
        ),
    ],
)
def test_each_disk_use_is_a_read_at_its_own_line(source: str, line: int, expression: str) -> None:
    """Binding, constructing, choosing or passing the disk reports the expression's own line,
    even when no named reader is called."""
    found = decide_path_scan.module_reads(_helper_context(), ast.parse(source))

    assert found.raw == {"f": [decide_path_scan.Call(line, expression, disk=True)]}


_FORESIGHT_TAKERS = (
    "def g(path, foresee: ForeseenStores | None):\n    return path\n\n\n"
    + "def h(path, foresee: ForeseenStores | None = None):\n    return path\n\n\n"
    + "class Lock:\n    def read(self, *, foresee: ForeseenStores | None):\n        return None\n\n\n"
    + "def make_lock() -> Lock:\n    return Lock()\n\n\n"
)
"""Functions with a required foresight parameter (``g``, ``Lock.read``), and one whose foresight
has a default (``h``)."""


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
            "def f(path):\n    return h(path, None)\n", [], id="none-for-a-foresight-with-a-default"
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
            [],
            id="a-method-of-a-receiver-of-no-known-type",
        ),
        pytest.param(
            "def f(path, foresee: ForeseenStores | None):\n"
            + "    if foresee is None:\n"
            + "        return g(path, None)\n"
            + "    return g(path, foresee)\n",
            [],
            id="none-in-the-runs-branch",
        ),
    ],
)
def test_a_none_given_for_a_required_foresight_reads_the_disk(
    caller: str, outside: list[str]
) -> None:
    """A call that gives None for a required foresight parameter of the function or method it
    calls, through an instance where the scan can tell the receiver's class, reads the disk at
    its line, as that function's run's branch does; a foresight given, a None for a foresight
    with a default, and a call in the run's branch are no such read."""
    tree = ast.parse(_FORESIGHT_TAKERS + caller)
    found = decide_path_scan.module_reads(_helper_context(sources={"m.py": tree}), tree)

    assert [read.call for read in found.raw.get("f", []) if read.disk] == outside, (
        "a None given for a required foresight is a read of the disk"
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
        module: decide_path_scan.parse(module) for module in ("storage/lock.py", "expansion.py")
    }
    context = _helper_context(sources=sources)._replace(imports=decide_path_scan.imported(tree))

    assert decide_path_scan.module_reads(context, tree).raw == {
        "f": [decide_path_scan.Call(6, call, ("storage/lock.py", "StageLock.read"), True)]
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
    )._replace(imports=decide_path_scan.imported(tree))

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
            + "def given(view: Foreseen, path):\n    return real_location_outside(view, path)\n\n\n"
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
    tree = decide_path_scan.parse(module)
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
    tree = decide_path_scan.parse(module)
    context = read_contexts["storage/track.py"]._replace(
        module=module, imports=decide_path_scan.imported(tree), run_alone=_helper_run_alone(module)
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

    assert decide_path_scan.write_helpers({"m.py": context}, {"m.py": tree}) == {
        ("m.py", "write"),
        ("m.py", "middle"),
        ("m.py", "top"),
        ("m.py", "remove"),
    }, "each function whose call reaches a write outside a foreseen write point is a write helper"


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

    before = _helper_stale(writes, WRITES_OUTSIDE, _NO_WRITE)
    after = _helper_stale(writes, outside, _NO_WRITE)

    assert {key: after[key] for key in after.keys() - before.keys()} == {
        (module, function): _NO_WRITE,
        (module, "_no_such_function"): "no such function",
    }, "the guard names each write outside entry that no longer fits"
