from __future__ import annotations

import collections.abc
import contextlib
import copy
import errno
import fcntl
import json
import logging
import os
import pathlib
import struct
import threading
import time
import typing
from typing import TYPE_CHECKING, Self

import lmdb

from pivot import exceptions, run_history
from pivot import state_dir as state_dir_mod
from pivot.storage import artifact_lock, cache, disk, mounts
from pivot.types import FileHashEntry

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Mapping

    from pivot.fingerprint import AstHashEntry
    from pivot.run_history import RunCacheEntry, RunManifest
    from pivot.types import DeferredWrites, NoCommitRecord, UndeclaredUse

# Key prefixes for different entry types
_HASH_PREFIX = b"hash:"  # File hash entries
_INODE_PREFIX = b"inode:"  # File identity (st_dev, st_ino) -> hash: key of one path with it
_REMOTE_PREFIX = b"remote:"  # Remote index entries
_REMOTE_URL_PREFIX = b"remote_url:"  # Remote URL tracking
_RUN_PREFIX = b"run:"  # Run history entries
_RUNCACHE_PREFIX = b"runcache:"  # Run cache entries for skip detection
_FP_PREFIX = b"fp:"  # AST fingerprint/hash cache entries
_SM_PREFIX = b"sm:"  # Stage manifest cache entries
_LOCK_FORM_PREFIX = b"lockform:"  # Each stage's lock file as JSON (``lock_forms``)
# Per stage, until a lock is written for it: what a --no-commit run of it ran, for `pivot commit`,
# and the `*.pvt` files Pivot wrote into its outputs as its own (`pvt_members`)
_NOCOMMIT_PREFIX = b"nocommit:"
# Per stage: what its last results used without declaring it (`types.UndeclaredUse`), newest first,
# and the version of that form. A record of another version reads as none. One of version 3 has each
# file among the finds, and one of version 2 is read as far as it goes: where the stage looked at a
# link, it lacks what is there that the link leads to.
_UNDECLARED_PREFIX = b"undeclared:"
_UNDECLARED_VERSION = 4
_UNDECLARED_WITHOUT_FILES = 3
_UNDECLARED_WITHOUT_BEHIND = 2
_UNDECLARED_KEPT = 5
# The keys `types.NoCommitRecord` declares that are each a str -> str mapping the reader validates
# alone; the bit maps are each a str -> bool mapping, `params` is a JSON object, `reads` a list of
# content hashes and `instance_of` a string, each validated alone too.
_NO_COMMIT_FIELDS = ("code_manifest", "dep_hashes", "output_hashes", "output_paths", "pvt_members")
_NO_COMMIT_BIT_FIELDS = ("dep_isexec", "output_isexec")
_NO_COMMIT_PARAMS = "params"
_NO_COMMIT_READS = "reads"
_NO_COMMIT_INSTANCE_OF = "instance_of"
# The keys a --no-commit run writes (`types.NoCommitRun`): applying its record replaces all of
# them, so the reads of an earlier run that read more never stay beside this run's outputs, and
# the `instance_of` of an earlier instance's run never stays beside a variant's of the same name.
_NO_COMMIT_RUN_FIELDS = (
    "code_manifest",
    "dep_hashes",
    *_NO_COMMIT_BIT_FIELDS,
    _NO_COMMIT_PARAMS,
    "output_hashes",
    "output_paths",
    _NO_COMMIT_READS,
    _NO_COMMIT_INSTANCE_OF,
)

# Default LMDB map size (10GB virtual - grows as needed)
_MAP_SIZE = 10 * 1024 * 1024 * 1024

# LMDB default max key size
_MAX_KEY_SIZE = 511


def _db_full_message(path: pathlib.Path) -> str:
    return f"State cache is full ({_MAP_SIZE // (1024**3)}GB limit). Delete {path}/ to reset."


# The file a write transaction holds its flock on, beside the database's own files
_WRITE_LOCK = "pivot-write.lock"


def _lmdb_path(state_dir: pathlib.Path) -> pathlib.Path:
    """The database directory of the state directory ``state_dir``, resolved."""
    return (state_dir / "state.lmdb").resolve()


def _cannot_write(lmdb_path: pathlib.Path) -> StateDBError:
    """``StateDB``'s refusal to write a database whose environment opened read-only."""
    return StateDBError(f"State database {lmdb_path} cannot be written by this user")


# How long a best-effort write-back waits for another process's write lock: a fraction of a
# pivot write's own 30 s, so a busy database costs a command a missed cache entry, not a stall.
_WRITE_BACK_TIMEOUT = 2.0


class _SharedEnv(typing.TypedDict):
    """One process-local lease over an LMDB environment."""

    env: lmdb.Environment | None
    identity: tuple[int, int, int, int]
    users: int


_FORK_DRAIN_TIMEOUT = 1.0


@typing.final
class _ForkGate:
    """Allow concurrent transactions while draining them before fork. A transaction holds the
    gate with ``with _fork_gate:``, which leaves the gate it entered: a fork's child replaces
    the module's gate (``_after_fork_child``)."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._transactions = 0
        self._forking = False

    def enter(self) -> None:
        """Begin a transaction, waiting while a fork drains them; ``leave`` ends it."""
        with self._condition:
            while self._forking:
                self._condition.wait()
            self._transactions += 1

    def leave(self, *_: object) -> None:
        """End a transaction ``enter`` began."""
        with self._condition:
            self._transactions -= 1
            if self._transactions == 0:
                self._condition.notify_all()

    __enter__ = enter
    __exit__ = leave

    def before_fork(self) -> bool:
        """Block new transactions and return whether existing ones drained."""
        self._condition.acquire()
        self._forking = True
        deadline = time.monotonic() + _FORK_DRAIN_TIMEOUT
        while self._transactions:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._forking = False
                self._condition.notify_all()
                self._condition.release()
                return False
            self._condition.wait(remaining)
        return True

    def after_fork_parent(self) -> None:
        self._forking = False
        self._condition.notify_all()
        self._condition.release()

    def after_fork_child(self) -> None:
        self._forking = False
        self._condition.release()

    def abort_fork(self) -> None:
        self._forking = False
        self._condition.notify_all()
        self._condition.release()


# LMDB permits one environment per process/file. Fingerprint, explain,
# coordinator, and worker paths create StateDB independently, so passing one
# explicit handle cannot cover their overlapping lifetimes.
_shared_envs = dict[pathlib.Path, _SharedEnv]()
_shared_envs_lock = threading.RLock()
_fork_gate = _ForkGate()
_fork_drained = False
_inherited_env_paths = set[pathlib.Path]()


def _write_refusal(
    lmdb_path: pathlib.Path, view: state_dir_mod.View
) -> StateDBError | PermissionError | None:
    """Why the open to write of the database at ``lmdb_path`` is refused, as reads through
    ``view`` tell, or None. LMDB opens a database, to read it or to write it, only with its lock
    file open to write, so where this user cannot write that file (another user's database, a
    read-only filesystem, a lock file left read-only), or where there is none beside a data file
    this user cannot write, no open is made (PermissionError): a reader that LMDB opened without
    it would not be protected from a writer, so a reader reads files instead (``open_readonly``).
    Otherwise a data file this user cannot write opens read-only, which ``StateDB`` refuses to a
    writer (``_cannot_write``). The one rule of the run's open (``_open_env``) and of a
    prediction's (``StateDB.write_problem``)."""
    lock_path = lmdb_path / "lock.mdb"
    data_writable = view.access(lmdb_path / "data.mdb", os.W_OK)
    if (view.lexists(lock_path) or not data_writable) and not view.access(lock_path, os.W_OK):
        return PermissionError(
            errno.EACCES, "state database lock file is not writable", str(lock_path)
        )
    return None if data_writable else _cannot_write(lmdb_path)


def _open_env(lmdb_path: pathlib.Path) -> lmdb.Environment:
    """Open the environment shared by readonly and writable StateDBs.

    It is writable when the database's files are. Where LMDB refuses the open and the data file
    is there, the refusal of a write (``_write_refusal``) decides: a lock file this process
    cannot write raises that PermissionError, so the caller reads files instead
    (``open_readonly``); a data file this process cannot write is opened read-only, with LMDB's
    lock file, so its readers stay registered against any writer, and ``StateDB`` refuses it to
    a writer. Any other failure raises as LMDB reports it, a damaged database included, except a
    damaged database whose lock file this process cannot write: the files are checked first, so
    that one raises the PermissionError above.
    """
    try:
        return lmdb.open(str(lmdb_path), map_size=_MAP_SIZE, max_spare_txns=0)
    except lmdb.Error:
        if not (lmdb_path / "data.mdb").is_file():
            raise
        refusal = _write_refusal(lmdb_path, disk.DISK)
        if refusal is None:
            raise
        if isinstance(refusal, PermissionError):
            raise refusal from None
        return lmdb.open(str(lmdb_path), map_size=_MAP_SIZE, max_spare_txns=0, readonly=True)


def _env_identity(lmdb_path: pathlib.Path) -> tuple[int, int, int, int] | None:
    """Return the identity of the data and lock files for an LMDB environment."""
    try:
        data_stat = (lmdb_path / "data.mdb").stat()
        lock_stat = (lmdb_path / "lock.mdb").stat()
    except FileNotFoundError:
        return None
    return data_stat.st_dev, data_stat.st_ino, lock_stat.st_dev, lock_stat.st_ino


def _acquire_shared_env(lmdb_path: pathlib.Path) -> _SharedEnv:
    """Acquire this process's shared LMDB environment lease for lmdb_path."""
    if lmdb_path in _inherited_env_paths:
        raise StateDBError(
            f"StateDB {lmdb_path} was open during fork; use spawn or forkserver to access it in the child"
        )
    with _shared_envs_lock:
        shared = _shared_envs.get(lmdb_path)
        if shared is not None and _env_identity(lmdb_path) != shared["identity"]:
            shared = None
        if shared is None:
            env = _open_env(lmdb_path)
            identity = _env_identity(lmdb_path)
            if identity is None:
                raise RuntimeError(f"LMDB environment files missing after open: {lmdb_path}")
            shared = _SharedEnv(env=env, identity=identity, users=0)
            _shared_envs[lmdb_path] = shared
        elif shared["env"] is None:
            shared["env"] = _open_env(lmdb_path)
        shared["users"] += 1
        return shared


def _release_shared_env(lmdb_path: pathlib.Path, shared: _SharedEnv) -> None:
    """Release a StateDB's lease and close its environment when it is unused."""
    with _shared_envs_lock:
        shared["users"] -= 1
        if shared["users"] != 0:
            return
        if _shared_envs.get(lmdb_path) is shared:
            del _shared_envs[lmdb_path]
        env = shared["env"]
        shared["env"] = None
        if env is not None:
            env.close()


def _before_fork() -> None:
    """Drain StateDB transactions, then close environments before a fork."""
    global _fork_drained

    _fork_drained = _fork_gate.before_fork()
    if not _fork_drained:
        return
    try:
        with _shared_envs_lock:
            for shared in _shared_envs.values():
                env = shared["env"]
                if env is not None:
                    env.close()
                    shared["env"] = None
    except BaseException:
        _fork_gate.abort_fork()
        _fork_drained = False
        raise


def _after_fork_parent() -> None:
    global _fork_drained

    if _fork_drained:
        _fork_gate.after_fork_parent()
    _fork_drained = False


def _after_fork_child() -> None:
    global _fork_drained, _fork_gate, _inherited_env_paths, _shared_envs, _shared_envs_lock

    if _fork_drained:
        _fork_gate.after_fork_child()
        _inherited_env_paths = set[pathlib.Path]()
    else:
        _inherited_env_paths = set(_shared_envs)
    _fork_drained = False
    _fork_gate = _ForkGate()
    _shared_envs = dict[pathlib.Path, _SharedEnv]()
    _shared_envs_lock = threading.RLock()


os.register_at_fork(
    before=_before_fork,
    after_in_parent=_after_fork_parent,
    after_in_child=_after_fork_child,
)


class StateDBError(Exception):
    """Base exception for StateDB errors."""


class PathTooLongError(StateDBError):
    """Raised when a file path exceeds LMDB's key size limit."""


class DatabaseFullError(StateDBError):
    """Raised when the state database reaches its size limit."""


def _make_key_file_hash(path: str | os.PathLike[str]) -> bytes:
    """Create the LMDB key for a file-hash entry: the absolute path as given, as bytes.

    Symlinks are not followed: the entry's value holds the ``cache.file_hash_fields`` of
    ``path.stat()``, which follows them. An entry read through a link retargeted at another
    file, on this filesystem or on another one (where an inode number can repeat), no longer
    matches, and the file is hashed again. ``os.fsencode`` keeps names that are not UTF-8.
    """
    return _HASH_PREFIX + os.fsencode(os.path.abspath(path))


def _make_key_file_identity(dev: int, inode: int) -> bytes:
    """Create the key of the identity index: a file's device and inode number.

    A file-hash entry is keyed by the path the file was read at, so a replica of a project
    (`cp -al`, or a copy that hard-links pivot's read-only outputs) finds no entry for its own
    paths, though its files are the very inodes the copied entries describe. The index maps
    each inode to the key of one file-hash entry written for it (a hint for one path per
    inode, not always the last written: a batch that writes P, Q, P for one inode leaves Q),
    and a lookup that misses by path follows it.

    The identity lookup is never weaker than a path lookup at the recorded path. It runs only
    on a filesystem that keeps one (st_dev, st_ino) for one live file (below), and serves
    another path's entry only when (1) that entry matches this file's stat exactly as a path
    lookup there would (``cache.file_hash_fields``) and (2) that path, stat'ed now, still
    names this file: the same device and inode, and the same change time. A path lookup at
    that path would then serve the same hash, and the two paths name one inode, so one
    content. In particular:

    - A hard link (`cp -al`, `os.link`) is the same inode, and every link of an inode shares
      its change time: a linked output is served without reading it. Making the link moved the
      change time, which the entry of any other file holds, so such a file is read once.
    - A copy is a new inode, with no index entry: read, as before.
    - Inode reuse: once a recorded file is deleted, the filesystem may give its number to a
      new file, and a copy that keeps mtimes (`cp -a`, `rsync -a`, `shutil.copy2`) can give
      that file the recorded size and mtime as well. The recorded path then names nothing,
      or another inode, so (2) refuses it.
    - Another filesystem: the device is part of the key, of the entry and of check (2).
    - A bind mount shows one filesystem, with one device number, at two places, so its two
      paths are two links to one inode: served while the recorded path still names it.

    The argument assumes that one (st_dev, st_ino) names one live file, as POSIX requires.
    Some filesystems break that: mergerfs with `inodecalc=passthrough` shows each branch's
    inode number under the mount's one device, and other FUSE, network and union filesystems
    make inode numbers up. No stat field tells two such files apart, the change time
    included: one command that changes both (`touch -d @T a b`, `chmod -R`, `chown -R`) gives
    them one change time to the nanosecond. So a file is looked up by identity only when
    ``/proc/self/mountinfo`` says its device keeps live identities unique
    (``storage.mounts.device_allowed``). Any other type, every ``fuse.*`` among them, an unknown
    type, or no mountinfo (macOS) gets the path lookup only: such a filesystem loses the replica
    speedup, never correctness. The change time in (2) stays a second check.

    Both change times in (2) are read at lookup time, from what should be one inode, so a hard
    link made before the lookup, which changes the inode's change time, passes (2). A hard link
    made between the stat of the file and the stat of the recorded path (during a long walk)
    turns the file away: one more read, never a wrong hash. The index is only a hint: an
    index entry that is stale or wrong fails (1) or (2) and serves nothing. Check (2) is a
    ``stat``, never a read of the file.
    """
    return _INODE_PREFIX + struct.pack(">QQ", dev, inode)


def _put_file_hashes(txn: lmdb.Transaction, entries: Iterable[FileHashEntry]) -> None:
    """Write file-hash entries, then point the identity index at each.

    The index entries are written after all the hash entries, so in a large write the pages
    of each lie together in the file, and a status whose lookups all hit by path reads no
    index page from disk. An entry this cache cannot hold is left out: a key too long for
    LMDB, or a time outside what the unsigned 64-bit field can store, before 1970 or after
    2554 (tmpfs and btrfs keep such times). The cache only saves a later read, so no such
    entry may fail the caller. When a path's previous entry named another inode, that inode's
    index entry is deleted if it still points there, and a path written twice in one batch (a
    worker reads an edited output, then restores it from the run cache as a new inode) is
    indexed only at its last inode, so the index never outgrows the entries.
    """
    index = dict[bytes, bytes]()  # file-hash key -> its identity key; a path's last entry wins
    for path, changed_ns, mtime_ns, size, dev, inode, hash_hex in entries:
        key = _make_key_file_hash(path)
        if len(key) > _MAX_KEY_SIZE:
            logger.debug("Not caching the hash of %s: path too long", path)
            continue
        if min(changed_ns, mtime_ns) < 0 or max(changed_ns, mtime_ns) > 0xFFFF_FFFF_FFFF_FFFF:
            logger.debug("Not caching the hash of %s: a time outside 1970-2554", path)
            continue
        previous = txn.get(key)
        if previous is not None and len(previous) > _FILE_HASH_STAT_SIZE:
            old_dev, old_inode = int(previous[48:64], 16), int(previous[64:80], 16)
            if (old_dev, old_inode) != (dev, inode):
                old_index = _make_key_file_identity(old_dev, old_inode)
                if txn.get(old_index) == key:
                    txn.delete(old_index)
        file_stat = _file_hash_stat((changed_ns, mtime_ns, size, dev, inode))
        txn.put(key, file_stat + hash_hex.encode("ascii"))
        index[key] = _make_key_file_identity(dev, inode)
    for key, index_key in index.items():
        txn.put(index_key, key)


def _names_inode(path: bytes, fs_stat: os.stat_result) -> bool:
    """Whether ``path`` exists now and is the file ``fs_stat`` describes: the same device and
    inode, and the same change time, which every link of one inode shares (a second check
    behind the filesystem allowlist, ``_make_key_file_identity``)."""
    try:
        current = os.stat(path)
    except OSError:
        return False
    return os.path.samestat(current, fs_stat) and current.st_ctime_ns == fs_stat.st_ctime_ns


def _identity_candidate(
    txn: lmdb.Transaction, key: bytes, fs_stat: os.stat_result
) -> tuple[bytes, str] | None:
    """The path and hash of another path's entry that the identity index offers for a file
    whose own entry (at ``key``) did not match: check (1) of ``_make_key_file_identity``. The
    caller still has to confirm check (2), with ``_names_inode``, outside the transaction."""
    other_key = txn.get(_make_key_file_identity(fs_stat.st_dev, fs_stat.st_ino))
    if other_key is None or other_key == key:
        return None
    other_hash = _match_cached_hash(txn.get(other_key), fs_stat)
    return None if other_hash is None else (other_key[len(_HASH_PREFIX) :], other_hash)


# What a hash-cache open or write can raise that the cache, being best-effort, absorbs: another
# process holding the write lock too long, a full map, a database this user cannot open or write
# (lmdb.ReadonlyError, EACCES), a read-only filesystem.
_CACHE_ERRORS = (exceptions.PivotDBWriteTimeoutError, StateDBError, lmdb.Error, OSError)


def _is_dict_of[T](value: object, kind: type[T]) -> typing.TypeGuard[dict[str, T]]:
    return isinstance(value, dict) and all(
        isinstance(key, str) and isinstance(item, kind)
        for key, item in typing.cast("dict[object, object]", value).items()
    )


def _is_hash_list(value: object) -> typing.TypeGuard[list[str]]:
    return isinstance(value, list) and all(
        cache.is_valid_hash(item) for item in typing.cast("list[object]", value)
    )


def _json_object(value: bytes | None) -> dict[str, object] | None:
    """`value` decoded as a JSON object, or None if it is absent or not one."""
    if value is None:
        return None
    try:
        data: object = json.loads(value)
    except (ValueError, RecursionError):  # no JSON, no UTF-8, or a number of too many digits
        return None
    return typing.cast("dict[str, object]", data) if isinstance(data, dict) else None


def _is_list_of[T](value: object, kind: type[T]) -> typing.TypeGuard[list[T]]:
    return isinstance(value, list) and all(
        isinstance(item, kind) for item in typing.cast("list[object]", value)
    )


def _is_undeclared_find(value: object) -> bool:
    if not _is_dict_of(value, object) or not _is_list_of(value.get("unreached", []), str):
        return False
    if value.keys() - {"unreached"} != {"question", "answer", "carried"}:
        return False
    question, answer = value["question"], value["answer"]
    if not _is_dict_of(question, object) or len(question) != 1:
        return False
    ((kind, of),) = question.items()
    if kind in ("dir_without", "others_in"):
        is_asked = (
            _is_list_of(of, object)
            and len(of) == 2
            and isinstance(of[0], str)
            and _is_list_of(of[1], str)
        )
    else:
        is_asked = kind in ("file", "link", "dir", "variable") and isinstance(of, str)
    is_answer = answer is None or isinstance(answer, str | bool)
    return is_asked and is_answer and isinstance(value["carried"], bool)


def _is_undeclared_files(value: object) -> bool:
    return (
        _is_dict_of(value, object)
        and value.keys() == {"names", "answers", "looks"}
        and isinstance(names := value["names"], str)
        and isinstance(answers := value["answers"], str)
        and isinstance(value["looks"], str | None)
        and names.count("/") == answers.count(" ")
    )


def _is_undeclared_use(value: object) -> typing.TypeGuard[UndeclaredUse]:
    return (
        _is_dict_of(value, object)
        and value.keys() == {"result", "finds", "files", "unheard"}
        and isinstance(value["result"], str)
        and _is_list_of(value["unheard"], str)
        and _is_list_of(value["finds"], object)
        and all(_is_undeclared_find(find) for find in value["finds"])
        and _is_dict_of(value["files"], object)
        and all(_is_undeclared_files(files) for files in value["files"].values())
    )


def _undeclared_uses(value: bytes | None) -> list[UndeclaredUse]:
    """The uses a stage's `undeclared:` record lists: none where it is of a version that is not
    read. A malformed use is dropped and hides no other."""
    record = _json_object(value)
    version = None if record is None else record.get("version")
    before = (_UNDECLARED_WITHOUT_FILES, _UNDECLARED_WITHOUT_BEHIND)
    if record is None or version not in (_UNDECLARED_VERSION, *before):
        return []
    uses = record.get("uses")
    if not _is_list_of(uses, object):
        return []
    if version in before:
        none = dict[str, object]()
        uses = [{**use, "files": none} if _is_dict_of(use, object) else use for use in uses]
    found = [use for use in uses if _is_undeclared_use(use)]
    if version == _UNDECLARED_WITHOUT_BEHIND:
        for find in (find for use in found for find in use["finds"]):
            if str(find["answer"]).startswith("link ") and "link" in find["question"]:
                find["answer"] = None  # nobody can tell, so the stage runs once more
    return found


def lock_form_key(stage_name: str) -> bytes:
    """Key for the form of a stage's lock file (``lock_forms``)."""
    return _LOCK_FORM_PREFIX + stage_name.encode()


class InvalidAstHashKeyError(Exception):
    """Raised when AST hash key components contain invalid characters."""


def _make_key_ast_hash(
    rel_path: str,
    source_digest: str,
    qualname: str,
    py_version: str,
    schema_version: int,
) -> bytes:
    """Create LMDB key for AST hash entry.

    Key format: fp:{rel_path}\x00{source_digest}\x00{qualname}\x00{py_version}\x00{schema_version}
    Uses null byte separator (can't appear in paths or qualnames). ``source_digest`` is the
    digest of the source file's content: an edit can keep the file's mtime, size and inode.

    Raises:
        InvalidAstHashKeyError: If rel_path, qualname, or py_version contains null bytes or is empty
    """
    if not rel_path:
        raise InvalidAstHashKeyError("rel_path cannot be empty")
    if not qualname:
        raise InvalidAstHashKeyError("qualname cannot be empty")
    if not py_version:
        raise InvalidAstHashKeyError("py_version cannot be empty")
    if "\x00" in rel_path:
        raise InvalidAstHashKeyError(f"rel_path contains null byte: {rel_path!r}")
    if "\x00" in qualname:
        raise InvalidAstHashKeyError(f"qualname contains null byte: {qualname!r}")
    if "\x00" in py_version:
        raise InvalidAstHashKeyError(f"py_version contains null byte: {py_version!r}")

    key = (
        _FP_PREFIX
        + f"{rel_path}\x00{source_digest}\x00{qualname}\x00{py_version}\x00{schema_version}".encode()
    )
    if len(key) > _MAX_KEY_SIZE:
        raise InvalidAstHashKeyError(f"key exceeds {_MAX_KEY_SIZE} bytes: {len(key)}")
    return key


_FILE_HASH_STAT_SIZE = 80


def _file_hash_stat(fields: tuple[int, int, int, int, int]) -> bytes:
    """What a file-hash entry's value holds before the hash: ``cache.file_hash_fields``, each as
    16 hex digits. It is text because an earlier pivot that reads the entry, in a project that
    two versions share, decodes as ASCII what follows its own binary fields, and fails on
    anything else. Read that way the entry matches no file, nor does that pivot's entry here."""
    return b"%016x%016x%016x%016x%016x" % fields


def _match_cached_hash(value: bytes | None, fs_stat: os.stat_result) -> str | None:
    """Return the cached hash if the entry's stat fields match ``fs_stat``, else None. An entry
    of an earlier pivot matches no file, so the file is read once again and recorded anew."""
    if value is None:
        return None
    # Compared whole: a time after 2554 takes 17 digits, which shift each field after it.
    if value[:_FILE_HASH_STAT_SIZE] != _file_hash_stat(cache.file_hash_fields(fs_stat)):
        return None
    return value[_FILE_HASH_STAT_SIZE:].decode("ascii")


class PrunePlan(typing.NamedTuple):
    """What ``StateDB.prune_runs`` does at a retention (``StateDB.plan_prune``)."""

    to_delete: list[str]  # the IDs of the runs it deletes, newest first
    to_keep: frozenset[str]  # the IDs of the runs it keeps (``run_history.run_cache_keeps``)


class StateDB:
    """LMDB cache of file hashes and the pipeline state its key prefixes name.

    StateDB instances for one state directory share one LMDB environment within
    a process. Separate processes open independent environments and LMDB's
    file locks provide MVCC isolation between them. Readonly StateDB instances
    enforce that restriction at the StateDB boundary; the shared environment is
    writable when the database's files are, so a later writer can use it safely,
    and read-only otherwise (``_open_env``), when a writable StateDB raises
    StateDBError at once. Forking closes shared environments before the child
    is created, so both processes reopen their own environment lazily.
    """

    _shared: _SharedEnv
    _lmdb_path: pathlib.Path
    _owner_pid: int
    _closed: bool
    _readonly: bool
    _write_timeout: float
    _write_lock_path: pathlib.Path
    _identity_devices: dict[int, bool]
    _known: dict[str, FileHashEntry]

    def __init__(
        self,
        state_dir: pathlib.Path,
        readonly: bool = False,
        write_timeout: float = 30.0,
    ) -> None:
        state_dir_mod.make_state_dir(state_dir)
        lmdb_path = _lmdb_path(state_dir)

        with _fork_gate:
            self._shared = _acquire_shared_env(lmdb_path)
            env = self._shared["env"]
            if not readonly and env is not None and env.flags()["readonly"]:
                _release_shared_env(lmdb_path, self._shared)
                raise _cannot_write(lmdb_path)
        self._lmdb_path = lmdb_path
        self._owner_pid = os.getpid()
        self._closed = False
        self._readonly = readonly
        self._write_timeout = write_timeout
        self._write_lock_path = lmdb_path / _WRITE_LOCK
        self._identity_devices = dict[int, bool]()
        self._known = dict[str, FileHashEntry]()

    @staticmethod
    def write_problem(
        state_dir: pathlib.Path, view: state_dir_mod.View
    ) -> StateDBError | OSError | None:
        """The error a write to the database of ``state_dir``, which holds one, meets before it
        writes, as reads through ``view`` tell, or None. The database is where ``state.lmdb``
        resolves through ``view`` (``View.resolve``), as the run's open resolves it once the
        run's writes before it ran: the open to write, refused as the run's open refuses it
        (``_write_refusal``: LMDB's lock file this user cannot write, or a data file it cannot
        write); then the write transaction's open of its write lock file to read and append,
        made where none is (``artifact_lock.open_problem``), and its ``flock()``, where that
        file's filesystem refuses it (``artifact_lock.flock_refused``, the refusal the run's
        ``flock()`` raises). What only the attempt tells (another writer holding the database
        past the wait, a full database) is the write's alone."""
        lmdb_path = view.resolve(state_dir / "state.lmdb")
        refusal = _write_refusal(lmdb_path, view)
        if refusal is not None:
            return refusal
        write_lock = lmdb_path / _WRITE_LOCK
        problem = artifact_lock.open_problem(write_lock, view)
        if problem is not None:
            return problem
        return write_lock_refused(write_lock, view, named=False)

    @property
    def _env(self) -> lmdb.Environment:
        """Return this instance's process-local shared LMDB environment."""
        self._check_closed()
        with _shared_envs_lock:
            env = self._shared["env"]
            if env is None:
                env = _open_env(self._lmdb_path)
                self._shared["env"] = env
            return env

    def _check_closed(self) -> None:
        """Raise if the database is closed or was inherited across a fork."""
        if self._closed:
            raise RuntimeError("Cannot operate on closed StateDB")
        if self._owner_pid != os.getpid():
            raise RuntimeError(
                "Cannot use StateDB inherited across fork; create a new StateDB in the child process"
            )

    def _check_write_allowed(self) -> None:
        """Raise if database is read-only."""
        if self._readonly:
            raise RuntimeError(
                "Internal error: worker attempted write to readonly StateDB. This is a bug in Pivot. Please report it."
            )

    def _database_full_error(self) -> DatabaseFullError:
        return DatabaseFullError(_db_full_message(self._lmdb_path))

    @contextlib.contextmanager
    def _read_transaction(self) -> Generator[lmdb.Transaction]:
        """Begin a short read transaction while excluding fork teardown."""
        # Plain calls, not `with`: inside this generator the statement costs more than the calls,
        # and every LMDB read passes here. The local leaves the gate it entered (`_ForkGate`).
        gate = _fork_gate
        gate.enter()
        try:
            self._check_closed()
            with self._env.begin() as txn:
                yield txn
        finally:
            gate.leave()

    @contextlib.contextmanager
    def _write_transaction(self, timeout: float = 30.0) -> Generator[lmdb.Transaction]:
        """Begin a write transaction with timeout protection.

        The outer flock on pivot-write.lock provides timeout detection only.
        LMDB's internal write serialization (via lock.mdb) handles actual
        mutual exclusion. This wrapper exists because LMDB's env.begin(write=True)
        blocks indefinitely with no timeout mechanism.
        """
        self._check_closed()
        self._check_write_allowed()
        start = time.monotonic()
        with self._write_lock_path.open("a+b") as lock_file:
            while True:
                try:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() - start >= timeout:
                        raise exceptions.PivotDBWriteTimeoutError(
                            f"Timed out after {timeout:.1f}s waiting for LMDB write lock"
                        ) from None
                    time.sleep(0.01)
            try:
                with _fork_gate:
                    self._check_closed()
                    with self._env.begin(write=True) as txn:
                        yield txn
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @property
    def readonly(self) -> bool:
        """Return True if database is opened in readonly mode."""
        return self._readonly

    @property
    def lmdb_path(self) -> pathlib.Path:
        """The database on disk: each instance with the same one holds the same."""
        return self._lmdb_path

    def get(self, path: pathlib.Path, fs_stat: os.stat_result) -> str | None:
        """Return cached hash if file metadata matches, else None (see ``get_many``)."""
        return self.get_many([(path, fs_stat)])[path]

    def with_known_file_hashes(self, entries: collections.abc.Iterable[FileHashEntry]) -> Self:
        """A view of this database whose file-hash lookups match ``entries`` first: hashes read
        and not saved yet, each serving its own path at the stat fields a stored entry is
        matched by (``_match_cached_hash``), the later of two for one path winning. They take no
        part in identity lookups (``_make_key_file_identity``). The view shares this database's
        environment and writes none of ``entries``: use it only while this database is open, and
        close this database, never the view."""
        view = copy.copy(self)
        view._known = {**self._known, **{os.path.abspath(entry[0]): entry for entry in entries}}
        return view

    def get_many[PathT: str | pathlib.Path](
        self, items: list[tuple[PathT, os.stat_result]]
    ) -> dict[PathT, str | None]:
        """Batch query for multiple files, each path given as text or as a ``Path``.

        A file whose own path has a known hash (``with_known_file_hashes``) at its stat takes
        it. A file whose own path has no matching entry is looked up by its identity, the entry
        of another path that names the same inode, when its filesystem is on the allowlist
        (``_make_key_file_identity`` says when that entry is served). The transaction holds
        only the database reads; the ``stat`` that confirms each identity match comes after it.
        """
        self._check_closed()
        if not items:
            return {}
        results = dict[PathT, str | None]()
        if self._known:
            stored = list[tuple[PathT, os.stat_result]]()
            for path, fs_stat in items:
                entry = self._known.get(os.path.abspath(path))
                if entry is not None and entry[1:6] == cache.file_hash_fields(fs_stat):
                    results[path] = entry[6]
                else:
                    stored.append((path, fs_stat))
            items = stored
            if not items:
                return results
        by_identity = list[tuple[PathT, os.stat_result, bytes, str]]()
        # Decided before the transaction: storage.mounts reads /proc and may resolve a path, and
        # neither may run while a read transaction pins a snapshot. Each device is decided once,
        # so the call inside the transaction is one dict read.
        for path, fs_stat in items:
            self._identity_allowed(fs_stat.st_dev, path)
        with self._read_transaction() as txn:
            for path, fs_stat in items:
                key = _make_key_file_hash(path)
                found = _match_cached_hash(txn.get(key), fs_stat)
                results[path] = found
                if found is None and self._identity_allowed(fs_stat.st_dev, path):
                    candidate = _identity_candidate(txn, key, fs_stat)
                    if candidate is not None:
                        by_identity.append((path, fs_stat, *candidate))
        for path, fs_stat, other_path, other_hash in by_identity:
            if _names_inode(other_path, fs_stat):
                results[path] = other_hash
        return results

    def _identity_allowed(self, device: int, path: str | pathlib.Path) -> bool:
        """Whether a file on ``device`` may be looked up by identity."""
        allowed = self._identity_devices.get(device)
        if allowed is None:
            allowed = self._identity_devices[device] = mounts.device_allowed(
                mounts.read_mounts(), device, pathlib.Path(path)
            )
        return allowed

    def save(self, path: pathlib.Path, fs_stat: os.stat_result, file_hash: str) -> None:
        """Cache file metadata and hash, as ``save_many`` does for one entry."""
        self.save_many([(path, fs_stat, file_hash)])

    def save_many(
        self,
        entries: Iterable[tuple[pathlib.Path, os.stat_result, str]],
        *,
        timeout: float | None = None,
    ) -> None:
        """Save multiple entries atomically, waiting at most ``timeout`` seconds (this
        database's write timeout when None) for another process's write lock."""
        self.save_file_hash_entries(
            (
                (os.fspath(path), *cache.file_hash_fields(fs_stat), file_hash)
                for path, fs_stat, file_hash in entries
            ),
            timeout=timeout,
        )

    def save_file_hash_entries(
        self, entries: Iterable[FileHashEntry], *, timeout: float | None = None
    ) -> None:
        """Save ``DeferredWrites`` file-hash entries in one write transaction.

        An entry whose key or timestamp is outside this cache's representation is left out:
        this cache only saves a later read, so it must not fail the caller.
        """
        self._check_closed()
        self._check_write_allowed()
        try:
            with self._write_transaction(
                timeout=self._write_timeout if timeout is None else timeout
            ) as txn:
                _put_file_hashes(txn, entries)
        except lmdb.MapFullError as e:
            raise self._database_full_error() from e

    def save_many_best_effort(
        self, entries: list[tuple[pathlib.Path, os.stat_result, str]]
    ) -> bool:
        """``save_many``, best-effort: it waits at most ``_WRITE_BACK_TIMEOUT`` for the write
        lock, as ``save_best_effort`` does, and a write that fails (``_CACHE_ERRORS``) is logged at
        debug level and dropped, so a hash save never fails or stalls the command. True if it
        saved."""
        try:
            self.save_many(entries, timeout=_WRITE_BACK_TIMEOUT)
        except _CACHE_ERRORS as error:
            logger.debug("Not saving %d file hashes: %s", len(entries), error)
            return False
        return True

    # -------------------------------------------------------------------------
    # AST hash cache for persistent fingerprint caching
    # -------------------------------------------------------------------------

    def get_ast_hash(
        self,
        rel_path: str,
        source_digest: str,
        qualname: str,
        py_version: str,
        schema_version: int,
    ) -> str | None:
        """Get cached AST hash; returns None if not found or key is invalid."""
        self._check_closed()
        try:
            key = _make_key_ast_hash(rel_path, source_digest, qualname, py_version, schema_version)
        except InvalidAstHashKeyError:
            return None
        with self._read_transaction() as txn:
            value = txn.get(key)
        if value is None:
            return None
        return value.decode("ascii")

    def save_ast_hash_many(self, entries: Iterable[AstHashEntry]) -> None:
        """Batch save AST hash entries; skips entries with invalid keys.

        A lazy iterable is consumed inside the write transaction, after writer exclusion.
        """
        self._check_closed()
        self._check_write_allowed()
        if isinstance(entries, collections.abc.Sized) and not entries:
            return
        try:
            with self._write_transaction(timeout=self._write_timeout) as txn:
                for (
                    rel_path,
                    source_digest,
                    qualname,
                    py_version,
                    schema_version,
                    hash_hex,
                ) in entries:
                    try:
                        key = _make_key_ast_hash(
                            rel_path, source_digest, qualname, py_version, schema_version
                        )
                    except InvalidAstHashKeyError:
                        continue  # Skip invalid entries
                    txn.put(key, hash_hex.encode("ascii"))
        except lmdb.MapFullError as e:
            raise self._database_full_error() from e

    def clear_fingerprint_caches(self) -> int:
        """Clear all AST hash (`fp:`) and stage manifest (`sm:`) cache entries.

        Returns number of entries deleted.
        """
        self._check_closed()
        self._check_write_allowed()
        deleted = 0
        with self._write_transaction(timeout=self._write_timeout) as txn:
            cursor = txn.cursor()
            keys_to_delete = list[bytes]()
            for prefix in (_FP_PREFIX, _SM_PREFIX):
                if cursor.set_range(prefix):
                    for key, _ in cursor:
                        if not key.startswith(prefix):
                            break
                        keys_to_delete.append(bytes(key))
            for key in keys_to_delete:
                txn.delete(key)
                deleted += 1
        return deleted

    # -------------------------------------------------------------------------
    # Raw key-value access for stage manifest cache
    # -------------------------------------------------------------------------

    def get_raw(self, key: bytes) -> bytes | None:
        """Get raw value by key. Returns None if not found."""
        self._check_closed()
        with self._read_transaction() as txn:
            return txn.get(key)

    def put_raw(self, key: bytes, value: bytes) -> None:
        """Put raw key-value pair."""
        self._check_closed()
        self._check_write_allowed()
        if len(key) > _MAX_KEY_SIZE:
            raise PathTooLongError(
                f"Key too long for state cache ({len(key)} bytes, max {_MAX_KEY_SIZE})"
            )
        try:
            with self._write_transaction(timeout=self._write_timeout) as txn:
                txn.put(key, value)
        except lmdb.MapFullError as e:
            raise self._database_full_error() from e

    def put_raw_many(self, entries: Iterable[tuple[bytes, bytes]]) -> None:
        """Batch put raw key-value pairs atomically.

        A lazy iterable is consumed inside the write transaction, after writer exclusion.
        """
        self._check_closed()
        self._check_write_allowed()
        if isinstance(entries, collections.abc.Sized) and not entries:
            return
        try:
            with self._write_transaction(timeout=self._write_timeout) as txn:
                for key, value in entries:
                    if len(key) > _MAX_KEY_SIZE:
                        continue  # Skip oversized keys
                    txn.put(key, value)
        except lmdb.MapFullError as e:
            raise self._database_full_error() from e

    def delete_raw_many(self, keys: list[bytes]) -> None:
        """Batch delete raw key-value pairs atomically."""
        self._check_closed()
        self._check_write_allowed()
        if not keys:
            return
        try:
            with self._write_transaction(timeout=self._write_timeout) as txn:
                for key in keys:
                    txn.delete(key)
        except lmdb.MapFullError as e:
            raise self._database_full_error() from e

    def iter_prefix(self, prefix: bytes) -> list[tuple[bytes, bytes]]:
        """Return all raw key-value pairs matching a prefix."""
        self._check_closed()
        results = list[tuple[bytes, bytes]]()
        with self._read_transaction() as txn:
            cursor = txn.cursor()
            if cursor.set_range(prefix):
                for key, value in cursor:
                    if not key.startswith(prefix):
                        break
                    results.append((bytes(key), bytes(value)))
        return results

    # -------------------------------------------------------------------------
    # Remote index: what each remote held when pivot last saw it there. A hint, which
    # `reads.unavailable` reads; no push trusts it, and push and `status --remote` correct it.
    # -------------------------------------------------------------------------

    def remote_hash_exists(self, remote_name: str, hash_: str) -> bool:
        """Check if hash is known to exist on remote."""
        self._check_closed()
        key = _REMOTE_PREFIX + f"{remote_name}:{hash_}".encode()
        with self._read_transaction() as txn:
            return txn.get(key) is not None

    def remote_hashes_intersection(self, remote_name: str, hashes: set[str]) -> set[str]:
        """Return subset of hashes known to exist on remote (batch lookup)."""
        self._check_closed()
        if not hashes:
            return set()
        prefix = _REMOTE_PREFIX + remote_name.encode() + b":"
        found = set[str]()
        with self._read_transaction() as txn:
            for hash_ in hashes:
                key = prefix + hash_.encode()
                if txn.get(key) is not None:
                    found.add(hash_)
        return found

    def remote_hashes_all(self, remote_name: str) -> set[str]:
        """Every hash the index records for ``remote_name``."""
        prefix = _REMOTE_PREFIX + remote_name.encode() + b":"
        return {key[len(prefix) :].decode() for key, _ in self.iter_prefix(prefix)}

    def remote_hashes_add(self, remote_name: str, hashes: Iterable[str]) -> None:
        """Mark hashes as existing on remote; no write when there are none."""
        self._check_closed()
        self._check_write_allowed()
        prefix = _REMOTE_PREFIX + remote_name.encode() + b":"
        keys = [prefix + hash_.encode() for hash_ in hashes]
        if not keys:
            return
        try:
            with self._write_transaction(timeout=self._write_timeout) as txn:
                for key in keys:
                    txn.put(key, b"1")
        except lmdb.MapFullError as e:
            raise self._database_full_error() from e

    def remote_hashes_remove(self, remote_name: str, hashes: Iterable[str]) -> None:
        """Mark hashes as no longer on remote; no write when there are none."""
        prefix = _REMOTE_PREFIX + remote_name.encode() + b":"
        self.delete_raw_many([prefix + hash_.encode() for hash_ in hashes])

    def remote_get_url(self, remote_name: str) -> str | None:
        """Get stored URL for a remote. Returns None if not tracked."""
        self._check_closed()
        key = _REMOTE_URL_PREFIX + remote_name.encode()
        with self._read_transaction() as txn:
            value = txn.get(key)
        if value is None:
            return None
        return value.decode("utf-8")

    def remote_set_url(self, remote_name: str, url: str) -> None:
        """Store URL for a remote."""
        self._check_closed()
        self._check_write_allowed()
        key = _REMOTE_URL_PREFIX + remote_name.encode()
        value = url.encode("utf-8")
        try:
            with self._write_transaction(timeout=self._write_timeout) as txn:
                txn.put(key, value)
        except lmdb.MapFullError as e:
            raise self._database_full_error() from e

    def remote_index_clear(self, remote_name: str) -> None:
        """Clear all index entries and stored URL for a remote (force re-indexing)."""
        self._check_closed()
        self._check_write_allowed()
        prefix = _REMOTE_PREFIX + remote_name.encode() + b":"
        with self._write_transaction(timeout=self._write_timeout) as txn:
            cursor = txn.cursor()
            keys_to_delete = list[bytes]()
            if cursor.set_range(prefix):
                for key, _ in cursor:
                    if not key.startswith(prefix):
                        break
                    keys_to_delete.append(key)
            for key in keys_to_delete:
                txn.delete(key)
            # Also delete the remote URL entry
            url_key = _REMOTE_URL_PREFIX + remote_name.encode()
            txn.delete(url_key)

    # -------------------------------------------------------------------------
    # Run history for tracking pipeline executions
    # -------------------------------------------------------------------------

    def write_run(self, manifest: RunManifest) -> None:
        """Write a run manifest to the database."""
        self._check_closed()
        self._check_write_allowed()

        key = _RUN_PREFIX + manifest["run_id"].encode()
        value = run_history.serialize_to_bytes(manifest)
        try:
            with self._write_transaction(timeout=self._write_timeout) as txn:
                txn.put(key, value)
        except lmdb.MapFullError as e:
            raise self._database_full_error() from e

    def read_run(self, run_id: str) -> RunManifest | None:
        """Read a run manifest by ID. Returns None if not found."""
        self._check_closed()

        key = _RUN_PREFIX + run_id.encode()
        with self._read_transaction() as txn:
            value = txn.get(key)
        if value is None:
            return None
        return run_history.deserialize_run_manifest(value)

    def list_runs(self, limit: int = 100) -> list[RunManifest]:
        """List recent runs, newest first.

        Uses reverse iteration since run IDs are timestamp-prefixed,
        avoiding loading all runs into memory for sorting.
        """
        self._check_closed()

        runs = list[run_history.RunManifest]()
        with self._read_transaction() as txn:
            cursor = txn.cursor()
            # Position at the end of the run: prefix range by seeking past it
            # Use "run;\xff" as upper bound (semicolon > colon in ASCII)
            end_key = _RUN_PREFIX[:-1] + b";\xff"
            if not cursor.set_range(end_key):
                # No keys >= end_key, position at last key in DB
                if not cursor.last():
                    return runs
            else:
                # Move back one to get into the run: range
                if not cursor.prev():
                    return runs

            # Iterate backwards through run: keys
            while True:
                key = cursor.key()
                if not key.startswith(_RUN_PREFIX):
                    break
                value = cursor.value()
                runs.append(run_history.deserialize_run_manifest(value))
                if len(runs) >= limit:
                    break
                if not cursor.prev():
                    break
        return runs

    def newest_run_id(self) -> str | None:
        """The newest recorded run's ID, read from its key alone; None when no run is recorded.

        A cheap check of whether runs were recorded since a reader last listed them.
        """
        self._check_closed()
        with self._read_transaction() as txn:
            cursor = txn.cursor()
            end_key = _RUN_PREFIX[:-1] + b";\xff"
            if not (cursor.prev() if cursor.set_range(end_key) else cursor.last()):
                return None
            key = bytes(cursor.key())
            return key[len(_RUN_PREFIX) :].decode() if key.startswith(_RUN_PREFIX) else None

    def last_change(self) -> int:
        """The ID of the last write transaction any process committed to this database.

        Read without a transaction. Two equal IDs mean nothing was written in between, so a
        reader can keep what it read until the ID changes.
        """
        self._check_closed()
        return int(self._env.info()["last_txnid"])

    def plan_prune(self, retention: int) -> PrunePlan | None:
        """What ``prune_runs`` does at ``retention``, read without mutating anything; None when
        no run is beyond the retention, and the prune removes nothing."""
        self._check_closed()
        # Get more than retention to find deletable ones
        runs = [run["run_id"] for run in self.list_runs(limit=retention + 1000)]
        if len(runs) <= retention:
            return None
        return PrunePlan(to_delete=runs[retention:], to_keep=frozenset(runs[:retention]))

    def prune_runs(self, retention: int) -> int:
        """Remove the oldest runs beyond the retention (``plan_prune``), and the run-cache rows
        the runs it keeps do not keep (``prune_run_cache``). Returns number of runs deleted."""
        self._check_closed()
        self._check_write_allowed()
        plan = self.plan_prune(retention)
        if plan is None:
            return 0

        with self._write_transaction(timeout=self._write_timeout) as txn:
            for run_id in plan.to_delete:
                txn.delete(_RUN_PREFIX + run_id.encode())

        self.prune_run_cache(plan.to_keep)

        return len(plan.to_delete)

    # -------------------------------------------------------------------------
    # Run cache for skip detection (like DVC's run cache)
    # -------------------------------------------------------------------------

    def lookup_run_cache(self, stage_name: str, input_hash: str) -> RunCacheEntry | None:
        """Look up run cache entry for skip detection. Returns None if not found."""
        self._check_closed()
        key = _RUNCACHE_PREFIX + f"{stage_name}:{input_hash}".encode()
        with self._read_transaction() as txn:
            value = txn.get(key)
        if value is None:
            return None
        return run_history.deserialize_run_cache_entry(value)

    def list_run_cache_rows(self) -> list[tuple[str, bytes]]:
        """Every run cache row in the database as stored: its key (``stage:input_hash``) and its
        bytes, for a collection that must keep what each names and must refuse one it cannot
        read whole. Materialized inside the read transaction, which is then closed."""
        self._check_closed()
        rows = list[tuple[str, bytes]]()
        with self._read_transaction() as txn:
            cursor = txn.cursor()
            if cursor.set_range(_RUNCACHE_PREFIX):
                key = cursor.key()
                while key.startswith(_RUNCACHE_PREFIX):
                    name = key[len(_RUNCACHE_PREFIX) :].decode(errors="backslashreplace")
                    rows.append((name, bytes(cursor.value())))
                    if not cursor.next():
                        break
                    key = cursor.key()
        return rows

    def lookup_run_cache_many(
        self, keys: Iterable[tuple[str, str]]
    ) -> dict[tuple[str, str], RunCacheEntry]:
        """``lookup_run_cache`` for each ``(stage_name, input_hash)``, in one read transaction.

        Keys with no entry are left out.
        """
        self._check_closed()
        raw = dict[tuple[str, str], bytes]()
        with self._read_transaction() as txn:
            for stage_name, input_hash in keys:
                value = txn.get(_RUNCACHE_PREFIX + f"{stage_name}:{input_hash}".encode())
                if value is not None:
                    raw[(stage_name, input_hash)] = value
        return {key: run_history.deserialize_run_cache_entry(value) for key, value in raw.items()}

    def get_no_commit_record(self, stage_name: str) -> NoCommitRecord | None:
        """The stage's `nocommit:` record, or None (absent, or not a JSON object).

        Each key `types.NoCommitRecord` declares (`code_manifest`, `dep_hashes`, `dep_isexec`,
        `params`, `output_hashes`, `output_isexec`, `output_paths`, `pvt_members`, `reads`,
        `instance_of`) is validated on its own: a malformed one is dropped and hides no other.
        Every other key reads as stored, and a record without these keys reads as present.
        """
        self._check_closed()
        with self._read_transaction() as txn:
            value = txn.get(_NOCOMMIT_PREFIX + stage_name.encode())
        record = _json_object(value)
        if record is None:
            return None
        for field in _NO_COMMIT_FIELDS:
            if field in record and not _is_dict_of(record[field], str):
                del record[field]
        for field in _NO_COMMIT_BIT_FIELDS:
            if field in record and not _is_dict_of(record[field], bool):
                del record[field]
        if _NO_COMMIT_PARAMS in record and not isinstance(record[_NO_COMMIT_PARAMS], dict):
            del record[_NO_COMMIT_PARAMS]
        if _NO_COMMIT_READS in record and not _is_hash_list(record[_NO_COMMIT_READS]):
            del record[_NO_COMMIT_READS]
        if _NO_COMMIT_INSTANCE_OF in record and not isinstance(record[_NO_COMMIT_INSTANCE_OF], str):
            del record[_NO_COMMIT_INSTANCE_OF]
        return typing.cast("NoCommitRecord", typing.cast("object", record))

    def get_undeclared_uses(self, stage_name: str) -> list[UndeclaredUse]:
        """What the stage's last results used without declaring it, newest first. What cannot be
        read counts as no record, as for a result whose run nobody watched."""
        self._check_closed()
        with self._read_transaction() as txn:
            value = txn.get(_UNDECLARED_PREFIX + stage_name.encode())
        return _undeclared_uses(value)

    def list_no_commit_reads(self) -> set[str]:
        """The objects every stage's `nocommit:` record lists as read by hash (`reads`), as
        `pivot commit` would write them into a lock: a malformed list is dropped, as
        ``get_no_commit_record`` drops it. For a collection, which must keep them until then.
        Materialized inside the read transaction, which is then closed."""
        self._check_closed()
        values = list[bytes]()
        with self._read_transaction() as txn:
            cursor = txn.cursor()
            if cursor.set_range(_NOCOMMIT_PREFIX):
                key = cursor.key()
                while key.startswith(_NOCOMMIT_PREFIX):
                    values.append(bytes(cursor.value()))
                    if not cursor.next():
                        break
                    key = cursor.key()
        read = set[str]()
        for value in values:
            record = _json_object(value)
            if record is not None and _is_hash_list(record.get(_NO_COMMIT_READS)):
                read.update(typing.cast("list[str]", record[_NO_COMMIT_READS]))
        return read

    def no_commit_stages(self, prefix: str) -> list[str]:
        """The names of the stages starting with ``prefix`` that have a `nocommit:` record,
        sorted; read in one short transaction."""
        self._check_closed()
        start = _NOCOMMIT_PREFIX + prefix.encode()
        names = list[str]()
        with self._read_transaction() as txn:
            cursor = txn.cursor()
            if cursor.set_range(start):
                key = bytes(cursor.key())
                while key.startswith(start):
                    names.append(key[len(_NOCOMMIT_PREFIX) :].decode(errors="replace"))
                    if not cursor.next():
                        break
                    key = bytes(cursor.key())
        return names

    def add_no_commit_pvt_members(self, stage_name: str, members: Mapping[str, str]) -> None:
        """Add `members` (path relative to the project root -> content hash) to the `*.pvt`
        members the stage's `nocommit:` record lists, keeping every other entry and field.

        Pivot calls this before it writes those files, so a crash leaves at worst a record
        without a file. An unreadable record is replaced.
        """
        self._check_closed()
        self._check_write_allowed()
        key = _NOCOMMIT_PREFIX + stage_name.encode()
        try:
            with self._write_transaction(timeout=self._write_timeout) as txn:
                value = txn.get(key)
                record = _json_object(value) or dict[str, object]()
                pvt_members = dict[str, str]()
                current = record.get("pvt_members")
                if _is_dict_of(current, str):
                    pvt_members.update(current)
                pvt_members.update(members)
                record["pvt_members"] = dict(sorted(pvt_members.items()))
                txn.put(key, json.dumps(record).encode())
        except lmdb.MapFullError as error:
            raise self._database_full_error() from error

    def set_no_commit_instance_of(self, stage_name: str, instance_of: str | None) -> bool:
        """Make the stage's `nocommit:` record name mapped stage ``instance_of`` in
        `instance_of`, or name none for None, keeping every other field as stored; return
        whether the record changed. A stage without a readable record has none to change."""
        self._check_closed()
        self._check_write_allowed()
        key = _NOCOMMIT_PREFIX + stage_name.encode()
        try:
            with self._write_transaction(timeout=self._write_timeout) as txn:
                record = _json_object(txn.get(key))
                if record is None:
                    return False
                recorded = record.get(_NO_COMMIT_INSTANCE_OF)
                if (recorded if isinstance(recorded, str) else None) == instance_of:
                    return False
                if instance_of is None:
                    del record[_NO_COMMIT_INSTANCE_OF]
                else:
                    record[_NO_COMMIT_INSTANCE_OF] = instance_of
                txn.put(key, json.dumps(record).encode())
                return True
        except lmdb.MapFullError as error:
            raise self._database_full_error() from error

    def prune_run_cache(self, valid_run_ids: frozenset[str]) -> int:
        """Remove the run-cache rows that a prune of run history keeping the runs
        ``valid_run_ids`` drops (``run_history.run_cache_keeps``). Returns number of entries
        deleted.

        The rows are read in a short read transaction and deleted in a write transaction, where
        each is read again: another process may have filed a row at the same key in between, and
        a row the rule now keeps stays."""
        self._check_closed()
        self._check_write_allowed()
        keeps = run_history.run_cache_keeps(valid_run_ids)
        to_delete = list[bytes]()
        with self._read_transaction() as txn:
            cursor = txn.cursor()
            if cursor.set_range(_RUNCACHE_PREFIX):
                key = cursor.key()
                while key.startswith(_RUNCACHE_PREFIX):
                    value = cursor.value()
                    entry = run_history.deserialize_run_cache_entry(value)
                    if not keeps(entry["run_id"]):
                        to_delete.append(key)
                    if not cursor.next():
                        break
                    key = cursor.key()

        if not to_delete:
            return 0

        deleted = 0
        with self._write_transaction(timeout=self._write_timeout) as txn:
            for key in to_delete:
                value = txn.get(key)
                if value is None or keeps(run_history.deserialize_run_cache_entry(value)["run_id"]):
                    continue
                txn.delete(key)
                deleted += 1
        return deleted

    # -------------------------------------------------------------------------
    # Deferred writes for multi-process safety
    # -------------------------------------------------------------------------

    def apply_deferred_writes(self, stage_name: str, deferred: DeferredWrites) -> None:
        """Apply all deferred writes in a single atomic transaction.

        Used by coordinator to apply writes collected from worker processes.
        Workers use readonly StateDB and return deferred writes for the
        coordinator to apply, ensuring LMDB multi-process safety.
        """
        self._check_closed()
        self._check_write_allowed()

        try:
            with self._write_transaction(timeout=self._write_timeout) as txn:
                # Run cache (only if both keys present)
                if "run_cache_input_hash" in deferred and "run_cache_entry" in deferred:
                    key = (
                        _RUNCACHE_PREFIX
                        + f"{stage_name}:{deferred['run_cache_input_hash']}".encode()
                    )
                    txn.put(key, run_history.serialize_to_bytes(deferred["run_cache_entry"]))
                if "run_cache_delete_input_hashes" in deferred:
                    for input_hash in deferred["run_cache_delete_input_hashes"]:
                        txn.delete(_RUNCACHE_PREFIX + f"{stage_name}:{input_hash}".encode())

                # File hash entries; ``_put_file_hashes`` leaves out cache entries that cannot
                # be represented, then writes every `hash:` before the `inode:` index entries.
                if "file_hash_entries" in deferred:
                    _put_file_hashes(txn, deferred["file_hash_entries"])

                # The objects the run's reads fetched (`reads.Recording.fetched`) count as on that
                # remote, as `pivot pull` counts what it downloads, where `fetch_lands` says.
                if "remote_hashes" in deferred:
                    for fetched in deferred["remote_hashes"]:
                        url_key = _REMOTE_URL_PREFIX + fetched["name"].encode()
                        stored = txn.get(url_key)
                        stored_url = None if stored is None else stored.decode("utf-8")
                        if not fetch_lands(stored_url, fetched["url"]):
                            continue
                        if stored_url is None:
                            txn.put(url_key, fetched["url"].encode("utf-8"))
                        prefix = _REMOTE_PREFIX + fetched["name"].encode() + b":"
                        for hash_ in fetched["hashes"]:
                            txn.put(prefix + hash_.encode(), b"1")

                nocommit_key = _NOCOMMIT_PREFIX + stage_name.encode()
                if "no_commit_record" in deferred:
                    # Replace the run's keys (`types.NoCommitRun`) and keep every other key:
                    # another feature writes its keys into the same record.
                    record = {
                        key: value
                        for key, value in (_json_object(txn.get(nocommit_key)) or {}).items()
                        if key not in _NO_COMMIT_RUN_FIELDS
                    }
                    record.update(deferred["no_commit_record"])
                    txn.put(nocommit_key, json.dumps(record).encode())
                elif "clear_no_commit_record" in deferred and deferred["clear_no_commit_record"]:
                    txn.delete(nocommit_key)

                if "undeclared_use" in deferred:
                    use = deferred["undeclared_use"]
                    undeclared_key = _UNDECLARED_PREFIX + stage_name.encode()
                    stored = _undeclared_uses(txn.get(undeclared_key))
                    uses = [one for one in stored if one["result"] != use["result"]]
                    if use["unheard"] is not None:
                        uses = [use, *uses][:_UNDECLARED_KEPT]
                    if uses != stored:
                        record = {"version": _UNDECLARED_VERSION, "uses": uses}
                        txn.put(undeclared_key, json.dumps(record).encode())
        except lmdb.MapFullError as e:
            raise self._database_full_error() from e

    def close(self) -> None:
        """Release this StateDB's lease on the shared environment."""
        with _fork_gate:
            if self._closed:
                return
            self._closed = True
            if self._owner_pid == os.getpid():
                _release_shared_env(self._lmdb_path, self._shared)

    def _check_capacity_warning(self) -> None:
        """Warn if database is approaching capacity limit (80% utilization)."""
        env_info = self._env.info()
        stat = self._env.stat()
        # Used bytes = page size * (last page number + 1) since pages are 0-indexed
        used_bytes = stat["psize"] * (env_info["last_pgno"] + 1)
        if used_bytes > _MAP_SIZE * 0.8:
            used_gb = used_bytes / (1024**3)
            limit_gb = _MAP_SIZE / (1024**3)
            percent = used_bytes / _MAP_SIZE * 100
            logger.warning(
                f"State database at {used_gb:.1f}GB ({percent:.0f}%), approaching "
                + f"{limit_gb:.0f}GB limit. Run `pivot gc` to prune run history and unused "
                + "cache objects; the database file itself shrinks only when you delete "
                + f"{self._lmdb_path}/"
            )

    def __enter__(self) -> Self:
        with _fork_gate:
            self._check_closed()
            self._check_capacity_warning()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def fetch_lands(stored_url: str | None, url: str) -> bool:
    """Whether the remote index entries a fetch from the remote at ``url`` records land in an
    index whose stored URL is ``stored_url`` (None for none): as in ``sync.check_remote_url``, a
    remote with no URL stored takes the fetch's; unlike it, an index kept for another URL is left
    alone rather than cleared, since the fetch adds nothing to it."""
    return stored_url is None or stored_url == url


def has_database(state_dir: pathlib.Path) -> bool:
    """Whether ``state_dir`` holds a state database: the one a save without ``create`` writes.
    False where this user cannot search the way to it, as no save or cache read can reach it
    there (``Path.exists`` raises for that on Python 3.13; ``os.path.exists`` does not)."""
    return os.path.exists(os.path.join(state_dir, "state.lmdb"))


def save_best_effort(
    state_dir: pathlib.Path,
    write: Callable[[StateDB], None],
    *,
    what: str,
    create: bool = True,
    timeout: float = _WRITE_BACK_TIMEOUT,
) -> bool:
    """Run ``write`` against a writable StateDB in ``state_dir``, best-effort; True if it ran.

    Every cache a command fills goes through here: file-hash entries (``save_file_hashes``) and
    the fingerprint caches (``fingerprint.flush_ast_hash_cache`` and ``flush_manifest_cache``).
    Each reader validates its entries and no decision depends on one being present, so a write
    that cannot happen at once is skipped with a debug log naming ``what`` instead of failing or
    holding up the command: another process holding the write lock for longer than ``timeout``
    (0 makes one attempt), a database this user cannot write, a read-only filesystem, a full
    map. Without ``create``, a state directory that has no database is left without one.
    """
    if not create and not has_database(state_dir):
        return False
    try:
        with StateDB(state_dir, write_timeout=timeout) as state_db:
            write(state_db)
    except _CACHE_ERRORS as error:
        logger.debug("Not saving %s in %s: %s", what, state_dir, error)
        return False
    return True


@contextlib.contextmanager
def open_readonly(
    state_dir: pathlib.Path | None, *, create: bool = True
) -> Generator[StateDB | None]:
    """Open ``state_dir``'s StateDB to read it, yielding None where its cache is unavailable.

    A database this user cannot open safely (``PermissionError`` or ``lmdb.ReadonlyError``)
    yields None first. Otherwise an open error yields None only when ``state.lmdb`` is on a
    read-only mount: the database directory's own mount flag is inspected, not its parent's,
    which may be a different, writable mount. The same error on a writable mount is a damaged
    database and propagates.
    Opening creates a database where there is none unless ``create`` is False; no ``state_dir``
    yields None. The caller's own errors propagate with no context from the open.
    """
    if state_dir is None or (not create and not (state_dir / "state.lmdb").exists()):
        yield None
        return
    lmdb_path = state_dir / "state.lmdb"
    state_db: StateDB | None
    try:
        state_db = StateDB(state_dir, readonly=True)
    except (PermissionError, lmdb.ReadonlyError) as error:
        logger.debug("Reading files without the state database in %s: %s", state_dir, error)
        state_db = None
    except (OSError, lmdb.Error) as error:
        try:
            readonly_filesystem = bool(os.statvfs(lmdb_path).f_flag & os.ST_RDONLY)
        except OSError:
            raise error from None
        if not readonly_filesystem:
            raise
        logger.debug("Reading files without the state database in %s: %s", state_dir, error)
        state_db = None
    if state_db is None:
        yield None
        return
    with state_db:
        yield state_db


def write_lock_refused(
    write_lock: pathlib.Path, view: state_dir_mod.View, *, named: bool
) -> OSError | None:
    """The refusal of ``flock()`` that the database's write lock at ``write_lock`` meets where
    that open lands through ``view``, as the shared probe reads it
    (``artifact_lock.flock_refused``: the lock file, else an unchanged file of the nearest
    unchanged directory above it that stands, the database's own where it is made); else None.
    Every write to the database takes that lock first (``StateDB._write_transaction``), so where
    it is refused, no write there can be made. With ``named``, the error names the lock file, as
    the start's refusal does (``database_refusal``); without, it is the error the write's own
    ``flock()`` raises, which names no file."""
    refused = artifact_lock.flock_refused(write_lock, view)
    if refused is None or not named:
        return refused
    return OSError(refused.errno, refused.strerror, os.fspath(write_lock))


def database_refusal(state_dir: pathlib.Path) -> OSError | None:
    """Why the start refuses the state database in ``state_dir``, as reads tell, or None: a
    database there that this user cannot write (``state_dir.database_write_problem``), then a
    filesystem that refuses the ``flock()`` every write takes, whether a database is there or the
    run would make one (``write_lock_refused``, named by the lock file). The one check of the
    run's start, each prediction that takes the start's refusals, ``pivot commit``
    (``open_state_database``) and a watch or serve session's start, which waits for an edit."""
    return state_dir_mod.database_write_problem(state_dir) or write_lock_refused(
        _lmdb_path(state_dir) / _WRITE_LOCK, disk.DISK, named=True
    )


def open_state_database(state_dir: pathlib.Path, *, writes: bool, checked: bool = False) -> None:
    """The start's open of the state database in ``state_dir``, which the start's state-directory
    check found there or able to be made (``state_dir.start_refusal``): in both modes, the reads
    that tell whether the database can be written (``database_refusal``), unless the caller made
    them for this open and found nothing (``checked``: a watch or serve session's start, which
    answers that refusal with its own error); with ``writes``, the open to write, which makes the
    state directory (``state_dir.make_state_dir``) and the database where there are none. Any
    other failure of the open is the run's alone.

    Raises:
        PermissionError: This user cannot write the database that is there.
        OSError: The database's filesystem refuses ``flock()`` (``artifact_lock.NO_FLOCK_ERRNO``).
    """
    if not checked and (problem := database_refusal(state_dir)) is not None:
        raise problem
    if writes:
        StateDB(state_dir).close()
        return
    # The same open read-only, so a database that open refuses (damaged, a FIFO in its place)
    # stops a prediction at this step, as it stops the run
    with open_readonly(state_dir, create=False):
        pass


def record_instance_of(
    state_dir: pathlib.Path,
    stage_name: str,
    instance_of: str | None,
    *,
    reader: StateDB | None = None,
) -> None:
    """Make each surviving `nocommit:` record of ``stage_name``, in ``state_dir`` and the
    project's other state directory (``state_dir.readable_state_dirs``), name mapped stage
    ``instance_of``, or none for None, where it names another. A committed skip of the stage
    calls this beside the same write to its lock (``lock.StageLock.record_instance_of``), under
    the artifact locks it decided under: the files are an instance's only when the lock and every
    record agree (``expansion.recorded_instance_of``), so a record an earlier run left must not
    keep naming another stage than the one the skip found current.

    ``reader``, a read-only database of ``state_dir`` the caller holds open (the database the
    skip was decided through), reads that directory's record, so a stage with no
    record costs one read transaction and no open. Only `instance_of` changes, and only a
    directory whose record differs is opened to write. A state database that is missing, or
    that this user cannot open to read, contributes no record and is logged at debug level by
    ``open_readonly``; a read or write that fails after that is logged as a warning. Either way
    the stage stays skipped."""
    for directory in state_dir_mod.readable_state_dirs(state_dir):
        try:
            if reader is not None and directory == state_dir:
                record = reader.get_no_commit_record(stage_name)
            else:
                with open_readonly(directory, create=False) as state_db:
                    record = None if state_db is None else state_db.get_no_commit_record(stage_name)
            if record is None:
                continue
            if (record["instance_of"] if "instance_of" in record else None) == instance_of:
                continue
            with StateDB(directory) as state_db:
                state_db.set_no_commit_instance_of(stage_name, instance_of)
        except (exceptions.PivotDBWriteTimeoutError, StateDBError, lmdb.Error, OSError) as e:
            logger.warning(
                "Could not record in the --no-commit record of '%s' in %s that it is an instance "
                + "of %s: %s",
                stage_name,
                directory,
                "no mapped stage" if instance_of is None else f"'{instance_of}'",
                e,
            )


FileHashSaveEntry = FileHashEntry | tuple[pathlib.Path, os.stat_result, str]


def _file_hash_entries(entries: Iterable[FileHashSaveEntry]) -> list[FileHashEntry]:
    """Normalize read-path entries and deferred worker entries for one cache write."""
    result = list[FileHashEntry]()
    for entry in entries:
        if len(entry) == 3:
            path, file_stat, file_hash = entry
            result.append((os.fspath(path), *cache.file_hash_fields(file_stat), file_hash))
        else:
            result.append(entry)
    return result


def save_file_hashes(
    state_dir: pathlib.Path,
    entries: Iterable[FileHashSaveEntry],
    *,
    create: bool,
    timeout: float = _WRITE_BACK_TIMEOUT,
) -> None:
    """Save file hashes best-effort in ``state_dir``.

    ``create`` makes each caller's database-creation policy explicit. Entries from a read-only
    comparison pass False; status's tracked-file pass and commands that materialize files pass
    True. A skipped write only costs one later file read.
    """
    normalized = _file_hash_entries(entries)
    if not normalized:
        return
    _ = save_best_effort(
        state_dir,
        lambda state_db: state_db.save_file_hash_entries(normalized),
        what=f"{len(normalized)} file hashes",
        create=create,
        timeout=timeout,
    )


class FileHashBatch:
    """The file-hash entries one command collects across its targets, by state directory.

    ``save`` writes each directory's entries once (``save_file_hashes``), so a checkout or get of
    many targets costs one write transaction and one fdatasync per state directory, not one per
    target. Restores running in several threads may ``add`` at once.
    """

    def __init__(self) -> None:
        self._lock: threading.Lock = threading.Lock()
        self._by_dir: dict[pathlib.Path, list[FileHashSaveEntry]] = {}

    def add(
        self, state_dir: pathlib.Path, entries: list[tuple[pathlib.Path, os.stat_result, str]]
    ) -> None:
        """Collect ``entries`` for ``state_dir``'s StateDB."""
        if not entries:
            return
        with self._lock:
            self._by_dir.setdefault(state_dir, []).extend(entries)

    def save(self) -> None:
        """Save what was collected, once per state directory, and start empty again."""
        with self._lock:
            by_dir, self._by_dir = self._by_dir, {}
        for state_dir, entries in by_dir.items():
            save_file_hashes(state_dir, entries, create=True)
