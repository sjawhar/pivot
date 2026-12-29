"""The mount table: the filesystem allowlist for persistent file metadata, and this process's
watch on the table.

The file-hash identity index and the .pvt walk memo both rely on a filesystem keeping a live
file's ``(st_dev, st_ino)`` unique. They must make the same decision from one mount table. Only
this machine writes to these filesystems, and to any tmpfs (``cache._has_writer``).
"""

from __future__ import annotations

import os
import pathlib
import re
import select
import threading
import typing

# Each type below has the identity and timestamp properties both persistent metadata users need.
# tmpfs is special: a 32-bit tmpfs inode counter wraps and can give live files one inode, so it is
# safe only when mountinfo's super options confirm the kernel's 64-bit counter.
_ALLOWED_FS_TYPES = frozenset({b"ext2", b"ext3", b"ext4", b"xfs", b"btrfs", b"f2fs", b"zfs"})
_MOUNTINFO = pathlib.Path("/proc/self/mountinfo")
_MOUNTINFO_ESCAPE = re.compile(rb"\\([0-7]{3})")
_MOUNTS_TABLE = pathlib.Path("/proc/self/mounts")
# Anything in /proc is on this, the one procfs mount a watch of the mount table must be on.
_PROC_SELF = pathlib.Path("/proc/self")


class Mounts(typing.TypedDict):
    """The identity/memo allowlist read from ``/proc/self/mountinfo``."""

    allowed: frozenset[int]  # devices mounted only with an allowlisted type and options
    refused: frozenset[int]  # devices mounted with any refused type or options
    tmpfs: frozenset[int]  # devices of a tmpfs, whatever its options
    points: tuple[tuple[bytes, bytes], ...]  # (mount point, type), deepest first


def _allowed_type(fstype: bytes, super_options: bytes) -> bool:
    """Whether this mount's type and options keep live inodes unique per device."""
    if fstype == b"tmpfs":
        return b"inode64" in super_options.split(b",")
    return fstype in _ALLOWED_FS_TYPES


def read_mounts() -> Mounts:
    """The allowlist from this process's mount table; without the file (not Linux) no device is
    allowed.

    The table is read once per process and again only after the process's watch reports a mount
    or an unmount (``mount_generation``); where there is no watch it is read at every call. A
    superblock reconfiguration through ``fsconfig(2)`` (``FSCONFIG_CMD_RECONFIGURE``) is not a
    mount event, so the memo misses it; the one allowlist input it can change is tmpfs
    ``inode64``.
    """
    memo = _MOUNTS_MEMO
    with memo.lock:
        generation = mount_generation()
        last = memo.last
        if last is not None and last.generation == generation:
            return last.mounts
        mounts = _read_mountinfo()
        if mounts is None:
            return Mounts(allowed=frozenset(), refused=frozenset(), tmpfs=frozenset(), points=())
        if generation is not None:
            memo.last = _MountsRead(generation, mounts)
        return mounts


def _read_mountinfo() -> Mounts | None:
    """The allowlist ``_MOUNTINFO`` holds, or None where it cannot be read."""
    try:
        lines = _MOUNTINFO.read_bytes().splitlines()
    except OSError:
        return None
    allowed = set[int]()
    refused = set[int]()
    tmpfs = set[int]()
    points = list[tuple[bytes, bytes]]()
    for line in lines:
        # id parent major:minor root mount-point options [optional fields...] - type source opts
        fields = line.split()
        try:
            separator = fields.index(b"-", 6)
            fstype = fields[separator + 1]
            super_options = fields[separator + 3]
            major, minor = fields[2].split(b":")
            device = os.makedev(int(major), int(minor))
        except (ValueError, IndexError):
            continue
        (allowed if _allowed_type(fstype, super_options) else refused).add(device)
        if fstype == b"tmpfs":
            tmpfs.add(device)
        point = _MOUNTINFO_ESCAPE.sub(lambda match: bytes([int(match[1], 8)]), fields[4])
        points.append((point, fstype))
    points.sort(key=lambda mount: len(mount[0]), reverse=True)
    return Mounts(
        allowed=frozenset(allowed - refused),
        refused=frozenset(refused),
        tmpfs=frozenset(tmpfs),
        points=tuple(points),
    )


class _MountsRead(typing.NamedTuple):
    """One read of the table: the watch's count of mount changes before the read, and the
    allowlist the table held."""

    generation: int
    mounts: Mounts


class _MountsMemo:
    """The read ``read_mounts`` last made of the table, and the mutex its callers hold. A test
    that points ``_MOUNTINFO`` at a file of its own installs a fresh one."""

    __slots__: tuple[str, ...] = ("last", "lock")

    def __init__(self) -> None:
        self.last: _MountsRead | None = None
        self.lock: threading.Lock = threading.Lock()


_MOUNTS_MEMO = _MountsMemo()


def device_allowed(mount_table: Mounts, device: int, path: str | os.PathLike[str]) -> bool:
    """Whether a file on ``device`` may use persistent identity/timestamp metadata.

    Any device with a refused mount is refused. An unlisted device can be a btrfs subvolume,
    which reports its own device; it is allowed only when the deepest mount holding ``path`` is
    btrfs. ``path`` is resolved only for that fallback.
    """
    if device in mount_table["allowed"]:
        return True
    if device in mount_table["refused"]:
        return False
    real_path = os.fsencode(os.path.realpath(path))
    for point, fstype in mount_table["points"]:
        if real_path == point or real_path.startswith(point.rstrip(b"/") + b"/"):
            return fstype == b"btrfs"
    return False


def mount_point(mount_table: Mounts, path: str | os.PathLike[str]) -> bytes | None:
    """The deepest mount point of ``mount_table`` that holds ``path``, resolved; None where none
    does (no table was read). A hard link between two mount points fails with ``EXDEV`` even on
    one filesystem (bind mounts share a device), as the kernel compares the mounts."""
    real_path = os.fsencode(os.path.realpath(path))
    for point, _ in mount_table["points"]:
        if real_path == point or real_path.startswith(point.rstrip(b"/") + b"/"):
            return point
    return None


def read_mount_table() -> bytes | None:
    """This mount namespace's mount table, or None where `/proc/self/mounts` cannot be read."""
    try:
        fd = os.open(_MOUNTS_TABLE, os.O_RDONLY | os.O_CLOEXEC)
    except OSError:
        return None
    chunks = list[bytes]()
    try:
        while chunk := os.read(fd, 65536):
            chunks.append(chunk)
    except OSError:
        return None
    finally:
        os.close(fd)
    return b"".join(chunks)


class _MountWatch(typing.NamedTuple):
    """An open mount table and the poll that reports every change to it since it was opened."""

    fd: int
    poller: select.poll
    pid: int


def _watch_mount_table() -> _MountWatch | None:
    """Open `/proc/self/mounts` and arm a watch on this mount namespace's mount table, or None
    where there is none to watch.

    The kernel records the namespace's mount event counter in the open file and reports
    ``POLLPRI`` (with ``POLLERR``) on the next poll after it changes, for every mount, unmount
    and propagated mount in this namespace (``proc(5)``, "this file is pollable"); the poll
    then re-arms. So one poll of this descriptor answers "has the mount table changed since I
    read it", for the price of one syscall, where reading the table costs the kernel a pass
    over every mount.

    The watch is only that file's: a descriptor on anything but the procfs that holds
    ``/proc/self`` reports no such event, so one that is not on it is refused and the caller
    reads the table's bytes instead.
    """
    try:
        fd = os.open(_MOUNTS_TABLE, os.O_RDONLY | os.O_CLOEXEC)
    except OSError:
        return None
    try:
        if os.fstat(fd).st_dev != os.stat(_PROC_SELF).st_dev:
            os.close(fd)
            return None
    except OSError:
        os.close(fd)
        return None
    poller = select.poll()
    poller.register(fd, select.POLLPRI)
    return _MountWatch(fd, poller, os.getpid())


class _SharedMountWatch:
    """The process's one mount watch, and how many changes of the mount table it has reported.
    A poll re-arms the watch, so its users share the count, not the poll: each records the count
    when it read the table (``mount_generation``), and a later count tells it the table
    changed."""

    __slots__: tuple[str, ...] = ("generation", "watch", "lock")

    def __init__(self) -> None:
        self.watch: _MountWatch | None = None
        self.generation: int = 0
        self.lock: threading.Lock = threading.Lock()


_SHARED_MOUNT_WATCH = _SharedMountWatch()


def _reset_locks_after_fork() -> None:
    _SHARED_MOUNT_WATCH.lock = threading.Lock()
    _MOUNTS_MEMO.lock = threading.Lock()


os.register_at_fork(after_in_child=_reset_locks_after_fork)


def mount_generation() -> int | None:
    """How many changes of this namespace's mount table this process's watch has seen, polling
    it now; None where there is no watch (``_watch_mount_table``), when no memo engages. Opens
    the watch at the first call in a process. Watch replacement, generation changes and polls
    share one mutex, reset after fork before the child opens its own watch.
    """
    shared = _SHARED_MOUNT_WATCH
    with shared.lock:
        watch = shared.watch
        if watch is None or watch.pid != os.getpid():
            watch = shared.watch = _watch_mount_table()
            shared.generation += 1
            if watch is None:
                return None
        try:
            events = watch.poller.poll(0)
        except OSError:
            os.close(watch.fd)
            shared.watch = None
            shared.generation += 1
            return None
        if any(event & (select.POLLPRI | select.POLLERR) for _fd, event in events):
            shared.generation += 1
        return shared.generation
