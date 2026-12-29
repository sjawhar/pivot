---
tags: [python, paths, database, caching]
category: design
module: storage
symptoms: ["duplicate cache entries", "symlink path confusion", "slow warm hash lookups"]
---

# StateDB Key Strategies: Lexical Paths and File Identities

## Correction — 2026-12-11

StateDB holds no output or dependency generation state, so its artifact-identity
keys are no StateDB pattern to implement. Skip decisions use
`pivot.skip.decide`: lock comparison, then, when no lock matches, an eligible
local row and a requested remote row only when no local row is filed. The
file-hash path and inode-index lessons below apply.

## Problem

Pivot's file-hash cache maps a file to its content hash so an unchanged file is
not read again. A key must be cheap because every warm lookup builds one. It
must also remain correct when a symlink is later pointed elsewhere.

## Solution

```python
def _make_key_file_hash(path: pathlib.Path) -> bytes:
    return _HASH_PREFIX + os.fsencode(os.path.abspath(path))
```

| Key | Built from | Why |
|-----|------------|-----|
| `hash:` | `os.fsencode(os.path.abspath(path))` | Cheap, and keeps names that are not UTF-8 |

The hash key does not follow symlinks. Correctness rests on the entry's value, not the key:
it holds the `(change time, mtime_ns, size, device, inode)` of `path.stat()`, which follows
symlinks. A link pointed at another file on the same filesystem stats to another inode. A link pointed at
another filesystem can find a file with the same inode number, size and mtime_ns (two tmpfs
mounts, fresh images, block-level clones), so the device is part of the entry too: either way
the entry no longer matches and the file is read again. Two links to one file hold two
entries and the file is read once for each, which costs less than resolving every lookup.

The change time catches a rewrite that puts mtime back. A new hard link changes it too: every
hardlink checkout, and every replica that hard-links pivot's files, would invalidate the entries
of every file it links. So the entry of a read-only file with two or more links, which a linked
output is, holds 0 in its place (`cache.file_hash_fields`).

Earlier keys called `path.resolve()`. That cost more per warm lookup (16.2 µs) than reading
and hashing a small file cold (8.8 µs), measured on main, and
`str(...).encode()` failed on a file name that is not UTF-8. Moving to the lexical key re-keys
every path that passes through a symlink, so after an upgrade each such file is read once
more, until a command that writes the workspace records it.

## Replicas: finding an entry by the file's identity

A replica of a project made outside pivot holds the original's state database: a typical replica
hard-links pivot's read-only outputs and copies the rest, `<state dir>/state.lmdb` included, and
`cp -al` hard-links even the database, so the two share it. Its `hash:` keys name the
original's paths. The replica's hard-linked outputs are the very inodes those entries
describe, yet a lookup by the replica's path misses, so on a 180,000-file replica every
`pivot status` read every output again.

Every write of a `hash:` entry also writes `inode:<st_dev><st_ino>` → that entry's key, and a
lookup that misses by path follows it. The other path's entry is served only when it matches
the file's stat (the five fields above) and that path, stat'ed now, still names the
same device and inode with the same change time: then a lookup at that path would serve the
same hash, and both paths name one inode, so the identity lookup is never weaker than a path
lookup at the recorded path. The second check is what keeps a reused inode number from being
served: a copy that keeps mtimes (`cp -a`, `rsync -a`, `shutil.copy2`) can give a new file the
number, size and mtime of a deleted one, but the deleted file's path names nothing any more.
The entry of a hard-linked output holds no change time; check (2) reads both change times at
lookup time instead.

The argument needs one device and inode number to name one live file. Some filesystems break
that: mergerfs with `inodecalc=passthrough` reports each branch's inode number under one
device, and other FUSE, network and union filesystems make inode numbers up. The change time
cannot tell two such files apart: one command that changes both (`touch -d @T a b`,
`chmod -R`) gives them one change time to the nanosecond, and with it one size and mtime: on
mergerfs that let `pivot repro` keep a stale output. So the identity lookup runs only where
`storage.mounts` says a device keeps live identities unique: ext2, ext3, ext4, xfs, btrfs, f2fs
and zfs, or tmpfs only with the `inode64` super option. A btrfs subvolume's own device counts as
btrfs. Any other filesystem, and macOS, which has no mountinfo, gets the path lookup only: it
loses the replica speedup, never correctness. The `.pvt` walk memo uses the same helper.

`pivot status`, every explanation, `pivot diff` and `pivot plots diff` read their selected
database, then save what they had to hash with `state.save_file_hashes`, best-effort. The tracked
file pass of status may create its selected database; explanation, diff and plots diff do not.
A `--no-commit` run saves the hashes its workers read the same way: a hash entry is a cache its
stat check validates, not part of the commit.

## Key Insight

A cache key only has to name the place a reader will look again; the value proves whether the
cached hash still applies. Put the validity check in the value (`stat` follows symlinks) and
keep the key lexical, so building it costs no system call.
