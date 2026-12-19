---
tags: [python, lmdb, database, architecture]
category: design
module: storage
symptoms: ["state scattered across files", "inconsistent state updates", "complex state management"]
---

# LMDB for All State: Extend StateDB with Prefixes

## Correction — 2026-12-11

Output and dependency generations have been removed. `pivot.skip.decide` now
compares the lock, then an eligible local row, then a requested remote row only
when no local row is filed. The lesson remains: keep related state in one LMDB
environment so updates across prefixes can commit atomically. The current
[prefix table](../architecture/storage.md#statedb-key-prefixes) lists its state.

## Problem

A build system tracks file hashes, run history, run-cache entries, remote indexes
and uncommitted output records. The naive approach creates separate storage for each:

```python
# Scattered state - each concern in a separate file/database
hash_cache = HashCache("hashes.db")
run_history = RunHistoryDB("runs.db")
```

This causes problems:

1. **Non-atomic updates** - After a stage runs, its file hashes, run-cache entry and uncommitted output records must agree. A crash between separate writes can leave inconsistent state.

2. **Complex cleanup** - Garbage collection must coordinate across multiple stores to avoid dangling references.

3. **Multiple file handles** - Each database needs its own connection management, increasing resource usage and complexity.

4. **Testing burden** - Tests must mock or manage multiple storage backends.

## Solution

Use a single LMDB database with key prefixes to namespace different data types:

```python
# Key prefixes for different entry types
_HASH_PREFIX = b"hash:"      # File hash entries
_INODE_PREFIX = b"inode:"    # (st_dev, st_ino) -> hash key hint
_REMOTE_PREFIX = b"remote:"  # Remote index entries
_RUN_PREFIX = b"run:"        # Run history entries
_RUNCACHE_PREFIX = b"runcache:"  # Run cache for skip detection
_FP_PREFIX = b"fp:"          # AST fingerprint cache
```

Each data type gets methods that use the appropriate prefix:

```python
def _make_key_file_hash(path: pathlib.Path) -> bytes:
    return _HASH_PREFIX + os.fsencode(os.path.abspath(path))


def _make_key_file_identity(dev: int, inode: int) -> bytes:
    return _INODE_PREFIX + struct.pack(">QQ", dev, inode)

```

Every `hash:` write updates its `inode:` hint in the same transaction. A path lookup that misses
may follow the hint only when shared `storage.mounts` says the device keeps live identities
unique (tmpfs needs `inode64`); it serves the other path's entry only after the entry matches the
file's stat and that path still names the same device and inode with the same change time. The
hint therefore saves a hard-linked replica from reading its outputs without making a stale path
entry authoritative.

Atomic multi-type updates happen in one transaction:
`StateDB.apply_deferred_writes(stage_name, deferred)` saves the file-hash entries,
run-cache entry, remote index entries and uncommitted result that the deferred
record supplies. Workers return these records to the coordinator; coordinator
settles also return them for skips and restores. No deferred record contains
output increments or dependency generation maps.

Prefix-scoped iteration enables efficient cleanup and queries. Start a cursor
with `cursor.set_range(prefix)`, consume matching keys inside the transaction,
and stop at the first key that no longer starts with that prefix. Materialize
results before closing the transaction; do not return its cursor or generator.


## Key Insight

LMDB's sorted key-value model makes prefix namespacing efficient: `cursor.set_range(prefix)` jumps directly to the first matching key, and iteration stops when keys no longer match the prefix. This gives you the benefits of separate logical databases (isolation, scoped queries) with the benefits of a single physical database (atomic cross-namespace transactions, single file handle, unified backup).

When adding new state types to a system, prefer extending an existing key-value store with a new prefix over creating a new database. The consistency guarantees of atomic transactions across all state types outweigh the apparent cleanliness of separate storage.
