# Pivot storage

StateDB (LMDB), lock and listing files, the content-addressed cache, restores, output ownership
and `pivot gc`. Which module keeps each rule below, and the StateDB prefix table:
`docs/architecture/storage.md`. User-facing behaviour: `docs/concepts/caching.md`.

Test: `uv run pytest packages/pivot/tests/storage -n auto`.

## StateDB
- One LMDB environment per state directory (`state.py`). New state gets a key prefix constant in
  `state.py` and a row in the docs page's table, not a new database.
- Workers open StateDB read-only and return `DeferredWrites`; the coordinator applies them in one
  transaction (`StateDB.apply_deferred_writes`). Two exceptions: a worker records a `*.pvt` member
  in `nocommit:` before it writes the file (`ownership.record_members`); if that fails, the stage
  fails. A committed skip writes the stage's membership (`instance_of`) into its `nocommit:`
  records under the artifact locks it holds (`settle.record_membership`); if that fails, it is
  logged and the stage stays skipped.
- Writes go through `StateDB._write_transaction`: its flock on `pivot-write.lock` only adds a
  timeout (`PivotDBWriteTimeoutError`); LMDB serializes the writers.
- `hash:` keys are absolute paths and `inode:` keys are device and inode numbers (both describe one machine's
  files); the other keys hold artifact identities or project-relative paths. The `hash:` stat holds the
  ctime, except of a linked output (`cache._change_time_ns`): a hard link moves it.
- What a result's runs used without declaring it is no StateDB entry: it lies in the cache, one
  file per record (`used_records.py`), so it goes where the result goes and writers need no lock.

## File-hash write-back
- A command that reads or writes workspace files saves each file's hash: pass `pending=` to
  `cache.hash_file`/`hash_directory`, then `state.save_file_hashes` or `state.FileHashBatch`.
  A run's predictions (`--dry-run`, `--explain`) are the exception: they take the run's own path
  with its writes off (`writes=False`), and a hash save is one of those writes.
- Hash-cache saves are best-effort (`state.save_best_effort`, `StateDB.save_many_best_effort`):
  a failed save never fails the command.

## Locks, listings and `.pvt` files
- `StageLock.write` is the one writer of lock, listing and restart-proof files. Pass the cache to
  every `StageLock.read`: the run's read stores an older lock's inline listings there. A
  prediction's read passes `foresee` (`lock.ForeseenStores`): it writes nothing and keeps those
  listings in its walk's model of the cache (`cache.Published`), where its later reads find them.
- A new lock key that names cache objects joins `lock._LOCK_KEYS` and the roots of
  `lock.recorded_hashes` in the same change: gc refuses a record it cannot fully read.
- `cache.hash_directory` leaves out members (`ignored`) for one reason only: a `pipeline.input`
  directory's `.pivotignore` rule (`WorkspaceStore.hash_artifact`). In a prediction it hashes the
  directory as the run's earlier writes inside it leave it (`state_dir.View.writes_inside`): its walk
  reads nothing at or below an entry a write lands at, and the writes then apply to the listing,
  the shallower first (`restore_record.written_listing`). Outputs, tracked data and restores
  otherwise hash every regular file and every link to a cache object (a file left out is lost on
  restore), and raise where an entry's type cannot be read; no restore reads an `=inputs` listing.
- `ignore.py` and `wildmatch.py` are a port of git's matcher; keep them a port (a regex backtracks
  where `dowild` aborts). `packages/pivot/tests/storage/test_input_ignore_matches_git.py` compares
  them with git.
- `track.discover_pvt_files` finds every `.pvt` that `os.walk` finds: never prune it by directory
  name or stage output. Another stage's `*.pvt` members are decided from its recorded lock or its
  `--no-commit` record (`member_skip.own_member_skip`), never by importing its `pipeline.py`.

## Output ownership
- Pivot replaces only what it owns: a tracked or imported file and its `.pvt` are the user's,
  also inside a stage output.
- Every path that removes or replaces an output calls `ownership.refuse_output_replacements` (or
  `find_output_overlaps`) before it removes anything. Add the call to each new such path. Stage
  writes use `WorkspaceStore.refuse_output_replacements` and `WorkspaceStore.prepare_output`.
- `ownership.stage_members` is the one rule for whether a `*.pvt` in an output is the stage's.
- Keep the common case (no `.pvt` near an output) at one `lstat` per path the check looks at.

## Cache objects and restores
- Publish file objects with `cache.publish_cache_object`. A published object never changes, mode
  included.
- Copy a file you hashed into the cache with `cache.copy_to_cache(verify=True)`: it may have been
  written since its hash.
- A tree member may be a hard link of its cache object (`cache._place_tree_member`): never chmod
  or write one in place; replace it (`cache._replace_tree_member`).
- Make each temporary entry in a prefix directory with `cache.staged_cache_file` or `_staging_in`
  (`.pivot_tmp_*`, under a shared flock on `.pivot_cache.lock`). Never judge one abandoned by
  host and pid: a process in another PID namespace or on another host looks dead.
- Never delete a lock file in the cache or in `<state dir>/locks/`: a waiter can hold the old
  inode while a new opener locks a new one.
- A cache shared across hosts needs flock coherent across them. With host-local locks, one host's
  sweep can remove another host's live temporary entry, or files of a tree being built. Where
  flock is refused, staging goes on without the shared lock (a host whose locks work can still
  sweep those entries), and that process neither sweeps nor repairs a tree. So a tree is marked
  only once it is checked, and only a commit repairs one.

## Cache lock order (the naming-lock protocol)
```
gc:     gc.lock EX → prefix .pivot_cache.lock EX (one at a time, to list) → naming.turnstile EX → naming.lock EX
writer: naming.turnstile SH → naming.lock SH → turnstile UN → prefix .pivot_cache.lock SH (only to re-publish)
```
- Take them in no other order. Writers never take `gc.lock`; gc takes no prefix lock while it
  holds `naming.lock`.
- A naming unit (`naming.naming_unit`) covers only the naming step: from the last existence check
  of each object to the record that names it. Hash, publish and download before it; never run a
  stage inside one. Get the lock paths from `naming.naming_lock_paths(<cache root as configured>)`.
- Every unit registers its project; a restore that links objects outside a unit registers first.
- Between publish and record, gc keeps every object whose `st_ctime` is inside the grace period
  (`--grace-hours`) and every object a directory entry outside the cache hardlinks. A link held
  by a tree the collection would remove keeps no object: `gc.build_plan` subtracts the links that
  members of the trees it would remove hold. A link or an unlink restarts the grace (`st_ctime`),
  and `gc.execute_plan` keeps an object whose `st_ctime_ns` or `st_nlink` moved since the plan.
- gc refuses, writers proceed. Where flock is refused, `gc.collection_lock` refuses the collection,
  so writers run unlocked. Change both sides together.
- Writers refuse when they cannot open `naming.turnstile` or `naming.lock`, except on `EROFS`.
