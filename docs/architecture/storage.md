# Storage

`pivot.storage` keeps Pivot's state: StateDB, the per-stage lock and listing files, the
content-addressed cache, restores, the output-ownership checks and `pivot gc`. This page maps each
rule that spans modules to the code that keeps it. The short list of rules a change must keep is
`packages/pivot/src/pivot/storage/AGENTS.md`. What users see is in
[Caching & Skip Detection](../concepts/caching.md), [Outputs](../concepts/outputs.md) and
[Dependencies](../concepts/dependencies.md); a rule inside one function is in its docstring.

## StateDB key prefixes

StateDB (`storage/state.py`) is one LMDB environment per state directory,
`<state dir>/state.lmdb`, with a 10 GiB virtual map (`_MAP_SIZE`). Keys and values are bytes.
Each kind of entry has a prefix constant at the top of `state.py`:

| Prefix | Key → value |
|--------|-------------|
| `hash:` | the absolute path as given (`os.fsencode(os.path.abspath(path))`) → `(change time, mtime_ns, size, dev, inode)` from a `stat()` that follows symlinks (`cache.file_hash_fields`; the change time is 0 for a read-only file with two or more links, which a linked output is), each as 16 hex digits, and the content hash. An earlier Pivot in the same project decodes the entry's end as ASCII, so binary fields would make it fail there |
| `inode:` | `(st_dev, st_ino)` → the `hash:` key of one path with that identity; served only after the stat and the recorded path's device, inode and change time match |
| `runcache:` | `stage:input_hash` → the run's output hashes (`run_history.RunCacheEntry`), filed under the run's ID (`pivot commit`: a new ID of no recorded run; a row restored from the remote's run cache: `__remote__`) |
| `run:` | run id → run history manifest; `StateDB.prune_runs` keeps the newest `core.run_history_retention` runs, and the `runcache:` rows `run_history.run_cache_keeps` keeps: a row no run filed (`__` prefix), a kept run's, or one whose ID carries a time no older than the oldest kept run's |
| `sm:` | fingerprint manifest cache (stage manifests and source maps); best-effort, never needed for correctness |
| `fp:` | AST fingerprint and hash cache |
| `lockform:` | stage → its lock file as JSON, behind a version, a digest of the file's bytes and one of the JSON (`storage/lock_forms.py`): a read of a lock with exactly those bytes takes it in place of YAML; any other row reads as none. Written when a command ends, where the database is there, for each lock that it read as YAML. None are written by a worker, `verify`, `status` without `--remote`, and the dry runs of `repro` and `run`. The row of a stage that is gone stays. Best-effort, never needed for correctness |
| `remote:` | `remote_name:hash` → present when `pivot push` found the object on the remote or sent it there, `pivot status --remote` found it there, or `pivot pull`, `pivot fetch`, `pivot commit`, a run's read or a restore from a remote run-cache row downloaded it from there. Plain `status` and `repro` read it as a hint (`reads.unavailable`); `pivot push` and `pivot status --remote` decide by the remote's own answer, not by this entry, and drop the entry of each object they find the remote lacks |
| `remote_url:` | remote name → the URL its `remote:` entries were recorded for |
| `nocommit:` | stage → `types.NoCommitRecord`: what the stage's outputs hold that no lock records yet |

A file-hash key costs no system call to build; the stat in its value decides whether the cached
hash still applies, so a link re-pointed at another file no longer matches.
StateDB holds no output or dependency generation state. An old lock's `dep_generations` key is
ignored, with no migration; run-cache keys do not depend on it.

A `nocommit:` record holds a `--no-commit` run's code manifest, the inputs it read (dependency
hashes and params), its output hashes and paths, each single file's executable bit among its
inputs and outputs (`dep_isexec`, `output_isexec`), and its `reads`, for `pivot commit`, and the
`*.pvt` members Pivot wrote (`pvt_members`). An instance's record also names its mapped stage
(`instance_of`); [instance cleanup](../concepts/outputs.md#one-stage-per-file-pipelinemap) uses
that membership, never the name alone. Each writer replaces only its own keys, in one write
transaction; a run replaces all of its keys, so an earlier run's `reads` or `instance_of` never
stays beside a later run's outputs. A committed run that skips a stage gives each of its records
the `instance_of` it gives the lock (`settle.record_membership`), changing no other key. A
`--no-commit` run of an older Pivot replaces only the keys it knows, so after switching versions,
run the stage again with this Pivot before `pivot commit`; a record with no bit maps is an older
Pivot's, and `pivot commit` refuses its stage. The reader validates each key on its
own and drops only a malformed one. A written lock (`DeferredWrites.clear_no_commit_record`) or
removal of the instance removes the record.

A `runcache:` row's run id names the run that filed it, and pruning run history drops the rows
`run_history.run_cache_keeps` does not keep (`StateDB.prune_run_cache`). A run id that starts
with `__` names no run and is never pruned: `__remote__` (`run_history.REMOTE_RUN_ID`) marks a
row read from the remote, filed by a restore under `pivot repro --remote-run-cache` (also with
`--no-commit`) or by `pivot pull --remote-run-cache`, so the row outlives the history retention,
and `pivot gc` keeps the objects it names (`gc._run_cache_keys`). The remote's own rows
(`<prefix>ac/<stage>/<run key>.json`) are in
[Remote Storage](../guides/remote-storage.md#sharing-run-cache-rows).

A write waits for `StateDB._write_transaction` up to the StateDB's `write_timeout` (30 s by
default); a best-effort hash-cache save waits `_WRITE_BACK_TIMEOUT` (2 s). The worker/coordinator
split is described in [Execution Model](execution.md#statedb-architecture).

`StateDB.save_ast_hash_many` and `StateDB.put_raw_many` accept iterable rows. An empty sized
input returns before opening a transaction. Lazy rows are consumed only inside the write
transaction, after writer exclusion, so a caller can snapshot its queue in commit order.

## File-hash write-back

Every command that hashes, commits or restores a workspace file saves its hash, so the next
`pivot status --explain` or `pivot verify` reads no file (the commands are listed in
[File Change Detection](../concepts/caching.md#file-change-detection)).

- A caller collects entries with `pending=` (`cache.hash_file`, `cache.hash_directory`) or
  `recorded=` (`cache.restore_from_cache`) and saves them with `state.save_file_hashes` or
  `state.FileHashBatch`, which writes once per state directory. A stage output's entry goes to
  the StateDB of the output stage's state directory; any other path's to the configured one.
- A worker returns its entries in `DeferredWrites.file_hash_entries`
  (`cache.deferred_file_hash_entries`). In a normal run they share the run's transaction with
  its run-cache entry and other deferred records; under `--no-commit` hashes are saved best-effort.
- An entry holds a stat that is known to be of the bytes the hash came from: one taken before the
  read, by a file clock that has moved on since the file's last change (`cache.outlast_change`),
  from the file that was then read, which no process had open for writing as the read began, as
  far as Linux can tell (`cache._hash_contents`, `cache._has_writer`); one taken once a rename
  put a restored file in place, whose mtime `cache.predate` set back by 1 ns
  (`cache.stat_in_place`); or, for an output a stage just committed, that of the cache object
  itself (`cache.known_file_hashes`).
- Every `hash:` write also writes the `inode:` entries, after the hash entries. Which filesystems
  the identity index trusts is decided in `storage/mounts.py`, from `/proc/self/mountinfo`. A
  process reads that table once (`mounts.read_mounts`), not once per StateDB, and again only
  after its watch on the table (`mounts.mount_generation`) reports a mount or an unmount. A
  superblock reconfiguration through `fsconfig(2)` (`FSCONFIG_CMD_RECONFIGURE`) is not a mount
  event, so the process's table can miss it; the one input it can change is tmpfs `inode64`.
- The `hash:` cache holds one content hash per file, shared by filtered and whole directory
  walks; no directory hash is cached by path.

## Directory inputs and `.pivotignore`

- `WorkspaceStore.hash_artifact` passes `ignored` to `cache.hash_directory` for a
  `pipeline.input` directory, and nothing else does.
- A directory input's committed listing (`listing.input_listing_path`) holds only the members its
  hash counts; `listing.parse` refuses any other listing for that hash. Only `cli/verify.py`, the
  engine's git-ignored warning and `status.py`'s orphaned-listing report read it. A restore takes
  members from an output's listing, a `.pvt.listing` or the cache object at the recorded hash.
- The listing object of a filtered hash is written only to the cache of the machine that ran the
  stage (`StageLock.write`), and only an untargeted `pivot push` sends it. So for a directory
  input held by tracked data, `verify --allow-missing` asks for what restores that data
  (`verify._tracked_input_objects`), never that object.
- An input hash taken from a record (a tracked directory's `.pvt`, in explain's `--allow-missing`
  fallback) goes through `WorkspaceStore.recorded_input_hash`, which filters the whole listing
  with `cache.filter_listing`. When that listing is missing, the `.pvt`'s whole hash stands.
- A dependency on a stage's directory output is the producer's whole output hash, from its
  decided result in the run or the prediction (`decision_inputs.Producers`).
- `push`, `fetch` and `pull` of a target transfer one set, `sync.get_target_hashes`: what
  `pivot checkout` of the target restores, the objects its lock lists under `reads`, and a mapped
  stage instance's producer listing.
- `ignore.py` ports git 2.52's `add_patterns_from_buffer`, `match_basename`, `match_pathname` and
  `dowild`. `packages/pivot/tests/storage/test_input_ignore_matches_git.py` compares the filtered
  walk, `filter_listing` and `check_ignore` with `git ls-files` on generated trees (set
  `PIVOT_IGNORE_GIT_CASES` for more cases).

## `.pvt` discovery

`track.discover_pvt_files` walks the whole project as `os.walk` does and considers every `.pvt`
candidate. A candidate whose own sidecar name (`<name>.pvt`) exists as a directory entry is data;
discovery reads the remaining file candidates as tracking metadata. The repro/run pre-flight
(`executor/core.py` `verify_tracked_files` with `writes`) records a memo: for each directory that
changed at least 2 s before the walk, its subdirectory and `.pvt` names under its stamp
(`st_dev`, `st_ino`, `st_mtime_ns`, `st_ctime_ns`). A later walk still stats each directory and
lists only those whose stamp changed, or changed in the last 2 s. A stamp whose mtime and ctime
are both whole seconds, or whose time does not fit signed 64-bit nanoseconds, is never trusted.
The memo is used only where `storage/mounts.py` allows it: ext2/3/4, XFS, Btrfs, F2FS, ZFS, and
tmpfs mounted with `inode64`.

- Only the pre-flight writes the memo, through its descriptor under an `flock`, emptying it
  first: a walk that reads it meanwhile sees a prefix, which never parses. Every other caller only
  reads it; a memo that cannot be read means every directory is listed. It holds no `.pvt`
  content, and one recorded under another project root is not used.
- The memo is a file of the running account's own, `state.lmdb/pvt-memo-<uid>` in the state
  directory, mode 0600, because other accounts can read StateDB. A walk opens it without following
  a symlink and uses it only when an `fstat` shows a regular file on an allowed filesystem, owned
  by the running account, with no group or other bits and one link; otherwise it lists every
  directory and writes nothing. The next pre-flight replaces a memo its owner loosened; another
  account's file is never touched.
- A listing in which an entry's type could not be read is never recorded.

A `.pvt` inside a stage's directory output can be the stage's own data rather than a tracked
file. Every command that discovers `.pvt` files passes `member_skip.own_member_skip`. The
command's own stages decide from the registry; any other `.pvt` is decided from the locks other
stages left (`lock.recorded_directories`, cached per lock file by `state_dir.recorded_locks`) and
their `nocommit:` records (`ownership.read_stage_claims`). `pivot track` refuses a path whose
sidecar a stage no pipeline declares records as its member (`member_skip.orphaned_member`).
`remote/sync.py` applies the same rule to the one `.pvt` it reads by path
(`_get_file_hash_from_pvt`).

## Paths in both forms

A missing tracked path meets a stage's dependencies and outputs in both its forms, its absolute
normalized path and its resolved path (`os.path.realpath`), and `Path.parts` in a `pygtrie.Trie`
decides containment. `storage/path_forms.py` keeps the forms, the tries and the questions
(`enclosing`, `held`, `overlapping`). Its callers include `engine/graph.py`
(`_tracked_file_errors`), `ownership.tracked_output_refusal` and `workspace.Foreseen`; each
docstring says its order of forms and questions.

## The prediction's workspace view

`storage/workspace.py` keeps the workspace a check reads (`state_dir.View`): the disk for the run
(`disk.DISK`, in `storage/disk.py`, which the restore record reads the disk through as well), and
for a prediction the disk as the run's earlier writes leave it (`workspace.Foreseen`). That view
records each removal, restore and time set of the run (`workspace.Write`; a stage's share is
`workspace.Effects.writes`) in the run's order, and a later walk replays a stage's writes where
they landed (`Foreseen.apply`). Its restores are a record of their own,
`storage/restore_record.py` (`restore_record.Restores`), with the restored entries
(`restore_record.Restored`) and the listing rule. `storage/view_permissions.py` keeps disk
permission reads separate: the owner write bits earlier chmods set, their status and access
answers, and read-only mount checks.

- A read whose resolution meets nothing the record holds makes the run's own call on the disk
  (`os.stat`, `os.lstat`, `os.access`, `os.path.realpath`) for the path as given. Any other read
  resolves the path one entry at a time through the record (`resolution.resolution`, through
  `resolution.restored_resolution` where the record holds restores), which asks the restore
  record what stands at each component (`Restores.mode`) and where a restore's link leads
  (`Restores.link_target`).
- A restored entry is keyed where its directory resolves, then its name, with how its restore
  checks out each file (`restore_record.Checkout`: the mode, the cache object, the time a copy
  keeps). Each symlink its checkout writes is also keyed at its target, so a read through the
  link reaches the restore; where several restores link one cache object, removing one keeps the
  object keyed to the last one left (`Restores.forget`). A file restore whose path already is
  its checkout (`cache._already_checked_out`: a symlink resolving to the object, or the object's
  own inode) leaves the entry as it stands, and the view records nothing there
  (`Restored.unchanged`), so a read of the path finds the entry that stands, a link's own text
  included.
- A restored entry reads with the status its checkout leaves (`restore_record.Projected.status`):
  a hard link is its object's inode, and the cache object or whole tree a symlink names is the
  cache's own entry, both read on the disk; a copy is its own, writable by its owner (0o644 or
  0o755), with the time it keeps; its size comes from its record (`Restored.size`, or its
  listing entry), a symlink's is the length of the path it holds.
- One query lists a directory as the run's writes leave it, `View.entries`: its names in sorted
  name order, each with its type, from a restore's listing with the later restores inside it, less
  each entry a later removal deletes, or from the disk less the entries the writes remove, with
  those the restores inside it write; a directory a later restore below a removal, or below a
  restore whose listing lacks it, makes again on its way counts. The removal model, the ownership
  walk (`View.walk`), the lock listing and a child's records take their listings from it, and the
  run's removal walk lists in the same order (`dir_entries.scandir_entries`). An entry whose type
  the listing cannot read gives type 0 there: the lock listing leaves it out (`lock._listed_file`),
  the ownership walk takes it for a file (`ownership._walk_viewed`), the run's removal walk and
  the removal model unlink it (`removal._rmtree`, `removal._rmtree_problem`), and a child's
  records key it (`view_finder.overlay_records`). The artifact hash lists through
  `View.entries_strict` instead, which raises that type read's error, naming the entry, so the
  hash fails rather than leave out a member. The run's memo walk of tracked files
  (`track._list_directory`) lists the disk in the filesystem's own order
  (`disk.DISK.entries_unsorted`), the order `os.walk` meets entries in.
  `restore_record.written_listing` applies the writes inside a directory (`View.writes_inside`),
  the shallower first, to its listing before them (a restore's or the disk walk's) for the hash
  of a directory (`cache.hash_directory`, whose walk reads no entry a write replaces).
  A directory made on the way to a restored entry starts empty, then receives those writes
  once when its reader lists or hashes it.
- A time set (`Foreseen.set_times`, `os.utime`) lands on the inode the path resolves to, so it
  holds for each name of that inode, a hard link a later restore makes included, and for a copy
  a later restore makes of it; on an entry only the record holds, until a later removal or
  restore there.
- A read that resolves through the record and does not reach its path raises the kernel's lookup
  error (`Resolution.looked`: `ENOTDIR` past a file, `ENOENT` at a missing or removed entry), not
  the error an open that makes the entry meets (`Resolution.made`, `View.resolve_problem`). A file
  no restore leaves is read through the view (`View.unrestored_bytes`). An entry only the record
  holds reports the device of the nearest directory above it that the disk can stat.

## Lock and listing files

- A lock records a directory as `{listing, size, nfiles}` on disk, not under `hash`, which a
  released pivot reads as one file; `types.StorageLockData` holds the listing's hash under `hash`
  (`lock._from_document`, `lock._to_document`). A lock that records a directory keeps every entry
  under `records` and leaves `deps` and `outs` empty (`lock._shaped`), so a released pivot reads
  it as recording nothing. Run-cache keys hold `run_history._DIRECTORY_RECORD` for the same
  reason.
- A single file's lock entry, `.pvt`, run-cache output entry and `nocommit:` bit maps hold its
  executable bit, `isexec` (`stat.S_IXUSR` of the stat `cache.hash_file` takes; a directory's
  listing holds each file's). A lock entry of a file with no `isexec` marks a lock an older Pivot
  wrote: `lock.SCHEMA_VERSION` stays 3, the entry reads as `isexec: None`, and `skip.check_stage`
  calls the stage changed with the reason `Lock written before Pivot recorded executable bits`
  when no other reason applies. A `.pvt` with no `isexec` reads as `false`. Every run key holds
  each file dependency's bit and a marker of this key format (`run_history.stage_run_key`), so
  no local entry or remote row an older Pivot wrote is read.
- A lock whose `schema_version` is below `lock.SCHEMA_VERSION` is read as it is, with one warning
  per process; a newer pivot's lock reads as missing.
- A restart proof (`lock.restart_proof_path`) beside a lock an older pivot wrote means that pivot
  may have restarted an incremental output. One rule, `skip.restart_refusal`, refuses such a stage
  unless forced: `skip.decide` gives it `cannot_run`, and a run refuses it before it starts any
  stage (`incremental_checks.incremental_refusal`). Both read the proofs beside the stage's current
  lock through `lock.current_lock_restart_reason`.
- Directory listings stay beside the stage's current lock during a `core.state_dir` move.
  Transfer object discovery, including run-cache row pushes, passes the `StageLock` that read
  the lock to `remote.blobs.output_blobs`. If its listing is missing, a listing in the other
  state directory is used only when its bytes match the recorded hash; otherwise the cache's
  copy is read. Explain and mapped expansion locate the current lock with
  `lock.current_stages_dir`.
- A worker that commits execution, or a coordinator settle that commits a local/remote row
  restore, returns `lock_written=True`. The coordinator records that lock as current before
  mapped expansion or completion push, until pushes finish. `--no-commit` returns no such flag.
- Every listing read follows `listing._resolve`: a committed listing is taken only when it hashes
  to the recorded hash and equals the cache's copy, if there is one. `listing.OnStale` chooses
  what a stale one does: `REFUSE` for `pivot verify`, `QUIET` for a stage the command does not run.
  Where a cache was read and could not give the listing, the refusal is
  `ListingUnavailableError` (its docstring says where), which a restore under
  `repro --all --keep-going` tolerates (`executor/tracked_restore.py`). Every other refusal is a
  `CorruptListingError` of its own kind: `ListingCollisionError` when the committed listing and
  the cache's copy both hash to the record and differ, `CachedListingHashError` when the cache's
  copy does not hash to the hash it is stored under, `ListingRecordMismatchError` when the bytes
  hash to the record but do not decode or do not hold its file count and size (`listing.parse`),
  and a plain `CorruptListingError` when a committed listing is refused with no cache or at once
  (`REFUSE`). A prefix directory of the cache that cannot be searched raises its `OSError`. A
  prediction passes `listing.read` its view of the cache as the run's downloads leave it
  (`cache.Published`): where neither cache holds the listing's object, a listing an earlier row's
  read downloaded stands in for it, past a missing or a refused committed listing, with the
  run's warning for a stale one.

### Objects read by hash

A lock lists the objects its run read with `pivot.read_by_hash` (`pivot/reads.py`) under a
top-level `reads` key, as do the run-cache entry (`RunCacheEntry.reads`) and the `nocommit:`
record.

- `skip.decide` obtains read availability through `decision_inputs.Observer.unavailable_reads`
  (`reads.lock_unavailable`) before comparing a non-forced, non-waiting stage's lock.
  `--allow-missing` does not bypass it. The check sends no remote request: a locally absent
  object counts as on the default remote only when `remote:` records it for that remote's
  current URL.
- A run that fetched an object returns it in `DeferredWrites.remote_hashes`
  (`reads.Recording.fetched`), applied in the run's transaction.
- When unavailable reads alone make the lock stale and a remote may hold them,
  `check_stage` records `Recovery.PULL_READS`. `decide` keeps that recovery only when the
  output check also permits recovery. Status can then suggest `pivot pull`.
- `verify --allow-missing` retains the shared decision and separately batches
  `remote.bulk_exists` for missing outputs, inputs and read objects, even indexed read objects.
- A read names nothing until a lock does, so each commit fetches again any read object the cache
  lost (`reads.fetch_missing`) and, inside its naming unit, refuses to write a lock naming one that
  is still missing (`reads.require_cached`).

## Output ownership

Pivot never removes a tracked file, an import or a `.pvt` sidecar to replace a stage output. The
user-facing rules and their limits are under [`pivot track`](../cli/index.md#pivot-track).

- Checked before anything is removed: a stage write (a stage with several outputs checks them all
  first, `worker._write_outputs_with_store` → `WorkspaceStore.refuse_output_replacements`; then
  `WorkspaceStore.prepare_output` checks each one just before clearing it), lock-output and
  run-cache restores (`WorkspaceStore.restore_from_cache`), commits (`WorkspaceStore.prepare_commit`
  and `finish_commit`), an incremental output's restore, `checkout`, `pull` and `get --force`.
- A stage write writes each output beside its path first (`worker._staging_path`) and replaces an
  old output only after every writer of the stage has succeeded, so a writer that raises or writes
  nothing leaves every output as it was (`worker._write_outputs_with_store`). It then clears each
  old output with `cache.remove_output_checked`, which renames a directory aside, checks it there
  (`ownership.swap_refusal`) and puts it back when the check refuses, and runs
  `WorkspaceStore.refuse_output_replacement_at_write` before it renames the staged output into
  place (`worker._place_output`). A symlink-mode commit checks a directory output the same way
  through `cache.store_hashed_output`.
- A forced restore makes one decision, `ownership.forced_restore_refusal`, over targets built once
  (`_checkout_restore._restore_targets`, `restore._restore_targets`), and checks each target three
  times: with every target before any changes, under its restore lock before its replacement is
  built (`_checkout_restore._restore_path_locked`, `restore._replace_checked`), and at its swap
  (`ownership.swap_refusal`, passed to `cache.restore_from_cache` as `before_swap`).
- A swap's backup cleanup (`cache._remove_backup_left`) catches only `OutputOwnershipError`, so
  every swap check raises that error itself (`ownership.refuse_swap`).
- A stage's own `*.pvt` members: `ownership.stage_members` decides from the lock, the hash a
  restore writes, what this run writes and the `nocommit:` record, read once per command
  (`ownership.StageClaims`). A run records the members its staged outputs hold
  (`worker._record_staged_members`, through `ownership.record_members`, which writes
  `StateDB.add_no_commit_pvt_members` from the worker and raises `MemberRecordError` when it
  cannot) before it renames any staged output into place. A restore records the members of a
  hash the lock does not record (`ownership.record_restored`).

## Cache objects

- Every file object is published by `cache.publish_cache_object` and every temporary entry made
  by `cache.staged_cache_file` or `cache._staging_in`; the sweep of `.pivot_tmp_*` entries runs at
  most once per `_CACHE_SWEEP_INTERVAL` per prefix directory, and sets the prefix lock's time to
  now. A prediction of a staging (`cache.staging_problem`) tries the run's own exclusive lock
  (`artifact_lock.exclusive_try`, through `cache._sweep_lock_free`) on the inode the lock's open
  lands on (`Foreseen.landing`: the lock itself where the run's writes leave its way untouched, a
  hard link's object, the cache entry a restored symlink names). A refusal skips the sweep, as NFS
  refuses one on a file open read-only, and so does another process's lock where the writes leave
  the lock untouched (`Foreseen.untouched`). Where no lock stands, or the open ends at an entry
  only the record holds, it reads only the filesystem's `flock()` refusal
  (`artifact_lock.flock_refused`). It records the sweep's removals and the time it sets on the
  lock, where this user owns the lock's inode or may write it: on what the lock's open reached
  before the sweep (`Foreseen.time_set`, then `Foreseen.set_times`), as the run's `os.utime` of
  the descriptor it opened lands even where the sweep removes the entry the lock links to, so a
  later staging in that prefix finds the lock fresh.
- An object is looked up with `cache.resolve_cache_object_path`, or `cache.has_cache_object` where
  the path is not needed. Both take one that `written_since.look` calls unwritten without a read:
  nobody may write it, and its modification time is earlier than its creation (`statx`). Any other
  is hashed (`cache._holds`), and one with other bytes than its key is absent to every reader and
  is replaced by the next store or download (`cache.is_damaged_object`). A copy has its source's
  modification time, 1 ns less where the source was written in the same clock tick
  (`cache.predate`), so it counts as unwritten; a download and a listing get such a time from
  `written_since.sign`. A reader that hashes the bytes itself takes the file as it is
  (`any_bytes`) and refuses wrong ones in its own words: each read of a directory listing, and
  `reads.py`. A workspace file with an object's inode has its bytes only where the object is so
  found.
- `cache._place_tree_member` places each file of a whole-directory tree, in a publish and in a
  repair: a hard link of the object when the object's executable bit is the one the listing
  records, else a private copy of it with mode 0o555 or 0o444. A link error in
  `cache._TREE_MEMBER_COPY_ERRNO` makes a copy too:
  a filesystem without hard links, or another user's object where the kernel protects hard links
  (`_NO_HARDLINK_ERRNO`), a tree on another filesystem than the object (`EXDEV`), or an object at
  its filesystem's link limit (`EMLINK`). An object that is absent, or gone at its read, its link
  or its copy, makes a copy of the source: the output's file in a publish, the member itself in
  the executable-bit repair. The file repair (`_repair_tree_dir_files`) has no source: an object
  gone at its link fails the commit with `FileNotFoundError` naming the object. A publish passes
  the member's listed hash (`expected_hash`), and an object whose bytes differ from it (changed
  outside Pivot) is not used: the member is a copy of the output's file. A repair does not check,
  so a repair over such an object fails its tree's hash check, and the commit says to remove
  the tree and its `.content-checked` marker, which removing the tree leaves. Any other link
  error is raised, `EACCES` included, and so is anything but a regular file at the object's path
  (`CacheError`). It never changes the object, nor the mode of a name it linked: that name is the
  object.
- `cache._publish_tree` (from `_store_directory` and `publish_hashed_output`) builds a tree under
  a temporary name beside it and renames it into place. Each directory below the root takes the
  mode of the output's directory at its relpath, and the root is 0o555. A FIFO, a socket or a
  device in the output fails the publish (`cache._refuse_unstored_special_files`).
- Only a commit repairs a tree (`cache._ensure_tree_complete(repair=True)`):
  `_repair_tree_dir_isexec` replaces each member whose executable bit is not the listing's,
  `_repair_tree_dir_layout` removes unlisted entries and makes missing empty directories, and
  `_repair_tree_dir_files` places each missing or wrong file from its object, or changes nothing
  when one of those objects is absent. A repaired member is placed under a temporary name and
  renamed over the old one (`_replace_tree_member`). A repair gives the owner write only on
  directories, and puts their modes back; it never changes a member in place, since a member may
  be its object.
- A whole-directory tree (`cache.tree_path`) is used unchecked only when its `.content-checked`
  marker holds the listing's bytes. Restores and `cache.missing_cache_objects` check it with
  `repair=False`; only the commit path repairs (`cache._ensure_tree_complete`).
- A directory restore starts from that tree only where it links the tree whole
  (`cache.restore_tree`: SYMLINK first, and links into the cache allowed or no COPY among the
  modes); `cache.missing_cache_objects`, which `pivot get` and `checkout --force` ask, reads the
  same rule, so where links are refused and COPY is among the modes it looks up each object of
  the restore's list (`cache.restore_objects`), as the restore that copies it does.
- A listing is also a cache object, at the directory's hash (`listing.store_object`).
- What the runs that made a result used without declaring it (`types.UndeclaredUse`, with
  `core.watch_undeclared`) is kept in the cache, not in StateDB (`storage/used_records.py`), so it
  goes where the result goes: one JSON file per record at `used/<key[:2]>/<key[2:]>/<name>.json`,
  beside the object store (beside the store that `files/` leads to, where it is a link). The key is
  `used_records.result_key`, and the name a digest of all that the record says, its time (`made`)
  included. So no file is ever written over, and writers need no lock. A write keeps the five
  newest records of a result (`used_records.KEPT`), and of those that differ in their time alone
  the newest. A file of another `_VERSION`, or one that does not parse, is no record. One that
  cannot be read makes the answer "not known"; a run that cannot write its record logs a warning; a
  push or a pull fails on either. The coordinator keeps a run's record once its lock is written,
  with the setting on (`engine._keep_used`, `undeclared.Asker.keep`); a run with the setting off
  keeps none and leaves the others as they are. Of a run nobody could watch, and for
  `pivot commit`, `Asker.keep` keeps one only where the result has records already: the questions
  of the newest, answered as things are now, and `unheard` saying nobody watched.
  `gc.collect_used_records` removes records under the naming lock
  ([`pivot gc`](../concepts/caching.md#pivot-gc)); `remote/used.py` keeps them on the remote.

## The naming lock and the register

[What Keeps a Cache Object Alive](../concepts/caching.md#what-keeps-a-cache-object-alive)
describes the protocol and the register as users see them. The writer side is
`storage/naming.py`; the collector, `storage/gc.py`, imports it. Writers import only `naming`, so
a worker never pays to import the collector.

- Naming-unit sites (`naming.naming_unit`): `executor/worker.py` (execution commit),
  `executor/settle.py` (row restore), `executor/commit.py`, `cli/track.py`,
  `storage/restore.py` (restore from a revision) and
  `naming.register_use`. `WorkspaceStore.prepare_commit` hashes and publishes before the unit
  (`cache.publish_hashed_output`); `WorkspaceStore.finish_commit` re-checks and links inside it.
- A commit and `pivot track` read a file twice, to hash it and to copy it into the cache, so each
  copy is made with `cache.copy_to_cache(verify=True)`. Where it is certain that nothing wrote to
  the file from before its hash until after its copy (`cache._is_unwritten_since`), the copy is
  published unread; any other copy is hashed first, and one that does not hash to its key is
  refused (`CacheError`), never published.
- The register and the lock files belong to the object store: `naming.store_layout` and
  `naming.register_root` find them, and writers refuse an `unshared` layout
  (`naming.unshared_store_problem`) as `gc.resolve_scopes` does.
- `Engine._orchestrate_execution` registers the project (`naming.register_use`) before any stage
  runs, so a project is in the register while its stages run. A restore that links objects
  outside a unit registers first, in the cache it restores from: `config.register_cache_use` for
  `checkout` and `pull`, `restore_outputs_to_hashes(register=…)` for a skipped stage, and
  `verify_tracked_files` for `--checkout-missing`. A restore inside a unit registers nothing more:
  a nested unit could wait on a collection that waits on the outer one.
- Where a registration write fails with `EROFS`, the process makes no link into that cache
  (`cache.refuse_links_from`); a restore copies instead, or refuses when copy is not a checkout
  mode (`cache.refuse_unregistered_link`).
- A naming unit and its registration run one code path (`naming._enter_unit`, `naming._register`),
  and each write on it goes through `naming._RegistrationWrites`. A command makes the writes. A
  prediction, which writes nothing and takes no lock, runs the same path with each write checked
  from reads instead: a check raises the error that a read shows the write would meet, and the
  path handles it as it handles that write's own error. So `naming.check_use` refuses where the
  run's registration refuses, with its error, and `naming.register_refuses_links` tells whether it
  refuses the links. A full disk, an I/O error and a change between the read and the write only
  the write tells.
- A run's settle passes the run's stop flag to its naming unit (`naming.register_use`,
  `naming.naming_unit`): a wait for the naming lock while a collection holds it then ends with
  `exceptions.RunStopped` once the run stops, every lock taken let go.
- A run's settle passes the run's stop flag to each output's restore lock (`cache.restore_lock`):
  a wait for it ends with `exceptions.RunStopped` once the run stops.
- A collection reads the register with `gc.read_register` and checks every other cache a project
  lists with `gc._other_caches_reason`. It removes nothing through a path: `gc.store_snapshot`
  holds each store directory open, and `gc.execute_plan` removes through descriptors that
  `gc._open_directory_at` checked.
- A record gc cannot fully interpret refuses the collection (`gc._lock_keys`, `gc._pvt_keys` and
  `gc._run_cache_keys` raise `_UninterpretableRecordError`; `gc.collect_roots` turns it into
  `ProjectUnreadableError`). The one exception is a `.pvt` a stage wrote into its own output.
