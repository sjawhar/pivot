# Caching & Skip Detection

Pivot's cache ensures you never re-run a stage whose inputs haven't
changed. It is content-addressed (same inputs → same outputs), per-file
(not per-directory), and uses one skip decision for execution and predictions.

## Content-Addressable Cache

Every output file is hashed with `xxhash64` and stored under
`<state dir>/cache/files/<hash[:2]>/<hash[2:]>` (a two-level directory structure
using the first two hex characters as a prefix). A directory has one cache
object at its directory hash too: its text listing. When `symlink` is the first
checkout mode, a commit also writes the directory's tree under
`<state dir>/cache/trees/<hash[:2]>/<hash[2:]>`, apart from the objects, so it cannot
collide with a file or listing object. A tree is a complete directory for symlink
checkout. Each of its files is a hard link of its cache object where a link can be
made, and a private copy otherwise: when the object's executable bit is not the one the
listing records for the file, when the filesystem refuses the link or the tree is on
another filesystem than the object, when the object already has as many links as the
filesystem allows, or when a collection removed the object, or a program outside Pivot
changed it, since the commit stored it: in those last two cases the output's file is copied. The
per-stage lock records a file's hash and executable bit, or a directory's listing hash, total
size and file count. `<state dir>` is `core.state_dir`, which defaults to `.pivot`.

```
<state dir>/
  cache/
    files/
      a1/
        b2c3d4e5f6g7h8     # cached file or a directory listing
        .pivot_cache.lock  # lock file pivot keeps in each prefix directory
      ...
    trees/
      a1/
        b2c3d4e5f6g7h8     # a complete directory for symlink checkout: each file a hard link of its object, or a copy
    used/
      c4/
        d5e6f7a8…/           # one result of a stage (see What a stage uses and does not declare)
          0a1b2c3d….json     # what one run that made it used and the stage does not declare
    projects/
      3f2a1c0d9e8b7a65.json  # one view of a project that uses this cache (see below)
    mounts/
      9e1b2c3d4f5a6b7c.json  # mount points below the cache root that one view saw
    gc.lock                  # held while `pivot gc` collects this cache
  stages/
    demo/
      clean.lock           # lock file for stage "demo/clean"
      clean=.listing       # listing for clean's directory output, if any
      train.lock           # lock file for stage "demo/train"
  state.lmdb/              # LMDB database and this project's pivot-project-id
```

Each prefix directory also holds a `.pivot_cache.lock` file. A file or directory cache operation
uses a `.pivot_tmp_*` entry. In `symlink` mode, each cached directory tree has a
`<hash>.content-checked` marker and can have a `<hash>.lock` file beside it. The marker contains
the canonical listing bytes after Pivot verifies the tree. Pivot uses a tree without a check only
when the listing bytes match that marker. It checks an unmarked tree by content first, and it does
not use a tree marked for other listing bytes. A restore can mark a matching tree, but it never
repairs a tree. `pivot status`, the dry runs, `--explain`, `pivot.api.stage_decisions`, the RPC
`explain` and `pivot verify` mark no tree: they foresee the restore's check and mark and
write nothing in the cache.
Only a commit can repair a tree from its file objects. A commit whose repair of
an existing tree meets an object whose bytes no longer match its key, or that finds the tree
marked for other listing bytes, fails and says to remove the tree with
`find <tree> -type d -exec chmod u+w {} +`, then `rm -rf <tree>` (the commands of
[Deleting a project](#deleting-a-project), given the tree), then its marker with
`rm -f <tree>.content-checked`, which `rm -rf <tree>` leaves; the next commit then publishes the
tree afresh. Pivot keeps lock files and removes stale `.pivot_tmp_*` entries at most once each
hour per prefix directory. Do not delete these files while Pivot runs. A tree that Pivot 0.5.11
or older marked `<hash>.verified` is checked by content again. A user who cannot write the cache
cannot mark or repair a tree. Pivot then checks the tree on each of their symlink restores and
commits, and their symlink commit through a stale tree fails. A `pivot checkout --checkout-mode
symlink` by a user who can write the cache marks a tree that matches. Only a symlink commit by
such a user repairs a stale tree.

A cache several machines share (a `cache.dir` on a network filesystem) needs
file locks that work across those machines: NFSv4, or NFSv3 with its lock
manager. With locks local to each machine (NFS mounted `nolock` or with
`local_lock`, Lustre with `localflock`), pivot on one machine can delete or
change files another machine is still writing into the cache.

Because the cache is content-addressed:

- Identical files are stored once, regardless of which stage produced them
- Reverting a parameter change can restore outputs from cache without
  re-executing
- The cache is shared across all [pipelines](pipelines.md) in a project

## What Keeps a Cache Object Alive

Nothing in the cache is ever removed by a pipeline run, so the cache only grows until you
run [`pivot gc`](../cli/index.md#pivot-gc). A collection reads what is on disk, never what
git records, and keeps every object that any of these names:

| Record | Where it lives | What it names |
|--------|----------------|---------------|
| Stage lock `outs` | `.pivot/stages/**/<stage>.lock` | each output's hash; for a directory, its listing's hash (the listing object and the whole-directory tree) **and** every file its listing names |
| Stage lock `deps` | the same file | each input's hash, which may outlive the stage that produced it |
| Stage lock `reads` | the same file | each object the run read by hash ([`pivot.read_by_hash`](dependencies.md#objects-named-by-hash)) |
| `.pvt` file | anywhere under the project root | a tracked file's hash, or a tracked directory's listing hash and every file its listing names |
| Run-cache row | `.pivot/state.lmdb/` | the output hashes a previous run can restore without executing, a directory's members included, and the objects that run read by hash |
| `--no-commit` record | `.pivot/state.lmdb/` | the objects an uncommitted run read by hash, which `pivot commit` writes into the lock |
| Workspace link | `data/**` and any tracked path | the object a `symlink` checkout points at: a file, or a whole directory's tree under `trees/`, which keeps the tree, its listing and each file object its listing names |

A directory's members are read from its listing, in an order that depends on the record. For a
`.pvt`, it is the `.pvt.listing` committed beside it when that file's bytes hash to the
directory hash and the cache's object at that hash, when there is one, holds the same bytes;
otherwise it is the cache's object. For a stage lock or a run-cache row, it is the cache's
object at the directory's hash first, and only when the cache has none (a fresh clone) a
listing file committed in the project or a state directory whose bytes hashed to the directory
hash when the collection first read it. For either kind, a cache object that cannot be read, or
whose bytes hash to another value, refuses the collection; for a stage lock or a run-cache row,
no committed file is tried then. A recorded directory whose listing is in neither place refuses
the collection, naming the record: its files are unknown, so none of them may be removed. The
refusal gives the steps for its kind of record (a stage lock, a run-cache row or a `.pvt`): how
to bring the listing back and, for a lock or a `.pvt` with no copy left, the last way out. A
listing whose bytes hash to the directory but that does not fit the record (another file count
or size, or bytes this pivot cannot decode) refuses too, and its steps replace or remove the
record, never the listing alone: the listing can be the directory's. Two copies of a `.pvt`'s
listing that both hash to the directory and hold other bytes refuse until the user moves aside
the one that does not list the directory's files. A tree a workspace link names is read by its
key as a stage lock's directory is, and one whose listing is in neither place refuses the
collection, naming the link. A `.pvt`
that a stage wrote into its own directory output is the stage's data, not a record; its objects
are kept, but a listing it lacks or cannot use does not refuse; only a cache prefix directory
that cannot be searched does. A
lock an older pivot wrote lists each directory's files inline, and those, with the directory
hash it recorded, are kept as they are. An entry a killed run left beside an output
(`.pivot_backup_<token>.*`) is walked like any other, so the links it still holds keep their
objects until a later restore of that path removes it. Each instance of a mapped stage
(`<stage>@<key>`, from `pipeline.map`) records its outputs in a lock of its own, and a
collection reads every lock on disk, of an instance a run expanded or not. The run that expands
a mapped stage removes the lock of each instance whose key left its producer's listing, so once
no other record names that instance's objects (a run-cache row, a `nocommit:` record), a
collection may remove them.

A record the collection cannot fully read refuses it, naming the record: a stage lock, `.pvt`
or run-cache row whose text does not parse (a git merge left conflict markers in it, a
truncated file), one that is not that kind of record, one that lacks a key or holds a key, a
schema version or a field this pivot does not know (a newer pivot may record objects there),
and a `.pvt` whose hash is not a cache key. Since a directory's `.pvt` and lock name its files
only through its listing, no reading of such a record's text could say which objects it
keeps. Finish the merge (or fix the file) and collect again. A `.pvt` a stage wrote into its
own output that does not parse is that stage's data, and names nothing.

Two more rules cover objects no record names yet:

- **A grace period.** A stage publishes its objects before it writes the lock that names
  them, so an object younger than `--grace-hours` (24 by default) is kept. The age is the
  object's `st_ctime`: a cached file carries its source file's mtime, which says nothing
  about when it was cached. The grace covers objects a run newly publishes; an object a run
  re-uses is protected by the naming lock below, not by its age.
- **Hard links.** An object that a directory entry outside the cache also links is kept.
  `--remove-linked` removes it anyway, for a worktree that was deleted without unlinking its
  outputs; the plan then says how many objects that is. A link held by a tree the collection
  would remove keeps no object: the collection subtracts, from each object's link count, the
  links that members of the trees it would remove hold (a member it cannot read, or a tree it
  keeps, counts as a link outside the cache). A link or an unlink of a second name moves an
  object's change time, so it restarts the object's grace; so does a collection's own removal
  of a dead tree that links an object that stays. A link added or removed between the plan and
  the removal keeps the object, with `--remove-linked` too: the removal compares each object's
  change time and link count with the plan's. On a filesystem with whole-second change times,
  one link added and another removed after the plan's read but in the same second as the
  object's last change leave both unchanged. A collection removes only an object whose last
  change is older than its grace, so only a run whose grace is shorter than one second,
  `--grace-hours 0` for one, can remove an object so changed.

A collection is safe to run while pipelines use the same cache, by mutual exclusion rather
than timing. Every pivot command that names a cache object — a stage committing its outputs
or restoring them from the run cache, `pivot commit`, `pivot track`, `pivot get --rev`, and a
project recording itself in a shared cache — holds `naming.lock` shared while it names: from
its last check that the objects it needs are in the cache to the record that names them. The
lock lives beside the cache's register: in the cache root (the directory that holds `files/`),
or, when `files/` is a link, in the directory that holds the store it links to (see
[A Cache Several Projects Share](#a-cache-several-projects-share)). So it is one file however
the cache path is spelled, and one
file for every cache root that uses the same object store.
Every writer hashes and copies its outputs (and `pivot get --rev` reads git and downloads)
before taking it, then re-checks the objects under it, publishing again any a collection removed
meanwhile, so a large output never holds the lock. A file that something still writes to between
its hash and its copy (a process a stage left behind, say) fails the command with `changed after
pivot hashed it`, because the cache would hold other bytes than the hash names. Where Linux
can't tell whether somebody writes to a file (see [File Change Detection](#file-change-detection)),
Pivot hashes each copy before it stores it. `pivot gc` holds the same lock exclusive while it
re-reads the register, prunes run history, re-reads every record and run-cache row and
deletes, so no object can be named between that re-read and its removal. The shared lock
never covers a stage's execution, and a turnstile keeps a stream of writers from starving a
collection. The plan and the prompt run before the lock is taken, so a dry run or a waiting
prompt blocks nobody; nothing read before the lock decides what is deleted.
A collection also takes `gc.lock`, beside the naming lock, so two collections never run on one
object store, and lists
each prefix directory under its `.pivot_cache.lock`, waiting there for a publish in progress
before it takes the naming lock; under the naming lock it waits for nothing. It lists both
stores, `files/` and `trees/`, and removes a directory tree with its `.content-checked` marker
(and the `.layout-checked` and `.verified` markers older pivot versions wrote), markers first,
and never removes a lock file or a `.pivot_tmp_*` entry another process owns.

A symlinked directory inside the project whose target lies outside it — `data -> /mnt/big/data`,
or a plain `.venv -> /opt/venvs/x` — hides whatever records are beneath it, since pivot does not
follow a link out of the project. A collection that finds one keeps every object and removes
nothing, and names the link: point it at a directory inside the project (or remove it) to
collect. A symlinked directory that stays inside the project is walked. A link into the cache's
own `files/` or `trees/` is a checkout, read as one; a link anywhere else under the cache root
(which may be a broad scratch directory holding your data too) leaves the project like any other.

What this does and does not cover: there is no timing window between pivot processes that take
the lock. It holds when every pivot that uses the cache is this version or newer, the
filesystem honours `flock` across every host that mounts the cache, and every project that
shares the cache is in its register. A pivot older than this release that re-uses a cached
output during a collection can have that output removed (the grace still protects what it
newly publishes). Where the filesystem refuses `flock` (NFS mounted `nolock`, some Lustre and
network filesystems), `pivot gc` refuses to collect at all; collect such a cache with every
pivot process stopped, or move it to a filesystem with working locks. Where the state
directory's filesystem refuses it, `pivot repro`, `pivot run` and `pivot commit` refuse at
their start, since every write to the state database takes a `flock`. `pivot gc` cannot detect
a mount that keeps locks local to each host (NFS `local_lock`), and must not be run across
hosts on one.

### A Cache Several Projects Share

A `cache.dir` outside the project root (or a `PIVOT_CACHE_DIR` pointing elsewhere) can hold
the outputs of projects whose locks this one cannot read. Each view of a project records itself
in the cache under `projects/<digest>.json`. A view is one hostname, machine id and mount
namespace, so the key holds the root, the project id and the view:

```json
{"root": "/home/me/experiment", "state_dir": "/home/me/experiment/.pivot",
 "host": "workstation", "machine": "4f1c...", "mount_ns": 4026531841,
 "last_write": "2026-10-27T06:43:11Z", "project_id": "0f8c...",
 "mounts": ["/home/me/experiment/data"]}
```

The project id is a random value in `<state dir>/state.lmdb/pivot-project-id`, so git never
copies it to another checkout. A copy of the project (`cp -a`, a container built from an image
that holds it, a VM cloned from its disk) keeps the id and can keep its directories' inode
numbers, so neither proves which project a view reads. Every naming step therefore writes one
fresh nonce to `<state dir>/state.lmdb/gc-views/<view>-<cache id>` and to the entry's sibling
`projects/<digest>.nonce`, so a clone taken while a writer runs holds a nonce the writer's next
step replaces. The cache id is a random value in `projects/cache-id` of the cache's register
(the cache root, or beside the object store when `files/` is a link; see below), so a project
that uses two caches keeps one nonce for each, and registering in one never invalidates the
other's entry.
A project that sets a new `core.state_dir` copies the id from its `.pivot` state.
`mounts` lists the mount points at or below the project root and state directory that this view
saw.

Every pivot process that names a cache object registers its project first, inside the naming
lock described above: a stage commit, a run-cache restore, `pivot commit`, `pivot track` and
`pivot get --rev`, whatever the command and whether or not the cache existed when it started
(the project whose first run creates a shared cache is registered by that run). `repro` and
`run` also register once before any stage runs, so a project that is not in the register yet
(last run by an older pivot) is in it while its stages run, skip or restore; a run started
while a collection deletes waits for it there. `checkout` and `pull` register before they link
anything. Read-only commands such as
`status`, `diff`, `list` and `dag` do not register. If the register cannot be written, the
command refuses before it names an object. A project id is best-effort through #503's state
resolver. If the state directory cannot store it, the entry has no id, the writer still
follows 0.5.2 behavior, and gc refuses that entry with recovery instructions. A read-only cache
is the one exception to a register-write failure, because no collection can delete from it
there. A view (a host or mount namespace) that sees a cache read-only, while another view
writes it, does not list that cache in the project's state directory either: it can never write
an entry there, and a collection of the project's other caches would otherwise wait for one.
Such a view links nothing from that cache either: a collection run where the cache is writable
cannot see the unregistered project, so it could remove an object the link names. When copy is
among the checkout modes, as in the default order (hardlink, symlink, copy), the command copies
instead, and the copies are the project's own data whatever a collection later removes. When it
is not (`[symlink]`, `[hardlink]`), the command refuses, saying to add copy
(`cache.checkout_mode: [copy]`) or to mount the cache read-write.

A collection reads every entry, and an entry is live only after the collection finds its
project id in the project's current state directory and reads there, in its own view, the
nonce in the entry's `.nonce` file. A project shared over NFS shows another host's latest nonce,
so it stays collectable. A container's overlay or a cloned disk holds the nonce of the moment it
was copied: once the original takes another naming step, the copy's nonce is older, and a
collection where the copy is visible refuses rather than read that copy as the project. Until
then the copy and the original are the same bytes (see
[A Copy That Writes First](#a-copy-that-writes-first)). An absent or unreadable root,
state directory, id or nonce refuses the collection and names the entry: the project may be on
a disk that is not mounted, in another mount namespace, or on another host, and a different
project may hold the same local path there. For an entry from this view,
every recorded mount must still be mounted. If you removed a mount on purpose, run
`pivot checkout` in that project; its naming step records the mounts it has now. An entry from
another host or mount namespace may record only the project root and state directory as
mounts: any other mount (a disk mounted under the project there) may hold records this host
cannot see, so the collection refuses. The cache's own mounts are recorded per view in
`mounts/` and checked the same way. If a project or a view of it is gone for good, or its state
database was reset, delete the entry the refusal names. `pivot gc` **refuses to remove
anything** from an external cache that records no project, or whose records it cannot read;
`pivot gc --projects` PATH names the projects that share it and records them, so later runs
need no flag. A `--projects` path must be a real pivot project — a directory with a readable
`.pivot` state directory. A path that is not one (the cache itself, a parent directory, a
worktree that was deleted and re-created, a typo) names no records, so pivot refuses the whole
run rather than collect this cache on one project's records alone.

The register (`projects/`), with the cache's id, its mount records (`mounts/`) and its lock
files (`naming.lock`, `naming.turnstile`, `gc.lock`), lives beside the object store: in the
cache root, or, when the cache root's `files/` is a link, in the directory that holds the
directory it links to. So every cache root that uses one object store (several roots whose
`files/` link one directory, or a root whose `files/` links another root's `files/`) shares one
register and one lock, and a collection through any of them reads every project that names
objects in the store. In a linked layout a commit through any root writes its whole-directory
tree beside the object store (`trees/` next to the register), which every root of the store
shares. A collection through a root lists two tree stores, that one and the root's own
`trees/`, and removes a dead tree from either. It never lists a tree under another root of the
store: when a project links such a tree, the tree's listing and member objects stay, and its
members' links to an object count as links outside the cache. The directory that holds the
store must be writable by every user who names objects in the store.
When the object store is the root of a mount of its own (a mount point or a bind mount), the
directory that holds it is on another filesystem, which other hosts and mount namespaces that
mount the store need not reach, so the register cannot follow the store: it stays at the cache
root. That is so when `files/` links to such a mount, and when `files/` is itself a mount point
(another device than the cache root, or a bind mount the mount table lists). Pivot refuses both
layouts: every command that names objects (a run, `pivot commit`, `pivot track`, `pivot
checkout`) refuses before it names anything, as do `--dry-run` and `--explain` of `pivot repro
--all --keep-going`, without `--watch` or `--fail-fast`, which plan a run; and `pivot gc`
refuses, each naming the layout. So no host or container writes into a store whose register is
not where every user of the store
looks (a container given only another root's `files/` would register in its own cache root, out
of sight of that root's collection). Two layouts are supported instead: mount the filesystem at
the cache root (or point `cache.dir` at a directory inside it), so `files/` is a plain directory
of that filesystem; or keep the objects in a directory inside the mounted filesystem and link
`files/` to it. A collection resolves where the register and the store are once, when it
starts, and works through that for every step; if `files/` is re-pointed, or a store directory
or one of its two-character prefix directories is replaced (or covered by a mount) while it
runs, it refuses before deleting anything more, naming what moved. It opens one prefix
directory at a time, so it needs only a few open files whatever `ulimit -n` allows. Races that
need root or FUSE, such as a mount made inside a dead tree while the collection removes it, are
not covered: whoever can make them can delete the cache's objects directly.

### A Project That Uses More Than One Cache

A project registers in every cache it names objects in: a changed `cache.dir`, or a library run
given another `cache_dir`. Its state directory lists each one, with where the view that used it
found it, in `<state dir>/state.lmdb/gc-views/<view>-<cache id>.cache`, written before that
cache's first nonce. A copy of the project (a cloned disk) keeps the nonce of every cache as it
was when it was taken, and only a write the original makes to shared storage after that tells
the two apart. Pivot makes that write and checks it in two places:

- **Every naming step, in any cache, rotates the project's nonce in its entry in every other
  cache the project lists**, in any view: a cache another mount namespace or host of the project
  used counts, and the step registers its own view there first. A step writes only its own
  view's nonces and entries, never another view's, so a copy's own steps never make the
  original's entries match the copy. Each other cache costs one nonce rotation per step (its
  first step in a process registers there in full); a project that uses one cache lists only it,
  and nothing more is written.
- **A collection checks every cache any view of the project lists**, besides its own entries:
  each must be readable where that view recorded it, hold the same cache, and hold that view's
  entry with the nonce the state directory holds for it. A mismatch says the path may hold a
  copy and never suggests `pivot forget-cache`. (A cache root copied with the disk whose
  `files/` links to shared storage keeps its register beside the shared store, not on the disk,
  so the original's steps there rotate the nonce the copy's collection reads.)

A cache this view lists that a naming step cannot reach (it cannot be read where it is recorded,
another cache is at that path now, or its register cannot be written) does not fail the step.
Pivot marks that cache `unconfirmed_since` in the view's record, and the command warns once,
naming the cache and `pivot forget-cache`; a cache only another view lists (a host cache a
container does not mount) is passed over without a word. Until a step reaches that cache again,
**a copy of the project that can reach a cache the original cannot reach may collect that
cache's copies of the original's objects**: the original then reports those outputs missing and
gets a stage output back by fetching it or running its stage again, never using a stale result;
a tracked file with no remote copy is lost (see
[A Copy That Writes First](#a-copy-that-writes-first)). Pivot keeps the run going rather than
refuse it for a cache it does not need. A collection, though, refuses while a listed cache
cannot be reached.

If this view of the project can no longer reach a cache it lists and no longer uses it (deleted,
or on a disk that is gone), remove it with
[`pivot forget-cache`](../cli/index.md#pivot-forget-cache) CACHE, the path or id the warning or
refusal names, in the project itself: never in a copy of it. It removes only this view's record
(another view removes its own; if that view is gone for good, delete the record file the
refusal names), refuses a cache this view reaches whose entry for the project is current, and
deletes nothing from any cache. Any pivot command that uses the removed cache lists it again.

### A Copy That Writes First

A copy of a project made by copying its disk (a VM snapshot, a cloned volume, `cp -a` at the
same path) holds the original's project id and nonces. Nothing in shared storage tells the two
apart until one of them takes a naming step. When the original writes first, the copy's nonces
are stale and every collection where the copy is visible refuses, as above. **When the copy
writes first** (it re-tracks a file or runs a stage) while the original stays idle, its step
rotates the nonces the original's entries share, and a collection where the copy is visible
then reads the copy's records as the original's. It can remove objects that only the
original's records name. The original then reports those outputs missing. A stage output comes
back with `pivot pull` (when a remote holds it) or a rerun, and is never used stale. **A tracked
file or directory may be lost for good**: its object exists only in the cache unless it was
pushed, no stage produces it, and in symlink checkout the workspace holds only a link to the
removed object, so with no remote copy it cannot be restored at all. No design
without an identity a disk copy cannot carry can catch this case, so pivot documents it as a
limit rather than refuse every collection. Keying entries on something a copy does not carry,
such as the boot id, does not close it either: the copy still reads its own records under the
original's entry whichever view keys it, and a reboot of the original looks the same as a clone.

Avoid it in either of two ways:

- Run `pivot gc` on a shared cache from one designated machine that holds the original
  projects and never a copy of them, and give copies their own cache (`cache.dir`, or
  `PIVOT_CACHE_DIR`) before they run.
- Before a copy runs any pivot command, give it its own identity: delete
  `<state dir>/state.lmdb/pivot-project-id` in the copy (and `.pivot/state.lmdb/pivot-project-id`
  too when `core.state_dir` names another directory, since a new state directory takes its id
  from `.pivot`). Its next command records a new project id. A collection where the copy is
  visible then finds that the original's entry names a different project at that path, and
  refuses instead of reading the copy as the original. Do not delete that entry to make the
  collection proceed; run the collection where the original is visible.

## Per-Stage Lock Files

Each stage has a `.lock` file that records everything about its last
successful run:

| Lock file field | Contents |
|-----------------|----------|
| `code_manifest` | [Fingerprint](fingerprinting.md) dict (key → hash) |
| `params` | Serialised [parameters](parameters.md) dict |
| `deps` | One entry per input: producer, key, content hash, and for a single file its executable bit (`isexec`) |
| `outs` | One entry per output: key, project-relative POSIX path, content hash, and for a single file its executable bit (`isexec`) |
| `reads` | The content hashes of the objects the run read by hash ([`pivot.read_by_hash`](dependencies.md#objects-named-by-hash)), sorted, each once; absent when it read none |
| `instance_of` | For an instance of a mapped stage (`p/cut@a`), the mapped stage (`p/cut`); absent for every other stage ([Which files are an instance's](outputs.md#one-stage-per-file-pipelinemap)) |

This is the ground truth for "what did the stage look like last time it
ran?" The skip algorithm compares current state against these fields.

A file's `isexec` is `true` when its owner may execute it (`stat.S_IXUSR`) and `false`
otherwise ([File Change Detection](#file-change-detection)). A directory's entry holds no
`isexec`: its listing records each file's bit
([Listing files](outputs.md#listing-files)).

### Records written before Pivot recorded executable bits

Earlier releases of Pivot recorded a single file by its hash alone, so their records of a single
file hold no `isexec`. This Pivot reads what they wrote as follows:

| Record an earlier Pivot wrote | What this Pivot does with it |
|-------------------------------|------------------------------|
| A lock that records a single file | Reads it as it is, with the file's bit unknown. The stage runs once, whatever the file's mode now, with the reason `Lock written before Pivot recorded executable bits`, unless another reason applies first, such as `--force` or a change of code, params, an input's bytes or output paths. That run writes the bits, and the next run is cached. An incremental stage runs once from the output the lock carries, so it adds to that output once more. A restore from such a lock gives the file no executable bit. |
| A lock that records only directories | Nothing changes: the stage stays cached. |
| A local run-cache entry, or a row on a remote ([Sharing Run-Cache Rows](../guides/remote-storage.md#sharing-run-cache-rows)) | Never read: the run key now holds each file input's executable bit, so no key an earlier Pivot wrote matches. |
| A `.pvt` of a file | Read as `isexec: false`, so a restore gives the file no executable bit. `pivot status`, the tracked-file check before a run and `pivot checkout` read an executable file there as changed until `pivot track --force <path>` records its bit. |
| A `--no-commit` record | `pivot commit` refuses the stage, saying that an older Pivot wrote the record: run the stage again. |
| The source's lock, for `pivot import` | The import records `isexec: false` and writes the file with no executable bit. |

So the first run after the upgrade runs each stage whose lock records a single file, and each
stage the run cache would have restored; a stage whose lock records only directories stays
cached. Until a stage runs again, `pivot push --remote-run-cache` sends no row for it: the local
run cache holds no row at the new key of a stage that stayed cached, and for a lock that records
no bits the push says so. The entries an earlier Pivot filed stay in `state.lmdb` until a prune
of run history removes them; a row restored from a remote (`__remote__`) is never pruned, and
`pivot gc` keeps the objects it names.

**Every machine of a project upgrades together.** An earlier Pivot does not know `isexec` on a
single file's record. It skips each `.pvt` of a file this Pivot writes, with
`Skipping <path>: invalid or unreadable tracking data`, and its `pivot gc` refuses to collect
while a lock, `.pvt` or run-cache row this Pivot wrote records a single file's bit.

## The skip decision

`pivot.skip.decide` chooses one outcome for each stage. The coordinator uses it
before dispatching work, and `pivot commit` to choose what it commits;
`pivot status`, explanations, dry runs, `pivot verify`, the RPC `explain` query
and `pivot.api.stage_decisions` use it to predict without running or restoring
anything. Workers do not make another skip decision.

Every caller reaches `decide` through one per-stage step (`decision_inputs.Step`).
It builds the stage with one fingerprint function, reads its lock and takes each
dependency's hash from its producer's decided result. Any error in the step is
that stage's `cannot_run`, with one formatter's reason, a stage whose fingerprint
cannot be computed included: the run fails that stage as it fails any other. The
run settles a stage only once the producers it waits on are current, so a
prediction decides such a stage `waits` even where its lock cannot be read or its
fingerprint cannot be computed. The run's settle, the
prediction walk and `pivot commit` differ only in what they apply. The
coordinator decides under artifact locks and applies restores; workers run only
stages already decided to run.

A prediction takes the run's own steps with the writes switched off at the write
points, so it refuses or fails exactly where and as its run does. It gives the
run's outcome wherever that outcome is fixed before the run starts: by the state
before the run, by Pivot's own checks of that state (a prediction's own reads of
a state the run meets in a step of its own included), and by the effects of work
the DAG orders earlier, the run's own fixed actions included, such as the
removal of the instances no plan holds. Two cases a person accepted are outside
both, as are the other cases below: an import finder that is neither Python's
nor Pivot's own, that looks for a module's file on the disk in its own code or
through Python's own finder that it calls, and whose lookup Pivot does not model
(any such finder but setuptools' editable finder, and that finder where Pivot
does not recognise its table); and a file that the code a prediction's child
interpreter runs reads itself, outside the import system, the interpreter's
startup code included (`sitecustomize`, `usercustomize` and the import lines of
`.pth` files). The reads `site` makes in the startup Pivot runs through the
run's earlier writes (`site.main()`'s directory listings, `.pth` reads and
`pyvenv.cfg`) and the reads of Pivot's own code in the child stay strict; a
`site.addsitedir` that the child's own code calls after that startup is code the
child runs, so its reads are this accepted case. So is a read of a zip archive
through any replacement of zipimport code on the data path, including one that
hands each read on to zipimport's own readers. A name belongs to the data path
when its own code, called through a captured reference, opens the archive's
file, itself or through zipimport's own readers, or when its replacement can
supply a table or bytes not from the restored archive. Replacing the C `_io`
module's `open_code` counts too, even where the module itself is unchanged.
An off-path replacement, such as one of `exec_module`, that opens the file
itself at offsets it was handed reads the disk with the restored table. An
in-place `__code__` change can make the same read: Pivot's data-path check
compares function identity. Those reads are the program's own file reads,
this accepted case; Pivot's own reads remain strict.

One foresight follows the prediction from its start into its stage walk. Its workspace view
records restored entries, removals and write bits in the run's order. A restored entry keeps its
hash, a directory's listing, and each symlink the restore writes with its target, so a path
through it resolves as the run's reads do; a directory a restore creates on the way to its entry
reads as holding that entry. A restored entry reads with the size, owner mode and modification
time its checkout leaves: a copy is writable by its owner and keeps its object's time, a hard
link shares its object's mode and time, and a read through a symlink reaches the object. A later
removal deletes an earlier restore; a later restore can put the path back. The hourly sweep of a
cache prefix is foreseen with the time it sets on the prefix's lock, so a later download into
that prefix finds the lock fresh, as the run does. A read the view's record is not involved in
is the run's own read of the disk. Dependencies, outputs, code files, `params.yaml`,
`.pivotignore` and lock files read that view rather than the disk before those writes. The
cache model also retains listings an older lock stores at the start, for object presence and
bytes as well as listings, so later decisions can use them without a prediction writing them
to disk.

The run removes the instances no plan holds: before any stage, those a stage
keeps from when it was mapped, and as each mapped stage expands, those whose key
left its producer's listing. Every prediction takes the same removals with their
writes off (`orphans.orphan_removal`) and decides each later stage on the
workspace they leave; an instance the run keeps, for a user's file in its output
or a record it cannot read, keeps its files in the prediction too. An expansion
whose producer's listing cannot be read again, or whose lock on the producer's
directory cannot be taken (its lock directory or lock file cannot be opened),
removes nothing, with a warning, in the run and in every prediction, and the run
goes on. A removal's own steps are foreseen too: its output's restore lock in the
stage's state directory, a backup a killed removal left, the write bit it sets on
a directory it must write in (which a later restore there then finds), and,
where deleting a directory fails partway, the entries deleted before the
failure, the rest going back; then the clear of the instance's `nocommit:`
records and the unlink of its listings and lock, each reading the write bits
the run's chmods set before it, where a write that fails keeps the instance,
with the outputs deleted before it gone. A removal deletes an instance's output
paths in sorted order, in the run and in every prediction. A mapped stage that
waits on a producer the run may still run names no removal and no orphaned lock
file, as it names no instance. A mapped stage the run blocks behind a failure,
and every mapped stage of a run refused at its start or where its pool would
start, is judged by its producer's lock as that run leaves it, so an instance
whose key that lock lacks counts among the lock files of removed stages. A
later stage that reads a path an existing instance of it holds, by that
instance's lock or its `nocommit:` records, `waits` on that mapped stage where
the run can still expand it.
The run cannot expand a mapped stage that reads the output of a stage that is
`cannot_run` or whose step fails, directly or through stages that wait: its
producer, a mapped stage it is mapped over, or the producer of an input its
instances share. The run blocks such a mapped stage, and every prediction shows
it `waits`, expands and removes nothing for it, and adds it to no later stage's
`waits_on`.

Two classes of outcome are outside that rule, and a difference in a stage's run
key, or in what a prediction says the run removes or leaves, that follows from a
case of either class is in that class:

1. **An outcome that depends on the order or timing of work the DAG does not
   order,** where that order changes from one schedule to the next. A prediction
   gives the outcome of the execution order. An order Pivot's own code picks
   within one step, such as the paths of an instance's removal, is not a
   schedule: the run and every prediction take the same order.
   - Stages with no order between them settle at the same time in the run.
     Where one such stage's remote-row download brings an object that another
     reads by hash, the run's outcome for the reader can depend on which settles
     first; a prediction gives the outcome of the execution order, as it does
     where a failing stage ends a fail-fast run before a mapped stage expands.
   - With more than one worker, a stage the run starts just before a mapped stage
     expands can read a path that expansion's removal deletes while the removal
     runs; a prediction gives the outcome of the order, in which every mapped
     stage the run reaches together expands, and removes, before any instance
     they add settles.
   - `pivot checkout` restores its tracked paths at once, and its expansion of
     the mapped stages foresees them in the order it starts them, as if each
     ended before the next began.
   - A run that pushes as it goes (`pivot repro --push`, or
     `remote.push_on_repro`) can let a later stage's remote-row read find objects
     that an earlier stage's push uploaded, so that stage restores where it would
     otherwise run; a prediction pushes nothing.
2. **What a stage sees after a fault that the state before the run, as Pivot's
   checks read it, does not fix.** The failing stage keeps its decision. A
   refusal that the state before the run fixes, and that Pivot's checks read,
   stays strict.
   - A write that fails after the read that checked it (a full disk, an I/O
     error, a change between the read and the write) is the run's alone. So is
     what reads cannot tell in a removal: a filesystem that cannot rename a
     directory aside, a mount point, a refusal of a security module or a file
     attribute, a backup that cannot go back.
   - A `flock()` refusal is read from a regular file on the lock's destination
     filesystem, through the prediction's workspace view. Where that filesystem
     has no regular file the probe can safely open, only the run's create and
     lock can reveal a refusal. The probe creates nothing and does not substitute
     a directory lock, which can have different semantics on NFS or FUSE. No
     observed refusal in that case is not a claim that file locking is supported.
   - A prediction does not check a remote non-listing object's bytes against its
     hash, but for an object it reads whole (a `*.pvt` a symlink names, a
     directory listing an earlier row's read brought), whose digest the read
     checks. Only `pivot repro` detects that corruption in any other object.
   - A remote object of a storage class a download can read (S3's STANDARD, for
     one) whose GET a bucket policy denies is confirmed by the listing, so every
     prediction foresees its restore, while the run's GET is refused and the
     stage runs: no Pivot check reads GET permission before the run.
   - A prediction asks the remote for the size of an object only a row's download
     brings, where no listing records it, and reads the bytes of such an object
     it reads whole; the run downloads the object and makes neither request.
     Where either request fails (a network fault between the row read and that
     read), the prediction names the failure once, while the run's download can
     still succeed. A failure that finds the remote unreachable ends the
     prediction's reads of that remote, as the run reads no row after its own
     such failure; any other failure, such as a digest that does not match, is
     that object's alone, and the remote stays readable.
   - The number of hard links a filesystem allows to one file is read by no
     reliable check (`pathconf` answers a fixed guess on many filesystems). A
     prediction foresees each hard-link restore as a hard link; where the run's
     link meets the limit (`EMLINK`), it copies the object instead.

A command-line usage error is outside this rule. A process whose real and
effective user or group differ is not: every access read Pivot makes uses the
effective ids where the platform supports them, as the run's opens do.

A platform whose access check disagrees with its open is outside it as well:
under gVisor, `access(2)` refuses a write on a read-only mount for a FIFO or a
device, which Linux allows as the open does, so a prediction there refuses a
lock the run opens.

The child interpreters a prediction starts load a restored extension module from
an anonymous memory file on Linux, or a private temporary copy elsewhere, rather
than from the workspace. A platform that forbids executing that scratch file
(a kernel that forbids executable memory files, or a `noexec` temporary
filesystem) can prevent the prediction's check from loading it although the
run can. The prediction names that platform limit once.

A prediction looks up a module a stage imports in its body as the run does, with
Python's own finder reading through its view: each path entry's finder whose
lookup is Python's `FileFinder`, whichever path hook made it, tries the suffixes
its hook gave it there, and a zip archive on the path that the run restores or
removes is read from the restored bytes, or has no finder. A program's
replacement of zipimport code off the data path runs where the run's zipimport
calls it. Where it leaves archive reads with zipimport's modeled code, the
prediction keeps the run's answer. This includes code that decodes what it is
handed (`_unpack_uint32`, `_compile_source` and the like), finds a module
(`find_spec`, `is_package`) or reaches the archive through `self.get_code()`
(`exec_module`). Where the program replaced code on the data path, even with a
replacement that hands each read on to zipimport's own, the prediction reads the
archive as the disk stood before the run, table and bytes alike, at every read
of the table, also one zipimport's code reads again after the program
invalidates the finder or rebinds it to another restored archive. A table
zipimport's code reads again while the program's `_io` stands is read from the
restored bytes with Pivot's own reader, so once that `_io` is gone its entries
read the restored bytes, as the run's do. These are names whose own code, called
through a captured reference, opens the archive's file, itself or through
zipimport's own readers, or whose replacement can hand Pivot a table or bytes
not from the restored archive.

An off-path replacement, such as one of `exec_module`, that opens the archive
file itself at offsets it was handed reads the disk with the restored table. An
in-place `__code__` change is not classified as a data-path identity replacement
and can make such a read too. Those are the program's own file reads, the
accepted file-read case.

In the confirming interpreter or a probe child, zipimport's own directory and
member readers read restored archives from their restored bytes. Its directory
cache holds that table, and a program's clear, deletion, replacement or in-place
edit of it is followed. A member-reader call keeps its entry's offsets; a loader
rebound to another archive instead gets that archive's own table and resources.
An archive the run leaves untouched is read there by the finder zipimport's own
hook makes, through zipimport's cache in that child, as the run's imports read
it: the child is a new interpreter for each check, so that cache holds only what
its own imports read, and a program's edit of it is followed. In Pivot's own
process, every lookup of an archive through the path hooks, one the run leaves
untouched included, unless the program replaced zipimport code on the data path
(as above), reads the archive through the view with Pivot's own loader over a
table made for that lookup, and the finder handed to the program is that loader:
it reads and edits that lookup's table, so the edit is followed as the run
follows it. A rebinding of its `archive` or `prefix` reaches no lookup on
another thread or in a later stage, and neither does anything the program does
through zipimport's methods of it, or the entries they give, during the lookup
or after it, a write to an entry's `__dict__` excepted (the run's entries, plain
tuples, have none): outside the lookup that loader reads a table of its own.
Program code inside the lookup that reads or edits zipimport's cache itself, or
asks `pkgutil`, acts on Pivot's process as it stands, and the prediction does
not follow it. A zipimporter that process already holds in
`sys.path_importer_cache`, where the path hooks would not make that same finder,
is asked as it stands, so it reads zipimport's cache in Pivot's process as the
program left it. A replaced `find_spec` that rebinds its `prefix` or `archive`
in one stage's lookup therefore carries to the next stage's prediction, and an
edit of that cache on another thread reaches its lookup. In a child, `pkgutil`'s
importer for a path entry follows the run's
writes, a directory they create included, and so does its listing of a restored
archive. A path entry the program itself marks as having no finder (`None` in
`sys.path_importer_cache`, under the key each reader uses: the working directory
for the entry `''` in an import, the entry as spelled for `pkgutil`) gives none
in a child, for its imports and `pkgutil` alike, as in the run; where the
child's own import system had marked that entry, at its start or at a lookup,
and no `importlib.invalidate_caches()` has dropped that mark since (the program
dropping or overwriting the entry in `sys.path_importer_cache` itself does not),
the child cannot tell the two apart and follows the run's writes. Its listing of
a plain directory, and a direct call of the finder it gives for one, read the
disk as it stood before the run (`pkgutil` lists that directory with
`os.listdir`, this accepted file-read case). Program code that opens the archive
file itself to build a table still reads the pre-run disk, or fails where no
file stood.

A path entry whose finder looks up in code of its own is asked as the disk
stands before the run. A zipimport finder whose `find_spec`, or a zipimport
function off the data path its lookup calls, is program code is not such a
finder: its lookup answers from the restored archive's table, as the run's does;
where the program replaced code on the data path, it reads the archive as the
disk stood before the run, as above. In Pivot's own process, that code's reads
and edits of zipimport's directory cache, and its `pkgutil` calls, are the case
the paragraph above accepts: they act on the process as it stands, and the
lookup answers as with no edit. Where Python's own finder does not find the
module's top-level name, the prediction asks the other finders on
`sys.meta_path`. It reads the table of setuptools' editable finder and resolves
the files that finder would try through its view. It asks setuptools' namespace
path hook and the `editables` finder, which answer from their own tables and
check no file, as the run does. Any other finder that checks the disk in its own
code, and setuptools' finder where the table is not in a form the prediction
reads, is outside this rule too: the prediction asks it as the disk stands
before the run. Where the run restores or removes, before the stage, a file such
a finder would try, the prediction decides with that file as it stood: for a
module the restore brings back, it gives the outcome it would give with the
module absent (`run`, or `skip`, `restore` or `run_cache` where a lock or a row
recorded it absent), while the run refuses the stage. A difference in a stage's
outcome or run key, or in what a prediction says the run removes or leaves, that
follows from this case is part of it.

The first stage a run sends to a worker starts its worker pool, which first
refuses a project file that would hide a module its workers import. A prediction
of a one-shot run makes the same check when a stage it decides would go to a
worker, on the workspace as its view holds it at that point: after the start's
writes and the settles of the stages before that one. Its probe interpreters
read each changed entry from that view: each starts as the confirming
interpreter does, running site's startup through that view, so a module a `.pth`
line or `sitecustomize` imports is the one a child started after those writes
holds; restored modules run their cached bytes in the child, and removed names
are absent. Python's filesystem finder uses each search entry's own suffixes,
including entries added by a static `.pth` file or `PYTHONPATH`, and follows
links inside regular packages and namespace portions through those changes.
Setuptools' recognized editable finder reads the same changes. One that startup
installs (by a `.pth` line, `sitecustomize` or `usercustomize`) reads them
before each lookup startup makes, through `importlib` too
(`importlib.import_module`, `importlib.util.find_spec`,
`importlib.resources.files`, an entry point's `load`), as well as through an
`import` statement. Unchanged files and untouched ZIP archives keep their native
loaders. A ZIP archive changed by the run's earlier writes runs the member
Python's ZIP importer would select from the archive's bytes read through the
view, and reads members (`pkgutil.get_data`, `importlib.resources`) from those
bytes too. Code that opens the archive's file itself (`loader.archive`, as
`pkg_resources` does) reads it as the disk stands before the run: the case of a
file that code in the probe interpreters reads itself, described below. Loaders
in Python's filesystem finder tables read changed files through the view when
they use Python's own file loaders. Pivot reads `get_data` and `path_stats` from
the loader's class, so it cannot measure a class that overrides either, even
when the override calls `super()`. It measures a loader with a `get_code` of its
own only when that load reads the module's own file through the patched
`get_data`, or the bytecode Python's source loader cached of that file; a load
that reads only another file, or reads the module's file with `open()`, is not
measured. Python's `importlib.util.LazyLoader` is checked through the loader it
wraps: the probe runs each module it defers before its imports end, and judges
that load then, so a wrapped `get_code` that reads its file with `open()` is
refused too. When Pivot cannot measure the loader's reads in an import after
interpreter startup, the probe ends at its module and the pool refuses every
suspected file, naming the module, loader class and reason. This also applies
when user code catches the first refusal. A class read is checked at lookup, so
`importlib.util.find_spec` for an optional module can refuse even if the module
never loads. A load that startup's code makes through such a loader refuses
nothing: one made while site's startup runs (in a `.pth` import line,
`sitecustomize` or `usercustomize`), and one made later on a thread other than
the one that ran startup whose stack, outside the import system and Pivot's own
lookup, shows code of modules whose code is startup's and of no other; each
probe drops that note, as the confirming interpreter does. The modules whose
code is startup's are those the interpreter holds once it has imported `io`,
`os` and `site`, as a normal start does before anything else, and those that
site's startup first loads. A note made on the thread that ran startup, where
the child imports what it measures, always counts, and so does one made on a
thread that runs code of a module imported after startup (a task of a package's
on an executor a `sitecustomize` made, a thread a package started), however that
thread was started. A thread that runs only C code shows no frame of startup's
code, so its note counts too. A task made of standard-library code alone is
judged startup's only where each of its modules is one whose code is startup's.
A thread whose target is `importlib.import_module` makes a note that counts
where startup did not first load `importlib`, and always in the confirming
interpreter, whose program loads `importlib` before startup (the third limit
below). Three limits: a module that a startup thread first imports after
startup is not startup's, so a note made in its body counts; a package that a
startup thread starts importing near the end of startup is startup's where its
import began before startup ended and not where it began after, so whether a
later note of that import counts depends on that timing; and a module that the
confirming interpreter's own program loaded before startup and that startup
also imports is startup's in each probe interpreter, whose program loads none,
but not in the confirming interpreter, which then counts a note the probes
drop: it refuses more, never less. The confirming interpreter leaves a
module whose package used such a loader at the place the check's own lookup
gives. Custom finders keep the boundary described above, and a file that code in
the probe interpreters reads itself keeps the boundary described below. The
overlay in a probe interpreter shares that interpreter's one monitoring tool
when import attribution needs it, and uses none when it records no observations.
The prediction refuses with the run's error. A watch session's run fails each
such stage instead, so its prediction does not refuse. A watch session
fingerprints every stage before its first run and waits, with its pipeline
invalid, where one fails; its prediction refuses with the errors the session
shows.

A module that interpreter startup imports (a `.pth` import line, `sitecustomize`
or `usercustomize`) is placed as a worker started after the run's earlier writes
imports it. The interpreter that confirms where a worker imports a module, and
each probe interpreter of the worker pool's check, start without site's startup
and run it through those writes: site's checks of each path, its listing of each
site directory, its read of the venv's `pyvenv.cfg` and its read of each `.pth`
file go through them too, in the run and every prediction alike. Its `os.lstat`
of a `.pth` file gives the file's flags as those writes leave them: a file a
restore copies or hard-links out of the cache carries its object's, which `site`
reads on macOS and BSD to skip a hidden file, and an entry the run makes new
carries none. A loader note that startup's code makes refuses nothing, whenever
it is made, as the paragraph above says. Those interpreters start without
`PYTHONPATH`; their program puts it back in the environment, and the entries it
adds on the path before site's startup runs, and Pivot's own code in them loads
with the working directory off the path. So no file of either replaces a module
Pivot's code imports, or one the interpreter's own start imports (`encodings`),
in the run and every prediction alike. Where the bytes of a file the run's
earlier writes restore do not come by the time such a child's report is due (an
object a download publishes, read slowly), or an exception cuts the child's ask
for them short (a signal handler that raises at any point of the ask, while it
waits for its answer or for the pipes another of the child's asks holds, or a
pipe that ends mid-answer), the child's report names the first such read: the
child keeps its path before any code of the exception's own runs. It names the
exception's type and message too, on one line, unless Pivot's answer deadline
expired, and the type alone where the exception's own code fails to give a
message. A read that a signal handler makes while its own thread's ask holds the
pipes fails at once, and the report names it. Before reporting, the child waits
for every one of its own asks still out, on any thread, until the report is due
at the latest, and names one still out then as a read whose bytes did not come
in time. A package's own process, a forked copy or a new interpreter the
confirming interpreter starts, bounds its own asks by that same time and waits
for them alike before it reports, so it names such a read too, unless Pivot ends
that process at the package's deadline first, which leaves the package's modules
to Pivot's own lookup. The confirming interpreter names the package's failed
read where it has none of its own. Pivot takes no answer of that child, whatever
startup or later code did with the failed read: the worker-import check places
the modules it asked about by Pivot's own lookup, refusing a stage only where
that place differs from the module Pivot holds; the pool's check refuses every
suspect, naming that read once. A child that also met a platform limit names the
limit instead, and one Pivot ends at its timeout is named by that timeout;
neither names the read. A worker takes such a module from a `PYTHONPATH`
directory (and, where frozen modules are off, the modules a start imports before
site's startup, `os` and `site` among them), and fails to start where that
module raises: a limit of how closely the child reproduces a worker. A file that
startup's own code reads itself, outside the import system, is the exception: it
is the case the next paragraph names. Where an earlier stage's output changes
which file startup imports, so that the module Pivot holds differs from the one
such a worker holds, the run and each prediction refuse the stage, naming the
module, the file startup imports and that cause. They refuse whether or not the
run's worker pool started before that output was written: which file a worker
holds depends on when its process started, which no read before the run fixes.
Code that runs in those child interpreters, startup's included, reads
`sys.flags` with `no_site` as a worker has it. C code that reads the
interpreter's startup configuration, and a subinterpreter that code creates,
still see the start without site, and the confirming interpreter and the
interpreters it starts for packages keep `-S` in `sys.orig_argv`, which they
need to start one another: limits of how closely the child reproduces a worker,
the same in the run and every prediction. A probe interpreter that runs site's
startup, one modelling a child started without `-S`, takes `-S` out of
`sys.orig_argv` before startup runs, so code it runs, startup's and the
coordinator's main among it, reads the arguments that child has.

A prediction runs code in two child interpreters: the
probe interpreters of that check, and the interpreter that confirms where a
worker would import a module, where the module's packages are imported and
their `__init__` runs. Each import lookup there reads a path as the run's
earlier writes leave it, `pkgutil.extend_path`'s reads of directories and `.pkg`
files included. That code can also read the disk itself, outside the import
system, for example through `open`, `os.stat`, `os.listdir`, `os.path.exists`, a
read beside `Path(__file__)`, a package resource, an `__init__` that builds its
`__path__` from its own reads of the disk, C code, or a process the code starts.
Such a read in a prediction's child sees the disk as it stands before the run,
while the run's child sees it as the run's earlier steps leave it, so where it
reaches a path the run restores or removes, the outcome or the run key can
differ. That case is outside the rule above. A difference in a stage's outcome
or run key, or in what a prediction says the run removes or leaves, that follows
from such a read is part of it. The run itself confirms a worker's imports
again after each of its writes (a restore, a removal or an output publication),
so no confirmation it keeps answers from a file a write since changed.

| Outcome | Meaning |
|---------|---------|
| `skip` | The lock matches and workspace outputs need no restore. |
| `restore` | The lock matches, but missing or edited outputs must be restored from the local cache. |
| `run_cache` | No lock matches, and a local or requested remote run-cache row can restore the stage without executing it. |
| `run` | Execute the stage function. |
| `cannot_run` | Invalid params, missing or unreadable inputs, an output link the check cannot read, or a refusal prevent execution. |
| `waits` | A prediction needs direct input producers to finish, or a mapped stage that waits to expand and that the run can still expand, whose existing instances hold a path the stage reads, before it can decide the stage's inputs. |

Each decision carries a `reason`, a `run_key` and `waits_on`. The run key is
64 hex characters when the inputs are known, otherwise null: invalid params,
missing or unreadable inputs and waiting stages have no key. `waits_on` lists
only the direct producers that are not current, not every stale ancestor: one
whose outcome is `run`, `cannot_run` or `waits`, and one whose step fails after
its decision returned, whatever its outcome. In one case it names a stage that
is no direct producer: a stage that reads a path an existing instance of a
waiting mapped stage holds, by that instance's lock or its `nocommit:` records,
`waits` on that mapped stage, whose expansion may remove the path, where the
run can still expand it.
A mapped stage that waits names the producer of each input it declares that is
not current, in the order it declares them: a mapped stage it is mapped over
that is not expanded, its producer, or the producer of an input its instances
share. Its reason names each. It is empty for other outcomes.

A step that fails after its decision returned (a restore that cannot read the
cache object of the locked version, an output path on a read-only mount) keeps
that decision's outcome, run key and `source`, with the error as its reason. The
run fails the stage and blocks its consumers; every prediction shows each
consumer as `waits` on it, and `pivot verify` fails it with the error. Every view
that counts stages (the status views, the dry run's `would_run`, the `--explain`
summaries, the RPC answer for a mapped stage) counts it where it counts a
`cannot_run` stage.

### Decision order

1. Validate effective parameters, then obtain dependency hashes and executable
   bits. Invalid params or missing or unreadable dependencies give `cannot_run`.
   Compute the run key only when the inputs are known.
2. Unless forced, refuse a lock with an incremental restart proof.
3. Compare the code fingerprint, parameters, dependency hashes and output
   identities with the lock. Code includes call-site input wiring: parameter
   bindings, collection kind and order, and each input's declared path.
   The comparison checks recorded read-object availability unless forced,
   waiting or missing a lock. A waiting prediction then gives `waits`, keeping
   its diffs; a forced stage gives `run` and reads no row. The comparison is
   the one of `incremental-python`, a package that comes with Pivot; where no
   ready-made wheel of it fits the machine, installing Pivot builds it with Rust
   1.98 or newer ([Installation](../getting-started/installation.md#installing-from-pypi)).
4. Check outputs for a matching lock, or when missing read objects alone made
   the comparison recoverable. With a matching lock, available outputs give
   `skip` or `restore`; edited outputs are restored, not accepted as new results.
   An output holding a link the check cannot read gives `cannot_run` naming the
   link: a run or a restore would replace it. Missing cache objects or
   unrecorded empty directories require `run`, retaining the output-loss
   reason and applicable recovery. A matching lock reads neither local nor
   remote run-cache rows, even if a row can restore different cached outputs.
5. When no lock matches, try an eligible local run-cache row. Only when no
   local row is filed at that key, try the remote row when opted in.
   A filed local row that cannot restore the stage (`skip.LocalRow.UNUSABLE`)
   gives `run` with the lock comparison's reason; it never triggers a remote
   lookup. A usable row gives `run_cache`, with `source` `local` or `remote`.
6. With no reusable result, give `run`, retaining any recovery suggestion.
   A remote miss other than no row also names why the row could not be used.

With `core.watch_undeclared` on, steps 4 and 5 and the recovery of a waiting stage
ask one question more before they keep a result: whether something that the runs which made it
used, and the stage does not declare, has changed
([What a stage uses and does not declare](#what-a-stage-uses-and-does-not-declare)).
If so, the stage gives `run`, with that reason, and reads no row. Where nobody knows all that the
run used, the outcome stays as it is, and its reason says that
([What is not known](#what-is-not-known)). The read of a remote row also asks the remote for the
records of its result: where that request fails, the row is a miss, and the stage runs.

Incremental stages, unsafe fingerprints, outputs the run cache does not restore
(such as metrics), and source-trust rerun marks make rows ineligible. Force
also bypasses row reads. No skip state is kept apart from the lock and the run
cache; an older lock's `dep_generations` key is ignored, with no migration.

### Run-cache keys and restores

The run key combines the code fingerprint, effective parameters, dependency
hashes (each single file's with its executable bit) and output specs. The local
StateDB key is `runcache:<stage>:<input_hash>`, where `input_hash` is the first
16 characters of the full run key. The executable-bit format change of these
keys is described under
[Records written before Pivot recorded executable bits](#records-written-before-pivot-recorded-executable-bits).

After a parameter changes and changes back, the local row can restore the
original outputs even though the current lock describes another run. Both
execution and predictions consider that row without an option.

`--remote-run-cache` (or `remote.run_cache: true`) adds the default remote's
row at the full run key. Execution downloads and verifies the objects it names,
restores outputs and records the row locally; a committed restore writes the
restored lock. Predictions only check the row and object availability. A
directory listing absent from the cache is read into memory, not stored in the
cache or written anywhere on disk. See
[Sharing Run-Cache Rows](../guides/remote-storage.md#sharing-run-cache-rows).
`pivot run` and `stage_decisions(single_stage=True)` never read remote rows.

When a symlink points to an object an earlier row's download brings, a prediction
uses a directory listing's recorded size, or asks the remote for the size; the run
makes no size request, since it downloads the object. For a GCS object stored with
a content encoding, that request streams the decoded bytes to count them. Where such
a link is a `*.pvt` file an ownership check reads, the prediction reads that object's
bytes from the remote into memory, as the run reads the file its download leaves.
Where such an object is a zip archive on `sys.path` that a later stage's code is
looked up in, the prediction's module lookup reads its bytes the same way and
answers from them in memory as zipimport answers from the restored file, writing
no file.
The command keeps the remote's answer to each request it makes: each row's bytes,
whether the remote holds each object a row names and whether a download can read it,
each listing's bytes, and each size and byte result, so it sends no request twice.
Each of its walks still checks each row it reads against the cache as that walk's
own run leaves it. A failed size or byte request is
named once and keeps every row hit already found. One that finds the remote
unreachable ends the command's reads of that remote, as an unreachable row read
does; any other failure is that object's alone. `pivot pull`, which walks its stages
again once it fetched the listings it lacked, takes the earlier walk's reads on in
that later walk: it sends no request twice, and reads no row of a remote the earlier
walk found unreachable.

Every run prunes history to `core.run_history_retention` runs (100 by default),
dropping rows older than the oldest retained run. A `pivot commit` row has a new
run ID of no recorded run and follows the same age rule. A remote row filed with
run ID `__remote__` survives history pruning. `pivot gc` applies the same prune.

### What a stage uses and does not declare

Pivot compares what a stage declares: its code, its params and its inputs. A file that the stage
opens by its own path, or an environment variable that it asks for, is none of these, and a
change of it starts nothing. With `core.watch_undeclared` on, Pivot also records what each stage
used and did not declare, and runs the stage again when that changed:

```console
$ pivot config set core.watch_undeclared true
$ pivot repro
$ echo "level: 2" > table.yaml
$ pivot status --explain
Stage: train
  Status: WILL RUN
  Reason: table.yaml changed; the result used it, and the stage does not declare it
```

On a machine other than Linux on x86-64, C code and started programs are not heard, and on a Mac
nobody watches what a stage uses: Pivot then decides as with the setting off, and says so.

The setting can only add a run: a stage
that runs without the setting runs with it too. The record belongs to one result of the stage and
lies in the cache beside that result's objects (`used/` in the
[cache's layout](#content-addressable-cache)), so every checkout that uses the cache has it, and
`pivot push`, `pivot pull`, `pivot fetch`, `pivot repro --push` and `--remote-run-cache` carry it
to and from the remote with the result
([What Gets Transferred](../guides/remote-storage.md#what-gets-transferred)). It names a place in
the project, or outside it in the same git checkout, by the path from the project, so each checkout
looks at its own. It names any other place by its absolute path: where a machine has something else
there, in another home directory for example, the stage runs once more, unless
[only an import](#what-only-an-import-used) used it. A result that has no record, such as one from
before the setting was on, is compared no further, and Pivot says that
[it is not known](#what-is-not-known) whether something else changed.

More than one run can make the same result, each with another content of something it does not
declare. The cache keeps the five newest records of each result, newest by the clock of the
machine that wrote each one, and the newest decides. Where it says that something changed, an
older record still keeps the result if nothing of what it says would run the stage. It has to have
each place that changed as it is now, or to be the record of a run in which everything was heard
(nothing of it is [not known](#what-is-not-known)). So two checkouts that differ in such a place run
the stage once each, and not in turns.

A record holds the value of a variable as a digest, made with a key that is in Pivot's source and
so public: whoever can read the cache or the remote can check a guess at a short value, such as a
PIN or a short password, against it.

| The stage used | Its change runs the stage |
|---|---|
| A file, a folder's list of names, or whether something is there, also from a program it started | Yes, and by way of a link also what is there that the link leads to |
| An environment variable that the project's own code asks for | Yes: the value Pivot was started with, not one that the code set itself |
| An environment variable that a script or a compiled program of the project asks for, which the stage starts: `$LEVEL`, `os.environ["LEVEL"]`, `getenv("LEVEL")` | Yes, unless the stage gives it to the script itself (`env={...}`) |
| One of these that only an earlier stage in the same worker asked for | Yes, unless a stage declares it as an input |
| One of these that only a module of the project asked for, as it was imported | Yes where the stage's own code uses something of that module, unless a stage declares it as an input. Else no, and Pivot [names it](#what-only-an-import-used) |
| An output of any stage, what lies in it, and the folders above it | No: declare it, and the DAG orders the two stages |
| The file of a Python module the stage imports, and where Python looked for it | No: the code fingerprint covers it |
| What the stage changed itself; each file in the temporary directory, also one that was there before the stage, and which ones there are, except where the temporary directory lies in the project (below); a file of the project that `.pivotignore` names; what the settings [excuse](#what-the-settings-excuse) | No |
| A folder that the stage made itself and then lists | Only what others add to it or remove from it, and not even that where the run that made the result first removed the folder (`shutil.rmtree`), or a link in its place |
| The system and installed packages, a variable that only a library, an installed program or a compiled program outside of the project asks for, which program, library or module of a started program `PATH`, `LD_LIBRARY_PATH` or `PYTHONPATH` finds, a file's permissions, the network | No |
| The time of a file, `os.path.getmtime("words.txt")`, or its number, `os.stat("words.txt").st_ino` | No: only its content counts |
| The size of a file that C code or a started program asks for and does not read: `subprocess.run(["test", "-s", "words.txt"])`, where `words.txt` was empty and gets content | No: read the file, or declare it |
| All variables at once, in a C program that goes through `environ[0]`, `environ[1]` and so on without `getenv` | No: give what it needs as a parameter |

- A worker runs many stages, and a module keeps what it read at its import for each of them. So
  such a change also runs a stage that only came after in the same worker and uses something of that
  module, and its reason says so.
- Which variables a script asks for, Pivot finds in the text: of the command, and of each file of
  code in the project, up to 1 MiB, that the started program read. So one in a line that did not run
  counts too, and one whose name the script puts together, `os.environ["LE" + "VEL"]`, does not. A
  name without a capital letter counts where the variable was set as the stage ran.
- A file that is gone counts as changed: the stage runs, and its own code may fail.
- Pivot reads such a file as it reads an input ([File Change Detection](#file-change-detection)):
  once for each of its states, however many stages used it, and not again while its size, its times
  and its inode are the same.
- A file that changed while the stage ran counts as changed at the next run. So does one that
  somebody else removed then, or whose place another one took, also where a folder or a link above it
  was exchanged. Pivot misses an exchanged folder where a started program only listed names below it,
  or only asked whether something is there, and an entry inside it was added or removed after that and
  before the stage ended: the stage runs `ls tables`, and meanwhile somebody does `mv other tables`
  and `touch tables/new`.
- For a list of names, and for whether something is there, Pivot cannot tell who made a link or moved
  a folder above it, nor a move from new permissions or times of the folder: a stage that does one of
  these itself in each run, and asks for one of these below it, runs each time. A file that it reads
  there is compared by its content.
- A stage can write a file and then read it by way of a link to its folder (`runs/1/x.txt`, read as
  `latest/x.txt`). It runs each time only where Pivot cannot tell that all in the file is the stage's
  own work, as after a write through a memory map, or where another stage turns the same link to a
  folder of its own. Read the file by the name it was written with, or return the files as a
  [directory output](outputs.md#directory-outputs) and read them in a later stage.
- Where somebody else puts another file in the place of one that the stage wrote, and the stage reads
  that one back, it runs again. Pivot misses it where they write into the stage's own file instead,
  and the stage reads that back by the name it was written with: the stage writes `own.txt`, somebody
  does `echo 2 > own.txt`, and the stage reads `own.txt`.
- A file that the stage itself removes is its own work: that it is gone starts nothing, also where
  the stage read it before.
- A stage can look for something and then make or remove it itself, or by a program it starts. What
  it found then starts nothing: `if not os.path.exists("out.db"): create("out.db")`. Nor does what a
  look found first, where the same line looks again until others change it
  (`while os.path.exists("lock"): time.sleep(1)`), or what others make just before a started program
  asks whether it is there, and remove just after.
- What others add to a folder that the stage makes starts nothing where the stage makes it under
  another name and renames it (`os.rename("made.tmp", "made")`), or removes it at its end.
- What a started program lists in a folder starts nothing where the stage then removes that folder
  and makes it again: `ls inbox; rm -rf inbox; mkdir inbox`. List it in Python.
- Two stages that keep one folder, remove each file in it, write their own and then list it start
  each other each time. Remove the folder itself (`shutil.rmtree`) and make it again, or give each
  stage a folder of its own.
- So do two stages that empty one folder with a started program, and make and list it in Python. One
  has this, the other one the same with `two.txt`:

    ```python
    subprocess.run(["rm", "-rf", "work"])
    os.makedirs("work")
    open("work/one.txt", "w").close()
    os.listdir("work")
    ```

    Remove the folder in Python (`shutil.rmtree("work")`), or give each stage a folder of its own.

- So do two stages that make one folder anew, in any way, and look for a file of the other one there:
  `os.path.exists("work/two.txt")`. Here only a folder for each stage helps.

- A stage that only reads a SQLite database with a write-ahead log, or lists its folder, runs each
  time where its connection stays open until the worker ends: SQLite removes the files of the log
  only then, after Pivot noted what the stage used.

    ```python
    @functools.cache
    def connection():
        found = sqlite3.connect("db/notes.db")
        found.execute("PRAGMA journal_mode=WAL")
        return found
    ```

    Open the connection in the stage itself, without the cache, and close it there.

- A stage that lists the temporary directory runs each time where that lies in the project
  (`TMPDIR=tmp`).
- A link that the stage itself makes or turns is its own work, but what it reads through that link is
  compared like any other file.
- A file that `.pivotignore` names starts nothing, also where a stage reads it.
- Of a path with `..` in it, Pivot compares what it leads to, and not the folder before the `..`: a
  stage that reads `tables/../words.txt` stays where `tables` goes. Nor does it compare how many hard
  links a file has (`os.stat("words.txt").st_nlink`), or the names that C code finds by `wordexp`.
- A file or a variable whose name is not valid UTF-8 starts nothing.
- An output is known by where its folder leads as the stage ends. Where a link above it is turned
  between two commands (`data/p` led to `old`, now to `new`), Pivot misses a later change in `old`,
  which a stage read by that path.
- A file in a folder that nobody may enter (`chmod 0 closed`) counts as changed each time, so the
  stage that asks for it runs in each `pivot repro`.
- `pivot repro`, its dry run, `pivot status` and `pivot verify` ask this question. The other
  commands decide as without the setting: plain `pivot commit` leaves a stage alone that only
  such a change would run, and `pivot commit NAME` records the outputs as current, whatever
  their run used: their result is then [not known](#what-is-not-known).
- A `--no-commit` run leaves no record, and `pivot repro --watch` does not wake for a file no
  stage declares.
- A stage whose own code asks for every file under which Python would look for a module (`m.py`,
  `m.so` and the other suffixes of a compiled module) looks like an import of it, so a change of
  these files starts nothing. Nor does a module that somebody adds later where the stage looked for
  it by a name that it puts together: `importlib.util.find_spec("plug" + "in")`.
- In each worker the watch holds two of the tool numbers of Python's `sys.monitoring`: 4 and 5, or 3
  where one of these is taken. Debuggers, coverage and profilers use 0, 1 and 2. A stage that asks
  for a number of the watch gets it and runs as without the setting. Pivot then no longer knows
  which code of that stage runs, so it counts everything that earlier stages of the worker used for
  that stage, and everything that stage used for the later ones. Where fewer than two numbers are
  free, it counts in that way for each stage.
- Where the temporary directory has a blank or a colon in its path or lies on a file system that
  runs no programs, or where the package raises an error, the stages run as without the setting,
  and one warning says so.
- C code and started programs are heard through a library that is loaded into them. What a program
  used that cannot load it, such as a statically linked one, starts nothing, and is
  [not known](#what-is-not-known). The same holds for all C code and programs of a worker where that
  library fails to load, and one warning in the run says so. What the stage's Python code opens
  itself still counts.

#### What the settings excuse

Some things change all the time and mean nothing for a result, such as the number of a build that a
stage writes to its log. One line in the settings excuses such a variable, or a file outside the
project by its absolute path, and gives the reason:

```yaml
excused:
  BUILD_ID: only names the build
  /srv/app/host.conf: only goes into the log
```

`pivot config set excused.BUILD_ID "only names the build"` writes such a line too. A change of what
it names then starts no stage. As long as the value is not the one that the result was made with,
`pivot status`, `pivot repro` and `pivot verify` name it with the reason:

```console
$ BUILD_ID=2 pivot status --explain
Stage: train
  Status: SKIP
  Reason: unchanged
  BUILD_ID changed; excused in the settings: only names the build
```

`--json` and `--jsonl` have these lines as the list `excused` of the stage. `pivot verify` passes.

- Where something else changed too, the stage runs for that, and its new result is compared with the
  variable as it was in that run.
- Pivot records what the stage used as before. So without the line, a stage runs again where the
  variable is not what its result was made with: `pivot config unset excused.BUILD_ID`.
- Pivot refuses a line without a reason. It also refuses a path in the project: name that file in
  `.pivotignore`.
- Write the absolute path that Pivot names in the reason for a run, or that of the place where it
  names one from the project (`../host.conf`). The line covers that one path: for a folder its list
  of names, not the files in it.
- Nothing is named for a stage that waits for another one, or that runs because its code, a parameter
  or an input changed: Pivot does not compare what else its last result used.
- What [only an import used](#what-only-an-import-used) can be excused too. A change of it then no
  longer makes the stage not known. `--explain` still has it among what was used at import.

#### What is not known

Pivot cannot always know all that the run of a result used:

- Nobody hears a program that is linked without the C library, C code that calls the kernel itself,
  or a process that C code forks. One that Python forks, as `multiprocessing` does, is heard.
- A stage that takes all environment variables at once (`os.environ.copy()`) does not say which of
  them it needs, one that uses the network does not say what came back, and one that appends to a
  file (`open("runs.log", "a").write("done")`) may depend on what was there.
- A file whose name is not UTF-8 is in no record, and the stage says so.
- Nobody watches a run with the setting on where nobody can watch what a stage uses (on a Mac, or
  after a fault of the watch), nor the run of a result that `pivot commit` records. Such a result
  gets a record only where it has one already: the questions of the newest one, with what is there
  now. Left out is a place of which nobody can tell then, such as a file that cannot be read: a later
  change of it runs nothing. That record counts as one with gaps: the result stays not known, and a
  later change of one of the other places runs the stage, as the newest record decides
  ([above](#what-a-stage-uses-and-does-not-declare)), in each checkout that gets the record. So of
  two checkouts on one cache, after `pivot commit NAME` in one, the other runs the stage where one
  of those places holds other content there, which no older record of the result has.
- A run and a `pivot commit` with the setting off keep no record and leave the others of the result
  as they are. A result has no record where only such runs or an older Pivot made it, where the
  cache that held its records was deleted or a record of it cannot be read, or where it travelled
  by a push, a pull or a fetch run with the setting off, which carry no record.

Such a stage is kept where all that is known is unchanged: that something is not known never runs a
stage. But no command calls it unchanged:

```console
$ pivot status --explain
Stage: train
  Status: SKIP
  Reason: kept; it is not known whether something else it used changed: nobody watched the run that made this result, or its record is not here
```

`pivot status` and `pivot verify` name each reason once, with the number of stages that have it, and
at most five of them. In JSON such a stage has the field `unknown`, the list of its reasons, beside
the status `cached` or `passed`. A stage whose outputs only need a pull has it too:
`pivot verify --allow-missing` counts that stage as passed and names the reason. What nobody heard
in one stage can be kept by a module or a process of its worker, so stages that run later in the same
worker name it as well, also where they never start that program. A later run of the stage in which everything is heard takes it away
(`pivot repro --force NAME`). Of one result Pivot keeps the first three reasons and the number of the
others.

#### What only an import used

Where `pipeline.py` imports a module that lies under its own name below the project root
(`flow/tables.py` as `flow.tables`), no worker imports that again. A worker gets the values that a
stage's code uses from Pivot's own process, and they are part of the stage's
[code fingerprint](fingerprinting.md), so another value of one runs the stage. This section is about
the modules that a worker imports itself: for an `import` in the code of a stage, and each module that
lies elsewhere, such as in `src/`.

A stage often imports a module only because another module does. Where that module asks for a
variable or a file as it is imported, and the stage's own code uses nothing of the module, a change
of the variable does not run the stage: nothing shows that the stage has anything of it. Its own code
uses the module where it names it, or a function, a class or a value of it, also by way of another
module that took one. Python can have one and the same value for many: a small number, `True`, `None`,
an empty tuple, a text of one letter, and each text that it keeps only once (`sys.intern`, and a text in
code that looks like a name). Such a value counts only under the name that it has in the module. A new
value that another module made from it as it was imported, such as
`DOUBLED = [size * 2 for size in settings.SIZES]`, does not count: a stage that uses only `DOUBLED` is
kept, and named as below.

But such a module can have set something that lies outside of it, or left a value with a library that
hands it on later, and each stage has that:

```python
# seeds.py
random.seed(int(os.environ["SEED"]))
```

So Pivot never keeps such a stage silently. `pivot status --explain` names each of these uses, and in
JSON the stage has them in the field `uncounted`:

```console
$ pivot status --explain
Stage: sample
  Status: SKIP
  Reason: unchanged
  Used at import, and a change of it does not run the stage:
    the environment variable SEED: only the import of seeds used it, and the stage's own code gets at nothing there
```

A stage that waits for another one, or that runs because its code, a parameter or an input changed,
has no such list: Pivot does not compare what else its last result used.

Once one of them has changed, the stage is [not known](#what-is-not-known), and `pivot status` and
`pivot verify` name it until the stage runs again. To have such a change run the stage, let the stage
use the value: give it as a parameter, or name it in the stage's code (`seeds.SEED`).

#### What Pivot does not say

Two things are left out. A stage that asks for the number of a line of its source, as a logged
traceback does: an edit that only moves lines runs nothing. And a library that a stage set up with
something it read, and that a later stage in the same worker uses (`random.seed(...)` in one stage,
`random.random()` in the next): each later stage of the worker would have to say so.

### Missing files and read objects

`--allow-missing` lets predictions use recorded dependency hashes when workspace
inputs are absent. It does not waive output or read-object availability checks.
`pivot verify --allow-missing` checks missing objects against the remote in its
own batch; a recoverable prediction alone is not proof that the objects exist.
Verification accepts matching-lock outcomes `skip` and `restore`, not a
`run_cache` outcome that would replace a mismatching lock.

For objects recorded under a lock's `reads`, a local cache miss remains current
when the local remote index records the object for the default remote's current
URL. That check sends no remote request. An unindexed missing object requires
`run`; when a default remote may supply it and all outputs are recoverable,
surfaces that report recovery may suggest `pull_reads`. `--allow-missing`
does not suppress this check.


## File Change Detection

Pivot uses a two-level strategy for detecting file changes in dependencies and
outputs Pivot committed:

1. **Stat check** — compare the file's change time, modification time, size, device and
   inode against the StateDB cache. If all five match, reuse the cached hash (no I/O).
2. **Content hash** — if stat differs, read the file and compute
   `xxhash64`. Store the new stat + hash in StateDB for next time.

This gives O(1) skip detection for unchanged files while remaining
correct when files do change (content hash is the source of truth).
Every write moves a file's change time as it begins, and no program can set it back, so
the fast path also detects an edit in place that keeps the size and restores the
modification time (`cp -p`, `tar --overwrite`, `touch -r`). A `chmod`, a `chown`, a
rename and a new hard link move the change time too: after one, the file is read
once again and its hash is the same.

A linked output is compared without its change time, because each checkout that
shares the cache adds a link to the same file. Pivot takes a read-only file with
two or more links for one. (The cached file behind a symlinked output has one link
until another checkout hard-links it: then the output is read once again, and once
more when the last such link goes.) The fast path cannot detect an edit in place of such a
file that lifts its write protection and restores its mode and modification time,
nor one by root's `cp -p`. Such an edit also changes the cached
object, so never edit a linked output in place.

A program that already has a file open for writing can change it with no file time to show
it: while one long write call runs, or through mapped memory (`mmap`, `numpy.memmap`). So
before Pivot reads a file, it asks Linux whether anybody has it open that way. If so, Pivot
does not remember the hash, and the next command reads the file again. Linux can tell for
your own files on ext2, ext3, ext4, XFS, Btrfs, F2FS, ZFS and tmpfs.

Some writes can still go unseen:

- such a write where Linux can't tell: to another user's file, on a network file system, on
  Docker's overlay, on any other disk (exFAT, NTFS), and on macOS,
- on tmpfs (`/dev/shm`, on many machines `/tmp`), a write through mapped memory by a program
  that opens the file after Pivot read it, and reads the page, or one near it, before it writes
  there,
- an edit that sets the modification time back on a file system that keeps no change time (FAT,
  exFAT, sshfs).

A single file's executable bit is part of what Pivot records for it: the owner's
execute bit (`stat.S_IXUSR`), read from the same stat as the check above. A
change of that bit alone (`chmod u+x`, `chmod 0644`) reruns each stage that
reads the file, and `pivot status` names a tracked file whose bit changed as
modified until `pivot track --force <path>` records it. Pivot reads no group or
other bit, so a change of those bits or of the umask changes nothing. The StateDB
cache holds the hash of the file's bytes, which a `chmod` does not change, and the
bit always comes from the fresh stat. A symbolic link to a file takes its target's bit. An output
whose bit was changed by hand gets its recorded bit back from the next full
`pivot repro`, and the stages that read it stay cached; `pivot run` of a reader
alone runs it, as after an edit of the output's bytes.

The StateDB entry is keyed by the file's path. A copy of a project made outside
Pivot holds the original's `<state dir>/state.lmdb`, whose entries name the original's
paths: a copy that hard-links Pivot's read-only outputs and copies the database,
or `cp -al`, which hard-links the database too, so the two share it. Pivot also
finds an entry by the file's device and inode: a hard-linked output reuses the
original's entry, after Pivot checks that the original path still names the same
file, so `pivot status` in such a copy reads no output. A writable file that the copy
hard-links is read once more, because the link moved its change time: once for both where
they share the database, else once in each. Pivot looks a file up this way only on a filesystem that gives
each live file its own inode number on its device: ext2, ext3, ext4, XFS, Btrfs, F2FS and ZFS,
or tmpfs only when mountinfo says `inode64`. On any other filesystem (FUSE mounts such as mergerfs
or sshfs, NFS, overlayfs, tmpfs without `inode64`), and on systems without
`/proc/self/mountinfo` such as macOS, a copy's outputs are read once instead. A copied output is a
new file and is read once: `pivot status` saves the hashes it computed, so the next `pivot status`
reads none of them. Every command that hashes a dependency or an output saves its hash the same
way, also those that write no lock file: `pivot repro --no-commit`, `pivot verify`, `pivot diff`
and `pivot plots diff`. A run's predictions (`--dry-run` and `--explain`) save none: they take the
run's own path with its writes switched off. The tracked-file pass of `pivot status`, and
commands that materialize or track files (`pivot checkout`, `get`, `import`, `update`, `track` and
restore), may create `state.lmdb` when they have hashes to save. The read-only comparison passes
of explanations, diff and plots diff never create it. A save is skipped, never an error, when the
database cannot be written or another Pivot command holds its write lock for more than 2 seconds.

### An Input That Changes While Its Stage Runs

Pivot hashes a stage's inputs before the stage starts, and the stage reads them later. So
after the stage has ended, Pivot looks at each input file again. If one was written, replaced
or removed meanwhile, nobody can tell which bytes the stage read, also where the old bytes
are back by then. The output stays in place, a warning names the file, and the result is not
reused: the next run reruns the stage ("An input changed while the previous run read it").

A stage that writes to one of its own inputs, itself or through a program it starts, runs
every time for this reason, even if it writes the same bytes. Let it write to a copy.

A new link to a cached file moves the file's change time, and each checkout that shares the
cache makes such links. Pivot reads a linked input again if only that time and the number of the
file's links moved. If a link was replaced by a new one, the number is the same, and the result is
not reused. Files that `.pivotignore` leaves out of an input directory don't count.

Pivot doesn't see:

- a file that comes into an input directory and is gone again before the stage ends,
- an input that is moved away, replaced and moved back, if another checkout links the same cached
  file meanwhile, or a file comes into the input directory after that or in the same moment,
- a directory above the inputs that is moved away, replaced and moved back,
- a write that moves no file time (see above).

## Checkout Modes

When restoring outputs from cache, Pivot supports three strategies,
tried in order of preference. The same order links each stage output to
its cache entry after the stage runs, and when a skipped stage restores it:

| Mode | How it works | Trade-off |
|------|-------------|-----------|
| `hardlink` | Hard link to cache file | Zero copy, but editing the file modifies the cache, and so does a `chmod` of it |
| `symlink` | Symbolic link to cache file; a directory output links to its tree | Zero copy, visibly a link, but editing a file through it modifies the cache, and so does a `chmod` through it |
| `copy` | Full file copy | Safe but uses disk space |

A file linked to its cache object has the object's mode, and an object has one mode. Pivot
publishes a single file's new object with mode 0555 when the file is executable and 0444 when
it is not, and an object downloaded from a remote is 0444. A single file that needs the other
executable bit than its object is a copy, with its bit, when `copy` is in the order, as in the
default order. With no `copy` in the order, its restore fails with `CacheModeCollisionError`
naming the file, and leaves the file's path as it was. A `chmod` through a hard link or a
symbolic link changes the cache object's mode, as it does for a file of a directory output.
Pivot does not prevent it: the next restore of a file that needs the other bit copies it, or,
with no `copy` in the order, fails as above.

When `symlink` is first in the order, a directory output is one symbolic link to its tree
under `trees/`. The tree's files are the cache objects themselves (hard links of them), so a
file made writable and edited in place through the link changes the cache, as in `hardlink`
mode. A file that cannot be a link is a private copy in the tree (see
[Content-Addressable Cache](#content-addressable-cache)). A marked tree is used where each of
its files is unchanged since the mark ([below](#a-cache-object-changed-outside-pivot)).

### A Cache Object Changed Outside Pivot

A program that writes to a linked output in place writes to the cache object too. Pivot looks at
each object before it uses it. It stores an object without write permission and with a
modification time earlier than the object's creation. If an object is writable, or its
modification time is not earlier than its creation, Pivot reads it. If it then holds other bytes
than its name says, a warning names it, and Pivot treats it as missing:

- the stage runs again, or `pivot pull` fetches the object, and the right file takes its place,
- `pivot checkout` and `pivot get` stop without writing the output, `pivot push` does not send
  it, and `pivot verify` reports it.

An edited output that is still there is treated as an edited copy: `pivot repro` replaces it, and
`pivot checkout` keeps it and stops. With `--force`, a checkout stops too, because no right file
is left to restore. `pivot checkout --only-missing` names an edited file in a directory, except
where the whole directory is one symbolic link: it skips that link without a look behind it.

Other outputs that link to the changed object keep the wrong bytes until they are restored. An
object that an earlier version of Pivot downloaded has a later modification time, so each command
that restores it reads it.

Pivot does not see a write after which the program takes the write permission away and sets the
modification time back to one before the object's creation. On a file system that keeps no
creation time, only the permission tells, so it does not see a write that leaves the object
read-only: by root, or by a program that takes the write permission away again.

### What a Restored File Looks Like

Each mode leaves a restored file with its cache object's modification time. Python loads a
module's cached bytecode (`__pycache__/<name>.<tag>.pyc`) wherever its header holds the source's
size and modification time in whole seconds, so bytecode compiled from other content of that
size and second would run in place of a restored module. A restore of a Python source file (a
suffix of `importlib.machinery.SOURCE_SUFFIXES`) therefore removes its bytecode, at each
optimization level, once it has restored the file: a stage output, a tracked file, `pivot
checkout` and `pivot get` alike. A directory output's restore replaces the whole directory, its
`__pycache__` directories included (`pivot checkout --only-missing` restores files in place only
where the directory holds no file its listing lacks), so it removes only its modules' bytecode
that a bytecode prefix (`PYTHONPYCACHEPREFIX`) keeps outside it. Where that bytecode cannot be
removed (in a `__pycache__` this user cannot search, say), the restore fails after it wrote the
file, and a prediction of the run says so.

The default order is `hardlink → symlink → copy`. A hard link refused because
the cache object already has as many links as the filesystem allows (65,000 on
ext4) makes that file a copy, even when `symlink` comes next or `copy` is not
in the order. Configure the order in `.pivot/config.yaml`:

```yaml
cache:
  checkout_mode: "copy"              # single mode
  checkout_mode: "hardlink,copy"     # fallback chain
```

Or override per-command:

```
$ pivot checkout --checkout-mode copy
```

### Deleting a project

A tree's root directory is read-only (mode 0o555), so `rm -rf <project>` on a project whose
cache is inside it and holds a tree exits 1 and leaves the trees. Give the owner write on every
directory of the project, then remove it:

```sh
find <project> -type d -exec chmod u+w {} +
rm -rf <project>
```

`find` changes the mode of directories only, never of a file. So a `cp -al` copy of the
project, whose files are hard links of the same inodes, keeps its read-only objects. Neither
command follows a symbolic link, so a cache outside the project (a `cache.dir` or
`PIVOT_CACHE_DIR` elsewhere) stays, with the trees and objects the project used. A collection
of that cache refuses while its register holds the deleted project's entry, and names the
entry. Delete it (see [A Cache Several Projects Share](#a-cache-several-projects-share)), and
`pivot gc` then collects what no other project names.

## CLI Commands

### `pivot status --explain`

Shows whether `pivot repro` would run, restore or skip each stage and why.
Local run-cache rows are considered only when no lock matches;
`--remote-run-cache` (or `remote.run_cache: true`) adds remote rows when no
local row is filed. A row hit is a restore, not an execution: text says
`RESTORE (local run cache)` or `RESTORE (remote run cache)`. A matching lock
whose outputs can be repaired from the cache says `RESTORE`; unavailable
locked outputs require `run`. A matching workspace says `SKIP`.

`pivot repro --dry-run` prints `would skip`, `would restore`, `would run`,
`would fail` or `would wait`. Its `--explain` takes precedence over `--dry-run`.
`pivot run --dry-run <targets>` and `pivot run --explain <targets>` predict
only the selected stages, using workspace bytes for inputs not produced by
another selected target, and read no remote row. Predictions run no
`before_run` hook. Nothing is restored or downloaded into the cache.


### `pivot checkout`

Restore tracked files and stage outputs from cache:

```
$ pivot checkout                   # restore all
$ pivot checkout demo/train        # restore specific stage outputs
$ pivot checkout --only-missing    # restore only missing files; never overwrite edits
$ pivot checkout --force           # overwrite existing data, never control paths
```

Checkout refuses targets that overlap this project's real Git/Pivot controls, or would replace
an in-project control-named directory, even with `--force`; see
[checkout's protected paths](../cli/index.md#pivot-checkout). A single tracked file under a
nested `.git`/`.pivot`, or ordinary data in the old `.pivot` marker after state moves, remains
restorable when it is not an actual control path.
For other targets, `--force` checks the required local cache objects before replacing an
existing file. If any object is missing, it names the missing hash and leaves
the workspace file unchanged.

Without `--force` or `--only-missing`, checkout refuses a file that exists with other content
than its record. A file whose bytes match its record and whose executable bit does not is
refused too, with a message that names the executable bit; `--force` restores the recorded bit,
and `--only-missing` skips the file.

### `pivot commit`

Record current outputs in lock files and cache without re-running:

```
$ pivot commit demo/train
```

Outputs a `pivot repro --no-commit` run wrote, unchanged since, are recorded
against the code that run ran, so a code edit made during or after it still
reruns the stage. They came from the inputs that run read, so when an input (its
bytes or its executable bit) or a param has changed since, `pivot commit`
refuses the stage, naming what changed, and records nothing for it: run it
again. (A stage whose lock already records those outputs with the current
inputs is committed as it is.) Other outputs (edited by hand, or written
another way) are recorded against the code on disk now, with a rerun mark (a
run imported a module its fingerprint does not cover) that the stage's lock or
`--no-commit` record holds for that code. When neither is of the code and the
inputs on disk now, one holds such a mark for other code, and the commit
carries no such mark, `pivot commit` refuses the stage and records nothing for
it: run it again.

### `pivot gc`

Remove the cache objects no record names (see
[What Keeps a Cache Object Alive](#what-keeps-a-cache-object-alive)):

```
$ pivot gc --dry-run               # what would go, and how much space it holds
$ pivot gc                         # collect, asking first on a terminal
$ pivot gc --yes                   # collect from a script or a CI job
$ pivot gc --projects ../other     # a cache this project and ../other share
```

A collection also prunes this project's run history to `core.run_history_retention`, the same
policy every pipeline run applies, and the run-cache rows that prune drops are counted in the
plan. A `--dry-run` prunes nothing and reports exactly what a real run would remove; a run
refused at the prompt (or without a terminal and without `--yes`) prunes nothing and removes
nothing. The first `pivot gc` of a project that has never cached anything finds no cache
directory, reports nothing to remove and exits 0.

A collection also removes each record of what a result's runs used
([What a stage uses and does not declare](#what-a-stage-uses-and-does-not-declare)) that is older
than `--grace-hours`, once one of its result's outputs is named by none of the records in
[What Keeps a Cache Object Alive](#what-keeps-a-cache-object-alive): nothing can restore that
result then. A result with no outputs keeps its records. The plan, its counts and `--dry-run`
leave these records out, and a collection that keeps every object removes none of them.

## Relationship to Other Concepts

The skip algorithm combines three input signals:

- **Code** — tracked by [fingerprinting](fingerprinting.md)
- **Parameters** — tracked via [parameters](parameters.md)
- **Data** — tracked via dependency hashes (see
  [dependencies](dependencies.md))

A stage is skipped only when all three match. Any single change is enough
to trigger re-execution.
