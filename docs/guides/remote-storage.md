# Remote Storage

Share cached pipeline outputs across machines using S3 or Google Cloud Storage (GCS). Push outputs from your laptop, pull them in CI or on a teammate's machine — stages with matching [cached](../concepts/caching.md) outputs skip instead of re-running.

## Prerequisites

Install Pivot with the extra for your storage:

```bash
uv add "pivot[s3]"   # S3, through aioboto3
uv add "pivot[gcs]"  # GCS, through gcloud-aio-storage
```

Credentials come from each cloud's standard chain; see [Credentials](#credentials).

## Configure a Remote

```bash
# Add an S3 remote
pivot config set remotes.origin s3://my-bucket/pivot-cache

# Or a GCS remote
pivot config set remotes.origin gs://my-bucket/pivot-cache

# Set it as default
pivot config set default_remote origin
```

Verify with:

```bash
pivot config list
```

The remote URL is `s3://bucket/prefix` or `gs://bucket/prefix`.
Pivot rejects other schemes when setting a URL or validating the merged configuration.
Pivot refuses a URL holding any control character as a URL it cannot parse.
This includes C0, DEL, C1 and the 11 Unicode layout characters listed under
[Global Options](../cli/index.md#global-options).
The bucket part is the text between `://` and the first `/`, as written.
Pivot refuses a bucket part with `@`, or with `:` unless it names an S3 access point ARN.
The ARN exception applies only to `s3://`, to a bucket part of the form
`arn:<aws partition>:s3[-object-lambda|-outposts]:<region or empty>:<12-digit account>:[outpost:<id>:]accesspoint:<name>`,
such as:

- Access point: `arn:aws:s3:us-west-2:123456789012:accesspoint:myap`
- Object Lambda: `arn:aws:s3-object-lambda:us-west-2:123456789012:accesspoint:myap`
- Multi-Region: `arn:aws:s3::123456789012:accesspoint:myap.mrap`
- Outposts: `arn:aws:s3-outposts:us-west-2:123456789012:outpost:op-0123456789abcdef0:accesspoint:myap`

Other AWS partitions, such as `aws-cn` and `aws-us-gov`, also work.
An `arn:` prefix alone does not exempt a colon.
No bucket name or access point alias holds `@` or `:`.

In a merged-config refusal, a remote URL shows only `<scheme>://***`, with no bucket or prefix, whatever the reason: user-info, an empty bucket part, another scheme, a `gs://` bucket name that Cloud Storage does not allow, or the remote's name.
This also applies to YAML `!!binary` URLs and literal `***@` user-info.
Nothing after the scheme appears, even when a password holds a space, `/`, or another `@`.
For example, both `s3://user:secret@bucket/prefix` and `s3://key:se/cret@bucket/prefix` show as `s3://***`.
A URL whose text before `://` is not a scheme, or that has no `://`, shows as `***`.
In these errors, a refused remote value that is neither text nor bytes, such as a list, a mapping, a YAML `!!set` or a YAML-tagged value, shows only its kind (`a list`, `a mapping`, `a set`, `a tagged value`), never its contents.
Commands that read the merged configuration, such as `status`, `doctor`, `config list` and
`remote list`, exit 1; the config error's key and file identify the remote, unless its name is
masked as `remotes.***` (below), when only the file does.
For a valid remote name, use `pivot config set remotes.<name> <url>` to replace the value, or
`pivot config unset remotes.<name>` to remove it, even when the stored URL is refused.

Pivot checks each remote name against its whole text, so a name with a final newline is refused.
A refused remote name that holds `@`, `:`, `/` or any control character shows as `***`: in a
merged-config refusal, in both the dotted key (`remotes.***`) and the rule, and in a
`config set remotes.<name>` refusal, as `'***'`. Other invalid names, such as `my.remote!`,
`bad name` and `[key]`, stay visible.
An invalid key still makes `config get`, `config get --json` or `config unset` exit 1;
their `Unknown config key` error shows an unsafe remote name as plain `remotes.***`.

Raw inspection under a valid key with `config get`, or a file listing with `config list --local`
or `--global`, keeps the supported remote value forms readable with exit 0, including in JSON.
It leaves the file unchanged. Raw listings show masked names as `***:<n>`, where `<n>` is the
1-based position among all of that file's remote entries, accepted entries included. Text and
JSON use the same placeholder for a masked name. A number, boolean or null name shows in JSON as
JSON writes it (`true`, `null`, `Infinity`) and in text as `True`, `None` or `inf`. In JSON, a
name whose text an earlier entry already holds (such as a YAML integer `7` and a string `'7'`)
shows as `***:<n>`. A literal `***` stays
literal; a literal `***:2` is unsafe because it contains `:` and is masked with its actual
position. No entry is lost in the JSON object. Refusal lines continue to use plain `***`, not an
ordinal.

Valid URLs stay whole in raw output; refused or unparsed URLs use the scheme-only mask.
Bytes and YAML-tagged scalars are checked through their URL content; bytes keep their
`b'...'` wrapper. For example, a valid binary URL shows as `b's3://good/x'`, and a refused one
as `b's3://***'`. JSON writes the same text value as ordinary output for both bytes and tagged
scalars. A remote list, mapping or YAML set shows only its kind, without parsing its contents;
this also covers a whole `remotes` list or set. Sets show as `a set` in both raw output and
merged-config errors. Other stored values retain general free-text URL redaction. JSON writes
every other value it cannot hold, such as a date, a timestamp or a set, as the text ordinary
output shows ([`pivot config list`](../cli/index.md#pivot-config-list)).

Pivot reads no credentials from a remote URL.
Use each cloud's standard credential chain (see [Credentials](#credentials)).
Pivot stores cached files under the prefix by content hash, with the same layout on both clouds:
`<prefix>/files/ab/cdef…` for hash `abcdef…`.

## Push Outputs

After running your pipeline locally, upload cached outputs to the remote:

```bash
pivot repro
pivot push
```

Output:

```
Pushed to 'origin': 3 transferred, 0 skipped, 0 failed
```

Before `pivot push` skips a file, it asks the remote itself whether it holds it, not its local
record of what the remote holds. It asks about every file the push considers in one batch: below
50 files, one existence request per file; from 50 files, one listing of each two-character prefix
their hashes start with (`<prefix>/files/ab/`), which ends once it has found every file of the
push under that prefix. A file deleted from the remote is therefore sent again from the local
cache. `pivot push --dry-run` asks the same way and sends nothing.

### Selective Push

```bash
# Push outputs from specific stages only
pivot push train

# Push a specific file
pivot push model/best.pkl

# Preview what would be uploaded: the files the remote does not hold yet
pivot push --dry-run

# More parallel uploads for large caches
pivot push --jobs 40
```

### Options

| Option | Description |
|--------|-------------|
| `-r`, `--remote` | Target a named remote instead of the default |
| `-n`, `--dry-run` | Show what would be pushed without uploading |
| `-j`, `--jobs` | Number of parallel upload threads |

## Pull Outputs

On another machine, download cached outputs and restore them to the workspace:

```bash
pivot pull
```

`pivot pull` combines two operations: **fetch** (download from the remote to local cache) and **checkout** (restore files from local cache to workspace). This mirrors `git pull` = `git fetch` + `git merge`.

```
Fetched from 'origin': 3 transferred, 0 skipped, 0 failed
Restored 3 file(s)
```

After pulling, `pivot repro` skips stages whose outputs are already present and match their lock file hashes.

Every downloaded file is checked against the hash it is stored under before it enters the local cache. A file that does not match is discarded and counted as failed (`Hash mismatch: expected …, got …`), and `pivot pull` exits without restoring anything. To repair the remote, delete that object from it, then run `pivot push` on a machine whose cache has a good copy: that push finds the object missing and sends it again. The check catches corruption in storage or transfer. It does not authenticate who wrote the file.

### Selective Pull

```bash
# Pull outputs for specific stages
pivot pull train

# Pull a specific file
pivot pull model/best.pkl

# Preview what would be downloaded
pivot pull --dry-run
```

### Options

| Option | Description |
|--------|-------------|
| `-r`, `--remote` | Pull from a named remote instead of the default |
| `-n`, `--dry-run` | Show what would be downloaded |
| `-j`, `--jobs` | Number of parallel download threads |
| `-f`, `--force` | Overwrite existing workspace files |
| `--only-missing` | Only restore files that don't exist on disk (the default without `--force`); a directory is replaced when every changed or extra file is pivot's own earlier output (an extra empty directory holds nothing to lose), and refused (naming the files) when one holds a local change the cache lacks |
| `--checkout-mode` | `symlink`, `hardlink`, or `copy` (default: project config) |

## Fetch and Checkout Separately

For more control, split the two steps:

```bash
# Download to local cache only (no workspace changes)
pivot fetch

# Restore from local cache to workspace
pivot checkout
```

This is useful when you want to pre-populate the cache without touching the working tree, or restore specific files after fetching.

```bash
# Fetch everything the checkout references, then selectively checkout
pivot fetch
pivot checkout model/best.pkl
pivot checkout --only-missing
```

## What Gets Transferred

| Data | Pushed/Pulled | Version controlled |
|------|---------------|-------------------|
| Cache files and directory listing objects (`<state dir>/cache/files/`) | Yes | No (`.gitignore`) |
| Lock files and directory listings (`<state dir>/stages/**/*.lock`, `<state dir>/stages/**/*.listing`) | No | Yes (commit both) |
| Run-cache rows (`<prefix>/ac/<stage>/<run key>.json` on the remote, `runcache:` entries in `<state dir>/state.lmdb` locally) | Only with `--remote-run-cache` or `pivot repro --push` ([Sharing Run-Cache Rows](#sharing-run-cache-rows)) | No |
| What the runs that made a result used without declaring it (`<prefix>/ac/<stage>/<result key>.json` on the remote, `<state dir>/cache/used/` locally) | With `core.watch_undeclared` on (below) | No |
| Config (`.pivot/config.yaml`) | No | Yes (commit this) |

`<state dir>` is `core.state_dir`, which defaults to `.pivot`.

**Lock files and listings are the bridge.** A lock maps each stage output to a content hash; a
directory's members are in its committed listing file. Push uploads the listing object and the
files it names; pull downloads them. Always commit lock files and their listing files so other
machines know what to pull.

Pushing and pulling a target transfer the same files: the ones `pivot checkout` of that target restores, plus the objects a stage read with `pivot.read_by_hash` (its lock lists them under `reads`). A mapped stage instance also carries the producer listing a clone needs to expand it; fetch and pull get that listing only for the mapped stages the targets name, count it in their summary, and fail naming it when the remote lacks it. Pulling a stage does not fetch the outputs of the stages upstream of it or its inputs tracked with `pivot track`: checkout does not need them, but without them a later `pivot repro` recomputes those upstream stages, or stops naming a tracked input that is missing. Name them as targets too, or run an untargeted `pivot pull`, which fetches every file the committed `.pvt` files and stage locks reference, read without loading the pipelines: each lock's outputs and `reads` (an instance of a mapped stage included, whether or not it can expand now), and, for each lock this pivot can read, the outputs its stage's lock records at git HEAD. A file on the remote that nothing references any more, such as an output a later run superseded, is not fetched, and no command downloads the whole remote. An untargeted pull asks only for the referenced files the remote lists: one the remote lacks is no transfer failure, and checkout then names what it could not restore and exits 1, so `pivot pull || true` in CI still restores everything the remote holds. No pull fetches raw inputs committed to git (`data/raw/...`), metric outputs (git carries both), or files brought in with `pivot import`: those come from the source repo's remote, and `pivot update` refreshes them.

A target that is not a stage, stage output or tracked path fails, naming it. A push that cannot send a file the remote lacks, because the local cache no longer holds it, fails and names the file's hash. `pivot status --remote` counts the files an untargeted push would upload and the files an untargeted pull would download, as `pivot pull --dry-run` counts them.

With `core.watch_undeclared` on, the record of what the runs that made a result used without
declaring it ([What a stage uses and does not declare](../concepts/caching.md#what-a-stage-uses-and-does-not-declare))
goes with the result. `pivot push` sends the records that the cache has of the result each
pushed stage's lock records, and `pivot repro --push` those of each stage it pushes; where
either sends a stage's row, its records go before it. `pivot pull` and `pivot fetch` bring the
remote's records of the result each pulled stage's lock records into the cache, and a row read
under `--remote-run-cache` brings those of the row's result (a prediction writes them nowhere).
The remote keeps one object for each result, with its five newest records, fewer where they
would not fit in 16 MiB; a result whose newest record alone does not fit fails the push. A push reads that
object, adds the cache's records and writes it only while it is still the version it read (S3
`If-Match` on its ETag, GCS `ifGenerationMatch` on its generation); an object that another writer
changes before each of ten attempts fails the push. A record request that fails fails `pivot
push`, `pivot pull` and `pivot fetch` (exit 1), naming the stage (`Cannot fetch what the run of
p/first used: …`), and a pull then checks out nothing. Under `pivot repro --push` and `pivot push
--remote-run-cache` it fails that stage's push, and no row of it is sent. Under `pivot repro
--remote-run-cache` it makes the row a miss, and
the stage runs ([When a row restores nothing](#when-a-row-restores-nothing)). A dry run, a command
that finds no pipeline, and every command with the setting off send and read no record. A record
holds the value of a variable as a digest made with a key that is public, so whoever can read the
remote can check a guess at a short value.

## Sharing Run-Cache Rows

A pull restores a stage's outputs only where a committed lock file names them. A stage's
[run-cache](../concepts/caching.md#the-skip-decision) row names the outputs one run of the
stage wrote, filed under the stage's run key: a hash of its code fingerprint, params, input hashes
(each single file's with its executable bit) and output specs. With `--remote-run-cache`, the
remote holds these rows beside the cache objects, so in a clone at any path, a stage that no lock
file matches is restored with no run when its code, params and inputs are the ones a run on
another machine had.

Local rows are considered when eligible and no lock matches, for execution
and predictions. `--remote-run-cache` or `remote.run_cache: true` adds remote
rows; it does not enable local caching. A matching lock is checked first:
unavailable locked outputs make the stage run without reading either row
tier. Only when no local row is filed at the key may the remote be read.
A filed but unusable local row makes the stage run with the lock comparison's
reason, without probing the remote. `pivot run` and
`pivot.api.stage_decisions(single_stage=True)` read no remote row, whatever
the setting.

On the machine that ran the pipeline, push each stage's objects, then its row:

```bash
pivot repro
pivot push --remote-run-cache
```

```
Pushed to 'origin': 2 transferred, 0 skipped, 0 failed
Run-cache rows to 'origin': 2 created, 0 already on the remote, 0 repaired, 0 replaced, 0 unreadable, 0 without a row, 0 failed
```

Or let the run push each stage's objects and row as soon as the stage finishes, so a run that
stops later keeps each stage it finished:

```bash
pivot repro --push
```

```
Run-cache rows pushed to 'origin': 2 created, 0 already on the remote, 0 repaired, 0 replaced, 0 unreadable, 0 without a row, 0 not committed, 0 failed
```

In another clone, see which stages the remote's rows restore (nothing is restored and nothing from the
remote enters the cache or is written to disk: a directory listing the cache lacks is read from the
remote into memory), then restore them:

```bash
pivot status --remote-run-cache
pivot repro --remote-run-cache
```

```
Pipeline Status
  2 stages: 2 cached, 0 stale
  ⇣ 2 stages in the remote run cache: p/first, p/second
```

`pivot status --remote-run-cache --json` gives such a stage
`"outcome": "run_cache"`, the full `"run_key"`, `"reason": "remote run cache"`
and a final `"source": "remote"`. `pivot repro --dry-run --remote-run-cache`
prints `would restore (remote run cache)`; explain text says
`RESTORE (remote run cache)`. A local row gives `run_cache` too, with reason
`local run cache`, and is considered even without the remote option.
`pivot pull --remote-run-cache` fetches the row of each
stage pulled that has no lock, with the objects it names, and files it in the local run cache;
it writes no lock and checks out nothing for that stage, and the next `pivot repro` restores it
with no run. Its row step keeps to the pull's limit on requests at once, `--jobs`, else
`remote.jobs`: the walk that reads each row asks whether its objects exist and reads its
directory listings within it, and so do the walk that expands a mapped stage and the downloads
of each row's objects. `pivot repro --remote-run-cache` keeps to neither:
each coordinator settle fetches its stage's row with the backend's default of
20 requests at once, then restores it under artifact locks. A stage the
pull fetches no row for is named with why (the stale stage above it, or its own reason), with
each URL's credentials shown as `***`. The pull's row line counts the stages whose rows it
fetched, those with no row it can fetch, and those whose row it found but whose objects it could
not fetch, which it names with why and which fail the pull (exit 1). With no targets, the file
transfer before the rows fetches only what the clone references, nothing of a stage with no
lock, so here the objects come with the rows:

```
Fetched from 'origin': 0 transferred, 0 skipped, 0 failed
Run-cache rows from 'origin': 2 fetched, 0 without a row, 0 failed
  p/first: row fetched; pivot repro restores it with no run
  p/second: row fetched; pivot repro restores it with no run
```

A row restored from the remote is kept in the local run cache with the run id `__remote__`, by a
`pivot repro --no-commit` run too, and no prune of run history removes it.

### Where rows live

A row is a JSON object at `<prefix>/ac/<stage>/<run key>.json`, beside `<prefix>/files/`, for
example `s3://team-bucket/pivot-cache/ac/p/first/38fe83ea…48bfe.json`. The run key is 64 hex
characters, the whole SHA-256 of the stage's inputs; the local run cache files its rows under
its first 16 characters. The key holds each single-file input's executable bit and a marker of
this key format, so it differs from the key an earlier Pivot, which recorded no executable bits,
computed for the same inputs, a stage with no file input included: a row such a Pivot pushed is
never read
([Records written before Pivot recorded executable bits](../concepts/caching.md#records-written-before-pivot-recorded-executable-bits)).
The same folder holds the records of what a run used
([What Gets Transferred](#what-gets-transferred)), one object for each result, under a key of 64
hex characters too: a SHA-256 of the result's local run-cache key and the hash of each of its
outputs, which no row read finds.

### How a push writes a row

- A push writes a stage's row only once the remote holds every object the row names. It asks
  the remote itself, not its local record of what the remote holds, and first sends each object
  the remote lacks: from the local cache, or, for a committed directory listing the cache lacks,
  from the listing file's bytes read into memory, storing nothing in the cache.
- A row is written create-only (S3 `If-None-Match: *`, GCS `ifGenerationMatch=0`): the first
  writer's row stays.
- A push that finds a row already at the key asks the remote the same way for each object that
  row names, but for the push's own objects, which it just confirmed, and sends again each one
  the remote lacks that the local cache holds, or that a committed listing gives (`repaired`).
- A row that then still names an object the remote lacks is replaced by the push's own row,
  only while it is still the version the push read (S3 `If-Match` on its ETag, GCS
  `ifGenerationMatch` on its generation; `replaced`). A row another writer rewrites before each
  of three attempts fails the push, naming the row.
- A stage pushed with no row to send, for example no local row at its lock's run key, a local
  row there that names other outputs or reads than the lock (the push confirms only the lock's
  objects; an output's executable bit counts), a lock that records no hash of a dependency added
  since the stage last ran, a lock that records a single file with no executable bit (an earlier
  Pivot wrote it; the push says so), or a metric output, counts as `without a row`. A request
  for the row that fails, an object in neither the local cache nor the remote, or a lock, a
  directory listing it records or a local row that cannot be read fails the push (exit 1),
  naming the stage and why; `pivot push` names
  every such stage. A row at the key that no restore reads is left and counted
  `unreadable`, never `already on the remote` (see below): one this Pivot cannot read (it does
  not parse, it is over 16 MiB, or the objects it names cannot be known: a directory that an
  older Pivot's row lists inline, a directory record without its size), or one that names
  other outputs than the stage declares.
- `pivot push --remote-run-cache --dry-run` decides each stage's row as the push does, by the
  same rules, and writes nothing: it sends, replaces or deletes no object or row, and stores
  nothing in the remote index or in the cache (but the inline listings of a lock an older Pivot
  wrote, which the run and every other command that reads such a lock store, except `pivot
  status`, `pivot verify` and the predictions of a run). It asks the remote itself for each
  stage's objects, counting a committed listing the cache lacks as one the push sends from
  memory, then reads the row already at the stage's key, its bytes alone, and checks it as the
  push checks it. A directory listing that row names and the cache lacks is taken from such a
  committed listing, else read from the remote into memory when the remote holds it, writing
  nothing to disk; each listing is checked against the row's file count and size for
  its directory. It names on stderr each stage the push would name, in the same words, and exits
  1 where the push would fail; a row the push would leave `unreadable` is named and does not
  fail it. It does not foresee an upload or a write failing later, or another writer changing
  the row in the meantime.
- `pivot push --remote-run-cache` and `pivot repro --push` push several stages at once and share
  one limit on requests at once between them: `pivot push`'s `--jobs`, else `remote.jobs`, and
  `remote.jobs` for `pivot repro --push`. About its square root of stages go at once, each with
  as many requests at once, so the requests in flight stay within that limit. `pivot push
  --remote-run-cache --dry-run` sends its requests for each stage's objects, row and listings in
  the same way.

### Options and keys

| Command | Option | What it does with rows |
|---------|--------|------------------------|
| `pivot repro` | `--remote-run-cache` | Restores a stage that no lock matches and the local run cache has no row for from the remote's row |
| `pivot repro` | `--push` | Pushes each stage's objects and row as the stage finishes; refused with `--dry-run` and `--explain` (exit 2) |
| `pivot status`, `pivot repro --dry-run`, `pivot repro --explain` | `--remote-run-cache` | Shows each stage that the local run cache's row or the remote's would restore as cached, restoring nothing and putting nothing from the remote into the cache |
| `pivot push` | `--remote-run-cache` | Sends each pushed stage's row after its objects |
| `pivot pull` | `--remote-run-cache` | Fetches the row of each pulled stage that has no lock, with its objects, and files it locally |

Rows go to and come from the default remote; `pivot push` and `pivot pull` use the remote
`-r NAME` names. The config key `remote.run_cache` turns `--remote-run-cache` on for each of
these commands, and `remote.push_on_repro` turns on `pivot repro --push`;
`--no-remote-run-cache` and `--no-push` turn them off for one command:

```bash
pivot config set remote.run_cache true
pivot config set remote.push_on_repro true
```

An option or key with no usable remote (none configured, several and no `default_remote`, or
the cloud's extra not installed) is refused, exit 1, naming the setting to fix:

```
Error: --remote-run-cache needs a usable remote: No remotes configured. Use 'pivot config set remotes.<name> <url>' to add one.
```

`pivot repro --watch`, `--serve` and `--tui` take neither option, with `--dry-run` or `--explain`
too: given `--push` or `--remote-run-cache`, `pivot repro` exits 2 before anything runs, and with
either key true such a run reads and pushes no row and says so once on stderr. Explicit
`--no-push` and `--no-remote-run-cache` override their keys and remain accepted in those modes.
`pivot fetch` and `pivot run` take neither option and ignore both keys. With no option and both
keys false (the default), no command reads or writes a remote run-cache row; the records of what
a run used go with `core.watch_undeclared` alone ([What Gets Transferred](#what-gets-transferred)).

### When a row restores nothing

A stage reads the remote's row only when no lock matches it and the local run cache has no row
at its key; under `--force`, and for a stage with a metric or an incremental output, no row is
read. A stage whose key has no row on the remote runs. Any other row that cannot restore its
stage (one this Pivot cannot read, a row over 16 MiB among them, one that names other outputs
than the stage declares, an object the remote lacks or whose bytes do not match its hash, a
request the remote refuses or fails) is named on stderr, and the stage runs:

```
Stage 'p/first': remote run cache miss at s3://team-bucket/pivot-cache/ac/p/first/38fe83ea…48bfe.json: the row cannot be read: Expecting value: line 1 column 1 (char 0). The stage runs.
```

A remote that cannot be reached is named once (`Remote 'origin' (…) cannot be reached: …`).
Such a remote is one Pivot cannot connect to, one whose connection fails with a network error
(a reset, for example) before it starts its answer to a row read, or one that makes no progress
on a row read for 60 seconds. This is not a deadline for reading the entire row. S3 retries the
request up to `remote.retries` times but does not retry a stalled response body. GCS retries
the whole read (request and body) up to `remote.retries` times.

The stage's settle that finds the remote unreachable sets a flag for the run before reporting
it. A settle that checks the flag after it is set sends no row request. A read that already
passed the check may still send its first request and wait for its retries.

A connection the remote closes without an answer, and an answer that breaks off part-way, are
failed requests like any other: the stage is named and runs, and the next stage asks the remote
again. An object download whose answer times out still fails only that object.

An S3 object whose restore has not completed, archived in GLACIER or DEEP_ARCHIVE or in an
archive tier of INTELLIGENT_TIERING (Archive Access or Deep Archive Access), counts as held for
a push, which does not send it again, but no row read can download it: `pivot repro`'s download
is refused (403 `InvalidObjectState`), and `pivot status` and the other predictions, which read
each object's storage class, archive tier and restore state, name the same miss. Restore the
object (`aws s3api restore-object`), or delete it and push it again. Glacier Instant Retrieval
objects, Intelligent-Tiering objects in its other tiers, and Cloud Storage objects in every
storage class, serve reads at once.

To read those, a prediction asks S3 about each object a row names, other than a listing, that the
local cache lacks. Below 50 such objects it sends one HEAD each, as `pivot repro`'s check of the
row does. From 50 up, both list each two-character key prefix once instead, and a prediction
also sends one HEAD for each object it asks about whose listed storage class is GLACIER,
DEEP_ARCHIVE or INTELLIGENT_TIERING, since a listing names the class but not the archive tier or
restore state. So in a bucket that keeps its objects in Intelligent-Tiering, each prediction of
such a row sends one HEAD per object it asks about beside the listings, where `pivot repro`
sends none. Cloud Storage needs no such request.

To clear a broken row:

- A row this Pivot cannot read, or one that names other outputs than the stage declares (see
  [How a push writes a row](#how-a-push-writes-a-row)): a push leaves it and names it with the
  command that deletes it,
  `… so this push leaves it; delete it with 'aws s3 rm s3://…/ac/p/first/….json' and push
  again` (`gcloud storage rm` on GCS). Delete it, then run `pivot push --remote-run-cache
  <stage>` on a machine whose current lock of the stage is at that row's run key (the same
  code, params and inputs) and whose local run cache holds a row at that key.
- A row that names an object the remote lost: run `pivot push --remote-run-cache <stage>` on a
  machine whose current lock of the stage is at that row's run key. The push first sends each
  object that lock names that the remote lacks and the local cache holds, or that a committed
  listing gives, whether or not the local run cache has a row at the key. With a local row
  there too, it then reads the remote's row and sends again each object that row names that
  the remote lacks and the cache holds or a committed listing gives
  (`repaired`), and replaces a row that still names an object no one can send with its own
  (`replaced`).
- An object whose bytes do not match its hash: delete the object from the remote and push it
  again, as for a [pull](#pull-outputs).

## Multiple Remotes

```bash
# Add a second remote (remotes may be on different clouds)
pivot config set remotes.backup gs://backup-bucket/pivot-cache

# Push to a specific remote
pivot push --remote backup

# Change the default
pivot config set default_remote backup
```

List configured remotes:

```bash
pivot remote list
```

## Credentials

No Pivot-specific credential configuration is needed: each cloud's standard chain applies.

**S3** uses the standard AWS credential chain:

1. Environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`)
2. AWS credentials file (`~/.aws/credentials`)
3. IAM roles (EC2, ECS, Lambda)
4. SSO/profile via `AWS_PROFILE`

If `aws s3 ls` works, `pivot push` works.

An assume-role profile with `mfa_serial` asks for a code when a remote session first resolves
its credentials. Predictions reuse one successful session per remote; a run opens a new session
for each run-cache row it fetches and can ask again for each row. If an initial MFA attempt
leaves no credentials (the prompt is abandoned, reaches EOF, fails or is interrupted, the code
is refused, or the request is cancelled before STS answers), Pivot replaces that session before
another client opens, so its next request can ask again. Credentials already obtained keep their
normal refresh behavior. A code that cannot be read, for example at the end of input with no
terminal, makes the run-cache row read a miss: the stage runs, and its reason names the error.
Other S3 requests in the process wait while the prompt reads the code. A run's run-cache row
reads log no line of the AWS libraries on stderr, at any level and with `--verbose` too, as a
stage's own process logs none there. A library warning a row read logs (WARNING or above)
belongs to its stage, as one from the stage's own process does: `--show-output` streams it under
the stage's name once the stage has started, the report shows it under a stage that ran, and no
`--json` event carries it. A stage that never started shows none, and Pivot prints no miss line
for it. Records below WARNING show nowhere, and a record that a filter on the library's logger
drops gives no line.

Pivot shows the prompt where Ctrl-C can end it. A Python API call shows it on the calling
thread, also when it is called from a running event loop. A `pivot repro` remote-run-cache
prompt reads on a thread of its own, and prompts show one at a time. While one waits, stages
that read no remote go on; a stage whose settle reads the remote, and every other S3 request of
the process, waits until the code is entered or the prompt is ended. One Ctrl-C ends the prompt
with terminal echo restored and stops the run: no other prompt of the run shows after it,
however many stages were reading rows, and Pivot prints no miss line for the stages the Ctrl-C
cancels, nor the warning of the credential refresh the Ctrl-C ended, on stderr or under the
stage with `--show-output`; a stage that had started shows, with `--show-output`, the library
warnings its row read logged before the stop. A `--watch`, `--serve` or `--tui` session reads no
remote run cache, so it shows no such prompt. At a prompt in a command such as `pivot status` or
`pivot repro --push`, or in a Python API call, the first Ctrl-C cancels the work while the
prompt keeps reading, and the second ends the prompt with terminal echo restored. A stage that
calls `read_by_hash` in its worker ends the prompt at the first Ctrl-C. A prompt that no Ctrl-C
reaches, such as one on a thread a program started, ends when you press Enter. If the process
ends while that prompt reads on a daemon thread, terminal echo stays off, and a prompt that
reads stdin itself (below) also leaves the terminal non-canonical: until something resets it
(`stty sane`), a read there returns at once with nothing, which a program takes as the end of
its input.

Where no `/dev/tty` opens and stdin is a terminal, every prompt reads the code as a `pivot repro`
prompt does there, at the terminal opened by its name or at stdin itself: one in `pivot status`, a
dry run or a Python API call too, where `getpass` would read stdin's own file description, so a
code typed on a stdin another program left non-blocking is read and the same keys give each
command the same answer. Where stdin's terminal does not open by its name, the prompt reads stdin
itself and edits the line as Linux's terminal does: erase, kill, word erase, literal next, the
terminal's end-of-line characters, and Ctrl-D, which on an empty line ends the input. A literal
next before Ctrl-C, Ctrl-\, Ctrl-Z, Ctrl-S or Ctrl-Q does not make that key text there: the
terminal still acts on it. On macOS, `^T` and `^R` are typed as text there, and word erase takes a
word as Linux does, not up to the last blank. On Linux the prompt there sees a hangup of that
terminal as the end of input; on macOS, where `poll` cannot wait on a terminal, and on gVisor on
any route, it does not. Such a process mostly has no controlling terminal, so a hangup sends it no
SIGHUP, and a `^C` typed at that terminal reaches it neither as a signal nor as a key: the
terminal takes the `^C` and signals its own foreground process group. Where the prompt sees no
hangup, it waits for a line, the end of input, a SIGINT sent to the process, or, in a `pivot repro`,
the run's stop.

**GCS** uses Application Default Credentials:

1. A service account key file named by `GOOGLE_APPLICATION_CREDENTIALS`
2. Your user credentials from `gcloud auth application-default login`
3. The attached service account on GCE, GKE, or Cloud Run (metadata server)

Pivot needs `storage.objects.get` and `storage.objects.list` to pull (Storage Object Viewer grants both). Pushing also needs `storage.objects.create` and `storage.objects.delete`: a push can overwrite an object that is already there (two machines pushing the same output at once, or a retry after a reply was lost), and an upload that overwrites an object requires `storage.objects.delete` ([IAM permissions for JSON methods](https://cloud.google.com/storage/docs/access-control/iam-json), Objects: insert). A create-only grant such as Storage Object Creator is therefore not enough; Storage Object User grants all four ([IAM roles](https://cloud.google.com/storage/docs/access-control/iam-roles)). `STORAGE_EMULATOR_HOST` points Pivot at a GCS emulator such as fake-gcs-server, which needs no credentials.

Run-cache rows ([Sharing Run-Cache Rows](#sharing-run-cache-rows)) need object create and get on
both clouds: a row is read with a get (`storage.objects.get`; S3 `s3:GetObject`) and written
only where no object is (`storage.objects.create`; S3 `s3:PutObject`). A push that replaces a
row naming a lost object overwrites it, which on GCS also needs `storage.objects.delete`, as an
object upload that overwrites does. On S3, rows also need `s3:ListBucket` on the bucket: without
it S3 answers a get of a key that holds no row with 403, not 404, so each stage with no row on
the remote still runs but is named on stderr as a read the remote refused.

With `core.watch_undeclared` on, the records of what a run used
([What Gets Transferred](#what-gets-transferred)) need the same permissions, on S3
`s3:ListBucket` too. Without it, `pivot pull` and `pivot fetch` fail for each stage whose result
has no record on the remote, `pivot push` and `pivot repro --push` fail for each stage whose
records are not on the remote yet, and a row whose result has no record there is a miss, so its
stage runs. A push that adds records to a result's object overwrites it, which on GCS needs
`storage.objects.delete`.

`remote.retries`, `remote.connect_timeout`, and `remote.jobs` apply to both clouds.

## GitHub Actions

For a complete GitHub Actions workflow, see the [CI Integration guide](ci-integration.md).
The key remote commands for CI are:

```bash
# In CI: pull cached outputs before running
pivot pull || true

# After successful run on main: push to remote
pivot push
```

## Typical Team Workflow

**Developer (local):**

```bash
# Iterate on a feature branch
pivot repro
pivot push
git add "<state dir>/stages"
git commit -m "Update pipeline outputs"
git push
```

**CI (after merge to main):**

```bash
pivot pull
pivot repro       # Only changed stages run
pivot push        # Update cache for the team
```

**Teammate (pulling latest):**

```bash
git pull
pivot pull        # Download cached outputs
pivot repro       # Instant — everything is cached
```

## Troubleshooting

**Push/pull fails with access denied:**

```bash
aws sts get-caller-identity              # S3: verify credentials
aws s3 ls s3://your-bucket/              # S3: verify bucket access
gcloud auth application-default login    # GCS: refresh Application Default Credentials
gcloud storage ls gs://your-bucket/      # GCS: verify bucket access
```

A GCS permission error names the object and the missing permission, for example `Permission 'storage.objects.create' denied`.

**Cache miss after pull — stages re-run unexpectedly:**

Lock files may be out of sync. Ensure the lock files under `<state dir>/stages/` are committed:

```bash
git add "<state dir>/stages"
git commit -m "Sync lock files"
```

**Slow transfers:**

Increase parallelism:

```bash
pivot push --jobs 40
pivot pull --jobs 40
```

Or set the default: `pivot config set remote.jobs 40`.

## Related

- [Caching](../concepts/caching.md) — content-addressed caching and skip detection
- [Cross-Repo Import](./cross-repo-import.md) — import artifacts from other Pivot projects
- [CI Integration](./ci-integration.md) — more CI patterns and providers
