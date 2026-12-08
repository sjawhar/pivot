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

Every downloaded file is checked against the hash it is stored under before it enters the local cache. A file that does not match is discarded and counted as failed (`Hash mismatch: expected …, got …`), and `pivot pull` exits without restoring anything. To repair the remote, delete that object from it, then run `pivot push` on a machine whose cache has a good copy and has not run `pivot push`, `pivot pull`, `pivot fetch`, or `pivot status --remote` against this remote for this object, nor completed a stage whose `pivot.read_by_hash` downloaded it from this remote. Pivot records hashes those commands upload, download, or find, and those a stage's reads downloaded when the stage completes (not when it fails), then skips recorded hashes. If every machine with a good copy has recorded it, delete `<state dir>/state.lmdb/` before pushing; this also clears run history and local caches. The check catches corruption in storage or transfer. It does not authenticate who wrote the file.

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
| Config (`.pivot/config.yaml`) | No | Yes (commit this) |

`<state dir>` is `core.state_dir`, which defaults to `.pivot`.

**Lock files and listings are the bridge.** A lock maps each stage output to a content hash; a
directory's members are in its committed listing file. Push uploads the listing object and the
files it names; pull downloads them. Always commit lock files and their listing files so other
machines know what to pull.

Pushing and pulling a target transfer the same files: the ones `pivot checkout` of that target restores, plus the objects a stage read with `pivot.read_by_hash` (its lock lists them under `reads`). A mapped stage instance also carries the producer listing a clone needs to expand it; fetch and pull get that listing only for the mapped stages the targets name, count it in their summary, and fail naming it when the remote lacks it. Pulling a stage does not fetch the outputs of the stages upstream of it or its inputs tracked with `pivot track`: checkout does not need them, but without them a later `pivot repro` recomputes those upstream stages, or stops naming a tracked input that is missing. Name them as targets too, or run an untargeted `pivot pull`, which fetches every file the committed `.pvt` files and stage locks reference, read without loading the pipelines: each lock's outputs and `reads` (an instance of a mapped stage included, whether or not it can expand now), and, for each lock this pivot can read, the outputs its stage's lock records at git HEAD. A file on the remote that nothing references any more, such as an output a later run superseded, is not fetched, and no command downloads the whole remote. An untargeted pull asks only for the referenced files the remote lists: one the remote lacks is no transfer failure, and checkout then names what it could not restore and exits 1, so `pivot pull || true` in CI still restores everything the remote holds. No pull fetches raw inputs committed to git (`data/raw/...`), metric outputs (git carries both), or files brought in with `pivot import`: those come from the source repo's remote, and `pivot update` refreshes them.

A target that is not a stage, stage output or tracked path fails, naming it. A push that cannot send a file the remote lacks, because the local cache no longer holds it, fails and names the file's hash. `pivot status --remote` counts the files an untargeted push would upload and the files an untargeted pull would download, as `pivot pull --dry-run` counts them.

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

**GCS** uses Application Default Credentials:

1. A service account key file named by `GOOGLE_APPLICATION_CREDENTIALS`
2. Your user credentials from `gcloud auth application-default login`
3. The attached service account on GCE, GKE, or Cloud Run (metadata server)

Pivot needs `storage.objects.get` and `storage.objects.list` to pull (Storage Object Viewer grants both). Pushing also needs `storage.objects.create` and `storage.objects.delete`: a push can overwrite an object that is already there (two machines pushing the same output at once, or a retry after a reply was lost), and an upload that overwrites an object requires `storage.objects.delete` ([IAM permissions for JSON methods](https://cloud.google.com/storage/docs/access-control/iam-json), Objects: insert). A create-only grant such as Storage Object Creator is therefore not enough; Storage Object User grants all four ([IAM roles](https://cloud.google.com/storage/docs/access-control/iam-roles)). `STORAGE_EMULATOR_HOST` points Pivot at a GCS emulator such as fake-gcs-server, which needs no credentials.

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
