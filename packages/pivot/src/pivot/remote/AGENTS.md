# Pivot Remote

Remote cache storage on S3 and GCS (`push`, `pull`, `fetch`, `get`), and the GitHub and git
access behind `pivot import` and `pivot update`.

Tests: `uv run pytest packages/pivot/tests/remote -n auto`.

## Async I/O

- All network I/O here is async. A sync caller wraps the call in `asyncio.run()` at the CLI
  boundary (`cli/import_cmd.py`, `cli/update.py`).
- Run independent requests concurrently (`asyncio.gather()` or a task group) on one shared
  `aiohttp.ClientSession`; the functions in `import_artifact.py` take it as `session=`.
- HTTP goes through `aiohttp`, a direct dependency. `httpx` and `requests` are not dependencies,
  and `urllib.request` blocks the event loop.
- S3 (`storage.S3Remote`, aioboto3): one `aioboto3.Session()` per remote instance, and every
  method that opens a client runs on the process's one loop of S3 requests (`storage._S3Loop`,
  through `@_s3_client_method`), whichever thread or loop calls it; `_client` raises
  `RuntimeError` on any other loop, so a new method that opens a client takes the decorator too.
  Clients are opened one at a time under the instance's lock, so its session resolves its
  credentials once in a process for all its calls, concurrent first calls included; two
  instances of one remote resolve them once each. A caller cancelled mid-request waits for the
  request to end before its cancellation goes on (`storage._run_on_s3_loop`). Blocking work on
  that loop holds up every S3 request, so a file read or write, and a download's staging in the
  cache with its prefix lock (`cache.staged_cache_file`), runs through `keys.to_its_end`: on a
  thread, awaited to its end even on a cancel, so no `finally` closes a file or lets go of a
  lock that thread still uses. An assume-role profile's MFA prompt is asked on the thread that
  asked for the request (`storage._prompted`), not on the loop's daemon thread, so Ctrl-C there
  restores the terminal. One client per method call (`async with self._client()`), shared by a
  batch's concurrent tasks. Type the client as `types_aiobotocore_s3.S3Client`, imported under
  `TYPE_CHECKING` (stubs: `types-aioboto3[all]`, a dev dependency), not `Any`.
- GCS (`gcs.GCSRemote`, gcloud-aio-storage on aiohttp): one `aiohttp.ClientSession` per method
  call, and Pivot's own `aiohttp.ClientTimeout` on every storage request, because gcloud-aio's
  defaults are whole-request deadlines too short for large objects. Read the module docstring and
  `_upload` before you change uploads, retries or error text.

## Backends

- Callers use the `protocol.RemoteStorage` interface and get a backend from
  `protocol.open_remote(url)`, never from a backend class. `config.validate_remote_url` is the
  one URL grammar.
- What both backends must agree on lives once: the object key layout, hash validation, the
  digest, the atomic download, and a row's size limit, version and body read
  (`keys.MAX_ROW_BYTES`, `keys.RowVersion`, `keys.read_row_body`) in `keys.py`; the existence
  strategy, which object names are cache objects, and a failed transfer as
  `TransferResult(success=False)` in `batch.py`. The question which objects a remote lacks
  lives once too, in `batch.unavailable` (`batch.absent` for a push, which counts an archived S3
  object as held). A check on one object belongs in the backend's per-object
  coroutine.
- No push skips an object because the `remote:` index lists it: the plain transfer
  (`sync._plan_push`, for `push_dry_run` too) and a row push ask the remote through
  `batch.absent`. The index is a hint that plain `status` and `repro` read
  (`reads.unavailable`); a push (`sync._push_objects`) and `status --remote`
  (`sync.compare_status`) correct it.
- Never write a run-cache row unconditionally
  ([How a push writes a row](../../../../../docs/guides/remote-storage.md#how-a-push-writes-a-row)).
- No GCS error or log line carries an HTTP client exception's str or repr, or chains one as its
  cause: aiohttp's repr holds the request headers, and so the bearer token. Report the status and
  Google's message and raise `from None` (`gcs._describe`, `gcs._remote_error`).

## Auth and errors

- GitHub: `GH_TOKEN`, then `GITHUB_TOKEN`. S3: the standard AWS credential chain. GCS:
  Application Default Credentials; `STORAGE_EMULATOR_HOST` points it at an emulator.
- An error names the action, the location and the fix (the variable to set or the command to
  run), as `github.py` and `gcs._AUTH_ERROR_MESSAGE` do.

## Test fixtures

S3 tests use moto through `moto_s3_bucket`; GCS tests use fake-gcs-server through `gcs_bucket`,
which needs Docker (skipped locally without it, failed in CI). Both are in
`packages/pivot/tests/conftest.py`.
