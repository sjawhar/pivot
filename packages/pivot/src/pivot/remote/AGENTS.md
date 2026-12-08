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
- S3 (`storage.S3Remote`, aioboto3): one `aioboto3.Session()` per instance, one client per method
  call (`async with self._client()`), shared by a batch's concurrent tasks. Type the client as
  `types_aiobotocore_s3.S3Client`, imported under `TYPE_CHECKING` (stubs: `types-aioboto3[all]`,
  a dev dependency), not `Any`.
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
  `TransferResult(success=False)` in `batch.py`. A check on one object belongs in the backend's
  per-object coroutine.
- A run-cache row lives at `<prefix>ac/<stage name>/<64-hex run key>.json` (`keys.run_cache_key`,
  which refuses a stage name no lock file could have and a run key that is not 64 lower-case hex
  before any request), beside the cache objects under `<prefix>files/`. Every listing reads
  `files/` alone, so no object count sees a row. A row's bytes are the local row's
  (`run_history.serialize_to_bytes`).
- A row is never written unconditionally. `put_run_cache_entry` creates it only where none is (S3
  `IfNoneMatch="*"`, GCS `ifGenerationMatch=0`; a 412 returns `False`); `replace_run_cache_entry`
  replaces it only at the version `get_run_cache_entry` read (S3 `IfMatch=<ETag>`, GCS
  `ifGenerationMatch=<generation>`; a 412, or S3's 404 for a row deleted since, returns `False`).
  Each attempt is one S3 `put_object` or one GCS simple media upload, never a multipart or
  resumable upload. GCS reads the generation before the bytes, so a version is never newer than
  the bytes it comes with. A read that writes nothing back (`run_cache.lookup_row`, `fetch_row`,
  `preview_stage`) takes the bytes alone (`get_run_cache_body`: GCS one media download, no
  metadata request).
- Raise `RemoteUnreachableError` only when no connection could be made after the retries (DNS,
  refused, connect timeout, TLS, proxy connect; on S3 also a connection an OS error broke before
  the answer began, a reset among them). A run-cache row read also raises it when an OS or
  network error breaks the connection before the answer begins or a read times out after 60
  seconds without progress. See the [guide's backend retry rules](../../../../../docs/guides/remote-storage.md#when-a-row-restores-nothing).
  Each backend's row-read functions name the classes (S3 `storage._row_error` and
  `_row_stream_error`; GCS `gcs.GCSRemote._read_row`). `get` then stops using the remote for
  the rest of the command. In a run, the worker sets a shared flag before sending the finding
  to the coordinator. A worker that checks the flag after it is set sends no row request.
  A read that already passed the check may still send its first request and wait for its
  retries. If the flag cannot be read, the worker tries the remote anyway. Any other failure
  is that object's or that call's error (a `RemoteError` subclass): a row read whose connection
  the server closed with no answer, or whose answer broke off; a GCS object request's connection
  reset; an object request's read timeout. Each backend's docstrings say which.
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
