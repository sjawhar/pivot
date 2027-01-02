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
- S3 (`storage.S3Remote`, aioboto3): a method that opens a client is an
  `@storage._s3_client_method`, which runs it on the process's one loop of S3 requests
  (`s3_loop`) whichever thread or loop calls it; `_client` raises `RuntimeError` on any other
  loop. One client per method call (`async with self._client()`), shared by a batch's concurrent
  tasks, typed `types_aiobotocore_s3.S3Client` under `TYPE_CHECKING` (stubs:
  `types-aioboto3[all]`, a dev dependency), not `Any`. `S3Remote._new_client` says when
  credentials resolve and why clients open one at a time.
- A client costs more CPU than a small request: a caller that makes many single requests, a few
  for each stage for example, makes them inside `async with remote.one_client()`.
- Blocking work on the loop of S3 requests holds up every S3 request of the process: run a file
  read or write, or a download's staging in the cache, through `keys.to_its_end`.
- An MFA prompt never shows on that loop's daemon thread, which no Ctrl-C reaches. Prompts show
  one at a time: while one waits, stages that read no remote go on, and a stage whose settle reads
  the remote, and every other S3 request of the process, waits until the code is entered or the
  prompt is ended. Where a prompt shows, and how a Ctrl-C or a run's stop ends it, is in the
  docstrings of `prompts` and `terminal`; the SIGINT handler a run sets while its prompt reads
  must take no lock (`prompts._Terminal._interrupted`). Keep the loop and its fork reset in
  `s3_loop`, which only `storage` imports, where a prompt shows in `prompts`, and the raw
  terminal read in `terminal`.
- A botocore whose assume-role provider keeps no `_prompter` fails each request of an S3 remote
  whose profile asks an MFA code, as that request opens its client, with a
  `RemoteConnectionError` that names why; the remote itself opens, because botocore builds its
  credential providers only as a client opens.
- GCS (`gcs.GCSRemote`, gcloud-aio-storage on aiohttp): one `aiohttp.ClientSession` per method
  call or `one_client` block, and Pivot's own `aiohttp.ClientTimeout` on every storage request,
  because gcloud-aio's defaults are whole-request deadlines too short for large objects. Read the
  module docstring and `_upload` before you change uploads, retries or error text.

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
  ([How a push writes a row](../../../../../docs/guides/remote-storage.md#how-a-push-writes-a-row)),
  nor the object of what a result's runs used (`used.py`), which lies beside the rows at the
  result's key and goes through the same methods. A failed request for it fails the push, pull or
  fetch as a failed object transfer does, and makes a row read a miss (`run_cache._checked_files`).
- No GCS error or log line carries an HTTP client exception's str or repr, or chains one as its
  cause: aiohttp's repr holds the request headers, and so the bearer token. Report the status and
  Google's message and raise `from None` (`gcs._describe`, `gcs._remote_error`).

## Auth and errors

- GitHub: `GH_TOKEN`, then `GITHUB_TOKEN`. S3: the standard AWS credential chain. GCS:
  Application Default Credentials; `STORAGE_EMULATOR_HOST` points it at an emulator.
- An error names the action, the location and the fix (the variable to set or the command to
  run), as `github.py` and `gcs._AUTH_ERROR_MESSAGE` do.
- A run's settle reads its rows in Pivot's own process inside `library_logs.kept_for_stage`. A
  handler on the root logger (`library_logs._TAKEN`: each read's start adds it where the root lacks
  it, and the last open read's end takes it alone off; the CLI's start, setup and put-back of the
  handlers keep it on the root's list exactly where a read is open then, in the place it stood in
  the list they give the root, else after the rest, and none of them changes a handler list in
  place, as a logging call on another thread may be walking it, `library_logs.set_handlers`) takes
  each library record that reaches the root as a stage's worker's root handler takes a record its
  code logs. A record at WARNING or above becomes a line of the stage's output, in the form that
  worker gives a record its code logs. The line goes on the settle's own list
  (`settle.settle_stage`'s `remote_logs`), which the engine sends as `log_line` events once the
  stage has started. The CLI's stderr handler filters with `library_logs.shown`, so no library
  record of the read reaches stderr, at any level or verbosity. `shown` decides in the context of
  the logging call, so a program that hands records to another thread filters the handler that takes
  them on the logging call's thread (`logging.handlers.QueueHandler`). A record a logger's filter
  drops, or one that does not propagate, gives no line. A prompt an interrupt or a stop ended fails
  its request with no failed refresh logged or shown under its stage (`prompts.StoppedError`,
  `s3_loop._kept`). Pivot's own records still show, and other commands' reads keep their libraries'
  lines on stderr. While a read is open, `logging.basicConfig` without `force` configures nothing,
  and each record that reaches `_TAKEN`, but a library record logged in a read, pays two walks: up
  the stack to the logger whose `callHandlers` hands it on, the whole stack where none does
  (`library_logs._handing`), and from that logger toward the root, as far as the first logger that
  holds another handler (`library_logs._alone`). Where `_TAKEN` is the only handler on that way, it
  passes the records `shown` keeps to `logging.lastResort`, as Python's `Logger.callHandlers` would;
  where no `callHandlers` hands a record on, its way starts at the logger its name gives. Root
  handlers a program puts in place without `_TAKEN` during a read take that read's library records
  until `_TAKEN` is back on the root; where it put none, a library whose loggers hold a handler of
  their own (botocore's, boto3's and s3transfer's `NullHandler`) prints nothing, and any other
  library's records of WARNING and above reach stderr through `logging.lastResort`; none reaches the
  stage. The next read to open puts `_TAKEN` back, and so does a CLI invocation in the process while
  the read is open. A program that saves the root's handlers while a read is open and puts them back
  after it ends brings `_TAKEN` back with no read open, until the next read ends or a CLI invocation
  in the process starts or sets up its logging, each of which takes it off where no read is open,
  and `logging.basicConfig` without `force` configures nothing until then. `_TAKEN`'s emit takes no
  logging module lock (`library_logs._handing`), since `logging.config.dictConfig` takes the module
  lock before each handler's.

## Test fixtures

S3 tests use moto through `moto_s3_bucket`; GCS tests use fake-gcs-server through `gcs_bucket`,
which needs Docker (skipped locally without it, failed in CI). Both are in
`packages/pivot/tests/conftest.py`.
