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
- S3 (`storage.S3Remote`, aioboto3): one session per remote instance (an aiobotocore session,
  wrapped in `aioboto3.Session`, whose MFA prompter Pivot replaces as each client opens), and
  every method that opens a client runs on the process's one loop of S3 requests (`s3_loop`,
  through `@storage._s3_client_method`), whichever thread or loop calls it; `_client` raises
  `RuntimeError` on any other loop (`s3_loop.client_lock`), so a new method that opens a client
  takes the decorator too. Clients open one at a time under the instance's opening lock. Where
  the profile asks an MFA code, initial deferred credentials resolve under that lock before the
  first client opens, so no queued opener binds to a session whose first MFA attempt failed: a
  failed initial resolution replaces the session before that lock releases. Any other profile's
  credentials resolve as the client opens, and credentials already obtained keep their normal
  refresh at signing. Two instances of one remote resolve credentials once each. A prompt that
  gave no credentials (it never showed or gave no code, STS refused the code, or the request was
  cancelled before STS answered) therefore leaves later clients a new session: botocore allows
  one prompt for each resolution. A caller cancelled mid-request waits for the request to end
  before its cancellation goes on (`s3_loop.run_on_s3_loop`); a request the loop's end cancels,
  which its caller did not give up, fails with the `RemoteError` of S3 requests that ended.
  Blocking work on that loop holds up every S3 request, so a file read or write, and a
  download's staging in the cache with its prefix lock (`cache.staged_cache_file`), runs through
  `keys.to_its_end`: on one daemon thread for each transfer (`keys.transfer_thread`), awaited to
  its end even on a cancel, so no `finally` closes a file or lets go of a lock that thread still
  uses, and a failed transfer's cleanup needs no new thread; the end of the process waits for
  none of those threads. An assume-role profile's MFA prompt is shown where Ctrl-C ends it
  (`s3_loop.prompt_through_pivot`, as each client opens; `s3_loop.asks_mfa` reads whether the
  profile asks one), never on the loop's daemon thread, and every S3 request of the process
  waits while it is asked. Where it shows is backend-neutral and lives in `prompts`, which the
  engine and `reads` use; only `storage` imports `s3_loop`. It shows on the thread whose loop
  asked; for work `reads.run_async` hands to a thread of its own, on the thread that called it,
  inside its wait (`prompts.run_while_waiting`); for a run's settle reads, where the run's loop
  runs on the main thread, on a thread of its own for each prompt, one at a time in the order
  asked (`prompts.on_the_main_loop`, given the run's stop): stages that read no remote go on
  while it reads, and a stage whose settle reads the remote waits with every other S3 request of
  the process until the code is entered or the prompt is ended. Pivot's own reader reads that
  prompt at `/dev/tty`, else at a terminal on stdin with the prompt on stderr, with echo off as
  `getpass` does, waiting with `poll` on the terminal and on wakes (`terminal.read_code`); with
  no terminal at all, `getpass` reads it on that thread, and a stop gives its answer up without
  waiting for it. Ctrl-C reaches only the main thread: there it ends the prompt with the
  terminal's echo restored, though under `asyncio.run` only the second Ctrl-C does (the first
  cancels the main task while `getpass`'s read goes on), except a settle's prompt, which the
  first Ctrl-C ends, and a stage helper's read in a worker, whose SIGINT handler ends it at the
  first. The SIGINT handler the run's loop sets while a settle's prompt reads takes no lock, as
  the main thread may hold any (the run's stop's among them): it puts the program's handler
  back, writes a byte that wakes the prompt's reader and the loop, and calls the program's
  handler; whichever takes the byte first sets the run's stop before the prompt's answer fails,
  so no later prompt of the run shows. A prompt an interrupt or a stop ended fails its request
  with no failed refresh logged (`prompts.StoppedError`, `s3_loop._kept`), and a row read that
  stop ended reports no miss (`run_cache.fetch_row`). The first settle of an answer stands, so a
  code typed into a prompt whose request was given up goes nowhere. A prompt on any other thread
  (a child's object read, a run whose loop is off the main thread, a thread a stage itself
  starts) gets no Ctrl-C; echo comes back once the user presses Enter where the process waits
  for that thread, and stays off if the process ends at a prompt on a daemon thread. A program
  whose showing thread blocks on a second request while its first request's prompt waits to run
  on that thread hangs every S3 request of the process; no Pivot caller does. A botocore whose
  assume-role provider keeps no `_prompter` refuses an S3 remote whose profile asks an MFA code,
  as its first request opens a client. `s3_loop` knows nothing of S3 objects; keep the loop and
  its fork reset there, where prompts show in `prompts`, and the raw terminal read in
  `terminal`. One client per method call (`async with self._client()`), shared by a batch's
  concurrent tasks. Type the client as `types_aiobotocore_s3.S3Client`, imported under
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
- A run's settle reads its rows in Pivot's own process inside `library_logs.kept_for_stage`, and
  the CLI's stderr handler filters with `library_logs.shown`: no library record from that read
  reaches stderr, at any level or verbosity, and each at WARNING or above becomes a line of the
  stage's output (`settle.Settled.remote_logs`, sent as `log_line` events), as a stage's worker
  process sends it. Pivot's own records still show, and other commands' reads keep their
  libraries' lines on stderr.

## Test fixtures

S3 tests use moto through `moto_s3_bucket`; GCS tests use fake-gcs-server through `gcs_bucket`,
which needs Docker (skipped locally without it, failed in CI). Both are in
`packages/pivot/tests/conftest.py`.
