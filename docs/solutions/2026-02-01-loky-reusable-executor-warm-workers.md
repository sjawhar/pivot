---
tags: [python, multiprocessing, loky, performance]
category: implementation
module: executor
symptoms: ["slow stage execution", "worker startup overhead", "process pool recreation"]
---

# loky Reusable Executor for Warm Worker Pools

## Problem

Creating a new `ProcessPoolExecutor` for each pipeline run incurs significant startup overhead:

1. **Process spawning** - Each new worker requires `fork()` or `spawn()`, which takes 50-200ms per process
2. **Import time** - Workers must re-import heavy libraries (numpy, pandas, scikit-learn) on every spawn
3. **Connection setup** - IPC channels between coordinator and workers require handshaking

For iterative development workflows (edit-run-edit-run), this overhead compounds: a 5-worker pool might add 500ms+ to every execution, even for stages that complete in milliseconds.

```python
# Naive approach - creates new pool every time
def run_stages():
    with ProcessPoolExecutor(max_workers=4) as executor:
        # Pool created here, workers spawn...
        executor.submit(stage_func)
        # Pool destroyed here, workers die
```

## Solution

Use Pivot's `_get_executor()` policy, which sets the shared timeout, child initializer and
reuse mode:

```python
def create_executor(
    max_workers: int, *, idle_timeout_s: float | None = None
) -> loky.ProcessPoolExecutor:
    """Get Pivot's reusable executor without growing it before work is submitted."""
    return _get_executor(max_workers, idle_timeout_s=idle_timeout_s)
```

The key behaviors:

1. **First dispatch** - The run's first submission starts the run's resource width
   (`Scheduler.resource_width`), capped by the Engine's limit. After it, `core.submit()` sets
   loky's private `_max_workers` to the number of pending stages, the one it submits included,
   or to a parent's direct consumer wave. Pending stages are the records loky still holds in
   `_pending_work_items`, except keep-alive ping records, which it leaves out by their callable
   (`_WorkItem.fn is core.keepalive_ping`) for as long as loky holds them: also a ping whose
   future the pool dropped at a consumer release, or when it stopped every ping at a run's end,
   and that loky still holds in the next run. The Engine records each direct consumer wave's
   half-timeout deadline, and its existing 100 ms execution loop services those deadlines, so a
   parent costs no thread. Once a deadline passes, the loop sends a barrier-coordinated ping to
   each idle pre-started worker. When the parent resolves or fails, or the run ends, the pings
   stop and the Engine cancels the queued ping futures. Those workers then follow the normal
   timeout.
2. **Later dispatches** - An existing idle worker takes the stage. A new worker starts when
   every live worker already has work, or for the direct consumer wave of the parent that the
   Engine dispatches.
3. **Idle cleanup** - One-shot Engines give idle workers a 10-second timeout. An idle worker
   exits after the 10-second idle timeout, or occasionally after a second one, when loky's
   worker loses its process-lock race. The timeout is 116 times the largest coordinator handoff
   gap of five 100-stage pandas/NumPy chains, 70.959 to 86.164 ms, measured at `3f72f1f2` on a
   32-CPU cloud machine, while remaining short relative to long remote-stage waits.
4. **Long-lived Engines** - Watch, serve and persistent TUI Engines use no idle timeout, so a
   later run reuses their warm workers.

Pivot constrains Loky to `>=3.5.6,<3.8`: 3.5.0–3.5.5 print `resource_tracker` tracebacks on
Python 3.13, and the code reads private executor state that a later release may move. It
finds the reusable executor in the legacy `_executor` singleton (3.5.6, 3.6) or 3.7's
`_executor_storage`; an unknown layout raises an error naming the installed Loky version. The
fresh-wheel test installs 3.5.6, 3.6.0 and 3.7.0 and checks the worker count and idle exit for
each. An upgrade must recheck reusable-executor lookup plus `_max_workers` and
`_pending_work_items` submission accounting, including that `_WorkItem.fn` holds the submitted
callable itself, by which submission sizing leaves keep-alive pings out; an upstream change can
reintroduce refill churn or count pings as stage work.

loky fixes an executor's call queue when it creates the executor: `queue_size` is
2 × max(cpu, width) + 1. It refuses to reuse an executor whose queue is smaller than the
requested width. Because `submit()` narrows loky's `_max_workers`, Pivot applies loky's whole
reuse test itself. `_reusable_worker_target` passes the requested width whenever loky will replace
the executor (missing, shut down, broken, arguments changed or a queue too small).
`WorkerPool.start()` retains only an executor that exists, is neither shut down nor broken, and
has a queue that fits the pool's width; it rechecks every newly acquired executor too. Without
both, a wide run after a narrow one could get a queue that holds submitted stages back until a
slot frees. An upgrade must also recheck `queue_size`, `_flags` and reusable-executor argument
storage.

### Starting Process Trackers for the TUI

Textual captures `sys.stderr` with an object whose `fileno()` is -1. Both loky's and
`multiprocessing`'s resource trackers pass `sys.stderr.fileno()` while launching, so the
trackers must start before Textual begins. `core.start_resource_trackers()` does that in
`run_tui_with_engine()`.

Workers themselves may start after the TUI begins. They use the already-running trackers, and
Pivot's normal worker output queue continues to capture stage logs.

### Killing Workers for Code Reload

In watch mode, code changes require fresh workers with updated imports. `WorkerPool.restart()`
first shuts down the executor the pool holds with `kill_workers=True`, then starts the reloaded
run's width of fresh workers together and waits for one of them to run a no-op. A replacement
that `start()` makes for its own run warms none, so the run submits every stage at once and loky
starts them in parallel:

```python
def _replace_executor(
    self, idle_timeout_s: float | None, *, warm_workers: int = 0
) -> loky.ProcessPoolExecutor:
    if self._executor is not None:
        executor = self._executor
        self._executor = None
        executor.shutdown(wait=True, kill_workers=True)
    if warm_workers:
        executor_core.restart_workers(
            self._max_workers, warm_workers=warm_workers, idle_timeout_s=idle_timeout_s
        )
        return executor_core.create_executor(self._max_workers, idle_timeout_s=idle_timeout_s)
    return executor_core.create_fresh_executor(self._max_workers, idle_timeout_s=idle_timeout_s)
```

The pool shuts down the executor it holds rather than asking loky for "the" reusable executor.
Loky 3.7 keeps one reusable executor per thread, and the reload restarts from an anyio worker
thread that never created the pool's executor, so `get_reusable_executor(kill_workers=True)`
there finds no executor and leaves the previous workers alive. `reuse=False` still makes loky
replace a compatible live executor instead of returning it unchanged. Every path that replaces
the pool's executor goes through `_replace_executor`: a reload's `restart()`, and a `start()`
that finds stale user code, a different idle timeout or an unusable executor (missing, shut
down, broken or a call queue smaller than the pool's width). After a restart from another thread,
loky's lookup on the calling thread no longer finds the executor the pool holds, so a `start()`
that let loky swap it for a new timeout would leave the restart's worker alive.

The pool forgets the old executor as soon as it is shut down. If the fresh worker then fails to
start, the Engine logs the failed restart and the pool holds no executor, so the next run's
`start()` creates one as on first use. A shut-down executor rejects every submission, so
keeping it would make that run fail. `restart_workers()` also shuts down the executor it just
created, killing its workers, before the error propagates: on loky 3.7 that executor sits in the
reload thread's slot, where no pool holds it, so its fresh worker would otherwise outlive the
failure and run beside the next run's workers, one beyond the cap.

### Cleanup on Exit

The Engine shuts its workers and manager down when it exits. An atexit fallback remains useful
when code creates a reusable executor outside an Engine context.

The `pivot` command's plain watch and serve mode take SIGTERM as Ctrl-C, so their Engine shuts
its workers and manager down. Neither path runs when the coordinator is killed: SIGKILL, or a
SIGTERM to a command or mode that leaves it at its default (a one-shot run, the TUI, or an
embedder's process).
The output-queue manager therefore starts with `_init_manager`, which runs
`_exit_when_parent_dies`, a thread that exits it once its parent pid changes. It also makes the
manager ignore SIGTERM, as multiprocessing makes it ignore SIGINT: a stop sent to the whole
process group (systemd, GNU `timeout`) would otherwise kill it before its finalizer removes its
`pymp-*` directory. Every worker starts with `core._init_worker`, which runs
`worker.unwind_when_stopped` (and, while a discovery's import session lasts, installs
discovery's checked loader):

- SIGTERM raises `worker.WorkerTerminated` (a `KeyboardInterrupt`) in the running stage, so its
  cleanup runs. Once the coordinator has taken the worker out of loky's executor, or has died,
  the worker exits as soon as the stage has unwound, and an idle worker exits at once. A SIGTERM
  to the whole process group (systemd, GNU `timeout`) reaches a worker the executor still lists:
  that worker waits, running no stage, until the coordinator takes it out and sends its own
  SIGTERM, or dies. Loky's manager thread takes a listed worker that exits for a broken pool and
  SIGKILLs every worker it still lists, which would cut a running stage's cleanup off. Either
  way the worker exits `worker.TERMINATION_GRACE_S` (10 s) after the first stop whatever the
  stage does; a worker still listed then breaks the pool, which the next run replaces.
- SIGINT (Ctrl-C at a terminal reaches the coordinator and its workers together) only raises
  `WorkerTerminated` in the running stage; the worker stays up until the coordinator stops it,
  for the same reason. A SIGINT inherited as ignored (a background job of a non-interactive
  shell) stays ignored. A SIGTERM inherited as ignored (a launcher's `trap '' TERM`, which the
  coordinator keeps) is ignored too while the executor lists the worker and the coordinator
  lives, so a SIGTERM to the process group leaves watch running and its workers taking stages;
  the coordinator's own stop and its death still stop the worker.
- Each worker starts with SIGTERM and SIGINT blocked (`core._WorkerProcess`, the process class of
  the context `_get_executor` passes to loky) and `worker.unwind_when_stopped` unblocks them once
  both handlers are installed. Loky lists a worker before that, so a stop sent to the whole
  process group while a worker is still starting waits until that worker can handle it, and
  cannot break the pool. The worker's bootstrap goes through a temporary file
  (`core._WorkerPopen`), so a stalled starting worker never blocks the coordinator's stop.
- When the parent pid changes, a thread sends the main thread SIGTERM and exits the worker
  after the same grace itself, in case the stage replaced the handler or is blocked.
- `WorkerTerminated` is raised into a stage once; later stop signals do not interrupt its
  cleanup. At worker startup, Pivot reserves one `sys.monitoring` tool ID for the worker's
  lifetime (`4`, else `3`, else `5`, leaving debugger `0`, coverage `1`, and profiler `2` free)
  and registers its recovery callbacks once with zero event masks enabled while idle, so a later
  `sys.monitoring.register_callback` audit hook does not block recovery. While a stop is in
  flight, live delivery tracking on the interrupted stage frames distinguishes an unresumed
  discard at a C boundary from a delivered stop replayed during cleanup. If Python discards that
  exact `WorkerTerminated` instance in a weakref callback, `__del__` finalizer, or
  `sys.monitoring`/`sys.settrace` callback finalizer, or if a stop arrives inside the chained
  `sys.unraisablehook`, Pivot shields the hook chain and arms a bounded ancestor continuation
  that redelivers the stop on the next non-`NOP` instruction or unwind of an enclosing stage frame
  down to `execute_stage`, without extending the 10 s grace. Each code object whose local
  `INSTRUCTION` events Pivot clears still has an origin, continuation, live or retiring frame
  available to restoration. Pivot restores `f_trace_opcodes` through those frames before releasing
  them, even when traced frames from earlier calls have already been freed. It does not call
  `sys.monitoring.restart_events()`, preserving other monitoring tools' `DISABLE`d locations.
  Non-discard reports and any discard report whose continuation cannot be armed are forwarded
  unchanged to the previous hook. A stage tool requesting Pivot's reserved ID gets CPython's
  `ValueError`.
  Startup registration is attempted only once. After partial registration fails, Pivot releases
  the ID only when no Pivot callback remains installed. If an audit hook refuses removal of an
  installed callback, the ID stays owned with zero local and global event masks and is never used
  for recovery. Repeated initialization neither retries registration nor consumes another slot.
  When no `sys.monitoring` continuation can be armed (IDs 3, 4, and 5 occupied before worker
  startup, an initial audit hook refusing `sys.monitoring.register_callback`, or a mid-arming
  monitoring failure), Pivot leaves every existing monitoring and tracing tool untouched and falls
  back to deferred main-thread signal redelivery from the worker's watchdog thread (`tgkill`,
  falling back to `pthread_kill`), shielding active `sys.unraisablehook` and `sys.settrace`
  callbacks so the stage's `KeyboardInterrupt` cleanup still runs within the original 10 s grace.
  If neither monitoring nor the watchdog can arm recovery, the discarded report is forwarded
  unchanged and `interrupted` is cleared. Under stock CPython 3.13, a discarded callback on the
  final instruction of a `try:` block immediately before a `return` outside its exception-table
  range cannot re-enter that `try:` handler even with a free monitoring ID; nothing is committed.
  Replacing `sys.unraisablehook`, rewriting `exc.__traceback__` (for example with
  `with_traceback(None)`), clearing exceptions in native code without reporting, or catching and
  swallowing the stop in an observer can bypass recovery, as swallowing `KeyboardInterrupt` can.
  A stage that catches `WorkerTerminated` and returns has its result discarded before any output
  is written.
- Every exit first SIGKILLs the processes still descended from the worker (psutil). A process
  that detached from that tree is not reached.

`WorkerPool.hard_cancel` (an Engine leaving on an exception, such as Ctrl-C) takes the workers
out of the executor's `_processes` first, for the reason above, then releases each worker's
`_worker_exit_lock` (`worker.permit_exit`), which lets it exit, and sends its main thread SIGTERM
(`worker.terminate`), waits up to the same grace, and SIGKILLs any worker left with its
descendants (by pid: loky's process object has no `kill()`). The release is loky's own clean-exit
handshake: `_adjust_process_count` gives each worker that semaphore acquired. Loky releases it
when accepting a worker's clean exit or shutting down its executor; Pivot's stop releases it
only after detaching the worker. An upgrade must recheck this handshake (`executor/AGENTS.md`).
Once `_processes` is cleared,
only `executor.shutdown` wakes loky's manager thread, so `hard_cancel` calls it in a `finally`: a
coordinator whose manager thread is left waiting never exits. After `executor.shutdown` the stop
waits, at most 5 s in all, for loky's manager thread and the call queue's feeder thread
(`core.shutdown_executor`), so the queue's three semaphores are unlinked and taken off loky's
resource tracker on the stop's thread; a daemon feeder that dropped them last could be stopped by
the exit between the two, and the tracker then reported a leaked semlock. `WorkerPool.shutdown`
stops the executor the same way. Start any new long-lived child
process with one of these initializers.

The SIGTERM goes to the main thread (`tgkill`), not to the process (`os.kill`), because the stage
runs there and Python runs a signal handler only there. A worker has other threads: NumPy, which
Pivot imports, starts an OpenBLAS thread for each CPU but one. Linux gives a signal sent to a
process to its main thread only while that thread is on a CPU or has no signal pending
(`complete_signal` in the kernel's `kernel/signal.c`). After Ctrl-C has woken the main thread
and load keeps it waiting for a CPU, Linux gives the SIGTERM to an OpenBLAS thread, which takes
the Ctrl-C as well. CPython's C handler there only marks both signals for the main thread, which
then finds no signal and goes back into the call it was blocked in, such as `time.sleep`: the
stage never stops, and the SIGKILL after the grace cuts its cleanup off. A signal sent to one
thread can wake only that thread. `worker.terminate` calls the tgkill system call through the C
library's `syscall()` (glibc and musl both export it), with tgkill's number for the process's
ABI from `worker._TGKILL_SYSCALLS`: x86-64, i386, arm64, 32-bit ARM, ppc64le, s390x, riscv64 and
loongarch64, each number cited from the Linux v7.0 syscall table. On any other ABI, macOS
included, it uses `os.kill` and logs that once at debug level; so does a tgkill that fails for
anything but a process that is gone, with a warning naming the worker, and `_stop_workers` goes
on to the other workers whatever one send raises, so the grace and the SIGKILL still bound the
stop. macOS gives a signal sent to a process to its first thread that does not block it, the main
thread (XNU `get_signalthread`; read from the source, not run).
`test_tgkill_system_call_number_fits_this_architecture` fails on an ABI whose number is wrong.

One behaviour narrows: a stage that keeps SIGTERM blocked on the worker's main thread and never
unblocks it now holds the stop pending until the SIGKILL after the grace, where a process-directed
signal went to a thread that did not block it and the worker exited sooner. The stage's cleanup
still runs, from Ctrl-C's own SIGINT, and the grace bounds the stop.

## Key Insight

The standard library's `ProcessPoolExecutor` is designed for batch workloads where pool creation
is amortized over many tasks. For iterative workflows with frequent re-runs, the per-run
overhead dominates.

`loky.get_reusable_executor()` makes the worker pool long-lived infrastructure while Pivot's
submission helper controls how many workers are live:

| Aspect | Standard ProcessPoolExecutor | Pivot reusable executor |
|---|---|---|
| Pool lifetime | Per `with` block | Engine lifetime |
| Worker spawn | Every run | The run's resource width at its first submission, then when an admitted stage has no idle worker or for a parent's direct consumer wave |
| Import overhead | Every worker spawn | Once per worker lifetime |
| One-shot idle worker | N/A | Exits after the idle timeout |
| Long-lived idle worker | N/A | Waits for the next run |

The tradeoff is deliberate: one-shot runs reclaim workers while they wait, while long-lived
interactive Engines retain their warm pool for the next run.

### Why Not threading?

Python's GIL serializes CPU-bound work in threads. Stages that do NumPy/pandas computation release the GIL and benefit from threads, but pure Python stages (file I/O, string processing) would run sequentially. Process pools provide true parallelism regardless of workload type.
