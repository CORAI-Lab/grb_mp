"""
GurobiPool: a process pool whose workers each hold one persistent Gurobi environment.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import threading
import time
from concurrent.futures import Executor, Future, ProcessPoolExecutor, as_completed
from typing import Any, Callable, Iterable, Iterator, List, Mapping, Optional, Union

from . import _env
from ._env import EnvFactory, WorkerStartupError

_POLL_SECONDS = 0.1


def available_cpus() -> int:
    """CPU cores this process may use: its affinity mask where the platform has one (so a
    cluster job sees its allocation, not the whole node), else the machine's core count."""
    if hasattr(os, "process_cpu_count"):          # Python 3.13+
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):          # Linux
        return len(os.sched_getaffinity(0)) or 1
    return os.cpu_count() or 1


class GurobiPool(Executor):
    """A ``concurrent.futures`` executor of worker processes with one Gurobi environment each.

    Every worker starts its environment once (one licence token per worker, kept for the
    life of the pool) and tasks reach it with ``grb_mp.get_env()``.  Start-ups are
    serialised and spaced ``checkout_delay`` seconds apart so that a large pool does not
    flood a licence server, and no task runs before every environment is up.  If a worker
    cannot start its environment, ``start()`` raises ``WorkerStartupError`` carrying the
    worker's own error.

    Parameters
    ----------
    n_workers:
        Number of worker processes, i.e. of licence tokens held.  Defaults to
        ``available_cpus()``, the CPU cores this process may use.
    checkout_delay:
        Minimum seconds between two consecutive environment start-ups (default 0.1).
    env_params:
        Parameters set on each environment before it starts (licence/connection parameters
        such as ``WLSACCESSID`` or ``TokenServer`` go here, as do solver defaults).
    quiet:
        Default ``OutputFlag=0`` (no licence banner, no solver log).  An explicit
        ``OutputFlag`` in ``env_params`` wins.
    threads:
        Default ``Threads`` of each environment; 1 by default, so that ``n_workers``
        processes use ``n_workers`` cores.  ``None`` leaves Gurobi's default (all cores, per
        worker).  An explicit ``Threads`` in ``env_params`` or on a model wins.
    env_factory:
        A picklable zero-argument callable returning a started environment, for full control
        over its creation.  Replaces ``env_params``, ``quiet`` and ``threads``.
    checkout_retries, retry_delay:
        Retry a failed start-up this many times, ``retry_delay`` seconds apart (useful when
        tokens are briefly exhausted).
    startup_timeout:
        Seconds to wait for all environments before giving up; ``None`` waits indefinitely.
    mp_context:
        A multiprocessing start method or context.  The default, ``"spawn"``, never copies a
        parent-process environment into the workers.

    Example
    -------
    ::

        def solve(task):
            with gp.Model(env=grb_mp.get_env()) as model:
                ...

        with GurobiPool(n_workers=40, checkout_delay=0.2) as pool:
            results = list(pool.map(solve, tasks))
    """

    def __init__(self, n_workers: Optional[int] = None, *, checkout_delay: float = 0.1,
                 env_params: Optional[Mapping[str, Any]] = None, quiet: bool = True,
                 threads: Optional[int] = 1, env_factory: Optional[EnvFactory] = None,
                 checkout_retries: int = 0, retry_delay: float = 5.0,
                 startup_timeout: Optional[float] = None,
                 mp_context: Union[str, Any] = "spawn"):
        if n_workers is None:
            n_workers = available_cpus()
        if int(n_workers) < 1:
            raise ValueError("n_workers must be at least 1")
        if env_factory is not None and env_params:
            raise ValueError("pass env_params or env_factory, not both")
        if checkout_delay < 0 or retry_delay < 0 or checkout_retries < 0:
            raise ValueError("checkout_delay, retry_delay and checkout_retries must be non-negative")
        self._n_workers = int(n_workers)
        self._checkout_delay = float(checkout_delay)
        self._env_params = _env.resolve_params(env_params, quiet, threads)
        self._env_factory = env_factory
        self._retries = int(checkout_retries)
        self._retry_delay = float(retry_delay)
        self._startup_timeout = startup_timeout
        self._mp_context = mp_context

        self._executor: Optional[ProcessPoolExecutor] = None
        self._closed = False
        self._lock = threading.Lock()
        self._worker_pids: List[int] = []
        self._startup_seconds: Optional[float] = None

    # ------------------------------------------------------------------ properties
    @property
    def n_workers(self) -> int:
        return self._n_workers

    @property
    def started(self) -> bool:
        return self._executor is not None

    @property
    def worker_pids(self) -> List[int]:
        """Process ids of the workers (empty before ``start()``)."""
        return list(self._worker_pids)

    @property
    def startup_seconds(self) -> Optional[float]:
        """Wall time ``start()`` took, i.e. the cost of the licence checkouts."""
        return self._startup_seconds

    def __repr__(self) -> str:
        state = "closed" if self._closed else ("started" if self.started else "not started")
        return f"GurobiPool(n_workers={self._n_workers}, {state})"

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> "GurobiPool":
        """Start the workers and their environments; returns once all are ready.  Called
        automatically by ``with`` and by the first ``submit``."""
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot start a GurobiPool after shutdown")
            if self._executor is None:
                self._start()
        return self

    def _start(self) -> None:
        ctx = mp.get_context(self._mp_context) if isinstance(self._mp_context, str) else self._mp_context
        n = self._n_workers
        status_queue = ctx.Queue()
        release = ctx.Event()
        initargs = (self._env_params, self._env_factory, self._checkout_delay, self._retries,
                    self._retry_delay, ctx.Lock(), ctx.Value("d", 0.0, lock=False), status_queue, release)
        executor = ProcessPoolExecutor(max_workers=n, mp_context=ctx,
                                       initializer=_env._init_worker, initargs=initargs)
        t0 = time.time()
        deadline = None if self._startup_timeout is None else t0 + float(self._startup_timeout)
        statuses = []
        try:
            # One blocking task per worker: the executor starts a process per pending task,
            # so this is what brings up all n workers, whatever the caller submits later.
            warmups = [executor.submit(_env._wait_for_release) for _ in range(n)]
            while len(statuses) < n:
                try:
                    statuses.append(status_queue.get(timeout=_POLL_SECONDS))
                    continue
                except queue.Empty:
                    pass
                dead = next((f for f in warmups if f.done()), None)
                if dead is not None:  # nothing was released yet, so the pool itself broke
                    raise WorkerStartupError(
                        f"a worker process died while starting its Gurobi environment "
                        f"({len(statuses)} of {n} had reported)") from dead.exception()
                if deadline is not None and time.time() > deadline:
                    raise WorkerStartupError(
                        f"only {len(statuses)} of {n} workers were ready after "
                        f"startup_timeout={self._startup_timeout}s")
            failures = [(pid, err) for pid, err, _ in statuses if err is not None]
            if failures:
                release.set()
                executor.shutdown(wait=True)  # let the workers that did start dispose their environments
                raise WorkerStartupError(
                    f"{len(failures)} of {n} workers could not start a Gurobi environment; "
                    f"first error: {failures[0][1]}", errors=failures)
            release.set()
            for fut in warmups:
                fut.result()
        except BaseException:
            release.set()
            _abort(executor)
            raise
        finally:
            status_queue.close()

        self._worker_pids = sorted(pid for pid, _, _ in statuses)
        self._startup_seconds = time.time() - t0
        self._executor = executor

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Stop the workers; each disposes its environment (releasing its token) as it exits."""
        with self._lock:
            self._closed = True
            executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=wait, cancel_futures=cancel_futures)

    def __enter__(self) -> "GurobiPool":
        return self.start()

    # ------------------------------------------------------------------ work
    def submit(self, fn: Callable[..., Any], /, *args, **kwargs) -> Future:
        """Schedule ``fn(*args, **kwargs)`` on a worker.  ``fn`` and its arguments must be
        picklable (a module-level function); inside it, ``get_env()`` is the worker's
        environment."""
        if self._executor is None:
            self.start()
        return self._executor.submit(fn, *args, **kwargs)

    def map(self, fn: Callable[..., Any], *iterables, timeout: Optional[float] = None,
            chunksize: int = 1) -> Iterator[Any]:
        """Like ``ProcessPoolExecutor.map``: results in input order."""
        if self._executor is None:
            self.start()
        return self._executor.map(fn, *iterables, timeout=timeout, chunksize=chunksize)

    def map_unordered(self, fn: Callable[..., Any], iterable: Iterable[Any]) -> Iterator[Any]:
        """Submit ``fn(item)`` for every item now and yield the results as they complete, in
        any order.  Put an index in the task if you need to match results to inputs."""
        futures = [self.submit(fn, item) for item in iterable]

        def results():
            try:
                for fut in as_completed(futures):
                    yield fut.result()
            finally:
                for fut in futures:
                    fut.cancel()

        return results()


def _abort(executor: ProcessPoolExecutor) -> None:
    """Tear down a pool whose start-up failed, without waiting on workers that may be stuck
    in a licence checkout."""
    processes = list((getattr(executor, "_processes", None) or {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    for proc in processes:
        try:
            if proc.is_alive():
                proc.terminate()
        except Exception:
            pass
