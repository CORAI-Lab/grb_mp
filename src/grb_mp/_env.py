"""
Process-side state: the Gurobi environment of the current process.

A pool worker holds the environment that ``_init_worker`` created when the worker started.
Any other process gets a *local* environment, created lazily on the first ``get_env()``
call and disposed at interpreter exit.  Either way a process checks out one licence token
and keeps it for all of its solves.
"""

from __future__ import annotations

import atexit
import os
import time
from typing import Any, Callable, Dict, Mapping, Optional, TypeVar

T = TypeVar("T")
EnvFactory = Callable[[], Any]


class GurobiPoolError(RuntimeError):
    """Base class of the errors raised by grb_mp."""


class WorkerStartupError(GurobiPoolError):
    """One or more workers could not start their Gurobi environment.

    ``errors`` is a list of ``(pid, message)`` pairs, one per failed worker; the message is
    the worker's own exception (for example Gurobi's "no tokens available" error).
    """

    def __init__(self, message: str, errors=()):
        super().__init__(message)
        self.errors = list(errors)


# --- worker state (set by _init_worker) --------------------------------------------------
_IN_WORKER = False
_WORKER_ENV = None
_WORKER_ERROR: Optional[str] = None
_RELEASE = None  # event the warm-up tasks wait on until every worker has reported

# --- local (non-worker) state ------------------------------------------------------------
_LOCAL_ENV = None
_LOCAL_PID: Optional[int] = None
_LOCAL_PARAMS: Dict[str, Any] = {"OutputFlag": 0}
_LOCAL_FACTORY: Optional[EnvFactory] = None
_ATEXIT_REGISTERED = False


def resolve_params(env_params: Optional[Mapping[str, Any]], quiet: bool, threads: Optional[int]) -> Dict[str, Any]:
    """The parameters an environment is started with.  ``quiet`` and ``threads`` are
    defaults: a key given explicitly in ``env_params`` wins."""
    params = dict(env_params or {})
    if quiet:
        params.setdefault("OutputFlag", 0)
    if threads is not None:
        params.setdefault("Threads", int(threads))
    return params


def create_env(env_params: Mapping[str, Any], env_factory: Optional[EnvFactory] = None):
    """Start one Gurobi environment (one licence checkout)."""
    if env_factory is not None:
        return env_factory()
    import gurobipy as gp

    env = gp.Env(empty=True)
    try:
        for key, value in env_params.items():
            env.setParam(key, value)
        env.start()
    except BaseException:
        _dispose(env)
        raise
    return env


def _dispose(env) -> None:
    try:
        env.dispose()
    except Exception:
        pass


# ------------------------------------------------------------------------------------------
# Pool workers
# ------------------------------------------------------------------------------------------

def _init_worker(env_params, env_factory, checkout_delay, retries, retry_delay,
                 checkout_lock, last_checkout_at, status_queue, release) -> None:
    """Initializer of the pool's worker processes.

    Start-ups are serialised by ``checkout_lock`` and spaced at least ``checkout_delay``
    seconds apart.  The outcome is reported on ``status_queue`` instead of being raised: an
    exception in an initializer would only reach the caller as an anonymous BrokenProcessPool.
    """
    global _IN_WORKER, _WORKER_ENV, _WORKER_ERROR, _RELEASE, _LOCAL_ENV, _LOCAL_PID

    _IN_WORKER = True
    _RELEASE = release
    _LOCAL_ENV = None  # an environment inherited through fork belongs to the parent
    _LOCAL_PID = None

    started = time.time()
    error = None
    try:
        with checkout_lock:
            wait = checkout_delay - (time.time() - last_checkout_at.value)
            if wait > 0:
                time.sleep(wait)
            try:
                for attempt in range(retries + 1):
                    try:
                        _WORKER_ENV = create_env(env_params, env_factory)
                        break
                    except Exception:
                        if attempt == retries:
                            raise
                        time.sleep(retry_delay)
            finally:
                last_checkout_at.value = time.time()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        _WORKER_ERROR = error
    else:
        # atexit handlers do not run in multiprocessing children; finalizers do.
        from multiprocessing.util import Finalize
        Finalize(None, _dispose_worker_env, exitpriority=0)
    status_queue.put((os.getpid(), error, time.time() - started))


def _dispose_worker_env() -> None:
    global _WORKER_ENV
    if _WORKER_ENV is not None:
        _dispose(_WORKER_ENV)
        _WORKER_ENV = None


def _wait_for_release() -> int:
    """Warm-up task: one per worker, blocking until the pool has heard from all of them.
    Blocking tasks are what makes the executor start every worker up front."""
    _RELEASE.wait()
    return os.getpid()


# ------------------------------------------------------------------------------------------
# Public, process-side API
# ------------------------------------------------------------------------------------------

def in_worker() -> bool:
    """True inside a worker process of a ``GurobiPool``."""
    return _IN_WORKER


def get_env():
    """The Gurobi environment of the current process.

    In a ``GurobiPool`` worker this is the worker's persistent environment.  Anywhere else
    it is a process-local environment, created on first use (see ``configure_local_env``)
    and disposed at exit.  Do not dispose it yourself, and do not share it between threads:
    Gurobi environments are not thread-safe.
    """
    global _LOCAL_ENV, _LOCAL_PID, _ATEXIT_REGISTERED

    if _IN_WORKER:
        if _WORKER_ENV is None:
            raise GurobiPoolError(
                f"this worker has no Gurobi environment: {_WORKER_ERROR or 'it was disposed'}")
        return _WORKER_ENV

    if _LOCAL_ENV is None or _LOCAL_PID != os.getpid():  # second clause: we are a fork of the owner
        _LOCAL_ENV = create_env(_LOCAL_PARAMS, _LOCAL_FACTORY)
        _LOCAL_PID = os.getpid()
        if not _ATEXIT_REGISTERED:
            atexit.register(dispose_local_env)
            _ATEXIT_REGISTERED = True
    return _LOCAL_ENV


def with_env(fn: Callable[..., T], *args, **kwargs) -> T:
    """Call ``fn(env, *args, **kwargs)`` with the environment of the current process."""
    return fn(get_env(), *args, **kwargs)


def configure_local_env(env_params: Optional[Mapping[str, Any]] = None, *, quiet: bool = True,
                        threads: Optional[int] = None, env_factory: Optional[EnvFactory] = None) -> None:
    """How the local (non-worker) environment is created.  Call it before the first
    ``get_env()``; if a local environment already exists it is disposed and the next
    ``get_env()`` starts a new one (a second licence checkout)."""
    global _LOCAL_PARAMS, _LOCAL_FACTORY
    if env_factory is not None and env_params:
        raise ValueError("pass env_params or env_factory, not both")
    dispose_local_env()
    _LOCAL_PARAMS = resolve_params(env_params, quiet, threads)
    _LOCAL_FACTORY = env_factory


def dispose_local_env() -> None:
    """Dispose the local environment, releasing its licence token.  Safe to call when there
    is none; the next ``get_env()`` starts a new one."""
    global _LOCAL_ENV, _LOCAL_PID
    if _LOCAL_ENV is not None and _LOCAL_PID == os.getpid():
        _dispose(_LOCAL_ENV)
    _LOCAL_ENV = None
    _LOCAL_PID = None
