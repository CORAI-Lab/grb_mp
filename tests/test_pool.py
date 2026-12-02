"""Pool mechanics, tested with fake environments (no Gurobi licence needed)."""

import os
import time
from concurrent.futures import as_completed
from functools import partial

import pytest

import _fakes
from grb_mp import GurobiPool, WorkerStartupError

TIMEOUT = 60  # generous: spawned workers re-import the test modules


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def test_fewer_tasks_than_workers_does_not_hang():
    # Regression: a barrier inside the initializer deadlocks here, because the executor
    # only starts as many workers as there are pending tasks.
    with GurobiPool(4, env_factory=_fakes.fake_env) as pool:
        assert pool.submit(_fakes.square, 3).result(timeout=TIMEOUT) == 9


def test_all_workers_are_up_before_the_first_task():
    with GurobiPool(3, env_factory=_fakes.fake_env) as pool:
        assert pool.started
        assert len(set(pool.worker_pids)) == 3
        assert all(_alive(pid) for pid in pool.worker_pids)
        assert pool.startup_seconds is not None


def test_one_persistent_env_per_worker():
    with GurobiPool(3, env_factory=_fakes.fake_env) as pool:
        seen = list(pool.map(_fakes.slow_describe, range(12)))
        pids = set(pool.worker_pids)
    token_of = {}
    for pid, token, in_worker in seen:
        assert in_worker and pid in pids
        assert token_of.setdefault(pid, token) == token      # same env on every task of a worker
    assert len(token_of) == 3                                # the work was spread over all workers
    assert len(set(token_of.values())) == 3                  # and no env is shared


def test_checkouts_are_spaced(tmp_path):
    delay = 0.3
    with GurobiPool(3, checkout_delay=delay, env_factory=partial(_fakes.logging_env, str(tmp_path))):
        pass
    starts = sorted(float(p.read_text()) for p in tmp_path.glob("started-*"))
    assert len(starts) == 3
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert min(gaps) >= delay - 0.02, gaps


def test_envs_are_disposed_on_shutdown(tmp_path):
    with GurobiPool(3, env_factory=partial(_fakes.logging_env, str(tmp_path))) as pool:
        list(pool.map(_fakes.square, range(6)))
    assert len(list(tmp_path.glob("disposed-*"))) == 3


def test_startup_failure_carries_the_workers_error():
    pool = GurobiPool(2, env_factory=_fakes.failing_env)
    with pytest.raises(WorkerStartupError, match="no tokens available") as info:
        pool.start()
    assert len(info.value.errors) == 2
    assert not pool.started


def test_partial_startup_failure_disposes_the_envs_that_started(tmp_path):
    pool = GurobiPool(3, env_factory=partial(_fakes.second_fails_env, str(tmp_path)))
    with pytest.raises(WorkerStartupError, match="2 of 3 workers") as info:
        pool.start()
    assert len(info.value.errors) == 2
    assert len(list(tmp_path.glob("disposed-*"))) == 1


def test_checkout_retries():
    with pytest.raises(WorkerStartupError, match="transient failure"):
        GurobiPool(2, env_factory=_fakes.flaky_env).start()
    with GurobiPool(2, env_factory=_fakes.flaky_env, checkout_retries=1, retry_delay=0.0) as pool:
        assert pool.submit(_fakes.square, 4).result(timeout=TIMEOUT) == 16


def test_worker_death_during_startup_raises_instead_of_hanging():
    with pytest.raises(WorkerStartupError, match="died"):
        GurobiPool(2, env_factory=_fakes.dying_env).start()


def test_startup_timeout():
    t0 = time.time()
    with pytest.raises(WorkerStartupError, match="startup_timeout"):
        GurobiPool(2, env_factory=_fakes.slow_env, startup_timeout=3.0).start()
    assert time.time() - t0 < 30


def test_map_keeps_order_and_map_unordered_returns_everything():
    with GurobiPool(2, env_factory=_fakes.fake_env) as pool:
        assert list(pool.map(_fakes.square, range(10))) == [x * x for x in range(10)]
        assert list(pool.map(_fakes.add, [1, 2], [10, 20])) == [11, 22]
        assert sorted(pool.map_unordered(_fakes.square, range(10))) == [x * x for x in range(10)]


def test_is_a_concurrent_futures_executor():
    with GurobiPool(2, env_factory=_fakes.fake_env) as pool:
        futures = [pool.submit(_fakes.add, i, y=1) for i in range(5)]
        assert sorted(f.result() for f in as_completed(futures)) == [1, 2, 3, 4, 5]


def test_task_exceptions_propagate_and_the_pool_survives():
    with GurobiPool(2, env_factory=_fakes.fake_env) as pool:
        with pytest.raises(ValueError, match="task failed"):
            pool.submit(_fakes.boom).result(timeout=TIMEOUT)
        assert pool.submit(_fakes.square, 2).result(timeout=TIMEOUT) == 4


def test_submit_starts_the_pool_lazily_and_shutdown_is_final():
    pool = GurobiPool(2, env_factory=_fakes.fake_env)
    assert not pool.started
    assert pool.submit(_fakes.square, 5).result(timeout=TIMEOUT) == 25
    assert pool.started
    pool.shutdown()
    pool.shutdown()  # idempotent
    with pytest.raises(RuntimeError):
        pool.submit(_fakes.square, 5)


def test_fork_context_works_where_available():
    import multiprocessing as mp
    if "fork" not in mp.get_all_start_methods():
        pytest.skip("no fork on this platform")
    with GurobiPool(2, env_factory=_fakes.fake_env, mp_context="fork") as pool:
        assert pool.submit(_fakes.square, 6).result(timeout=TIMEOUT) == 36


def test_defaults():
    import inspect
    from grb_mp import available_cpus
    pool = GurobiPool(env_factory=_fakes.fake_env)       # not started: no processes
    assert pool.n_workers == available_cpus() >= 1
    assert inspect.signature(GurobiPool).parameters["checkout_delay"].default == 0.1


def test_argument_validation():
    with pytest.raises(ValueError):
        GurobiPool(0)
    with pytest.raises(ValueError):
        GurobiPool(2, env_params={"Threads": 1}, env_factory=_fakes.fake_env)
    with pytest.raises(ValueError):
        GurobiPool(2, checkout_delay=-1)
