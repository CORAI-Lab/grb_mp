"""The process-local environment, and end-to-end runs on real Gurobi (skipped without a licence)."""

import os

import pytest

import _fakes
import grb_mp
from conftest import requires_gurobi
from grb_mp import GurobiPool, WorkerStartupError
from grb_mp._env import resolve_params


def test_resolve_params_defaults_never_override_explicit_values():
    assert resolve_params(None, quiet=True, threads=1) == {"OutputFlag": 0, "Threads": 1}
    assert resolve_params({"OutputFlag": 1, "Threads": 4}, quiet=True, threads=1) == {"OutputFlag": 1, "Threads": 4}
    assert resolve_params({"MIPGap": 0.01}, quiet=False, threads=None) == {"MIPGap": 0.01}


def test_local_env_is_created_once_and_reused():
    grb_mp.configure_local_env(env_factory=_fakes.fake_env)
    assert not grb_mp.in_worker()
    env = grb_mp.get_env()
    assert grb_mp.get_env() is env
    assert grb_mp.with_env(lambda e, k, scale=1: (e, k * scale), 2, scale=3) == (env, 6)


def test_dispose_local_env_releases_and_recreates():
    grb_mp.configure_local_env(env_factory=_fakes.fake_env)
    first = grb_mp.get_env()
    grb_mp.dispose_local_env()
    assert first.disposed
    grb_mp.dispose_local_env()  # safe when there is none
    assert grb_mp.get_env() is not first


def test_reconfiguring_disposes_the_existing_local_env():
    grb_mp.configure_local_env(env_factory=_fakes.fake_env)
    first = grb_mp.get_env()
    grb_mp.configure_local_env(env_factory=_fakes.fake_env)
    assert first.disposed and grb_mp.get_env() is not first


def test_same_task_runs_inside_and_outside_a_pool():
    grb_mp.configure_local_env(env_factory=_fakes.fake_env)
    pid, token, in_worker = _fakes.describe()
    assert (pid, in_worker) == (os.getpid(), False)
    with GurobiPool(2, env_factory=_fakes.fake_env) as pool:
        w_pid, w_token, w_in_worker = pool.submit(_fakes.describe).result(timeout=60)
    assert w_in_worker and w_pid != pid and w_token != token


# ------------------------------------------------------------------ real Gurobi

@requires_gurobi
def test_local_solve_with_real_gurobi():
    pid, _, x = _fakes.solve_lp(10)
    assert pid == os.getpid() and x == 10.0


@requires_gurobi
def test_pool_solves_with_real_gurobi():
    with GurobiPool(2, checkout_delay=0.1) as pool:
        out = list(pool.map(_fakes.solve_lp, range(1, 9)))
    assert [x for _, _, x in out] == [float(u) for u in range(1, 9)]
    assert {pid for pid, _, _ in out} <= set(pool.worker_pids)
    assert {threads for _, threads, _ in out} == {1}          # the pool's default


@requires_gurobi
def test_env_params_reach_the_workers():
    with GurobiPool(1, env_params={"Threads": 2}) as pool:
        assert pool.submit(_fakes.solve_lp, 1).result(timeout=60)[1] == 2


@requires_gurobi
def test_bad_parameter_surfaces_gurobis_own_error():
    with pytest.raises(WorkerStartupError, match="GurobiError"):
        GurobiPool(1, env_params={"NotAGurobiParameter": 1}).start()
