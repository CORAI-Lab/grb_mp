"""
Stand-ins for Gurobi environments, so the pool mechanics are tested without a licence.
Everything here is module-level because spawned workers must be able to import it.
"""

import os
import time
import uuid

import grb_mp

_CALLS = 0  # per-process count of factory calls


class FakeEnv:
    def __init__(self, log_dir=None):
        self.token = uuid.uuid4().hex
        self.log_dir = log_dir
        self.disposed = False

    def dispose(self):
        self.disposed = True
        if self.log_dir is not None:
            _touch(self.log_dir, f"disposed-{os.getpid()}")


def _touch(log_dir, name, text=""):
    with open(os.path.join(log_dir, name), "w") as fh:
        fh.write(text)


def fake_env():
    return FakeEnv()


def logging_env(log_dir):
    """Records the wall time of the start-up and, later, the dispose."""
    _touch(log_dir, f"started-{os.getpid()}", repr(time.time()))
    return FakeEnv(log_dir)


def second_fails_env(log_dir):
    """The first start-up of the pool succeeds; every later one fails."""
    try:
        os.close(os.open(os.path.join(log_dir, "first"), os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        raise RuntimeError("no tokens available (fake)")
    return FakeEnv(log_dir)


def failing_env():
    raise RuntimeError("no tokens available (fake)")


def flaky_env():
    """Fails on the first call of each process, succeeds afterwards."""
    global _CALLS
    _CALLS += 1
    if _CALLS == 1:
        raise RuntimeError("transient failure (fake)")
    return FakeEnv()


def dying_env():
    os._exit(3)


def slow_env():
    time.sleep(60)
    return FakeEnv()


# --- tasks -----------------------------------------------------------------------------

def describe(_=None):
    """(pid, token of this worker's environment, in_worker)."""
    return os.getpid(), grb_mp.get_env().token, grb_mp.in_worker()


def slow_describe(_=None):
    time.sleep(0.2)
    return describe()


def square(x):
    return x * x


def add(x, y):
    return x + y


def boom(_=None):
    raise ValueError("task failed")


def solve_lp(ub):
    """max x  s.t. 0 <= x <= ub, on this process's real Gurobi environment."""
    import gurobipy as gp
    from gurobipy import GRB

    with gp.Model(env=grb_mp.get_env()) as model:
        x = model.addVar(lb=0.0, ub=float(ub), name="x")
        model.setObjective(x, GRB.MAXIMIZE)
        model.optimize()
        return os.getpid(), model.Params.Threads, float(x.X)
