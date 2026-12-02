"""
grb_mp — process pools whose workers each hold one persistent Gurobi environment.

    import gurobipy as gp
    from grb_mp import GurobiPool, get_env

    def solve(task):
        with gp.Model(env=get_env()) as model:
            ...

    with GurobiPool(n_workers=40, checkout_delay=0.2) as pool:
        results = list(pool.map(solve, tasks))

``get_env()`` also works outside a pool (one lazily created environment per process), so
the same ``solve`` runs sequentially without change.
"""

from ._env import (
    GurobiPoolError,
    WorkerStartupError,
    configure_local_env,
    dispose_local_env,
    get_env,
    in_worker,
    with_env,
)
from ._pool import GurobiPool, available_cpus

__version__ = "0.1.0"

__all__ = [
    "GurobiPool",
    "GurobiPoolError",
    "WorkerStartupError",
    "available_cpus",
    "configure_local_env",
    "dispose_local_env",
    "get_env",
    "in_worker",
    "with_env",
    "__version__",
]
