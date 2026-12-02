"""
Solve many small knapsacks in parallel, then one more in the main process.

    python examples/knapsacks.py --n_workers 4 --n_tasks 200

Runs on the size-limited licence that ships with the gurobipy wheel.
"""

import argparse
import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from grb_mp import GurobiPool, get_env


def solve(task):
    index, seed = task
    rng = np.random.default_rng(seed)
    values, weights = rng.uniform(1, 10, 50), rng.uniform(1, 10, 50)
    with gp.Model(env=get_env()) as model:
        x = model.addMVar(50, vtype=GRB.BINARY)
        model.setObjective(values @ x, GRB.MAXIMIZE)
        model.addConstr(weights @ x <= 0.3 * weights.sum())
        model.optimize()
        return index, float(model.ObjVal)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_workers", type=int, default=4)
    ap.add_argument("--n_tasks", type=int, default=200)
    ap.add_argument("--checkout_delay", type=float, default=0.1)
    args = ap.parse_args()

    tasks = [(i, 1000 + i) for i in range(args.n_tasks)]
    with GurobiPool(args.n_workers, checkout_delay=args.checkout_delay) as pool:
        print(f"{pool.n_workers} environments ready in {pool.startup_seconds:.1f}s")
        t0 = time.time()
        objective = dict(pool.map_unordered(solve, tasks))
        print(f"{len(objective)} solves in {time.time() - t0:.1f}s")

    index, value = solve(tasks[0])          # same function, no pool
    assert abs(value - objective[index]) < 1e-6
    print("sequential solve matches the pool's result")
