# grb_mp

Parallel Gurobi solves in Python: a process pool whose workers each hold **one persistent
Gurobi environment**.

The usual recipe for solving many small models in parallel with `gurobipy` is one environment
per process, often opened fresh for every solve. On token-limited licences, which are common
on shared servers and clusters, each new environment is a licence checkout, so thousands of
solves become thousands of requests to the licence server, and a burst of them can overload
it. `grb_mp` keeps the recipe and takes care of the licensing side:

- **A fixed number of environments.** Each worker starts one environment when the pool starts
  and reuses it for every task, so the pool holds exactly `n_workers` tokens: one per
  process, not one per solve. You choose a worker count that fits your checkout limit.
- **Spaced-out checkouts.** Environments start one at a time, at least `checkout_delay`
  seconds apart, so a large pool does not flood the licence server.
- **A clean start.** No task runs until every environment is up, and if a worker cannot get
  a licence you get a `WorkerStartupError` with Gurobi's own message, not an anonymous
  `BrokenProcessPool`.
- **The same solve code with or without a pool.** `get_env()` returns the worker's
  environment inside a pool and a lazily created per-process environment outside one.
- **A standard executor.** `GurobiPool` is a `concurrent.futures.Executor`, so `submit`,
  `map` and `as_completed` all work.

Not affiliated with Gurobi Optimization. You need your own Gurobi licence; the size-limited licence that ships with the `gurobipy` wheel is enough to try it.

## Install

```bash
pip install git+https://github.com/CORAI-Lab/grb_mp      # or, from a clone:  pip install -e .
```

Requires Python ≥ 3.9 and `gurobipy` ≥ 10.

## Use

```python
import gurobipy as gp
from gurobipy import GRB
from grb_mp import GurobiPool, get_env


def solve(capacity):                       # a module-level function: it is pickled to the workers
    with gp.Model(env=get_env()) as model:
        x = model.addVar(ub=capacity)
        model.setObjective(x, GRB.MAXIMIZE)
        model.optimize()
        return x.X


if __name__ == "__main__":                 # required: workers are spawned, and re-import this file
    with GurobiPool(n_workers=40, checkout_delay=0.2) as pool:
        results = list(pool.map(solve, range(1000)))          # input order
        # or: for r in pool.map_unordered(solve, tasks): ...   # as completed
        # or: futures = [pool.submit(solve, t) for t in tasks]

    solve(3.0)                             # no pool: same function, the process's own environment
```

If you prefer the environment as an argument, `with_env(fn, *args)` calls `fn(env, *args)`.

### `GurobiPool(n_workers=None, *, ...)`

| argument | default | meaning |
|---|---|---|
| `n_workers` | CPU cores available | worker processes = licence tokens held; `None` uses the cores available to the process |
| `checkout_delay` | `0.1` | minimum seconds between consecutive environment start-ups |
| `env_params` | `None` | parameters set on each environment before it starts (`TokenServer`, `WLSACCESSID`, `CSManager`, solver defaults, …) |
| `quiet` | `True` | default `OutputFlag=0`; an explicit `OutputFlag` in `env_params` wins |
| `threads` | `1` | default `Threads` per environment; `None` leaves Gurobi's default. `env_params` or a model-level setting wins |
| `env_factory` | `None` | picklable zero-argument callable returning a started environment, replacing the three arguments above |
| `checkout_retries`, `retry_delay` | `0`, `5.0` | retry a failed start-up, e.g. when tokens are briefly exhausted |
| `startup_timeout` | `None` | give up (and kill the workers) if the environments are not all up in time |
| `mp_context` | `"spawn"` | start method; `spawn` never copies a parent environment into the workers |

`pool.start()` is called by `with` and by the first `submit`; `pool.worker_pids` and
`pool.startup_seconds` describe the result. `shutdown()` stops the workers, and each
disposes its environment on the way out.

### Outside a pool

`get_env()` in an ordinary process creates one environment on first use and disposes it at
exit. `configure_local_env(env_params, quiet=..., threads=..., env_factory=...)` sets how it
is created (by default only `OutputFlag=0`); `dispose_local_env()` releases the token early.

## Things to know

- **Threads.** The pool defaults to one Gurobi thread per worker, which is what you want for
  many small solves. For a few large solves use fewer workers and `threads=k`, keeping
  `n_workers × k` at or below your core count.
- **Licence types.** With a token server or WLS, `n_workers` is the number of tokens the pool
  holds for its whole lifetime, plus one for the main process if it also calls `get_env()`.
  With WLS a token stays occupied for its lifespan after the environment is disposed. A
  single-use licence allows one process at a time, so only `n_workers=1` can work.
- **Never dispose the environment you are handed**, and build models with
  `gp.Model(env=get_env())` — a bare `gp.Model()` uses gurobipy's default environment and
  checks out a second token in that process.
- **Tasks and results are pickled.** Send data, not `Model`/`Var` objects, and return plain
  values (floats, NumPy arrays). For a large array shared by every task, write it to an
  `.npy` file once and `np.load(path, mmap_mode="r")` in the task instead of sending it
  each time.
- **A worker that dies mid-task breaks the pool**, as with `ProcessPoolExecutor`; create a
  new pool to continue.
- **Threads within a process** must not share an environment; this package is about
  processes.

## Development

```bash
pip install -e ".[test]"
pytest
```

Most tests use fake environments and need no licence; the end-to-end tests run on any
Gurobi licence and are skipped when none is found.

## Status

0.1.0. The pattern comes from research code that ran 40-worker pools against a token
server; this packaged version has so far been tested on Linux (Python 3.9, 3.10 and 3.13)
with the `gurobipy` wheel's restricted licence. Token-server, WLS, macOS and Windows runs
are still to be confirmed.
