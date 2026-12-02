import pytest

import grb_mp


def _gurobi_available() -> bool:
    try:
        import gurobipy as gp
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
        return True
    except Exception:
        return False


requires_gurobi = pytest.mark.skipif(not _gurobi_available(), reason="no usable Gurobi licence")


@pytest.fixture(autouse=True)
def _reset_local_env():
    """Each test starts and ends with the default local-environment configuration."""
    grb_mp.configure_local_env()
    yield
    grb_mp.configure_local_env()
