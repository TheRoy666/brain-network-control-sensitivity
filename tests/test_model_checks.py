"""
Tests for pipeline/06_model_checks/checks_common.py: the shared pieces equal the
package functions, the closed form is the exact GraphNet minimizer and the
package returns it, the iterative solver of the originally submitted analysis
approaches it when run to convergence, Ljung-Box matches statsmodels, and
order selection recovers the true order on simulated data.
"""
import os
import sys
import warnings

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline", "06_model_checks"))
import checks_common as rc  # noqa: E402
from nctsens import connectivity as C, physics as P  # noqa: E402


def _data(N, T, seed=1):
    rng = np.random.default_rng(seed)
    X = C.standardize_timeseries(rng.normal(size=(N, T)))
    SC = np.abs(rng.normal(size=(N, N)))
    return X, SC + SC.T


@pytest.mark.parametrize("N,T", [(20, 400), (60, 150)])
def test_shared_pieces_equal_package(N, T):
    X, SC = _data(N, T)
    assert np.array_equal(rc.graph_laplacian(SC), C.graph_laplacian(SC))
    assert np.allclose(rc.ridge_effective_connectivity(X, 1.0), C.ridge_effective_connectivity(X, 1.0), atol=1e-10)
    A = C.graphnet_effective_connectivity(X, SC)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.array_equal(rc.normalise_matrix(A), P.normalise_matrix(A))


@pytest.mark.parametrize("lr,lg", [(1.0, 1.0), (0.01, 100.0)])
def test_closed_form_is_package_estimator(lr, lg):
    X, SC = _data(20, 400)
    Reg = lr * np.eye(20) + lg * rc.graph_laplacian(SC)
    Y, Z, _ = rc.lagged_design(X, 1)
    A_cf = rc.fit_closed_form(Y, Z, Reg)
    grad = 2 * (A_cf @ Z @ Z.T - Y @ Z.T) + 2 * A_cf @ Reg
    assert np.abs(grad).max() < 1e-8
    assert np.allclose(A_cf, C.graphnet_effective_connectivity(X, SC, lambda_ridge=lr, lambda_graph=lg), atol=1e-10)


def test_iterative_solver_converges_to_exact_minimizer():
    X, SC = _data(20, 400)
    A_long, _, _ = rc.graphnet_fista(X, SC, 1.0, 1.0, max_iter=20000, tol=1e-12)
    A = C.graphnet_effective_connectivity(X, SC)
    assert np.linalg.norm(A_long - A) / np.linalg.norm(A) < 1e-6


def test_ljung_box_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.diagnostic")
    rng = np.random.default_rng(2)
    e = rng.normal(size=(3, 500))
    e[1] += 0.3 * np.roll(e[1], 1)
    Q, Pv, _ = rc.ljung_box(e, [1, 5, 10])
    for i in range(3):
        ref = sm.acorr_ljungbox(e[i], lags=[1, 5, 10], return_df=True)
        assert np.allclose([Q[h][i] for h in (1, 5, 10)], ref.lb_stat.values, rtol=1e-10)
        assert np.allclose([Pv[h][i] for h in (1, 5, 10)], ref.lb_pvalue.values, rtol=1e-8)


@pytest.mark.parametrize("true_p", [1, 2])
def test_order_recovery(true_p):
    rng = np.random.default_rng(3 + true_p)
    N, T = 15, 3000
    A1 = rng.normal(scale=0.15, size=(N, N))
    A2 = rng.normal(scale=0.15, size=(N, N)) if true_p == 2 else 0 * A1
    x = np.zeros((N, T))
    for t in range(2, T):
        x[:, t] = A1 @ x[:, t - 1] + A2 @ x[:, t - 2] + rng.normal(size=N)
    if np.abs(x).max() > 1e6:
        pytest.skip("unstable simulation")
    bic = {}
    for p in (1, 2, 3):
        Y, Z, _ = rc.lagged_design(x, p, t_min=3)
        E = Y - rc.fit_ols(Y, Z) @ Z
        bic[p] = np.linalg.slogdet(E @ E.T / Y.shape[1])[1] + p * N * N * np.log(Y.shape[1]) / Y.shape[1]
    assert min(bic, key=bic.get) == true_p
    Y1, Z1, _ = rc.lagged_design(x, 1, t_min=3)
    E1 = Y1 - rc.fit_closed_form(Y1, Z1, 1e-3 * np.eye(N)) @ Z1
    _, Pv, _ = rc.ljung_box(E1, [5])
    frac = np.mean(rc.bh_reject(Pv[5]))
    assert (frac < 0.2) if true_p == 1 else (frac > 0.8)
