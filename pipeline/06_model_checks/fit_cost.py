#!/usr/bin/env python3
"""
fit_cost.py -- computational cost of the estimator and of the control
quantities (Section 4.6; Supplementary Section S9).

One subject per cohort (the first in sorted order; its identifier is not
written), one BLAS thread. For each (cohort, N, T):
  exact  : X_t X_t^T, X_{t+1} X_t^T and the regularizer, one N x N solve
           (O(N^2 T + N^3)); median of --reps repetitions
  fista  : the iterative solver of the originally submitted analysis
           (checks_common.graphnet_fista: at most 3000 iterations, tol 1e-6);
           median of --reps-fista repetitions
HCP is also truncated to T = 197 and 1200 to separate N from T. Also times one
minimum-energy evaluation (Gramian by doubling, horizon 10) and one driver
ranking (discrete Lyapunov solve) at each N.
Output: g2_fit_cost.txt (no identifiers; deposited as
results/06_model_checks/fit_cost_summary.txt).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import platform
import sys
import time

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from operator_normalizations import load_od  # noqa: E402
import checks_common as rc  # noqa: E402


def timed(f, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); out = f(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--case", action="append", required=True,
                    help="label,ts_file,sc_file[,T1;T2...]  (T list optional; default native T)")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--reps-fista", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    OD, od_sha = load_od(a.repo)
    L = [f"fit_cost: {platform.processor() or platform.machine()}, "
         f"numpy {np.__version__}, one BLAS thread; od sha {od_sha[:16]}",
         f"{'case':10s} {'N':>4s} {'T':>5s} {'exact s':>9s} {'fista s':>9s} {'rel diff':>9s} {'energy s':>9s} {'lyap s':>8s}"]
    for c in a.case:
        parts = c.split(",")
        lab, tsf, scf = parts[:3]
        SC = OD.load_connectome(scf)
        Xr = np.load(tsf); n = SC.shape[0]
        X = Xr.T if Xr.shape[1] == n else Xr
        Ts = [int(t) for t in parts[3].split(";")] if len(parts) > 3 else [X.shape[1]]
        for T in Ts:
            Xs = X[:, :T]
            N = Xs.shape[0]

            def exact():
                Xt, Yt = Xs[:, :-1], Xs[:, 1:]
                Reg = np.eye(N) + OD.graph_laplacian(SC, normalised=True)
                return np.linalg.solve(Xt @ Xt.T + Reg, Xt @ Yt.T).T
            te, Ae = timed(exact, a.reps)
            def fista():
                return rc.graphnet_fista(Xs, SC, 1.0, 1.0, max_iter=3000, tol=1e-6)[0]
            tf, Af = timed(fista, a.reps_fista)
            rel = float(np.linalg.norm(Af - Ae) / np.linalg.norm(Ae))
            An = OD.normalise_matrix(Ae, target_rho=0.9)
            x0 = np.ones(N) / np.sqrt(N); x1 = np.roll(x0, 1)
            tE, _ = timed(lambda: OD.minimum_energy(An, np.eye(N), x0, x1, T=10), 5)
            tL, _ = timed(lambda: solve_discrete_lyapunov(An.T, np.eye(N)), 5)
            L.append(f"{lab:10s} {N:4d} {T:5d} {te:9.4f} {tf:9.3f} {rel:9.2e} {tE:9.4f} {tL:8.3f}")
            print(L[-1], flush=True)
    L.append("exact = one linear solve of the N x N normal equations; fista = iterative solver of the originally submitted analysis "
             "(checks_common.graphnet_fista); rel diff = ||A_fista - A_exact||_F / ||A_exact||_F")
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
