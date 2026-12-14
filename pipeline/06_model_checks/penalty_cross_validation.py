#!/usr/bin/env python3
"""
penalty_cross_validation.py -- which penalty does held-out prediction support,
does the first-order model survive tuning, and how do driver rankings depend on
the penalty? Also the estimation-only control for the in/out-strength relation.
(Results 2.6; Supplementary Sections S10 and S11.) Standardized inputs, exact
GraphNet solutions throughout.

Per subject:
  A. Blocked K-fold cross-validated one-step normalized MSE (training excludes
     every window that overlaps the test block; HCP windows crossing a run
     boundary dropped with --run-length 1200), for AR orders 1 and 2, over
       lambda_ridge in {0.01, 0.1, 1, 10, 100, 1e3, 1e4}
       lambda_graph in {0, 1, 10, 100, 1e3}
     (contains the 3 x 3 grid of Section 2.6, {0.01, 1, 100} x {0, 1, 100}).
  B. AR(1) fitted to the whole recording in every cell: driver scores (average
     controllability after normalization to spectral radius 0.9) compared with
     the setting used (1, 1): Spearman rho and top-five Jaccard.
  C. Estimation-only control: a VAR(1) with an i.i.d. Gaussian operator (no
     in/out structure; spectral radius 0.9, unit noise) simulated at the
     subject's N and T and fitted with the same estimator and the subject's own
     Laplacian at (1, 1), once demeaned only and once with each region
     standardized, to separate estimation from standardization. In/out strength
     as manjunatha_hub_asymmetry_check.py (|A|, diagonal zeroed, row vs column
     sums, Spearman), for the true operator, the fitted one and the subject's
     real standardized data.

Outputs (--out-dir, prefixed exp2_<cohort>): _summary.txt (no identifiers;
deposited as results/06_model_checks/penalty_cv_summary.txt); _cells.csv and
_subjects.csv carry identifiers: keep with the data.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checks_common as rc  # noqa: E402

LR = [0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4]
LG = [0.0, 1.0, 10.0, 100.0, 1e3]
PAPER_GRID = {(lr, lg) for lr in (0.01, 1.0, 100.0) for lg in (0.0, 1.0, 100.0)}
REF = (1.0, 1.0)
TOP_K = 5


def gu_scores(A):
    An = rc.normalise_matrix(A, target_rho=0.9)
    return np.diag(solve_discrete_lyapunov(An.T, np.eye(len(An))))


def inout_rho(A):
    B = np.abs(np.asarray(A, float)).copy()
    np.fill_diagonal(B, 0.0)
    return float(spearmanr(B.sum(axis=0), B.sum(axis=1))[0])


def zscore_rows(X):
    return (X - X.mean(1, keepdims=True)) / X.std(1, ddof=1, keepdims=True)


def topk(s, k=TOP_K):
    return set(np.argsort(-s)[:k])


def process(job):
    sid, ts_path, sc_path, cfg = job
    t0 = time.time()
    try:
        X, SC = rc.load_subject(ts_path, sc_path)
        N, T = X.shape
        L = rc.graph_laplacian(SC, normalised=True)
        I = np.eye(N)
        orders, K, rl = cfg["orders"], cfg["folds"], cfg["run_length"]
        pmax = max(orders)
        design = {p: rc.lagged_design(X, p, t_min=pmax, run_length=rl) for p in orders}
        Yc, _, tt = design[pmax]
        folds = np.array_split(np.arange(len(tt)), K)
        cells = [(lr, lg) for lr in LR for lg in LG]
        sse = {(p, c): 0.0 for p in orders for c in cells}
        sst = 0.0
        for f in folds:
            lo, hi = tt[f[0]], tt[f[-1]]
            train = np.where((tt < lo) | (tt - pmax > hi))[0]
            mu = Yc[:, train].mean(axis=1, keepdims=True)
            sst += float(((Yc[:, f] - mu) ** 2).sum())
            for p in orders:
                Yp, Zp, _ = design[p]
                ZZ = Zp[:, train] @ Zp[:, train].T
                ZY = Zp[:, train] @ Yp[:, train].T
                for c in cells:
                    Reg = np.kron(np.eye(p), c[0] * I + c[1] * L)
                    Ap = np.linalg.solve(ZZ + Reg, ZY).T
                    sse[(p, c)] += float(((Yp[:, f] - Ap @ Zp[:, f]) ** 2).sum())
        # B. AR(1) on the whole recording, every cell
        Y1, Z1, _ = rc.lagged_design(X, 1, run_length=rl)
        ZZ1, ZY1 = Z1 @ Z1.T, Z1 @ Y1.T
        A = {c: np.linalg.solve(ZZ1 + c[0] * I + c[1] * L, ZY1).T for c in cells}
        g = {c: gu_scores(A[c]) for c in cells}
        ref_top = topk(g[REF])
        rows = []
        for p in orders:
            for c in cells:
                r = dict(subject_id=sid, order=p, lambda_ridge=c[0], lambda_graph=c[1],
                         paper_grid=c in PAPER_GRID, cv_nmse=sse[(p, c)] / sst)
                if p == 1:
                    tk = topk(g[c])
                    r.update(rho_drv_vs_ref=float(spearmanr(g[c], g[REF])[0]),
                             jac_drv_vs_ref=len(tk & ref_top) / len(tk | ref_top),
                             raw_rho=float(np.max(np.abs(np.linalg.eigvals(A[c])))))
                rows.append(r)
        # C. estimator-only control
        rng = np.random.default_rng(zlib.crc32(f"{cfg['cohort']}:{sid}".encode()))
        G = rng.normal(size=(N, N)) / np.sqrt(N)
        At = 0.9 * G / np.max(np.abs(np.linalg.eigvals(G)))
        S = np.zeros((N, T + 200))
        E = rng.normal(size=(N, T + 200))
        for t in range(1, T + 200):
            S[:, t] = At @ S[:, t - 1] + E[:, t]
        S = S[:, 200:]
        fit = lambda M: np.linalg.solve(rc.lagged_design(M, 1)[1] @ rc.lagged_design(M, 1)[1].T + I + L,
                                        rc.lagged_design(M, 1)[1] @ rc.lagged_design(M, 1)[0].T).T
        As_raw = fit(S - S.mean(1, keepdims=True))
        As = fit(zscore_rows(S))
        best = {p: min(cells, key=lambda c: sse[(p, c)]) for p in orders}
        subj = dict(subject_id=sid, N=N, T=T, n_targets=len(tt),
                    inout_real_z=inout_rho(A[REF]), inout_sim_true=inout_rho(At), inout_sim_fit_raw=inout_rho(As_raw),
                    inout_sim_fit=inout_rho(As), sim_sd_spread=float(np.percentile(S.std(1), 90) / np.percentile(S.std(1), 10)),
                    seconds=round(time.time() - t0, 1), error="")
        for p in orders:
            subj[f"best_lr_ar{p}"], subj[f"best_lg_ar{p}"] = best[p]
            subj[f"best_nmse_ar{p}"] = sse[(p, best[p])] / sst
            subj[f"ref_nmse_ar{p}"] = sse[(p, REF)] / sst
        subj["rho_drv_best_vs_ref"] = float(spearmanr(g[best[1]], g[REF])[0])
        tb = topk(g[best[1]])
        subj["jac_drv_best_vs_ref"] = len(tb & ref_top) / len(tb | ref_top)
        return subj, rows
    except Exception as e:  # noqa: BLE001
        return dict(subject_id=sid, error=f"{type(e).__name__}: {str(e)[:160]}"), []


def summarise(cohort, subj, cells):
    ok = subj[subj.error.fillna("") == ""]
    lines = [f"E2 {cohort}: {len(ok)} subjects ok, {len(subj) - len(ok)} errors"]
    for p in sorted(cells.order.unique()):
        m = cells[cells.order == p].groupby(["lambda_ridge", "lambda_graph"]).cv_nmse.median().unstack()
        lines += [f"\nAR({p}) median CV normalized MSE (rows lambda_ridge, columns lambda_graph):",
                  m.to_string(float_format=lambda v: f"{v:.3f}")]
        bc = m.stack().idxmin()
        lines.append(f"  best cell by cohort median: ridge {bc[0]:g}, graph {bc[1]:g} -> {m.stack().min():.3f}; "
                     f"paper's (1, 1): {m.loc[1.0, 1.0]:.3f}")
        pub = cells[(cells.order == p) & cells.paper_grid].groupby(["lambda_ridge", "lambda_graph"]).cv_nmse.median()
        lines.append(f"  within the paper's 3x3 grid: best {pub.idxmin()} -> {pub.min():.3f}")
        lines.append(f"  subjects whose best cell beats the training mean (nMSE < 1): {(ok[f'best_nmse_ar{p}'] < 1).mean():.1%}")
        lines.append("  per-subject best cell, counts: "
                     + ok.groupby([f"best_lr_ar{p}", f"best_lg_ar{p}"]).size().sort_values(ascending=False).head(6).to_string().replace("\n", "; "))
    if {1, 2} <= set(cells.order.unique()):
        d = ok.best_nmse_ar2 - ok.best_nmse_ar1
        lines.append(f"\nTuned AR(2) minus tuned AR(1), best nMSE: median {d.median():+.4f}; AR(2) better in {(d < 0).mean():.1%}")
    c1 = cells[cells.order == 1]
    agr = c1.groupby(["lambda_ridge", "lambda_graph"])[["rho_drv_vs_ref", "jac_drv_vs_ref"]].median()
    lines += ["\nAR(1) driver scores against the paper's (1, 1): median Spearman / top-five Jaccard per cell:",
              agr.to_string(float_format=lambda v: f"{v:.3f}")]
    lines.append(f"At each subject's CV-best AR(1) cell: Spearman with (1, 1) median {ok.rho_drv_best_vs_ref.median():.3f}, "
                 f"top-five Jaccard median {ok.jac_drv_best_vs_ref.median():.3f}")
    lines.append(f"\nIn/out strength (Spearman across regions, median): real z-scored data {ok.inout_real_z.median():+.3f} "
                 f"({(ok.inout_real_z < 0).mean():.0%} < 0); simulated true operator {ok.inout_sim_true.median():+.3f}; "
                 f"fitted to the simulation without standardization {ok.inout_sim_fit_raw.median():+.3f} ({(ok.inout_sim_fit_raw < 0).mean():.0%} < 0), "
                 f"fitted after per-region z-scoring {ok.inout_sim_fit.median():+.3f} ({(ok.inout_sim_fit < 0).mean():.0%} < 0); "
                 f"simulated regional SD spread (P90/P10) {ok.sim_sd_spread.median():.2f}")
    lines.append(f"N {int(ok.N.median())}, T {int(ok['T'].median())}; seconds per subject median {ok.seconds.median():.1f}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--ts-dir", required=True)
    ap.add_argument("--ts-suffix", required=True)
    ap.add_argument("--sc-dir")
    ap.add_argument("--sc-suffix")
    ap.add_argument("--sc-file")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-workers", type=int, default=78)
    ap.add_argument("--orders", default="1,2")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--run-length", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    subs, _, _ = rc.discover_subjects(a.ts_dir, a.ts_suffix, a.sc_dir, a.sc_suffix, a.sc_file)
    items = sorted(subs.items())[: a.limit or None]
    cfg = dict(cohort=a.cohort, orders=[int(x) for x in a.orders.split(",")], folds=a.folds, run_length=a.run_length)
    base = os.path.join(a.out_dir, f"exp2_{a.cohort}")
    prov = rc.provenance(__file__, a)
    jobs = [(s, ts, sc, cfg) for s, (ts, sc) in items]
    subj_rows, cell_rows = [], []
    t0 = time.time()
    with Pool(min(a.n_workers, max(1, len(jobs)))) as pool:
        for k, (srow, rows) in enumerate(pool.imap_unordered(process, jobs), 1):
            subj_rows.append(srow)
            cell_rows += rows
            if k % 10 == 0 or k == len(jobs):
                print(f"[{time.time() - t0:7.0f}s] {k}/{len(jobs)} done, errors so far "
                      f"{sum(bool(r.get('error')) for r in subj_rows)}", flush=True)
    subj = pd.DataFrame(subj_rows)
    cells = pd.DataFrame(cell_rows)
    subj.to_csv(base + "_subjects.csv", index=False)
    cells.to_csv(base + "_cells.csv", index=False)
    text = summarise(a.cohort, subj, cells)
    text += f"provenance: {prov}\n"
    open(base + "_summary.txt", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
