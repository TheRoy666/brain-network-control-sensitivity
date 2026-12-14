#!/usr/bin/env python3
"""
ar_order_and_residuals.py -- is a first-order autoregressive model adequate
for the effective-connectivity operator? (Supplementary Section S11, Table S5)

For every subject of one cohort, on standardized signals:

 A. The first-order operator at the setting used (ridge 1, graph 1, lag 1),
    exact solution; also the iterative solver of the originally submitted
    analysis (checks_common.graphnet_fista) and its distance from the exact
    minimizer (Section S9). With --ec-dir, saved operators are loaded instead.
 B. Residual whiteness, region by region: lag-1 to 10 residual
    autocorrelation against the signal's own and against white noise of the
    same length; Ljung-Box Q(h) for h in --lb-lags with Benjamini-Hochberg
    control across regions; mean absolute lag-1 cross-correlation between
    regions. With 4800 timepoints Ljung-Box rejects very small
    autocorrelations, so the sizes are reported next to the rejection rates.
 C. The same residual statistics for AR(p), p in --orders, with the same
    penalty on every lag block.
 D. Model order by held-out one-step prediction: blocked K-fold
    cross-validation over contiguous time blocks, the same training pairs for
    every order (windows touching the test block dropped; HCP windows crossing
    a run boundary dropped with --run-length 1200); error = normalized MSE,
    1 - out-of-sample R^2.
 E. BIC for unpenalized VAR(p), only where identified with room to spare
    (N*p <= n/2; in practice HCP only), on a common sample.

Usage (one cohort per call):
  python3 ar_order_and_residuals.py --cohort HCP \
     --ts-dir <standardized timeseries> --ts-suffix _native_timeseries.npy \
     --sc-dir <connectomes> --sc-suffix _SC_SIFT2_410.csv \
     --run-length 1200 --out-dir <out> --n-workers 8

Outputs (--out-dir): exp1_<cohort>_summary.csv (cohort medians and IQRs, no
identifiers; deposited as results/06_model_checks/ar_order_<cohort>.csv after
removing the subject_id row that summarizes numeric identifiers),
exp1_<cohort>_subjects.csv (one row per subject, with identifiers: keep with
the data), a log and a provenance record.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"          # one BLAS thread per worker process

import argparse
import json
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checks_common as rc  # noqa: E402

KMAX_AC = 10


def resid_stats(E, lb_lags, tag):
    """Whiteness statistics of residual matrix E (N, n)."""
    Q, P, r = rc.ljung_box(E, lb_lags)
    out = {f"{tag}_r{k}_median_abs": float(np.median(np.abs(r[:, k - 1])))
           for k in (1, 2, 5, 10) if k <= r.shape[1]}
    for h in lb_lags:
        out[f"{tag}_LB{h}_frac_p05"] = float(np.mean(P[h] < 0.05))
        out[f"{tag}_LB{h}_frac_fdr05"] = float(np.mean(rc.bh_reject(P[h])))
        out[f"{tag}_LB{h}_Q_median"] = float(np.median(Q[h]))
    out[f"{tag}_crosslag_mean_abs"] = rc.crosslag_mean_abs(E)
    return out


def process(job):
    sid, ts_path, sc_path, a = job
    row = {"subject_id": sid, "cohort": a["cohort"], "error": ""}
    t0 = time.time()
    try:
        X, SC = rc.load_subject(ts_path, sc_path)
        N, T = X.shape
        row.update(N=N, T=T)
        lr, lg = a["lambda_ridge"], a["lambda_graph"]
        Reg = lr * np.eye(N) + lg * rc.graph_laplacian(SC, normalised=True)

        # A. the originally submitted operator: loaded from the saved point estimate
        #    ({sid}_EC.npy, written by compute_and_save_ec_matrices.py with the
        #    package estimator at its defaults) when --ec-dir has it; otherwise
        #    estimated with the verbatim copy of that estimator.
        Y1, Z1, _ = rc.lagged_design(X, 1)
        ec_file = rc.find_ec_file(a.get("ec_dir"), sid)
        if ec_file:
            A_pub = np.load(ec_file)
            if A_pub.shape != (N, N):
                raise ValueError(f"saved EC {A_pub.shape} does not match N={N}")
            it, conv, src = -1, True, "saved"
        else:
            A_pub, it, conv = rc.graphnet_fista(X, SC, lr, lg, max_iter=3000, tol=1e-6, lag=1)
            src = "estimated"
        A_cf = rc.fit_closed_form(Y1, Z1, Reg)
        row.update(operator_source=src, fista_iters=it, fista_converged=conv,
                   raw_rho=float(np.max(np.abs(rc.eigvals(A_pub)))),
                   raw_rho_closed_form=float(np.max(np.abs(rc.eigvals(A_cf)))),
                   fista_rel_diff_to_exact=float(np.linalg.norm(A_pub - A_cf) / np.linalg.norm(A_cf)))

        # B. whiteness of the originally submitted operator's residuals
        E_pub = Y1 - A_pub @ Z1
        n = E_pub.shape[1]
        r_raw = rc.autocorr(X, KMAX_AC)
        row.update(n_resid=n,
                   raw_r1_median_abs=float(np.median(np.abs(r_raw[:, 0]))),
                   raw_r2_median_abs=float(np.median(np.abs(r_raw[:, 1]))),
                   raw_r5_median_abs=float(np.median(np.abs(r_raw[:, 4]))),
                   raw_crosslag_mean_abs=rc.crosslag_mean_abs(X),
                   null_median_abs_r=0.6745 / np.sqrt(n),        # white noise, |r_k|
                   null_mean_abs_crosslag=np.sqrt(2 / (np.pi * n)))
        row.update(resid_stats(E_pub, a["lb_lags"], "ar1pub"))
        row["insample_nmse_ar1pub"] = float((E_pub ** 2).sum() /
                                            ((Y1 - Y1.mean(1, keepdims=True)) ** 2).sum())

        # C. GraphNet AR(p), closed form, common sample, run boundaries respected
        orders, pmax = a["orders"], max(a["orders"])
        rl = a["run_length"]
        for p in orders:
            Yp, Zp, _ = rc.lagged_design(X, p, t_min=pmax, run_length=rl)
            Ap = rc.fit_closed_form(Yp, Zp, Reg)
            Ep = Yp - Ap @ Zp
            row.update(resid_stats(Ep, a["lb_lags"], f"ar{p}"))
            row[f"insample_nmse_ar{p}"] = float((Ep ** 2).sum() /
                                                ((Yp - Yp.mean(1, keepdims=True)) ** 2).sum())
            if p == 1:
                row["ar1_rho"] = float(np.max(np.abs(rc.eigvals(Ap))))

        # D. blocked K-fold CV, identical training pairs for every order
        design = {p: rc.lagged_design(X, p, t_min=pmax, run_length=rl) for p in orders}
        Yc, _, tt = design[pmax]
        for p in orders:
            assert np.array_equal(design[p][2], tt)
        folds = np.array_split(np.arange(len(tt)), a["folds"])
        sse = {p: 0.0 for p in orders}
        sst = 0.0
        for f in folds:
            lo, hi = tt[f[0]], tt[f[-1]]
            train = np.where((tt < lo) | (tt - pmax > hi))[0]
            for p in orders:
                Yp, Zp, _ = design[p]
                Ap = rc.fit_closed_form(Yp[:, train], Zp[:, train], Reg)
                sse[p] += float(((Yp[:, f] - Ap @ Zp[:, f]) ** 2).sum())
            mu = Yc[:, train].mean(axis=1, keepdims=True)
            sst += float(((Yc[:, f] - mu) ** 2).sum())
        for p in orders:
            row[f"cv_nmse_ar{p}"] = sse[p] / sst
        row["cv_n_targets"] = len(tt)

        # E. unpenalized VAR(p) information criteria where well identified
        for p in orders:
            Yp, Zp, _ = rc.lagged_design(X, p, t_min=pmax, run_length=rl)
            nn = Yp.shape[1]
            if N * p <= nn / 2:
                Ep = Yp - rc.fit_ols(Yp, Zp) @ Zp
                S = Ep @ Ep.T / nn
                sign, logdet = np.linalg.slogdet(S)
                k = p * N * N
                row[f"ols_aic_ar{p}"] = float(logdet + 2 * k / nn) if sign > 0 else np.nan
                row[f"ols_bic_ar{p}"] = float(logdet + k * np.log(nn) / nn) if sign > 0 else np.nan
            else:
                row[f"ols_aic_ar{p}"] = row[f"ols_bic_ar{p}"] = np.nan
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"[:300]
        row["traceback"] = traceback.format_exc()[-800:]
    row["seconds"] = round(time.time() - t0, 1)
    return row


def summarize(df, cohort):
    ok = df[df.error.fillna("") == ""]
    num = ok.select_dtypes("number").drop(columns=["N", "T", "error"], errors="ignore")
    s = pd.DataFrame({"median": num.median(), "q25": num.quantile(0.25),
                      "q75": num.quantile(0.75), "min": num.min(), "max": num.max()})
    s.insert(0, "n_subjects", len(ok))
    s.index.name = "statistic"
    for p in (2, 3):  # paired comparison of held-out error, AR(p) vs AR(1)
        if f"cv_nmse_ar{p}" in ok:
            d = ok[f"cv_nmse_ar{p}"] - ok["cv_nmse_ar1"]
            s.loc[f"cv_nmse_ar{p}_minus_ar1"] = [len(ok), d.median(), d.quantile(.25),
                                                 d.quantile(.75), d.min(), d.max()]
            s.loc[f"frac_subjects_ar{p}_better_cv"] = [len(ok), float((d < 0).mean())] + [np.nan] * 4
        if f"ols_bic_ar{p}" in ok and ok[f"ols_bic_ar{p}"].notna().any():
            b = ok[f"ols_bic_ar{p}"] - ok["ols_bic_ar1"]
            s.loc[f"frac_subjects_bic_prefers_ar{p}"] = [b.notna().sum(), float((b < 0).mean())] + [np.nan] * 4
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--ts-dir", required=True)
    ap.add_argument("--ts-suffix", required=True)
    ap.add_argument("--sc-dir")
    ap.add_argument("--sc-suffix")
    ap.add_argument("--sc-file", help="one connectome for all subjects (epilepsy DK-68 template)")
    ap.add_argument("--subjects-csv",
                    help="restrict to the subjects listed here (subject_id or participant_id "
                         "column), e.g. the original run's path_b_bootstrap_results.csv")
    ap.add_argument("--ec-dir",
                    help="folder of saved point-estimate operators {subject}_EC.npy "
                         "(compute_and_save_ec_matrices.py output); used instead of "
                         "re-estimating wherever present")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-workers", type=int, default=78)
    ap.add_argument("--orders", default="1,2,3")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--lb-lags", default="1,5,10")
    ap.add_argument("--run-length", type=int, default=0,
                    help="frames per run if runs were concatenated (HCP: 1200); 0 = one run")
    ap.add_argument("--lambda-ridge", type=float, default=1.0)
    ap.add_argument("--lambda-graph", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0, help="first N subjects only (dry run)")
    args = ap.parse_args()
    if not args.sc_file and not (args.sc_dir and args.sc_suffix):
        ap.error("give --sc-dir and --sc-suffix, or --sc-file")

    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.join(args.out_dir, f"exp1_{args.cohort}")
    log = rc.Log(base + ".log")
    prov = rc.provenance(__file__, args)
    with open(base + "_provenance.json", "a") as fh:
        fh.write(json.dumps(prov) + "\n")
    log(f"START exp1 cohort={args.cohort} provenance={json.dumps(prov)}")

    subs, miss_sc, miss_ts = rc.discover_subjects(args.ts_dir, args.ts_suffix, args.sc_dir,
                                                  args.sc_suffix, args.sc_file)
    if miss_sc or miss_ts:
        log(f"WARNING {len(miss_sc)} timeseries without SC, {len(miss_ts)} SC without timeseries (skipped)")
    if args.subjects_csv:
        wanted = rc.read_subject_list(args.subjects_csv)
        subs, missing = rc.restrict(subs, wanted)
        log(f"restricted to {len(wanted)} listed subjects: {len(subs)} have both files, "
            f"{len(missing)} listed but missing")
        if missing:
            log("STOP: listed subjects without files -- check the folders before running")
            sys.exit(1)
    writer = rc.RowWriter(base + "_subjects.csv")
    err_writer = rc.RowWriter(base + "_errors.csv")
    done = writer.done_keys()
    todo = [s for s in subs if s not in done]
    if args.limit:
        todo = todo[:args.limit]
    log(f"subjects found {len(subs)}, already done {len(done)}, to run now {len(todo)}, "
        f"workers {args.n_workers}")
    if not todo:
        log("nothing to run")

    cfg = dict(ec_dir=args.ec_dir, cohort=args.cohort, lambda_ridge=args.lambda_ridge, lambda_graph=args.lambda_graph,
               orders=[int(x) for x in args.orders.split(",")], folds=args.folds,
               lb_lags=[int(x) for x in args.lb_lags.split(",")], run_length=args.run_length)
    jobs = [(s, subs[s][0], subs[s][1], cfg) for s in todo]
    n_ok = n_err = 0
    t0 = time.time()
    with Pool(min(args.n_workers, max(1, len(jobs)))) as pool:
        for k, row in enumerate(pool.imap_unordered(process, jobs), 1):
            tb = row.pop("traceback", None)
            if row["error"]:
                err_writer.write({"subject_id": row["subject_id"], "error": row["error"],
                                  "seconds": row["seconds"]})
                n_err += 1
                log(f"[{k}/{len(jobs)}] ERROR {row['error']}" + (f"\n{tb}" if tb else ""))
            else:
                writer.write(row)
                n_ok += 1
                log(f"[{k}/{len(jobs)}] ok  N={row['N']} T={row['T']} operator={row['operator_source']} iters={row['fista_iters']} "
                    f"resid|r1|={row['ar1pub_r1_median_abs']:.3f} (raw {row['raw_r1_median_abs']:.3f}) "
                    f"cvNMSE ar1={row['cv_nmse_ar1']:.4f}"
                    + "".join(f" ar{p}={row[f'cv_nmse_ar{p}']:.4f}" for p in cfg['orders'] if p > 1)
                    + f"  {row['seconds']}s")
    log(f"this call: {n_ok} ok, {n_err} errors, {(time.time() - t0) / 60:.1f} min")

    df = pd.read_csv(base + "_subjects.csv")
    s = summarize(df, args.cohort)
    s.to_csv(base + "_summary.csv")
    ok = df[df.error.fillna("") == ""]
    # no IDs: sorted raw spectral radii, to check the refit reproduces the
    # originally submitted operators against the deposited (pseudonymized) cohort files
    pd.DataFrame({"raw_rho_sorted": np.sort(ok.raw_rho.values)}).to_csv(
        base + "_raw_rho_sorted.csv", index=False)
    key = ["raw_r1_median_abs", "ar1pub_r1_median_abs", "ar2_r1_median_abs", "null_median_abs_r",
           "raw_crosslag_mean_abs", "ar1pub_crosslag_mean_abs", "null_mean_abs_crosslag",
           "ar1pub_LB10_frac_fdr05", "cv_nmse_ar1", "cv_nmse_ar2", "cv_nmse_ar3",
           "cv_nmse_ar2_minus_ar1", "frac_subjects_ar2_better_cv", "frac_subjects_bic_prefers_ar2",
           "fista_iters", "fista_rel_diff_to_exact", "raw_rho"]
    log("SUMMARY (median [q25, q75]) -- full table in " + base + "_summary.csv")
    for k in key:
        if k in s.index:
            r = s.loc[k]
            log(f"  {k:34s} {r['median']:.4g}  [{r['q25']:.4g}, {r['q75']:.4g}]  n={int(r['n_subjects'])}")
    log("END")


if __name__ == "__main__":
    main()
