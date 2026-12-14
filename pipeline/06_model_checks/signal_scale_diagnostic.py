#!/usr/bin/env python3
"""
signal_scale_diagnostic.py -- are the cohorts' regional signals on the same
footing? (Supplementary Section S10)

Reads only the timeseries (no estimation) and reports, per cohort, medians
[IQR] across subjects of:
  mean_over_sd     median over regions of |regional mean| / regional SD
  sd_ratio_90_10   90th / 10th percentile of regional SDs (amplitude spread)
  cos_states       cosine of the quiescent and high-variance states as
                   define_states builds them (1 = identical states)
  cos_states_z     the same after standardizing each region
Run on the timeseries as extracted, before standardize_timeseries.py.
No subject identifiers are printed or written.

  python3 signal_scale_diagnostic.py --cohort HCP --ts-dir <timeseries> \
     --ts-suffix _native_timeseries.npy --n-regions 410 [--subjects-csv <list>] --out scale_HCP.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd


def define_states(X):
    """Verbatim from operator_divergence_both_directions.py / the batches."""
    N, T = X.shape
    n = max(1, T // 5)
    tvar = X.var(axis=0)
    idx = np.argsort(tvar)
    x_q = X[:, idx[:n]].mean(axis=1)
    x_h = X[:, idx[-n:]].mean(axis=1)
    x_q /= (np.linalg.norm(x_q) + 1e-8)
    x_h /= (np.linalg.norm(x_h) + 1e-8)
    return x_q, x_h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--ts-dir", required=True)
    ap.add_argument("--ts-suffix", required=True)
    ap.add_argument("--n-regions", type=int, required=True)
    ap.add_argument("--subjects-csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(f for f in os.listdir(a.ts_dir) if f.endswith(a.ts_suffix))
    if a.subjects_csv:
        d = pd.read_csv(a.subjects_csv, dtype=str)
        col = "subject_id" if "subject_id" in d else "participant_id"
        want = {s.replace("sub-", "", 1) for s in d[col].dropna()}
        files = [f for f in files if f[:-len(a.ts_suffix)].replace("sub-", "", 1) in want]
    rows = []
    for f in files:
        X = np.load(os.path.join(a.ts_dir, f)).astype(float)
        X = X.T if X.shape[1] == a.n_regions else X          # -> (N, T)
        if X.shape[0] != a.n_regions:
            continue
        mu, sd = X.mean(1), X.std(1)
        q, h = define_states(X)
        Z = (X - mu[:, None]) / (sd[:, None] + 1e-12)
        qz, hz = define_states(Z)
        rows.append(dict(N=X.shape[0], T=X.shape[1],
                         mean_over_sd=float(np.median(np.abs(mu) / (sd + 1e-12))),
                         sd_ratio_90_10=float(np.percentile(sd, 90) / max(np.percentile(sd, 10), 1e-12)),
                         median_sd=float(np.median(sd)), median_abs_mean=float(np.median(np.abs(mu))),
                         cos_states=float(q @ h), cos_states_z=float(qz @ hz)))
    df = pd.DataFrame(rows)
    s = df.describe(percentiles=[.25, .5, .75]).T[["count", "25%", "50%", "75%", "min", "max"]]
    s.insert(0, "cohort", a.cohort)
    s.to_csv(a.out)
    print(f"{a.cohort}: {len(df)} subjects")
    for k in ("mean_over_sd", "sd_ratio_90_10", "median_sd", "median_abs_mean", "cos_states", "cos_states_z"):
        r = s.loc[k]
        print(f"  {k:16s} {r['50%']:10.4g}  [{r['25%']:.4g}, {r['75%']:.4g}]  range {r['min']:.4g}-{r['max']:.4g}")


if __name__ == "__main__":
    main()
