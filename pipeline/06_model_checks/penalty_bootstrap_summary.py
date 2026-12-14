#!/usr/bin/env python3
"""
penalty_bootstrap_summary.py -- the bootstrap of Section 2.4 repeated at each
cohort's cross-validated penalty (Supplementary Section S11). Summarizes the
per-subject tables written by ../02_ec_uncertainty/graphnet_sensitivity.py,
run with 50 resamples on standardized inputs:

  HCP, ADNI-400, ADNI-450:  --lambda-ridge 1,1000,10000 --lambda-graph 0,1,1000
  epilepsy:                 --lambda-ridge 1,10 --lambda-graph 1,10
  block length 69 (HCP) and 14 (ADNI, epilepsy); --n-boot 50

and prints, per cohort and cell, the median driver tau, driver top-five
Jaccard and receiver tau, then the area under the curve separating HCP from
each ADNI parcellation. The per-subject tables name participants and stay
with the data; the printed summary is deposited as
results/06_model_checks/penalty_bootstrap_summary.txt.

    python3 penalty_bootstrap_summary.py --dir <folder with e2b_{cohort}.csv>
"""
import argparse

import numpy as np
import pandas as pd

COHORTS = ("HCP", "ADNI-400", "ADNI-450", "epilepsy")


def auc(h, l):
    return float(np.mean([(x > y) + 0.5 * (x == y) for x in h for y in l]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = {c: pd.read_csv(f"{a.dir}/e2b_{c}.csv").dropna(subset=["mean_tau_gu"]) for c in COHORTS}
    for c, x in d.items():
        m = x.groupby(["lambda_ridge", "lambda_graph"])[["mean_tau_gu", "jaccard_top5_gu", "mean_tau"]].median()
        print(f"== {c}: {x.subject_id.nunique()} subjects; median driver tau / driver top-5 Jaccard / receiver tau per cell")
        print(m.round(3).to_string())

    def cell(c, k):
        return d[c][(d[c].lambda_ridge == k[0]) & (d[c].lambda_graph == k[1])].mean_tau_gu.values

    for k in ((1.0, 1.0), (1000.0, 1000.0), (10000.0, 0.0)):
        for c in ("ADNI-400", "ADNI-450"):
            print(f"AUC HCP vs {c}, driver tau, both at ridge {k[0]:g} graph {k[1]:g}: {auc(cell('HCP', k), cell(c, k)):.3f}")
    for c in ("ADNI-400", "ADNI-450"):
        print(f"AUC HCP at (1,1) vs {c} at its CV-best (1000,1000): "
              f"{auc(cell('HCP', (1.0, 1.0)), cell(c, (1000.0, 1000.0))):.3f}")


if __name__ == "__main__":
    main()
