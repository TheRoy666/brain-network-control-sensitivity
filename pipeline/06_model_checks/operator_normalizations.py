#!/usr/bin/env python3
"""
operator_normalizations.py -- does the normalization of the operators drive
the FC/EC energy ratio or the driver rankings? (Section 4.6; Supplementary
Section S8, Table S4)

For every subject of one cohort (standardized inputs; exact GraphNet
operator, ridge 1, graph 1, lag 1), EC and FC are normalized in three ways,
identically for both:

  rho09   A * 0.9 / rho(A)            spectral radius 0.9 (used throughout)
  sig09   A * 0.9 / sigma_max(A)      largest singular value 0.9 (for the
                                      symmetric FC identical to rho09)
  nctc1   A / (rho(A) + 1)            nctpy's discrete-time default, c = 1
                                      (Parkes et al., 2024)

and records, per normalization: the FC/EC minimum-energy ratio in both
directions (B = I, horizon 10, states from define_states, as in
operator_divergence_both_directions.py); the driver ranking and its Spearman
correlation and top-five Jaccard overlap with the rho09 ranking; the spectral
radii of the normalized EC and FC; and the raw EC's sigma_max / rho.

Check: the rho09 ratios equal those of results/01_operator_divergence/directions_*.csv.

The energy, FC, states and loader are imported from
pipeline/01_operator_divergence/operator_divergence_both_directions.py (--repo).
Outputs: e3_<cohort>_summary.txt (no identifiers; deposited in
results/06_model_checks/operator_normalizations_summary.txt);
e3_<cohort>_subjects.csv carries identifiers: keep with the data.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import importlib.util
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import checks_common as rc  # noqa: E402

HORIZON = 10
NORMS = ("rho09", "sig09", "nctc1")
OD = None


def load_od(repo):
    p = os.path.join(repo, "pipeline", "01_operator_divergence", "operator_divergence_both_directions.py")
    spec = importlib.util.spec_from_file_location("od_vendored", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, rc.sha256_of(p)


def exact_ec(X, SC, lr=1.0, lg=1.0, lag=1):
    """Exact GraphNet minimizer, as nctsens.connectivity.graphnet_effective_connectivity."""
    N = X.shape[0]
    Xt, Yt = X[:, :-lag], X[:, lag:]
    Reg = lr * np.eye(N) + lg * OD.graph_laplacian(SC, normalised=True)
    return np.linalg.solve(Xt @ Xt.T + Reg, Xt @ Yt.T).T


def rho(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def normalise(A, how):
    if how == "rho09":
        return OD.normalise_matrix(A, target_rho=0.9)
    if how == "sig09":
        return A * (0.9 / np.linalg.norm(A, 2))
    if how == "nctc1":
        return A / (rho(A) + 1.0)
    raise ValueError(how)


def driver(An):
    return np.diag(solve_discrete_lyapunov(An.T, np.eye(len(An))))


def top5(s):
    return set(np.argsort(-s)[:5])


def init(repo):
    global OD
    OD, _ = load_od(repo)


def one(job):
    sid, ts_path, sc_path = job
    t0 = time.time()
    try:
        X_raw = np.load(ts_path)
        SC = OD.load_connectome(sc_path)
        n_sc = SC.shape[0]
        X_in = X_raw.T if X_raw.shape[1] == n_sc else (X_raw if X_raw.shape[0] == n_sc else None)
        if X_in is None:
            raise ValueError(f"timeseries {X_raw.shape} has no axis of {n_sc} regions")
        d = OD.from_arrays(X=X_in, SC=SC, subject_id=sid, validate=True)
        X, SC, N, T = d["X"], d["SC"], d["N"], d["T"]
        EC = exact_ec(X, SC)
        FC = OD.functional_connectivity(X)
        B = np.eye(N)
        x_q, x_h = OD.define_states(X)
        r = dict(subject_id=sid, N=N, T=T, raw_rho_ec=rho(EC), raw_sigma_ec=float(np.linalg.norm(EC, 2)),
                 raw_rho_fc=rho(FC))
        drv = {}
        for nm in NORMS:
            A, F = normalise(EC, nm), normalise(FC, nm)
            r[f"rho_ec_{nm}"], r[f"rho_fc_{nm}"] = rho(A), rho(F)
            for dn, (x0, x1) in (("q2h", (x_q, x_h)), ("h2q", (x_h, x_q))):
                ee = float(OD.minimum_energy(A, B, x0, x1, T=HORIZON)[0])
                ef = float(OD.minimum_energy(F, B, x0, x1, T=HORIZON)[0])
                r[f"E_ec_{dn}_{nm}"], r[f"E_fc_{dn}_{nm}"] = ee, ef
                r[f"ratio_{dn}_{nm}"] = ef / (ee + 1e-12)
            drv[nm] = driver(A)
        for nm in NORMS[1:]:
            r[f"drv_spearman_{nm}"] = float(spearmanr(drv[nm], drv["rho09"])[0])
            a, b = top5(drv[nm]), top5(drv["rho09"])
            r[f"drv_jac5_{nm}"] = len(a & b) / len(a | b)
        r["seconds"] = round(time.time() - t0, 1)
        r["error"] = ""
        return r
    except Exception as ex:
        return dict(subject_id=sid, error=f"{type(ex).__name__}: {str(ex)[:160]}")


PAPER = {"HCP": ("h2q", 3.07, "q2h", 3.84), "ADNI-400": ("h2q", 9.09, "q2h", 13.48),
         "ADNI-450": ("h2q", 7.97, "q2h", 12.38), "epilepsy": ("h2q", 6.01, "q2h", 5.99)}


def summarise(cohort, df):
    ok = df[df.error.fillna("") == ""]
    L = [f"== {cohort}: {len(ok)} subjects (errors {len(df) - len(ok)})"]
    if cohort in PAPER:
        d1, v1, d2, v2 = PAPER[cohort]
        L.append(f"GATE rho09 median FC/EC: {d1} {ok[f'ratio_{d1}_rho09'].median():.2f} (paper {v1}), "
                 f"{d2} {ok[f'ratio_{d2}_rho09'].median():.2f} (paper {v2})")
    L.append("median FC/EC ratio [IQR], share of subjects > 1, by normalisation:")
    for nm in NORMS:
        for dn in ("q2h", "h2q"):
            x = ok[f"ratio_{dn}_{nm}"]
            L.append(f"  {nm} {dn}: {x.median():8.2f} [{x.quantile(.25):.2f}-{x.quantile(.75):.2f}]  >1 in {(x > 1).mean():.0%}")
    L.append("median spectral radius after normalisation (EC / FC):")
    for nm in NORMS:
        L.append(f"  {nm}: {ok[f'rho_ec_{nm}'].median():.3f} / {ok[f'rho_fc_{nm}'].median():.3f}")
    L.append(f"raw EC: median rho {ok.raw_rho_ec.median():.3f}, sigma_max {ok.raw_sigma_ec.median():.3f}, "
             f"sigma/rho {(ok.raw_sigma_ec / ok.raw_rho_ec).median():.2f}; raw FC rho {ok.raw_rho_fc.median():.2f}")
    L.append("driver ranking vs rho09: median Spearman [min], median top-5 Jaccard:")
    for nm in NORMS[1:]:
        s, j = ok[f"drv_spearman_{nm}"], ok[f"drv_jac5_{nm}"]
        L.append(f"  {nm}: {s.median():.3f} [{s.min():.3f}]  {j.median():.3f}")
    # does the cohort-level conclusion (FC/EC > 1) depend on the normalisation?
    L.append("rank agreement of subjects' FC/EC (h2q) across normalisations: Spearman rho09 vs sig09 "
             f"{spearmanr(ok.ratio_h2q_rho09, ok.ratio_h2q_sig09)[0]:.3f}, rho09 vs nctc1 "
             f"{spearmanr(ok.ratio_h2q_rho09, ok.ratio_h2q_nctc1)[0]:.3f}")
    L.append(f"seconds per subject median {ok.seconds.median():.1f}")
    return "\n".join(L)


def main():
    global OD
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--repo", required=True, help="this repository (root)")
    ap.add_argument("--ts-dir", required=True); ap.add_argument("--ts-suffix", required=True)
    ap.add_argument("--sc-dir"); ap.add_argument("--sc-suffix"); ap.add_argument("--sc-file")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-workers", type=int, default=78)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    OD, od_sha = load_od(a.repo)
    prov = rc.provenance(__file__, a) | dict(od_script_sha256=od_sha)
    json.dump(prov, open(os.path.join(a.out_dir, f"e3_{a.cohort}_provenance.json"), "w"), indent=1)
    subs, _, _ = rc.discover_subjects(a.ts_dir, a.ts_suffix, a.sc_dir, a.sc_suffix, a.sc_file)
    jobs = [(s, *subs[s]) for s in subs][: a.limit or None]
    out = os.path.join(a.out_dir, f"e3_{a.cohort}_subjects.csv")
    print(f"{a.cohort}: {len(jobs)} subjects, {a.n_workers} workers", flush=True)
    rows, t0 = [], time.time()
    with Pool(min(a.n_workers, len(jobs)), initializer=init, initargs=(a.repo,)) as pool:
        for i, r in enumerate(pool.imap_unordered(one, jobs), 1):
            rows.append(r)
            if i % 20 == 0 or i == len(jobs):
                pd.DataFrame(rows).to_csv(out, index=False)
                print(f"  {i}/{len(jobs)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    txt = summarise(a.cohort, df) + f"\nprovenance: {json.dumps(prov, default=str)}\n"
    open(os.path.join(a.out_dir, f"e3_{a.cohort}_summary.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
