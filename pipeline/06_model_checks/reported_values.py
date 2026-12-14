#!/usr/bin/env python3
"""
reported_values.py — every number of the model checks (Supplementary
Sections S8 Normalization, S9, S10 and S11, Supplementary Tables S4 and S5,
and the fit-cost paragraph) recomputed from the deposited files in
results/06_model_checks/ and compared with the value printed in the paper.

    python3 pipeline/06_model_checks/reported_values.py [--results results]

Inputs, all written by the scripts in this folder:
  original_solver_convergence.csv     ar_order_and_residuals.py on the signals as
                                      originally scaled (solver of the original submission)
  ar_order_{cohort}.csv               ar_order_and_residuals.py on standardized signals
                                      (ADNI: as extracted, already standardized)
  penalty_cv_summary.txt              penalty_cross_validation.py
  penalty_bootstrap_summary.txt       bootstrap of Section 2.4 at the cross-validated settings
  operator_normalizations_summary.txt operator_normalizations.py
  fit_cost_summary.txt                fit_cost.py
  signal_scaling_comparison.csv       signal_scaling_comparison.py
"""
import argparse
import io
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from reported import Report  # noqa: E402

N = {"HCP": 238, "ADNI-400": 49, "ADNI-450": 49, "epilepsy": 62}


def cv_blocks(txt):
    """Split penalty_cv_summary.txt into one block per cohort."""
    out = {}
    for m in re.finditer(r"^E2 (\S+): .*?(?=^E2 |\Z)", txt, flags=re.S | re.M):
        out[m.group(1)] = m.group(0)
    return out


def boot_blocks(txt):
    out = {}
    for m in re.finditer(r"^== (\S+): \d+ subjects.*?\n(.*?)(?=^== |^AUC|\Z)", txt, flags=re.S | re.M):
        rows, lr = {}, None
        for line in m.group(2).splitlines()[2:]:
            f = line.split()
            if len(f) == 5:
                lr = float(f[0]); f = f[1:]
            if len(f) == 4:
                rows[(lr, float(f[0]))] = tuple(float(x) for x in f[1:])
        out[m.group(1)] = rows
    return out


def norm_block(txt, cohort):
    b = txt[txt.index(f"== {cohort}:"):]
    return b[: b.index("seconds per subject")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    R = lambda p: os.path.join(a.results, "06_model_checks", p)
    rep = Report("06 Model checks")

    # ------------------------------------------------------------------ S9
    rep.section("S9 Solver of the original submission against the exact minimizer")
    oc = pd.read_csv(R("original_solver_convergence.csv")).set_index(["cohort", "statistic"])
    g = lambda c, s, col="median": float(oc.loc[(c, s), col])
    for c in ("HCP", "epilepsy"):
        rep.check(f"{c}: stopped after its first iteration in every participant (max iterations)",
                  g(c, "fista_iters", "max"), 1, digits=0)
    for c in ("ADNI-400", "ADNI-450"):
        rep.check(f"{c}: reached the 3000-iteration cap in every participant (min iterations)",
                  g(c, "fista_iters", "min"), 3000, digits=0)
    rep.check("HCP: median relative distance from the exact minimizer", g("HCP", "fista_rel_diff_to_exact"), "5.8e-07", kind="sci")
    rep.check("ADNI-400: same", g("ADNI-400", "fista_rel_diff_to_exact"), "3.1e-04", kind="sci")
    rep.check("ADNI-450: same", g("ADNI-450", "fista_rel_diff_to_exact"), "3.5e-04", kind="sci")
    rep.check("ADNI: largest distance", max(g("ADNI-400", "fista_rel_diff_to_exact", "max"),
                                            g("ADNI-450", "fista_rel_diff_to_exact", "max")), "3.8e-03", kind="sci")
    rep.check("epilepsy: median distance", g("epilepsy", "fista_rel_diff_to_exact"), 0.18)
    rep.check("epilepsy: largest distance", g("epilepsy", "fista_rel_diff_to_exact", "max"), 0.23)
    ar = {c: pd.read_csv(R(f"ar_order_{c}.csv")).set_index("statistic") for c in N}
    for c, it, d in (("HCP", 224, "2e-05"), ("epilepsy", 2304, "5e-05")):
        rep.check(f"{c}, standardized signals: median iterations to convergence", ar[c].loc["fista_iters", "median"], it, digits=0)
        rep.check(f"{c}, standardized signals: median distance from the exact minimizer",
                  ar[c].loc["fista_rel_diff_to_exact", "median"], d, kind="sci")
    for c in N:
        rep.check(f"{c}: exact and iterative operators share the spectral radius (|difference| < 1e-5)",
                  abs(ar[c].loc["raw_rho", "median"] - ar[c].loc["raw_rho_closed_form", "median"]) < 1e-5, True)

    # ------------------------------------------------------------ fit cost
    rep.section("Fit cost (Supplementary Section S9), one processor thread")
    ft = open(R("fit_cost_summary.txt")).read()
    tab = pd.read_csv(io.StringIO("\n".join(ft.splitlines()[2:8])), sep=r"\s+", header=None,
                      names=["case", "N", "T", "exact", "fista", "rel", "energy", "lyap"])
    for T, v in ((197, 0.024), (1200, 0.031), (4800, 0.068)):
        rep.check(f"HCP, 410 regions, {T} timepoints: exact fit, s", tab[(tab.case == "HCP") & (tab["T"] == T)].exact.iloc[0], v)
    rep.check("ADNI-400 exact fit, s", tab[tab.case == "ADNI-400"].exact.iloc[0], 0.020)
    rep.check("ADNI-450 exact fit, s", tab[tab.case == "ADNI-450"].exact.iloc[0], 0.026)
    rep.check("epilepsy exact fit, s", tab[tab.case == "epilepsy"].exact.iloc[0], 0.0004)
    big = tab[tab.N >= 400]
    rep.check("iterative solver at 400-450 regions, fastest, s", big.fista.min(), 8, digits=0)
    rep.check("iterative solver at 400-450 regions, slowest, s", big.fista.max(), 26, digits=0)
    rep.check("iterative solver at 68 regions, s", tab[tab.case == "epilepsy"].fista.iloc[0], 0.23)
    rep.check("minimum-energy evaluation at 400-450 regions, fastest, s", big.energy.min(), 0.17)
    rep.check("minimum-energy evaluation, slowest, s", big.energy.max(), 0.24)
    rep.check("Lyapunov solution, fastest, s", big.lyap.min(), 0.17)
    rep.check("Lyapunov solution, slowest, s", big.lyap.max(), 0.22)

    # ------------------------------------------------------------- S10
    rep.section("S10 Regional signal scaling (original submission -> exact estimator)")
    sc = pd.read_csv(R("signal_scaling_comparison.csv")).set_index(["cohort", "quantity"])
    s = lambda c, q, arm: float(sc.loc[(c, q), arm])
    O, U, Z, D = "original_submission", "exact_estimator_unstandardized", "exact_estimator_standardized", "exact_estimator_demeaned_only"
    rep.check("epilepsy raw spectral radius, original (every operator > 0.999)", s("epilepsy", "raw spectral radius > 0.999, fraction", O), 1.0)
    rep.check("epilepsy raw spectral radius, median, original", s("epilepsy", "raw spectral radius, median", O), 1.000)
    rep.check("epilepsy raw spectral radius, median, standardized", s("epilepsy", "raw spectral radius, median", Z), 0.985)
    rep.check("epilepsy cosine of the two states, original", s("epilepsy", "cosine of the two states, median", O), 1.000)
    rep.check("epilepsy cosine of the two states, standardized", s("epilepsy", "cosine of the two states, median", Z), -0.63)
    q = "FC/EC median, h->q"
    rep.check("epilepsy FC/EC, original", s("epilepsy", q, O), 65.4)
    rep.check("epilepsy FC/EC, demeaned only", s("epilepsy", q, D), 7.3)
    rep.check("epilepsy FC/EC, standardized", s("epilepsy", q, Z), 6.01)
    q = "symmetrized/EC, median at 0.9"
    rep.check("epilepsy symmetrized/EC, original", s("epilepsy", q, O), 142)
    rep.check("epilepsy symmetrized/EC, standardized", s("epilepsy", q, Z), 5.7)
    q = "share of log FC/EC reproduced by symmetrization, %"
    rep.check("epilepsy share of the divergence reproduced, original, %", s("epilepsy", q, O), 120)
    rep.check("epilepsy share, standardized, %", s("epilepsy", q, Z), 98)
    rep.check("epilepsy FC/EC growth from radius 0.80 to 0.95, standardized", s("epilepsy", "growth 0.80 -> 0.95", Z), 1.45)
    rep.check("epilepsy FC/EC growth, original (about fivefold)", s("epilepsy", "growth 0.80 -> 0.95", O), 5, digits=0)
    hq = [("FC/EC median, h->q", 3.22, 3.07), ("FC/EC median, q->h", 4.45, 3.84),
          ("symmetrized/EC, median at 0.9", 2.56, 2.37),
          ("FC/EC h->q median at radius 0.80", 2.66, 2.50), ("FC/EC h->q median at radius 0.95", 3.47, 3.33)]
    for qq, before, after in hq:
        rep.check(f"HCP {qq}, not standardized", s("HCP", qq, U), before)
        rep.check(f"HCP {qq}, standardized", s("HCP", qq, Z), after)
    worst = max(abs(s("HCP", qq, Z) / s("HCP", qq, U) - 1) for qq, _, _ in hq)
    rep.check("HCP: largest change of a control-energy ratio with standardization, %", 100 * worst, 14, kind="range", lo=0, hi=14.5)
    for c in ("ADNI-400", "ADNI-450"):
        rep.check(f"{c}: FC/EC unchanged by standardization (already standardized at extraction)",
                  s(c, "FC/EC median, h->q", U) == s(c, "FC/EC median, h->q", Z), True)
    rep.server_only([
        ("HCP 90th/10th percentile regional SD 2.2; epilepsy regional mean / SD 165",
         "signal_scale_diagnostic.py on the source timeseries"),
        ("HCP driver vs receiver without standardization, rho -0.52, top-five overlap 0",
         "pipeline/02_ec_uncertainty/reported_values.py at commit 475c38c (original results)"),
    ])

    # ------------------------------------------------------------ S11 / Table S5
    rep.section("S11 / Supplementary Table S5 Model order and residuals (first order at the setting used)")
    t5 = {"HCP": dict(cv=(0.717, 0.806, 0.932), better=(0, 0), r1=(0.454, 0.017, 0.010), x1=(0.099, 0.008, 0.012), lb=(62, 24)),
          "ADNI-400": dict(cv=(5.74, 3.06, 1.82), better=(48, 48), r1=(0.141, 0.069, 0.048), x1=(0.086, 0.065, 0.057), lb=(30, 84)),
          "ADNI-450": dict(cv=(6.71, 3.17, 1.79), better=(48, 49), r1=(0.128, 0.069, 0.048), x1=(0.083, 0.065, 0.057), lb=(32, 86)),
          "epilepsy": dict(cv=(0.364, 0.446, 0.503), better=(0, 0), r1=(0.765, 0.056, 0.048), x1=(0.338, 0.053, 0.057), lb=(2.2, 0))}
    for c, v in t5.items():
        m = ar[c]["median"]
        for k, p in enumerate((1, 2, 3)):
            rep.check(f"{c} held-out error, AR({p})", m[f"cv_nmse_ar{p}"], v["cv"][k], digits=3 if v["cv"][k] < 1 else 2)
        for k, p in enumerate((2, 3)):
            rep.check(f"{c} participants in whom AR({p}) predicts better than AR(1)",
                      round(m[f"frac_subjects_ar{p}_better_cv"] * N[c]), v["better"][k], digits=0)
        for k, key in enumerate(("raw_r1_median_abs", "ar1_r1_median_abs", "null_median_abs_r")):
            rep.check(f"{c} lag-one autocorrelation: {('signal', 'AR(1) residual', 'white noise')[k]}", m[key], v["r1"][k])
        for k, key in enumerate(("raw_crosslag_mean_abs", "ar1_crosslag_mean_abs", "null_mean_abs_crosslag")):
            rep.check(f"{c} lag-one cross-correlation: {('signal', 'AR(1) residual', 'white noise')[k]}", m[key], v["x1"][k])
        for k, p in enumerate((1, 2)):
            rep.check(f"{c} regions rejecting whiteness (Ljung-Box lag 10, FDR), AR({p}), %",
                      100 * m[f"ar{p}_LB10_frac_fdr05"], v["lb"][k])
    hb = ar["HCP"]["median"]
    rep.check("HCP: BIC prefers AR(1) in every participant (238 of 238)",
              round((1 - max(hb["frac_subjects_bic_prefers_ar2"], hb["frac_subjects_bic_prefers_ar3"])) * 238), 238, digits=0)

    rep.section("S11 Penalty (blocked five-fold cross-validation, first order)")
    cv = cv_blocks(open(R("penalty_cv_summary.txt")).read())

    def ar1(c, pat):
        b = cv[c][: cv[c].index("AR(2) median")]
        return re.search(pat, b)

    exp = {"HCP": (0.717, 0.667, "1000", "1000"), "ADNI-400": (5.78, 0.954, "1000", "1000"),
           "ADNI-450": (6.89, 0.958, "1000", "1000"), "epilepsy": (0.357, 0.304, "10", "10")}
    for c, (used, best, lr, lg) in exp.items():
        m = ar1(c, r"best cell by cohort median: ridge (\S+), graph (\S+) -> ([\d.]+); paper's \(1, 1\): ([\d.]+)")
        rep.check(f"{c} held-out error at the setting used", float(m.group(4)), used)
        rep.check(f"{c} held-out error at the best setting", float(m.group(3)), best)
        rep.check(f"{c} best setting is ridge {lr}, graph {lg}", (m.group(1), m.group(2)) == (lr, lg), True)
    for c, v in (("ADNI-400", 1.08), ("ADNI-450", 1.11)):
        m = ar1(c, r"within the paper's 3x3 grid: best \(np.float64\(([\d.]+)\), np.float64\(([\d.]+)\)\) -> ([\d.]+)")
        rep.check(f"{c} best within the grid of Section 2.6 (at 100, 100)", float(m.group(3)), v)
        rep.check(f"{c} that cell is ridge 100, graph 100", (float(m.group(1)), float(m.group(2))) == (100.0, 100.0), True)
    m = ar1("epilepsy", r"per-subject best cell, counts: [^;]*; 10\.00\s+10\.0\s+(\d+)")
    rep.check("epilepsy participants whose best setting is (10, 10)", int(m.group(1)), 52, digits=0)
    for c, rho, jac in (("HCP", 0.963, 0.43), ("epilepsy", 0.677, 0.25), ("ADNI-400", 0.117, 0), ("ADNI-450", 0.102, 0)):
        m = re.search(r"At each subject's CV-best AR\(1\) cell: Spearman with \(1, 1\) median ([-\d.]+), top-five Jaccard median ([\d.]+)", cv[c])
        rep.check(f"{c} driver ranking at the best vs the setting used, median Spearman", float(m.group(1)), rho)
        rep.check(f"{c} same, top-five overlap", float(m.group(2)), jac)
    for c, frac, imp in (("epilepsy", 74, None), ("HCP", 30, None), ("ADNI-400", 14, None), ("ADNI-450", 20, None)):
        m = re.search(r"Tuned AR\(2\) minus tuned AR\(1\), best nMSE: median ([-+\d.]+); AR\(2\) better in ([\d.]+)%", cv[c])
        rep.check(f"{c} tuned AR(2) better than tuned AR(1), % of participants", float(m.group(2)), frac, digits=0)
        if c == "epilepsy":
            rep.check("epilepsy median improvement of tuned AR(2)", -float(m.group(1)), 0.005)
    for c, v in (("HCP", -0.90), ("ADNI-400", 0.19), ("ADNI-450", 0.30), ("epilepsy", -0.56)):
        m = re.search(r"real z-scored data ([-+\d.]+)", cv[c])
        rep.check(f"{c} in/out strength, real standardized data (cross-check with Section 2.1)", float(m.group(1)), v)

    rep.section("S11 Bootstrap at the cross-validated settings (50 resamples)")
    bt_txt = open(R("penalty_bootstrap_summary.txt")).read()
    bt = boot_blocks(bt_txt)
    for c, cell, v in (("HCP", (1000.0, 1000.0), 0.750), ("ADNI-400", (1000.0, 1000.0), 0.224),
                       ("ADNI-450", (1000.0, 1000.0), 0.224), ("epilepsy", (10.0, 10.0), 0.220)):
        rep.check(f"{c} median driver tau at the best setting", bt[c][cell][0], v)
    for c, v in (("HCP", 0.796), ("ADNI-400", 0.329), ("ADNI-450", 0.374), ("epilepsy", 0.405)):
        rep.check(f"{c} median driver tau at the setting used", bt[c][(1.0, 1.0)][0], v)
    for c, v in (("ADNI-400", 0.066), ("ADNI-450", 0.054)):
        rep.check(f"{c} top-five overlap at the best setting", bt[c][(1000.0, 1000.0)][1], v)
    aucs = [float(x) for x in re.findall(r"^AUC .*: ([\d.]+)$", bt_txt, flags=re.M)]
    rep.check("every HCP participant more stable than every ADNI participant, at every setting (lowest AUC)", min(aucs), 1.000)

    # ------------------------------------------------------- S8 / Table S4
    rep.section("S8 Normalization / Supplementary Table S4")
    nt = open(R("operator_normalizations_summary.txt")).read()
    t4 = {"HCP": dict(rho09=(3.07, 100), nctc1=(1.29, 97), sig09=(1.20, 92), rad=((0.48, 0.98), (0.43, 0.90)),
                      sr=2.10, drv=((0.986, 0.67), (0.985, 0.67))),
          "ADNI-400": dict(rho09=(9.09, 100), nctc1=(2.48, 100), sig09=(0.97, 45), rad=((0.48, 0.99), (0.08, 0.90)),
                           sr=10.98, drv=((0.812, 0.25), (0.699, 0.11))),
          "ADNI-450": dict(rho09=(7.97, 100), nctc1=(2.29, 100), sig09=(1.00, 51), rad=((0.48, 0.99), (0.09, 0.90)),
                           sr=9.70, drv=((0.858, 0.25), (0.768, 0.11))),
          "epilepsy": dict(rho09=(6.01, 100), nctc1=(1.79, 100), sig09=(0.97, 44), rad=((0.50, 0.96), (0.16, 0.90)),
                           sr=5.71, drv=((0.944, 0.43), (0.904, 0.43)))}
    for c, v in t4.items():
        b = norm_block(nt, c)
        for key in ("rho09", "nctc1", "sig09"):
            m = re.search(rf"{key} h2q:\s+([\d.]+) \[[^\]]*\]\s+>1 in (\d+)%", b)
            rep.check(f"{c} FC/EC ratio, {key}", float(m.group(1)), v[key][0])
            rep.check(f"{c} share of participants with FC/EC > 1, {key}, %", int(m.group(2)), v[key][1], digits=0)
        for k, key in enumerate(("nctc1", "sig09")):
            m = re.search(rf"  {key}: ([\d.]+) / ([\d.]+)\n", b)
            rep.check(f"{c} EC spectral radius after {key}", float(m.group(1)), v["rad"][k][0])
            rep.check(f"{c} FC spectral radius after {key}", float(m.group(2)), v["rad"][k][1])
            m = re.search(rf"  {key}: ([\d.]+) \[[\d.]+\]\s+([\d.]+)", b)
            rep.check(f"{c} driver ranking vs radius 0.9 under {key}, Spearman", float(m.group(1)), v["drv"][k][0])
            rep.check(f"{c} same, top-five overlap", float(m.group(2)), v["drv"][k][1])
        rep.check(f"{c} EC largest singular value over spectral radius", float(re.search(r"sigma/rho ([\d.]+)", b).group(1)), v["sr"])
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
