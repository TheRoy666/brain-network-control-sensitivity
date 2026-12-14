#!/usr/bin/env python3
"""
signal_scaling_comparison.py -- how the originally submitted analysis, the
exact estimator and standardization each change the operator-divergence and
clinical numbers (Supplementary Section S10). Deposited summary:
results/06_model_checks/signal_scaling_comparison.csv.

Arms (one cohort per call), each running this repository's own pipelines:
  original     the timeseries as extracted and the iterative solver: the
               originally submitted analysis. --repo must be a checkout of
               commit 475c38c, whose pipelines carry that solver; the arm must
               reproduce that commit's deposited results (the gate).
  exact_raw    the timeseries as extracted, exact GraphNet minimizer
  exact_z      each region standardized over its whole series (ddof = 1),
               exact minimizer: the rule used in the article
  exact_demean (epilepsy only) each region demeaned, not scaled: separates
               the offset from the amplitude effect

Per arm the script stages the inputs (links or transformed copies, listed
subjects only); runs pipeline/01_operator_divergence/
operator_divergence_both_directions.py --extensions (the estimator call is
swapped by a source transform asserted to occur once, for exact arms); for
epilepsy runs run_unam_nctn_batch.py, tle_lateralization_test.py and
energy_barrier_analysis.py; and estimates every subject's operator, recording
its raw spectral radius, the cosine of the two states, and in/out strength
(manjunatha_hub_asymmetry_check.py) for all subjects.

Usage (one cohort per call):
  python3 signal_scaling_comparison.py --cohort HCP --repo <checkout of 475c38c> \
     --ts-dir <timeseries as extracted> --ts-suffix _native_timeseries.npy \
     --sc-dir <connectomes> --sc-suffix _SC_SIFT2_410.csv \
     --subjects-csv <subject list> --out-dir <out> --n-workers 8

Outputs (--out-dir): <arm>/ (outputs with subject identifiers, staged inputs,
operators: keep with the data) and, identifier-free, estd_<cohort>_numbers.csv
and estd_<cohort>.log.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import datetime as dt
import hashlib
import io
import json
import re
import subprocess
import sys
import textwrap
import tokenize
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

DIRS = "pipeline/01_operator_divergence/operator_divergence_both_directions.py"
BATCH = "pipeline/01_operator_divergence/run_unam_nctn_batch.py"
LAT = "pipeline/05_clinical/tle_lateralization_test.py"
BARRIER = "pipeline/05_clinical/energy_barrier_analysis.py"
INOUT = "pipeline/01_operator_divergence/manjunatha_hub_asymmetry_check.py"
CALL = "EC = graphnet_effective_connectivity(X, SC, lambda_ridge=1.0, lambda_graph=1.0)"
EXACT_SRC = '''
def _graphnet_exact(X, SC, lambda_ridge=1.0, lambda_graph=1.0, max_iter=3000, tol=1e-6, lag=1):
    """Exact minimizer of ||X+ - A X||^2 + lr||A||^2 + lg tr(A L A^T)."""
    import numpy as _np
    X = _np.asarray(X, dtype=float)
    N = X.shape[0]
    Xt, Yt = X[:, :-lag], X[:, lag:]
    Reg = lambda_ridge * _np.eye(N) + lambda_graph * graph_laplacian(SC, normalised=True)
    return _np.linalg.solve(Xt @ Xt.T + Reg, Xt @ Yt.T).T
'''
RUNNER = '''
import sys, runpy
repo_src, mode, script = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, repo_src)
import numpy as np
import nctsens.connectivity as C
if mode != "original":
    graph_laplacian = C.graph_laplacian
{exact}
    orig = C.graphnet_effective_connectivity
    for m in list(sys.modules.values()):
        if m is not None and getattr(m, "__name__", "").startswith("nctsens"):
            for k, v in list(vars(m).items()):
                if v is orig:
                    setattr(m, k, _graphnet_exact)
    C.graphnet_effective_connectivity = _graphnet_exact
sys.argv = [script] + sys.argv[4:]
runpy.run_path(script, run_name="__main__")
'''
DEP_NAME = {"HCP": "HCP", "ADNI-400": "ADNI-400", "ADNI-450": "ADNI-450", "epilepsy": "epilepsy"}


class Log:
    def __init__(self, path):
        self.fh = open(path, "a", buffering=1)

    def __call__(self, msg):
        line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")


def codeprint(path):
    src = open(path, encoding="utf-8").read().replace("\r\n", "\n").replace("\r", "\n")
    src = "\n".join(l.rstrip() for l in src.split("\n")) + "\n"
    parts = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        n = tokenize.tok_name[tok.type]
        if n in {"COMMENT", "NL", "ENCODING", "ENDMARKER"}:
            continue
        parts.append(f"{n}:{'' if n in ('INDENT', 'DEDENT', 'NEWLINE') else tok.string}")
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


def run(cmd, out_path, log, env):
    log("RUN " + " ".join(cmd))
    with open(out_path, "w") as fh:
        p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    tail = [re.sub(r"sub-[0-9A-Za-z]+|\b\d{6}\b", "<id>", t)
            for t in open(out_path).read().strip().splitlines()[-8:]]
    log(f"  exit {p.returncode}; tail of {os.path.basename(out_path)}:\n    " + "\n    ".join(tail))
    return p.returncode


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


def transform(X, arm, n_regions):
    """Per-region transform along time; X keeps its stored orientation
    (the region axis is the one of length n_regions)."""
    if arm in ("original", "exact_raw"):
        return X
    t_ax = 0 if X.shape[1] == n_regions else 1
    if X.shape[1 - t_ax] != n_regions:
        raise ValueError(f"timeseries {X.shape} has no axis of {n_regions} regions")
    mu = X.mean(axis=t_ax, keepdims=True)
    if arm == "exact_demean":
        return X - mu
    sd = X.std(axis=t_ax, ddof=1, keepdims=True)
    return (X - mu) / np.where(sd > 0, sd, 1.0)


def subject_operator(job):
    """Operator for in/out, states cosine, raw rho, amplitude coupling."""
    sid, ts_path, raw_path, sc_path, arm, repo, ec_out = job
    sys.path.insert(0, os.path.join(repo, "src"))
    from nctsens import connectivity as C, loader as Ld
    try:
        SC = Ld.load_connectome(sc_path)
        X = np.load(ts_path)
        X = X.T if X.shape[1] == SC.shape[0] else X
        Xr = np.load(raw_path)
        Xr = Xr.T if Xr.shape[1] == SC.shape[0] else Xr
        if arm == "original":
            A = C.graphnet_effective_connectivity(X, SC, lambda_ridge=1.0, lambda_graph=1.0)
        else:
            Xt, Yt = X[:, :-1], X[:, 1:]
            Reg = np.eye(len(X)) + C.graph_laplacian(SC, normalised=True)
            A = np.linalg.solve(Xt @ Xt.T + Reg, Xt @ Yt.T).T
        np.save(os.path.join(ec_out, f"{sid}_EC.npy"), A)
        Aa = np.abs(A); np.fill_diagonal(Aa, 0)
        ins, outs = Aa.sum(1), Aa.sum(0)
        q, h = define_states(X)
        return dict(subject_id=sid, raw_rho=float(np.max(np.abs(np.linalg.eigvals(A)))),
                    cos_states=float(q @ h),
                    inout_rho=float(stats.spearmanr(outs, ins)[0]),
                    outminusin_vs_logsd=float(stats.spearmanr(outs - ins, np.log(Xr.std(1) + 1e-300))[0]),
                    error="")
    except Exception as e:
        return dict(subject_id=sid, error=f"{type(e).__name__}: {e}"[:200])


def numbers(dirs, ops=None, clin=None):
    v = {}
    d = dirs[dirs.error.fillna("") == ""] if "error" in dirs else dirs
    v["n subjects (directions)"] = len(d)
    v["FC/EC median, h->q"] = d.ratio_h2q.median()
    v["FC/EC median, q->h"] = d.ratio_q2h.median()
    v["FC/EC h->q, min"] = d.ratio_h2q.min()
    v["FC/EC h->q, max"] = d.ratio_h2q.max()
    v["FC/EC > 1, fraction (h->q)"] = (d.ratio_h2q > 1).mean()
    v["FC/EC > 1, fraction (q->h)"] = (d.ratio_q2h > 1).mean()
    v["EC energy h->q / q->h, median"] = (d.E_ec_h2q / d.E_ec_q2h).median()
    v["EC energy h->q, median"] = d.E_ec_h2q.median()
    v["FC energy h->q, median"] = d.E_fc_h2q.median()
    if "sym_over_ec_h2q_r090" in d:
        v["symmetrized/EC, median at 0.9"] = d.sym_over_ec_h2q_r090.median()
        v["symmetrized/EC > 1, fraction"] = (d.sym_over_ec_h2q_r090 > 1).mean()
        v["share of log FC/EC reproduced by symmetrization, %"] = \
            100 * np.median(np.log(d.sym_over_ec_h2q_r090) / np.log(d.fc_over_ec_h2q_r090))
        v["fixed-scale symmetric part, median spectral radius"] = d.rho_symfixed_r090.median()
        v["fixed-scale symmetrization raises energy, fraction"] = (d.symfixed_over_ec_h2q_r090 > 1).mean()
        v["fixed-scale symmetric part unstable, fraction"] = (d.rho_symfixed_r090 > 1).mean()
        v["FC/EC h->q median at radius 0.80"] = d.fc_over_ec_h2q_r080.median()
        v["FC/EC h->q median at radius 0.95"] = d.fc_over_ec_h2q_r095.median()
        v["growth 0.80 -> 0.95"] = d.fc_over_ec_h2q_r095.median() / d.fc_over_ec_h2q_r080.median()
        v["every ratio > 1 at 0.80 and 0.95, fraction"] = np.mean(
            [(d[f"fc_over_ec_{x}_r{r}"] > 1).mean() for r in ("080", "095") for x in ("h2q", "q2h")])
    if ops is not None:
        o = ops[ops.error.fillna("") == ""]
        v["n subjects (operators)"] = len(o)
        v["raw spectral radius, median"] = o.raw_rho.median()
        v["raw spectral radius > 0.999, fraction"] = (o.raw_rho > 0.999).mean()
        v["cosine of the two states, median"] = o.cos_states.median()
        v["in/out strength Spearman, median"] = o.inout_rho.median()
        v["in/out strength Spearman < 0, fraction"] = (o.inout_rho < 0).mean()
        v["out-minus-in vs log raw regional SD, Spearman median"] = o.outminusin_vs_logsd.median()
    if clin is not None:
        res, comp, summ, cls, bar = clin
        pr = summ.set_index("test").loc["primary_MTL_classification"]
        v["lateralization: correct"] = float(pr.correct)
        v["lateralization: patients"] = float(pr.n)
        v["lateralization: accuracy %"] = 100 * float(pr.accuracy)
        v["lateralization: binomial p"] = float(pr.p_value)
        for g in ("F", "M"):
            s_ = cls[cls.gender == g]
            v[f"lateralization stratum {g}: accuracy %"] = 100 * s_.correct.mean()
            v[f"lateralization stratum {g}: binomial p"] = stats.binomtest(int(s_.correct.sum()), len(s_), 0.5).pvalue
        v["Kruskal-Wallis p over six metrics, lowest"] = comp.p_value.min()
        v["Kruskal-Wallis p over six metrics, highest"] = comp.p_value.max()
        v["sex vs EC asymmetry, Mann-Whitney p"] = stats.mannwhitneyu(
            res[res.gender == "F"].ec_asymmetry, res[res.gender == "M"].ec_asymmetry).pvalue
        v["energy barrier p, lowest"] = bar.p_value.min()
        v["energy barrier p, highest"] = bar.p_value.max()
        v["EC energy rest->demand (batch), median"] = res.E_rest_to_demand.median()
        v["teleport ratio (batch), median"] = res.teleport_ratio.median()
        v["raw rho (batch), median"] = res.raw_rho.median()
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True, choices=list(DEP_NAME))
    ap.add_argument("--repo", required=True)
    ap.add_argument("--commit", default="475c38c")
    ap.add_argument("--ts-dir", required=True)
    ap.add_argument("--ts-suffix", required=True)
    ap.add_argument("--sc-dir"); ap.add_argument("--sc-suffix"); ap.add_argument("--sc-file")
    ap.add_argument("--subjects-csv")
    ap.add_argument("--meta", help="epilepsy participants.tsv")
    ap.add_argument("--arms", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-workers", type=int, default=78)
    a = ap.parse_args()
    arms = a.arms.split(",") if a.arms else (["original", "exact_raw", "exact_z"] +
                                             (["exact_demean"] if a.cohort == "epilepsy" else []))
    os.makedirs(a.out_dir, exist_ok=True)
    log = Log(os.path.join(a.out_dir, f"estd_{a.cohort}.log"))
    head = subprocess.run(["git", "-C", a.repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", a.repo, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    log(f"START estd cohort={a.cohort} arms={arms}; script codeprint {codeprint(__file__)}; repo {head} "
        f"(expected {a.commit}), modified: {dirty or 'none'}; python {sys.executable} numpy {np.__version__} "
        f"pandas {pd.__version__}; args {json.dumps(vars(a))}")
    if not head.startswith(a.commit) or dirty:
        raise SystemExit("STOP: repo is not the pinned, unmodified commit")
    R = lambda p: os.path.join(a.repo, p)

    files = sorted(f for f in os.listdir(a.ts_dir) if f.endswith(a.ts_suffix))
    if a.subjects_csv:
        d = pd.read_csv(a.subjects_csv, sep="\t" if a.subjects_csv.endswith(".tsv") else ",", dtype=str)
        col = "subject_id" if "subject_id" in d else "participant_id"
        want = {s.replace("sub-", "", 1) for s in d[col].dropna()}
        files = [f for f in files if f[:-len(a.ts_suffix)].replace("sub-", "", 1) in want]
        if len(files) != len(want):
            raise SystemExit(f"STOP: {len(want)} listed subjects, {len(files)} timeseries found")
    sids = [f[:-len(a.ts_suffix)] for f in files]
    sc_of = (lambda sid: a.sc_file) if a.sc_file else (lambda sid: os.path.join(a.sc_dir, sid + a.sc_suffix))
    sys.path.insert(0, os.path.join(a.repo, "src"))
    from nctsens import loader as _Ld
    n_regions = _Ld.load_connectome(sc_of(sids[0])).shape[0]
    log(f"{len(sids)} subjects, {n_regions} regions")

    env = dict(os.environ, PYTHONPATH=os.path.join(a.repo, "src"))
    table = {}
    dep01 = R(f"results/01_operator_divergence/directions_ext2_{DEP_NAME[a.cohort]}.csv")
    clin_dep = None
    if a.cohort == "epilepsy":
        c5 = lambda f: pd.read_csv(R(f"results/05_clinical/{f}"))
        clin_dep = (c5("unam_results.csv"), c5("unam_group_comparison.csv"), c5("unam_lateralization_summary.csv"),
                    c5("unam_lateralization_classification.csv"), c5("unam_energy_barrier_healthy_vs_tle.csv"))
    table["deposited"] = numbers(pd.read_csv(dep01), None, clin_dep)

    for arm in arms:
        od = os.path.join(a.out_dir, arm); stage = os.path.join(od, "inputs"); ecd = os.path.join(od, "operators")
        for p_ in (od, stage, ecd):
            os.makedirs(p_, exist_ok=True)
        for f in files:      # 1. staged inputs, listed subjects only
            dst = os.path.join(stage, f)
            if os.path.lexists(dst):
                os.remove(dst)
            if arm in ("original", "exact_raw"):
                os.symlink(os.path.join(a.ts_dir, f), dst)
            else:
                np.save(dst, transform(np.load(os.path.join(a.ts_dir, f)).astype(float), arm, n_regions))
        # 2. directions
        src = open(R(DIRS)).read()
        if arm != "original":
            assert src.count(CALL) == 1
            src = src.replace(CALL, "EC = _graphnet_exact(X, SC, lambda_ridge=1.0, lambda_graph=1.0)")
            src = src.replace("\ndef one(job):", "\n" + EXACT_SRC + "\n\ndef one(job):", 1)
        dscript = os.path.join(od, f"directions__{arm}.py"); open(dscript, "w").write(src)
        sc_args = ["--sc-file", a.sc_file] if a.sc_file else ["--sc-dir", a.sc_dir, "--sc-suffix", a.sc_suffix]
        dout = os.path.join(od, "directions.csv")
        if os.path.exists(dout):
            os.remove(dout)                       # never resume across code versions
        run([sys.executable, dscript, "--ts-dir", stage, "--ts-suffix", a.ts_suffix, *sc_args,
             "--cohort", f"{a.cohort}[{arm}]", "--out", dout, "--extensions",
             "--n-workers", str(a.n_workers)], os.path.join(od, "directions.out"), log, env)
        # 3. epilepsy clinical chain
        clin = None
        if a.cohort == "epilepsy":
            runner = os.path.join(od, "_runner.py")
            open(runner, "w").write(RUNNER.format(exact=textwrap.indent(EXACT_SRC, "    ")))
            run([sys.executable, runner, os.path.join(a.repo, "src"), arm, R(BATCH), "--sc-file", a.sc_file,
                 "--ts-dir", stage, "--meta", a.meta, "--out-dir", od], os.path.join(od, "batch.out"), log, env)
            run([sys.executable, R(LAT), "--results", os.path.join(od, "unam_results.csv"),
                 "--asymmetry", os.path.join(od, "unam_node_asymmetry.csv"), "--out-dir", od],
                os.path.join(od, "lateralization.out"), log, env)
            run([sys.executable, R(BARRIER), "--results", os.path.join(od, "unam_results.csv"), "--out-dir", od],
                os.path.join(od, "barrier.out"), log, env)
            rd = lambda f: pd.read_csv(os.path.join(od, f))
            clin = (rd("unam_results.csv"), rd("unam_group_comparison.csv"), rd("unam_lateralization_summary.csv"),
                    rd("unam_lateralization_classification.csv"), rd("unam_energy_barrier_healthy_vs_tle.csv"))
        # 4. operators, in/out for all subjects
        jobs = [(sid, os.path.join(stage, f), os.path.join(a.ts_dir, f), sc_of(sid), arm, a.repo, ecd)
                for sid, f in zip(sids, files)]
        with Pool(min(a.n_workers, len(jobs))) as pool:
            ops = pd.DataFrame(pool.map(subject_operator, jobs))
        ops.to_csv(os.path.join(od, "operators_summary.csv"), index=False)
        nerr = (ops.error.fillna("") != "").sum()
        log(f"{arm}: operators for {len(ops) - nerr} subjects, {nerr} errors")
        run([sys.executable, R(INOUT), "--ec-dir", ecd, "--top-k", "20", "--out", os.path.join(od, "inout_all.csv")],
            os.path.join(od, "inout.out"), log, env)
        table[arm] = numbers(pd.read_csv(dout), ops, clin)

    tab = pd.DataFrame(table)
    tab.index.name = "quantity"
    if "original" in tab:
        comp_rows = [q for q in tab.index if pd.notna(tab.loc[q, "deposited"])]
        same = np.isclose(tab.loc[comp_rows, "original"].astype(float),
                          tab.loc[comp_rows, "deposited"].astype(float), rtol=1e-6, atol=1e-12)
        tab["gate_original_equals_deposited"] = pd.Series(dict(zip(comp_rows, same)))
        bad = [q for q, s in zip(comp_rows, same) if not s]
        log("GATE: original arm reproduces every deposited number" if not bad else
            "GATE FAILED -- nothing below may be used until explained:\n    " + "\n    ".join(bad))
    tab.to_csv(os.path.join(a.out_dir, f"estd_{a.cohort}_numbers.csv"))
    log("NUMBERS\n" + tab.to_string(float_format=lambda x: f"{x:.4g}"))
    log("END")


if __name__ == "__main__":
    main()
