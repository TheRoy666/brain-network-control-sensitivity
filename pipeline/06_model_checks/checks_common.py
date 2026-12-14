"""
checks_common.py -- shared code for the model checks (Supplementary Sections
S9 to S11): subject discovery and loading, the GraphNet estimator in closed
form for AR(p), the iterative solver of the originally submitted analysis
(for the comparison in Section S9 only), residual autocorrelation,
Ljung-Box with Benjamini-Hochberg correction, and provenance.
Needs numpy, scipy and pandas; scikit-learn if installed (the iterative
solver's ridge starting point).

Import this AFTER capping BLAS threads (see the top of each script).
"""
import csv
import datetime as _dt
import hashlib
import json
import os
import platform
import socket
import sys

import numpy as np
from scipy.linalg import eigvals, solve_discrete_lyapunov  # noqa: F401
from scipy.stats import chi2

try:
    from sklearn.linear_model import Ridge as _Ridge
    HAVE_SKLEARN = True
except Exception:  # pragma: no cover
    HAVE_SKLEARN = False


# ----------------------------------------------------------------------------
# Data loading (behaviour of graphnet_sensitivity._load + loader.load_connectome
# + loader.from_arrays, which is what every originally submitted EC estimate went through)
# ----------------------------------------------------------------------------
def discover_subjects(ts_dir, ts_suffix, sc_dir=None, sc_suffix=None, sc_file=None):
    """Subject ID = file name minus suffix (as run_ec_bootstrap_batch.py)."""
    ts = {f[:-len(ts_suffix)]: os.path.join(ts_dir, f)
          for f in os.listdir(ts_dir) if f.endswith(ts_suffix)}
    if sc_file:
        return {s: (ts[s], sc_file) for s in sorted(ts)}, [], []
    sc = {f[:-len(sc_suffix)]: os.path.join(sc_dir, f)
          for f in os.listdir(sc_dir) if f.endswith(sc_suffix)}
    common = sorted(set(ts) & set(sc))
    return ({s: (ts[s], sc[s]) for s in common},
            sorted(set(ts) - set(sc)), sorted(set(sc) - set(ts)))


def read_subject_list(path):
    """Subject IDs from any CSV/TSV with a subject_id or participant_id
    column (every row counts, whatever its status column says)."""
    import pandas as pd
    sep = "\t" if path.lower().endswith(".tsv") else ","
    d = pd.read_csv(path, sep=sep, dtype=str)
    col = next((c for c in ("subject_id", "participant_id") if c in d), None)
    if col is None:
        raise SystemExit(f"STOP: {path} has no subject_id or participant_id column")
    return [str(x) for x in d[col].dropna()]


def restrict(subs, wanted):
    """Keep the subjects in `wanted`, matching with or without 'sub-'."""
    out, missing = {}, []
    for w in wanted:
        for cand in (w, f"sub-{w}", w.replace("sub-", "", 1)):
            if cand in subs:
                out[cand] = subs[cand]
                break
        else:
            missing.append(w)
    return out, missing


def find_ec_file(ec_dir, sid):
    """Saved point estimate {sid}_EC.npy, trying with and without 'sub-'."""
    if not ec_dir:
        return None
    for cand in (sid, f"sub-{sid}", sid.replace("sub-", "", 1)):
        p = os.path.join(ec_dir, f"{cand}_EC.npy")
        if os.path.exists(p):
            return p
    return None


def load_connectome(path):
    """VERBATIM behaviour of loader.load_connectome(normalise=False)."""
    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".npy":
        SC = np.load(path)
    elif suffix in (".csv", ".tsv", ".txt"):
        import pandas as pd
        SC = pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",",
                         header=None).values.astype(float)
    else:
        SC = np.loadtxt(path)
    if SC.ndim != 2 or SC.shape[0] != SC.shape[1]:
        raise ValueError(f"connectome not square: {SC.shape}")
    SC = (SC + SC.T) / 2.0
    np.fill_diagonal(SC, 0.0)
    return SC.astype(float)


def load_subject(ts_path, sc_path):
    """Returns X (N, T) and SC (N, N), oriented and validated as in the original analysis."""
    X_raw = np.load(ts_path)
    SC = load_connectome(sc_path)
    N = SC.shape[0]
    if X_raw.shape[0] == N:
        X = X_raw
    elif X_raw.shape[1] == N:
        X = X_raw.T
    else:
        raise ValueError(f"X {X_raw.shape} matches neither dim of SC {SC.shape}")
    X = np.asarray(X, dtype=float)
    if np.any(~np.isfinite(X)):
        raise ValueError("X contains NaN or inf")
    SC = (SC + SC.T) / 2.0
    np.fill_diagonal(SC, 0.0)
    return X, SC


# ----------------------------------------------------------------------------
# Estimator pieces shared with nctsens.connectivity
# ----------------------------------------------------------------------------
def graph_laplacian(SC, normalised=True):
    """VERBATIM."""
    SC = np.asarray(SC, dtype=float)
    SC = (SC + SC.T) / 2.0
    np.fill_diagonal(SC, 0.0)
    D = np.diag(SC.sum(axis=1))
    L = D - SC
    if normalised:
        d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(np.diag(D), 1e-12)))
        L = d_inv_sqrt @ L @ d_inv_sqrt
    return L


def ridge_effective_connectivity(X, alpha=1.0, lag=1):
    """VERBATIM when scikit-learn is present; otherwise the identical
    closed-form solution (differs only at floating-point level)."""
    X = np.asarray(X, dtype=float)
    N, T = X.shape
    X_past = X[:, :-lag].T
    X_future = X[:, lag:].T
    if HAVE_SKLEARN:
        EC = np.zeros((N, N))
        model = _Ridge(alpha=alpha, fit_intercept=False)
        for i in range(N):
            model.fit(X_past, X_future[:, i])
            EC[i, :] = model.coef_
        return EC
    G = X_past.T @ X_past + alpha * np.eye(N)
    return np.linalg.solve(G, X_past.T @ X_future).T


def graphnet_fista(X, SC, lambda_ridge=1.0, lambda_graph=1.0, max_iter=3000,
                   tol=1e-6, lag=1):
    """The iterative solver of the originally submitted analysis (fast
    iterative shrinkage-thresholding from the ridge solution, at most
    max_iter iterations, stopped when the relative change between iterates
    falls below tol), returned with its iteration count. Kept only for the
    comparison with the exact minimizer in Supplementary Section S9; every
    analysis uses the exact solution (nctsens.connectivity)."""
    X = np.asarray(X, dtype=float)
    SC = np.asarray(SC, dtype=float)
    N, T = X.shape
    X_t = X[:, :-lag]
    X_tp1 = X[:, lag:]
    L = graph_laplacian(SC, normalised=True)
    XXT = X_t @ X_t.T
    YXT = X_tp1 @ X_t.T
    Reg = lambda_ridge * np.eye(N) + lambda_graph * L
    A = ridge_effective_connectivity(X, alpha=lambda_ridge, lag=lag)
    A_prev = A.copy()
    t_k = 1.0
    eigmax_XXT = np.max(np.abs(np.linalg.eigvalsh(XXT)))
    step = 1.0 / (2.0 * eigmax_XXT + 2.0 * np.max(np.abs(np.linalg.eigvalsh(Reg))) + 1e-8)
    n_iter, converged = max_iter, False
    for k in range(max_iter):
        Y = A + ((t_k - 1) / (t_k + 1)) * (A - A_prev)
        grad_data = 2.0 * (Y @ XXT - YXT)
        grad_reg = 2.0 * (Reg @ Y.T).T
        A_new = Y - step * (grad_data + grad_reg)
        A_prev = A.copy()
        A = A_new
        if np.linalg.norm(A - A_prev, 'fro') / (np.linalg.norm(A_prev, 'fro') + 1e-12) < tol:
            n_iter, converged = k + 1, True
            break
        t_k = (1.0 + np.sqrt(1.0 + 4.0 * t_k ** 2)) / 2.0
    return A, n_iter, converged


def normalise_matrix(A, target_rho=0.9):
    """VERBATIM nctsens.physics.normalise_matrix."""
    A = np.asarray(A, dtype=float)
    rho = np.max(np.abs(eigvals(A)))
    if rho < 1e-12:
        raise ValueError("near-zero spectral radius")
    return A * (target_rho / rho)


# ----------------------------------------------------------------------------
# Closed-form GraphNet AR(p). For p = 1 this is the
# exact minimizer of the objective that graphnet_fista approximates:
#   A (X_t X_t^T + Reg) = X_{t+1} X_t^T,  Reg = lr*I + lg*L.
# For p > 1 the same penalty is applied to every lag block.
# ----------------------------------------------------------------------------
def lagged_design(X, p, t_min=None, run_length=0):
    """Targets Y (N, n) and stacked predictors Z (N*p, n) [lag 1 first].
    t_min sets a common first target across orders; with run_length > 0,
    windows reaching back across a run boundary are dropped."""
    N, T = X.shape
    t_min = p if t_min is None else max(t_min, p)
    t = np.arange(t_min, T)
    if run_length:
        t = t[(t // run_length) == ((t - t_min) // run_length)]
    Y = X[:, t]
    Z = np.vstack([X[:, t - l] for l in range(1, p + 1)])
    return Y, Z, t


def fit_closed_form(Y, Z, Reg):
    """A_stack (N, N*p) = Y Z^T (Z Z^T + I_p (x) Reg)^-1."""
    p = Z.shape[0] // Reg.shape[0]
    M = Z @ Z.T + np.kron(np.eye(p), Reg)
    return np.linalg.solve(M, Z @ Y.T).T


def fit_ols(Y, Z):
    return np.linalg.lstsq(Z.T, Y.T, rcond=None)[0].T


# ----------------------------------------------------------------------------
# Residual diagnostics
# ----------------------------------------------------------------------------
def autocorr(E, kmax):
    """Per-row sample autocorrelation r_k, k = 1..kmax (rows demeaned)."""
    E = E - E.mean(axis=1, keepdims=True)
    den = (E * E).sum(axis=1)
    return np.stack([(E[:, k:] * E[:, :-k]).sum(axis=1) / den
                     for k in range(1, kmax + 1)], axis=1)


def ljung_box(E, lags):
    """Per-row Ljung-Box Q(h) and p-value (chi-square, df = h) for each h."""
    n = E.shape[1]
    r = autocorr(E, max(lags))
    w = r ** 2 / (n - np.arange(1, max(lags) + 1))
    cum = n * (n + 2) * np.cumsum(w, axis=1)
    Q = {h: cum[:, h - 1] for h in lags}
    P = {h: chi2.sf(Q[h], h) for h in lags}
    return Q, P, r


def bh_reject(p, alpha=0.05):
    """Benjamini-Hochberg rejections (boolean array)."""
    p = np.asarray(p)
    m = len(p)
    order = np.argsort(p)
    thresh = alpha * np.arange(1, m + 1) / m
    passed = p[order] <= thresh
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    rej = np.zeros(m, bool)
    rej[order[:k]] = True
    return rej


def crosslag_mean_abs(E):
    """Mean |corr(e_i(t+1), e_j(t))| over i != j, rows standardized."""
    E = E - E.mean(axis=1, keepdims=True)
    E = E / (E.std(axis=1, keepdims=True) + 1e-15)
    n = E.shape[1] - 1
    C = E[:, 1:] @ E[:, :-1].T / n
    off = ~np.eye(C.shape[0], dtype=bool)
    return float(np.abs(C[off]).mean())


# ----------------------------------------------------------------------------
# Bookkeeping: provenance, resumable CSV, timestamped log
# ----------------------------------------------------------------------------
def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def provenance(script_path, args):
    here = os.path.dirname(os.path.abspath(script_path))
    import scipy
    info = dict(
        started=_dt.datetime.now().isoformat(timespec="seconds"),
        host=socket.gethostname(), python=sys.version.split()[0],
        numpy=np.__version__, scipy=scipy.__version__,
        sklearn_used_for_init=HAVE_SKLEARN, platform=platform.platform(),
        script=os.path.basename(script_path), script_sha256=sha256_of(script_path),
        common_sha256=sha256_of(os.path.join(here, "checks_common.py")),
        args=vars(args))
    return info


class Log:
    def __init__(self, path):
        self.fh = open(path, "a", buffering=1)

    def __call__(self, msg):
        line = f"[{_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")


class RowWriter:
    """Appends one row per finished unit and flushes, so an interrupted run
    keeps everything already done; done_keys() lets a rerun skip it."""
    def __init__(self, path, key="subject_id"):
        self.path, self.key, self.fields = path, key, None
        if os.path.exists(path) and os.path.getsize(path) > 0:
            with open(path, newline="") as fh:
                r = csv.DictReader(fh)
                self.fields = r.fieldnames
                self._done = {row[key] for row in r if not row.get("error")}
        else:
            self._done = set()

    def done_keys(self):
        return set(self._done)

    def write(self, row):
        new = self.fields is None
        if new:
            self.fields = list(row.keys())
        extra = [k for k in row if k not in self.fields]
        if extra:  # keep the header stable; park unexpected keys in 'extra'
            row = {k: v for k, v in row.items() if k in self.fields} | {
                "error": (row.get("error") or "") + f" extra:{json.dumps({k: row[k] for k in extra}, default=str)[:200]}"}
        with open(self.path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=self.fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
