#!/usr/bin/env python3
"""
Process tolerance windows from production data with an additive
Kolmogorov-Arnold network (AKAN).

Code for the paper "Deriving Process Tolerance Windows from Production Data
for Injection Molding Using Additive Kolmogorov-Arnold Networks" by
P.N. Boakye, H. Hafizh, P. Lohar and A.P.P. Abdul Majeed.

One AKAN is trained per quality characteristic. Each learned curve is turned
into a worst-cavity Cpk profile along its machine signal, and the range in
which Cpk stays at or above 1.33 is the tolerance window of that signal. The
windows of both characteristics are then joined, checked with all signals
varying at once, and the whole analysis is repeated on training sets drawn
from 1, 2, 4 or 8 material lots.

Usage
    python KAN_ToleranceWindows.py                       full study
    python KAN_ToleranceWindows.py --quick               short test run
    python KAN_ToleranceWindows.py --data example_data   use another input folder
    python KAN_ToleranceWindows.py --figures             redraw figures from an earlier run
    python KAN_ToleranceWindows.py --env                 print the software environment

The input format is described in README.md.
"""

import argparse
import json
import math
import os
import pickle
import platform
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

warnings.filterwarnings("ignore")

# --- Settings -----------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "results")

# "budget" is the number of shots per training set in the material-lot study
CHARACTERISTICS = {
    "GD": dict(file="GearDiameter_TrainingData.csv", name="Gear diameter", unit="mm", budget=64),
    "TF": dict(file="TensileForce_TrainingData.csv", name="Tensile force", unit="N", budget=32),
}
SPEC_FILE = "Specification_Limits.csv"
TOL_FILE = "Process_Tolerances.csv"

# column names in the input files
SHOT, CAV, LOT, Y = "ID_Zk", "CavityNumber", "BatchNumberResin", "Value"
CAVITIES = [1, 2, 3, 4]

CPK_TARGET = 1.33
EVAL_RANGE = 2.0             # windows are searched within +/- 2 set-up tolerances
GRID_POINTS = 161            # step of 0.025 in set-up sheet units
EXTRAP_FACTOR = 1.0          # curves are continued for at most one data-range width per side
SUPPORT_PCT = (1.0, 99.0)    # the data range, i.e. the confirmed part of a window

LOTS_IN_TRAINING = [1, 2, 4, 8]
N_DRAWS = 20                 # random training sets per number of material lots

SPEARMAN_MAX = 0.90          # signals with |rho| >= 0.90 are treated as duplicates
EFFECT_SHARE = 0.80          # keep the signals that make up 80 % of the importance
PI_REPEATS = 5
MIN_FEATURES, MAX_FEATURES = 2, 6

GRID, SPLINE_K = 5, 3
LR, EPOCHS, EVAL_EVERY, PATIENCE = 0.01, 1500, 5, 150
LAM_SMOOTH, LAM_COEF = 1e-2, 1e-4
SEEDS = [0, 1, 2]
CV_FOLDS = 4
RANDOM_STATE = 42
MC_SAMPLES = 20000
MC_CHECK_SIZES = [5000, 10000, 20000, 40000]
MC_CHECK_REPEATS = 10

LABEL = {
    "ActTimCycle": "Cycle time", "ActTimInjection": "Injection time",
    "ActTimPlastification": "Plasticizing time", "ActVolMaterialCushion": "Material cushion",
    "ActVolSwitchOver": "Switch-over volume", "ActVolPstDecompression": "Decompression volume",
    "ActPrsSwitchOver": "Switch-over pressure", "ActPrsInjectionMax": "Max. injection pressure",
    "ActTmpFeedZone": "Feed zone temp.", "ActTmpNozzleZone": "Nozzle temp.",
    "ActTmpBarrelZone2": "Barrel temp. zone 2", "ActTmpBarrelZone3": "Barrel temp. zone 3",
    "ActTmpBarrelZone4": "Barrel temp. zone 4", "ActTmpBarrelZone5": "Barrel temp. zone 5",
    "ActTmpMoldZone1": "Mold temp. zone 1", "ActTmpMoldZone2": "Mold temp. zone 2",
}
for _n in (1, 2, 3, 5, 6, 7):
    LABEL[f"ActTmpCoolingUnit{_n}"] = f"Coolant temp. unit {_n}"
    LABEL[f"ActFlwCoolingUnit{_n}"] = f"Coolant flow unit {_n}"

# signals that result from the settings and the material rather than being set directly
RESPONSE_SIGNALS = {"ActTimCycle", "ActTimInjection", "ActTimPlastification",
                    "ActVolMaterialCushion", "ActVolSwitchOver", "ActPrsSwitchOver",
                    "ActPrsInjectionMax"}


def label(f):
    return LABEL.get(f, f)


def signal_type(f):
    return "process response" if f in RESPONSE_SIGNALS else "set point"


C_GD, C_TF = "#2a78d6", "#eb6834"
C_TEXT, C_TEXT2, C_GRID = "#0b0b0b", "#52514e", "#e6e5e1"
C_SETUP, C_DATA = "#ecebe7", "#c9c7c0"
C_WIN, C_WIN_X = "#2a78d6", "#9ec5f4"
C_BAD = "#d03b3b"
CHAR_COLOR = {"GD": C_GD, "TF": C_TF}
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.default": "regular",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": "#8a8984", "axes.linewidth": 0.6, "axes.labelcolor": C_TEXT,
    "xtick.color": C_TEXT2, "ytick.color": C_TEXT2, "text.color": C_TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": C_GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 600,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
MM = 1 / 25.4                # Elsevier widths: 90 mm single column, 190 mm double

LOG = []


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    LOG.append(line)


def environment():
    from importlib import metadata
    vers = {}
    for lib in ("numpy", "pandas", "scipy", "matplotlib", "torch"):
        try:
            vers[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            vers[lib] = "not installed"
    cpu = platform.processor() or platform.machine()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    gpu = torch.cuda.get_device_name(0) + " (not used)" if torch.cuda.is_available() else "none"
    return dict(python=platform.python_version(), os=f"{platform.system()} {platform.release()}",
                cpu=cpu, cpu_cores=os.cpu_count(), torch_threads=torch.get_num_threads(),
                gpu=gpu, versions=vers)


# --- Data ---------------------------------------------------------------------

def read_spec():
    s = pd.read_csv(os.path.join(DATA_DIR, SPEC_FILE))
    out = {}
    for _, r in s.iterrows():
        lsl = None if pd.isna(r["LSL"]) else float(r["LSL"])
        usl = None if pd.isna(r["USL"]) else float(r["USL"])
        out[str(r["characteristic"]).strip()] = (lsl, usl)
    return out


def load_characteristic(key):
    d = pd.read_csv(os.path.join(DATA_DIR, CHARACTERISTICS[key]["file"]), low_memory=False)
    for c in d.columns:
        if c.startswith("ActTmp"):
            v = pd.to_numeric(d[c], errors="coerce")
            d[c] = v.where(v < 999.0)            # the controller writes 999 when it has no reading
    d[Y] = pd.to_numeric(d[Y], errors="coerce")
    d = d.dropna(subset=[Y]).copy()
    d[SHOT] = d[SHOT].astype(str)
    d[LOT] = d[LOT].astype(str)
    d[CAV] = pd.to_numeric(d[CAV], errors="coerce").astype(int)
    n_raw = len(d)
    # outliers: modified z-score above 3.5 within each cavity
    z = np.zeros(len(d))
    for c in CAVITIES:
        m = (d[CAV] == c).values
        v = d.loc[m, Y].values
        med = np.median(v)
        mad = np.median(np.abs(v - med))
        z[m] = 0.6745 * (v - med) / mad if mad > 0 else 0.0
    d = d.loc[np.abs(z) <= 3.5].reset_index(drop=True)
    info = dict(parts_raw=int(n_raw), parts=int(len(d)), removed=int(n_raw - len(d)),
                shots=int(d[SHOT].nunique()), lots=int(d[LOT].nunique()))
    return d, info


class CodedSpace:
    """Set-up sheet units. The set value maps to 0 and the tolerance limits to
    -1 and +1. If the sheet gives a set range instead of one value, the
    production median is used as the centre and the outer limits as -1 / +1."""

    def __init__(self, pooled_shots):
        t = pd.read_csv(os.path.join(DATA_DIR, TOL_FILE))
        self.info = {}
        for _, r in t.iterrows():
            s = str(r["signal"]).strip()
            if s.startswith("ActPrsCavity") or s not in pooled_shots.columns:
                continue
            if pd.isna(r["tol_min"]) or pd.isna(r["tol_max"]):
                continue
            x = pd.to_numeric(pooled_shots[s], errors="coerce").dropna().values
            if len(x) == 0:
                continue
            nominal = float(r["nominal"]) if not pd.isna(r["nominal"]) else float(np.median(x))
            lo, hi = float(r["tol_min"]), float(r["tol_max"])
            if not lo < nominal < hi:
                continue
            self.info[s] = dict(nominal=nominal, tol_min=lo, tol_max=hi,
                                set_value=not pd.isna(r["nominal"]),
                                sheet=str(r.get("setup_sheet_entry", "")))

    def to_coded(self, x, f):
        i = self.info[f]
        x = np.asarray(x, float)
        return np.where(x >= i["nominal"], (x - i["nominal"]) / (i["tol_max"] - i["nominal"]),
                        (x - i["nominal"]) / (i["nominal"] - i["tol_min"]))

    def from_coded(self, u, f):
        i = self.info[f]
        u = np.asarray(u, float)
        return np.where(u >= 0, i["nominal"] + u * (i["tol_max"] - i["nominal"]),
                        i["nominal"] + u * (i["nominal"] - i["tol_min"]))


def candidate_signals(d, cs):
    """Signals with a set-up tolerance that actually moved in production."""
    shots = d.drop_duplicates(SHOT)
    out = []
    for f in cs.info:
        if f not in d.columns:
            continue
        x = pd.to_numeric(shots[f], errors="coerce").dropna()
        if x.nunique() < 3:
            continue
        p1, p99 = np.percentile(x, [1, 99])
        if p99 <= p1:
            continue
        out.append(f)
    return out


def cpk(mean, sd, lsl, usl):
    if not np.isfinite(sd) or sd <= 0:
        return np.nan
    c = np.inf
    if lsl is not None:
        c = min(c, (mean - lsl) / (3 * sd))
    if usl is not None:
        c = min(c, (usl - mean) / (3 * sd))
    return float(c)


def observed_cpk(d, lsl, usl):
    """Measured Cpk of the worst cavity."""
    vals = []
    for c in CAVITIES:
        v = d.loc[d[CAV] == c, Y].values
        if len(v) > 2:
            vals.append(cpk(v.mean(), v.std(ddof=1), lsl, usl))
    return float(np.nanmin(vals)) if vals else np.nan


# --- Kolmogorov-Arnold network ------------------------------------------------

def bspline_basis(x, knots, k):
    """Cox-de Boor recursion. x has shape (N, D) and lies in [0, 1]."""
    x = x.unsqueeze(-1)
    t = knots
    B = ((x >= t[:-1]) & (x < t[1:])).to(x.dtype)
    for p in range(1, k + 1):
        left = (x - t[:-(p + 1)]) / (t[p:-1] - t[:-(p + 1)]) * B[..., :-1]
        right = (t[p + 1:] - x) / (t[p + 1:] - t[1:-p]) * B[..., 1:]
        B = left + right
    return B


class KANLayer(nn.Module):
    """Each input-output pair gets its own function
    phi(x) = w * silu(x) + sum_j c_j B_j(x)."""

    def __init__(self, n_in, n_out, grid, k, gen):
        super().__init__()
        h = 1.0 / grid
        self.register_buffer("knots", torch.arange(-k, grid + k + 1, dtype=torch.float32) * h)
        self.k = k
        self.coef = nn.Parameter(0.1 * torch.randn(n_in, n_out, grid + k, generator=gen))
        self.w_base = nn.Parameter(torch.randn(n_in, n_out, generator=gen) / math.sqrt(n_in))

    def edges(self, x):
        B = bspline_basis(x, self.knots, self.k)
        spline = torch.einsum("nib,iob->nio", B, self.coef)
        return spline + torch.nn.functional.silu(x).unsqueeze(-1) * self.w_base

    def forward(self, x):
        return self.edges(x).sum(1)

    def penalty(self):
        # second differences keep the splines smooth, the small L2 term keeps them small
        d2 = self.coef[..., 2:] - 2 * self.coef[..., 1:-1] + self.coef[..., :-2]
        return LAM_SMOOTH * (d2 ** 2).mean() + LAM_COEF * (self.coef ** 2).mean()


class KANNet(nn.Module):
    """Widths [n_in, *hidden, 1] plus one offset per cavity. With hidden=()
    this is the additive KAN used for the windows."""

    def __init__(self, n_in, hidden, seed):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        widths = [n_in] + list(hidden) + [1]
        self.layers = nn.ModuleList(KANLayer(a, b, GRID, SPLINE_K, gen)
                                    for a, b in zip(widths[:-1], widths[1:]))
        self.bias = nn.Parameter(torch.zeros(1))
        self.cav = nn.Parameter(torch.zeros(len(CAVITIES)))

    def cavity_offsets(self):
        return self.cav - self.cav.mean()      # the offsets sum to zero

    def forward(self, x, cav_idx):
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.layers) - 1:
                h = torch.sigmoid(h)
        return h.squeeze(-1) + self.bias + self.cavity_offsets()[cav_idx]

    def penalty(self):
        return sum(layer.penalty() for layer in self.layers)


class KANModel:
    """Scaling, training with early stopping, and prediction. For the additive
    KAN the curves are continued linearly outside the training range."""

    def __init__(self, features, hidden=(), seed=0):
        self.features = list(features)
        self.hidden = tuple(hidden)
        self.seed = seed

    def _matrix(self, d):
        X = d[self.features].apply(pd.to_numeric, errors="coerce").values.astype(float)
        return np.where(np.isnan(X), self.med, X)

    def _scale(self, X):
        return (X - self.lo) / self.span

    def fit(self, d, val_groups):
        X = d[self.features].apply(pd.to_numeric, errors="coerce").values.astype(float)
        self.med = np.nanmedian(X, axis=0)
        X = np.where(np.isnan(X), self.med, X)
        first = ~d[SHOT].duplicated().values
        p1, p99 = np.percentile(X[first], SUPPORT_PCT, axis=0)
        w = (p99 - p1) * EXTRAP_FACTOR
        self.cap_lo, self.cap_hi = p1 - w, p99 + w
        self.lo, hi = X.min(0), X.max(0)
        self.span = np.where(hi > self.lo, hi - self.lo, 1.0)
        y = d[Y].values.astype(float)
        self.ymu, self.ysd = y.mean(), y.std() if y.std() > 0 else 1.0
        cav = np.array([CAVITIES.index(c) for c in d[CAV].values])
        Xs = torch.tensor(self._scale(X), dtype=torch.float32)
        ys = torch.tensor((y - self.ymu) / self.ysd, dtype=torch.float32)
        cv = torch.tensor(cav, dtype=torch.long)

        # hold out 20 % of the groups (material lots, or shots) for early stopping
        rng = np.random.RandomState(self.seed + 1000)
        groups = np.asarray(val_groups)
        ug = np.unique(groups)
        n_val = max(1, int(round(0.2 * len(ug))))
        va = np.isin(groups, rng.choice(ug, n_val, replace=False))
        if va.all() or (~va).sum() < 8:
            va = np.zeros(len(y), bool)
        tr = ~va

        torch.manual_seed(self.seed)
        self.net = KANNet(len(self.features), self.hidden, self.seed)
        opt = torch.optim.Adam(self.net.parameters(), lr=LR)
        best, best_state, wait = np.inf, None, 0
        ttr, tva = torch.tensor(tr), torch.tensor(va)
        for ep in range(EPOCHS):
            self.net.train()
            opt.zero_grad()
            p = self.net(Xs[ttr], cv[ttr])
            loss = ((p - ys[ttr]) ** 2).mean() + self.net.penalty()
            loss.backward()
            opt.step()
            if ep % EVAL_EVERY == 0:
                if va.any():
                    with torch.no_grad():
                        v = float(((self.net(Xs[tva], cv[tva]) - ys[tva]) ** 2).mean())
                else:
                    v = float(loss)
                if v < best - 1e-6:
                    best, wait = v, 0
                    best_state = {k: t.detach().clone() for k, t in self.net.state_dict().items()}
                else:
                    wait += EVAL_EVERY
                    if wait >= PATIENCE:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        if not self.hidden:
            self._edge_slopes()
        return self

    def _phi(self, xs):
        with torch.no_grad():
            return self.net.layers[0].edges(torch.tensor(xs, dtype=torch.float32))[:, :, 0].numpy()

    def _edge_slopes(self):
        # slope over the outer 15 % of the scaled range, used for the linear continuation
        h = 0.15
        pts = np.array([[0.0], [h], [1.0 - h], [1.0]]).repeat(len(self.features), 1)
        P = self._phi(pts)
        self.slope_lo = (P[1] - P[0]) / h
        self.slope_hi = (P[3] - P[2]) / h

    def contributions(self, X):
        """Contribution of each signal in standardized units, shape (N, D).
        Beyond the training range a curve keeps its edge slope for one
        data-range width past the 1st and 99th percentile, then stays flat."""
        Xs = self._scale(np.clip(X, self.cap_lo, self.cap_hi))
        E = self._phi(np.clip(Xs, 0.0, 1.0))
        E = E + np.where(Xs > 1, (Xs - 1) * self.slope_hi, 0.0) + np.where(Xs < 0, Xs * self.slope_lo, 0.0)
        return E

    def cavity_offsets(self):
        with torch.no_grad():
            return self.net.cavity_offsets().numpy()

    def predict_matrix(self, X, cav):
        cav_idx = np.array([CAVITIES.index(c) for c in cav])
        if self.hidden:
            with torch.no_grad():
                Xs = torch.tensor(np.clip(self._scale(X), 0, 1), dtype=torch.float32)
                p = self.net(Xs, torch.tensor(cav_idx, dtype=torch.long)).numpy()
        else:
            b = float(self.net.bias.detach())
            p = b + self.contributions(X).sum(1) + self.cavity_offsets()[cav_idx]
        return p * self.ysd + self.ymu

    def predict(self, d):
        return self.predict_matrix(self._matrix(d), d[CAV].values)


# --- Model building -----------------------------------------------------------

def grouped_folds(groups, k, seed):
    ug = np.unique(groups)
    rng = np.random.RandomState(seed)
    rng.shuffle(ug)
    chunks = np.array_split(ug, min(k, len(ug)))
    idx = np.arange(len(groups))
    return [(idx[~np.isin(groups, ch)], idx[np.isin(groups, ch)]) for ch in chunks]


def validation_groups(d):
    # early stopping needs at least three lots to hold one out, otherwise use shots
    return d[LOT].values if d[LOT].nunique() >= 3 else d[SHOT].values


def select_features(d, cands, seed):
    shots = d.groupby(SHOT).agg({**{f: "first" for f in cands}, Y: "mean"})
    X = shots[cands].apply(pd.to_numeric, errors="coerce")
    rho_y = X.apply(lambda c: abs(stats.spearmanr(c, shots[Y], nan_policy="omit")[0])).fillna(0)
    R = X.corr(method="spearman").abs().fillna(0)
    # of two near-duplicate signals keep the one closer to the characteristic
    kept = []
    for f in rho_y.sort_values(ascending=False).index:
        if all(R.loc[f, g] < SPEARMAN_MAX for g in kept):
            kept.append(f)

    # permutation importance on held-out lots: shuffle one signal at shot level
    # and see how much the squared error grows
    groups = d[LOT].values if d[LOT].nunique() >= 2 else d[SHOT].values
    rng = np.random.RandomState(seed)
    imp = np.zeros(len(kept))
    for tr, te in grouped_folds(groups, CV_FOLDS, seed):
        dtr, dte = d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True)
        m = KANModel(kept, seed=seed).fit(dtr, validation_groups(dtr))
        X = m._matrix(dte)
        cav = dte[CAV].values
        yt = dte[Y].values
        base = np.mean((yt - m.predict_matrix(X, cav)) ** 2)
        _, first, inv = np.unique(dte[SHOT].values, return_index=True, return_inverse=True)
        for j in range(len(kept)):
            vals = X[first, j]
            inc = []
            for _ in range(PI_REPEATS):
                Xp = X.copy()
                Xp[:, j] = vals[rng.permutation(len(vals))][inv]
                inc.append(np.mean((yt - m.predict_matrix(Xp, cav)) ** 2) - base)
            imp[j] += np.mean(inc) / CV_FOLDS

    imp_pos = np.clip(imp, 0, None)
    order = np.argsort(-imp)
    total = imp_pos.sum()
    share = imp_pos[order] / total if total > 0 else np.ones(len(imp)) / len(imp)
    n = int(np.searchsorted(np.cumsum(share), EFFECT_SHARE) + 1)
    n = int(np.clip(n, MIN_FEATURES, min(MAX_FEATURES, len(kept))))
    sel = [kept[i] for i in order[:n]]
    ranking = pd.DataFrame({"signal": [kept[i] for i in order], "importance": imp[order],
                            "share": share, "selected": [kept[i] in sel for i in order]})
    return sel, ranking, len(cands), len(kept)


def data_ranges(d, signals, cs):
    """Data range (1st to 99th percentile of the shots) and assessable range
    (data range plus one data-range width per side), in set-up sheet units."""
    shots = d.drop_duplicates(SHOT)
    support, assess = {}, {}
    for f in signals:
        x = pd.to_numeric(shots[f], errors="coerce").dropna().values
        p1, p99 = np.percentile(x, SUPPORT_PCT)
        w = (p99 - p1) * EXTRAP_FACTOR
        support[f] = (float(cs.to_coded(p1, f)), float(cs.to_coded(p99, f)))
        assess[f] = (max(float(cs.to_coded(p1 - w, f)), -EVAL_RANGE),
                     min(float(cs.to_coded(p99 + w, f)), EVAL_RANGE))
    return support, assess


def build_model(d, cands, lsl, usl, cs, seed=RANDOM_STATE, hidden=(), selected=None):
    """Signal selection, error from lot-grouped cross-validation and the
    three-seed ensemble. With hidden layers only the error is needed, so the
    ensemble is skipped and the signals of the additive model can be passed in."""
    if selected is None:
        sel, ranking, n_cand, n_kept = select_features(d, cands, seed)
    else:
        sel, ranking, n_cand, n_kept = list(selected), None, len(cands), None
    n_lots = d[LOT].nunique()
    groups = d[LOT].values if n_lots >= 2 else d[SHOT].values
    oof = np.full(len(d), np.nan)
    for tr, te in grouped_folds(groups, CV_FOLDS, seed):
        dtr = d.iloc[tr].reset_index(drop=True)
        m = KANModel(sel, hidden, seed=seed).fit(dtr, validation_groups(dtr))
        oof[te] = m.predict(d.iloc[te])
    sigma = float(np.sqrt(np.mean((d[Y].values - oof) ** 2)))
    M = dict(selected=sel, ranking=ranking, n_candidates=n_cand, n_after_filter=n_kept,
             sigma=sigma, cv_scheme="lot" if n_lots >= 2 else "shot", lsl=lsl, usl=usl,
             oof=oof, n_lots=n_lots, n_shots=int(d[SHOT].nunique()))
    if hidden:
        return M
    members = [KANModel(sel, hidden, seed=s).fit(d, validation_groups(d)) for s in SEEDS]
    op = np.median(members[0]._matrix(d), axis=0)
    support, assess = data_ranges(d, cands, cs)
    M.update(members=members, op=op, support=support, assess=assess,
             op_coded={f: float(cs.to_coded(op[j], f)) for j, f in enumerate(sel)})
    return M


U = np.linspace(-EVAL_RANGE, EVAL_RANGE, GRID_POINTS)


def mean_per_cavity(M, X):
    """Predicted mean of each cavity, averaged over the seed ensemble, and the
    spread between the seeds. Both have shape (N, 4)."""
    P = []
    for m in M["members"]:
        b = float(m.net.bias.detach())
        base = b + m.contributions(X).sum(1)
        off = m.cavity_offsets()
        P.append((base[:, None] + off[None, :]) * m.ysd + m.ymu)
    P = np.stack(P)
    return P.mean(0), P.std(0)


def curve(M, f, cs, u=U):
    """Move signal f along u with all other signals at the operating point."""
    j = M["selected"].index(f)
    X = np.repeat(M["op"][None, :], len(u), axis=0)
    X[:, j] = cs.from_coded(u, f)
    mu, sd = mean_per_cavity(M, X)
    s_tot = np.sqrt(M["sigma"] ** 2 + sd ** 2)
    c = np.full(mu.shape, np.inf)
    if M["lsl"] is not None:
        c = np.minimum(c, (mu - M["lsl"]) / (3 * s_tot))
    if M["usl"] is not None:
        c = np.minimum(c, (M["usl"] - mu) / (3 * s_tot))
    return dict(u=u, mean=mu.mean(1), cpk=c.min(1))


def cpk_at_operating_point(M):
    mu, sd = mean_per_cavity(M, M["op"][None, :])
    s_tot = np.sqrt(M["sigma"] ** 2 + sd ** 2)
    return float(min(cpk(mu[0, c], s_tot[0, c], M["lsl"], M["usl"]) for c in range(len(CAVITIES))))


def window(M, f, cs):
    """Connected range around the operating point where the predicted
    worst-cavity Cpk stays at or above the target. Each end is set either by
    capability or by evidence (the end of the assessable range)."""
    cv = curve(M, f, cs)
    a_lo, a_hi = M["assess"][f]
    inside = (U >= a_lo - 1e-9) & (U <= a_hi + 1e-9)
    ok = (cv["cpk"] >= CPK_TARGET) & inside
    i0 = int(np.argmin(np.abs(U - np.clip(M["op_coded"][f], a_lo, a_hi))))
    lim_lo = lim_hi = "none"
    if not ok[i0]:
        lo = hi = np.nan
    else:
        a = i0
        while a > 0 and ok[a - 1]:
            a -= 1
        b = i0
        while b < len(U) - 1 and ok[b + 1]:
            b += 1
        lo, hi = float(U[a]), float(U[b])
        lim_lo = "capability" if (a > 0 and inside[a - 1]) else "evidence"
        lim_hi = "capability" if (b < len(U) - 1 and inside[b + 1]) else "evidence"
    s_lo, s_hi = M["support"][f]
    conf = (max(lo, s_lo), min(hi, s_hi)) if np.isfinite(lo) else (np.nan, np.nan)
    if np.isfinite(conf[0]) and conf[0] > conf[1]:
        conf = (np.nan, np.nan)
    return dict(lo=lo, hi=hi, conf_lo=conf[0], conf_hi=conf[1], assess_lo=a_lo, assess_hi=a_hi,
                limit_lo=lim_lo, limit_hi=lim_hi,
                cpk_m1=float(np.interp(-1, U, cv["cpk"])), cpk_p1=float(np.interp(1, U, cv["cpk"])),
                cpk_min_data=float(cv["cpk"][(U >= s_lo) & (U <= s_hi)].min()))


def window_any(M, f, cs):
    """Window of f for a model that may not use f. An unused signal has no
    effect, so only the evidence limits apply."""
    if f in M["selected"]:
        return window(M, f, cs)
    a_lo, a_hi = M["assess"][f]
    ok = cpk_at_operating_point(M) >= CPK_TARGET
    return dict(lo=a_lo if ok else np.nan, hi=a_hi if ok else np.nan)


def iou(a, b, lim=1.0):
    """Intersection over union of two windows, clipped to the set-up tolerance."""
    def clip(w):
        if not np.isfinite(w[0]):
            return None
        lo, hi = max(w[0], -lim), min(w[1], lim)
        return (lo, hi) if hi > lo else None
    a, b = clip(a), clip(b)
    if a is None and b is None:
        return 1.0
    if a is None or b is None:
        return 0.0
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 1.0


# --- Study --------------------------------------------------------------------

def short_rec(rec):
    """Shorter recommendation text for Fig. 5, with a proper minus sign."""
    return rec.replace("-", "−").replace("Tighten lower limit to", "Tighten to").replace(
        " and upper limit to", " and")


def eta_squared_lot(d):
    """Share of the part-to-part variation that lies between the lot means,
    after removing the cavity offsets."""
    y = d[Y].values.astype(float)
    y = y - pd.Series(y).groupby(d[CAV].values).transform("mean").values + y.mean()
    lm = pd.Series(y).groupby(d[LOT].values).transform("mean").values
    return float(np.sum((lm - y.mean()) ** 2) / np.sum((y - y.mean()) ** 2))


def lot_study(key, d, cands, spec, cs, ref, n_draws, lots_list):
    """Same number of shots, spread over k material lots. Each training set is
    judged on all shots of the lots it did not contain."""
    lsl, usl = spec
    budget = CHARACTERISTICS[key]["budget"]
    shots_per_lot = d.groupby(LOT)[SHOT].nunique()
    rng = np.random.RandomState(RANDOM_STATE + (0 if key == "GD" else 1))
    rows, curves = [], []
    ref_feats = ref["selected"]
    ref_win = {f: window(ref, f, cs) for f in ref_feats}
    for k in lots_list:
        per = budget // k
        eligible = shots_per_lot[shots_per_lot >= per].index.values
        order = rng.permutation(eligible)
        for r in range(n_draws):
            t0 = time.time()
            lots = [order[r % len(order)]] if k == 1 else list(rng.choice(eligible, k, replace=False))
            train_shots = []
            for L in lots:
                s = d.loc[d[LOT] == L, SHOT].unique()
                train_shots.extend(rng.choice(s, per, replace=False))
            dtr = d[d[SHOT].isin(train_shots)].reset_index(drop=True)
            dte = d[~d[LOT].isin(lots)].reset_index(drop=True)
            M = build_model(dtr, cands, lsl, usl, cs, seed=RANDOM_STATE + r)
            p = np.mean([m.predict(dte) for m in M["members"]], axis=0)
            e = dte[Y].values - p
            cpk_pred = cpk_at_operating_point(M)
            cpk_training = observed_cpk(dtr, lsl, usl)
            cpk_new = observed_cpk(dte, lsl, usl)

            # agreement with the all-lot windows, and the share of later shots
            # that fall inside the confirmed windows of this training set
            ious, inside = [], np.ones(dte[SHOT].nunique(), bool)
            shots_te = dte.drop_duplicates(SHOT)
            for f in ref_feats:
                w = window_any(M, f, cs)
                ious.append(iou((w["lo"], w["hi"]), (ref_win[f]["lo"], ref_win[f]["hi"])))
                x = pd.to_numeric(dtr.drop_duplicates(SHOT)[f], errors="coerce").dropna().values
                s_lo, s_hi = cs.to_coded(np.percentile(x, SUPPORT_PCT), f)
                if np.isfinite(w["lo"]):
                    c_lo, c_hi = max(w["lo"], s_lo), min(w["hi"], s_hi)
                else:
                    c_lo, c_hi = np.nan, np.nan
                ut = cs.to_coded(pd.to_numeric(shots_te[f], errors="coerce").values, f)
                inside &= (ut >= c_lo) & (ut <= c_hi) if np.isfinite(c_lo) else np.zeros(len(ut), bool)

            ratio = float(np.sqrt(np.mean(e ** 2)) / ref["sigma"])
            rows.append(dict(characteristic=key, lots=k, draw=r, shots_per_lot=per,
                             train_shots=int(dtr[SHOT].nunique()), test_lots=int(dte[LOT].nunique()),
                             test_parts=int(len(dte)), selected="|".join(M["selected"]),
                             sigma_cv=M["sigma"], rmse_new=float(np.sqrt(np.mean(e ** 2))),
                             error_ratio=ratio, cpk_training=cpk_training, cpk_pred=cpk_pred,
                             cpk_new=cpk_new, gap_pred=cpk_pred - cpk_new,
                             gap_training=cpk_training - cpk_new,
                             window_agreement=float(np.mean(ious)), coverage_new=float(inside.mean())))

            # learned curve of the most important signal, for Fig. 7
            f0 = ref_feats[0]
            if f0 in M["selected"]:
                mean = curve(M, f0, cs)["mean"].tolist()
            else:
                mu, _ = mean_per_cavity(M, M["op"][None, :])
                mean = [float(mu.mean())] * len(U)
            curves.append(dict(lots=k, draw=r, mean=mean, support=M["support"][f0],
                               assess=M["assess"][f0], selected=f0 in M["selected"]))
            log(f"  {key} lots={k} draw={r + 1}/{n_draws}: error ratio {ratio:.2f}, "
                f"Cpk pred {cpk_pred:.2f} vs new {cpk_new:.2f}, agreement {np.mean(ious):.2f}, "
                f"coverage {inside.mean():.2f} ({time.time() - t0:.1f} s)")
    return pd.DataFrame(rows), curves


def monte_carlo(M, windows_coded, cs, rng, n=MC_SAMPLES):
    """Worst-cavity Cpk when every selected signal varies uniformly and
    independently within its range."""
    X = np.repeat(M["op"][None, :], n, axis=0)
    for j, f in enumerate(M["selected"]):
        lo, hi = windows_coded.get(f, (None, None))
        if lo is None or not np.isfinite(lo):
            continue
        X[:, j] = cs.from_coded(rng.uniform(lo, hi, n), f)
    mu, _ = mean_per_cavity(M, X)
    out = []
    for c in range(len(CAVITIES)):
        s = math.sqrt(np.var(mu[:, c]) + M["sigma"] ** 2)
        out.append(cpk(mu[:, c].mean(), s, M["lsl"], M["usl"]))
    return float(min(out))


def tradeoff(REF, Jw, cs):
    """GD against TF on the signals both models use. Within the confirmed joint
    window (and the full one) we report the best setting for each
    characteristic and the maximin setting."""
    shared = [f for f in REF["GD"]["selected"] if f in REF["TF"]["selected"]]
    rows = []
    for f in shared:
        r = Jw.loc[f]
        c_gd = curve(REF["GD"], f, cs)["cpk"]
        c_tf = curve(REF["TF"], f, cs)["cpk"]
        u0 = float(np.median([REF["GD"]["op_coded"][f], REF["TF"]["op_coded"][f]]))
        for seg, lo, hi in (("confirmed", r.conf_lo, r.conf_hi), ("full", r.win_lo, r.win_hi)):
            if not (np.isfinite(lo) and np.isfinite(hi)):
                continue
            idx = np.where((U >= lo - 1e-9) & (U <= hi + 1e-9))[0]
            i_gd = idx[np.argmax(c_gd[idx])]
            i_tf = idx[np.argmax(c_tf[idx])]
            i_bal = idx[np.argmax(np.minimum(c_gd, c_tf)[idx])]
            rows.append(dict(signal=f, label=label(f), segment=seg, lo=lo, hi=hi, u_median=u0,
                             cpk_gd_median=float(np.interp(u0, U, c_gd)),
                             cpk_tf_median=float(np.interp(u0, U, c_tf)),
                             u_best_gd=float(U[i_gd]), cpk_gd_at_best_gd=float(c_gd[i_gd]),
                             cpk_tf_at_best_gd=float(c_tf[i_gd]),
                             u_best_tf=float(U[i_tf]), cpk_gd_at_best_tf=float(c_gd[i_tf]),
                             cpk_tf_at_best_tf=float(c_tf[i_tf]),
                             u_balanced=float(U[i_bal]), cpk_gd_balanced=float(c_gd[i_bal]),
                             cpk_tf_balanced=float(c_tf[i_bal]),
                             governing="GD" if c_gd[i_bal] <= c_tf[i_bal] else "TF"))
    return pd.DataFrame(rows)


# --- Figures ------------------------------------------------------------------

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, "figures", f"{name}.{ext}"))
    plt.close(fig)


def fig_workflow():
    """Fig. 1, the nine steps of the framework."""
    INK, INK2 = "#1a1a1a", "#4d4d4d"
    G_MID, G_LIGHT, G_PALE = "#9a9a9a", "#d4d4d4", "#f0f0f0"
    ACCENT = "#1f4e79"
    W, H = 190.0, 186.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    rng = np.random.RandomState(3)

    w, gx, h, gy = 56.0, 9.0, 49.0, 9.0
    xs0 = [1.5 + i * (w + gx) for i in range(3)]
    ys0 = [H - 1.5 - h - r * (h + gy) for r in range(3)]
    cards = [
        ("Data", "Data collection",
         ["Series production, 4-cavity mold", "Machine signals recorded once per shot",
          "Quality per part, linked by serial number", "Material lot recorded for every shot",
          "18 material lots for GD and TF"]),
        ("Data", "Outlier removal and scaling",
         ["Modified z-score > 3.5 within cavity", "GD: 5,850 parts from 1,464 shots",
          "TF: 2,022 parts from 506 shots", "Candidates: 28 signals (GD), 27 (TF)",
          "Set-up sheet units: set value 0, limits ±1"]),
        ("Model", "Signal selection",
         ["Redundancy filter: |Spearman ρ| ≥ 0.90", "Permutation importance on held-out lots",
          "4 folds by material lot, 5 shuffles", "Keep signals with 80% of the importance",
          "At least 2, at most 6 signals"]),
        ("Model", "AKAN training",
         ["ŷ = b + Σ φ$_j$(x$_j$) + δ$_c$, one curve per signal", "SiLU base + cubic B-spline, 5 intervals",
          "Smoothness penalty, Adam, rate 0.01", "≤ 1,500 epochs, early stop after 150",
          "Mean of 3 networks (seeds 0, 1, 2)"]),
        ("Model", "Validation",
         ["Cross-validation grouped by material lot", "4 folds, each with unseen material lots",
          "Error on unseen lots gives σ$_{CV}$", "Benchmark: two-layer KAN, 4 hidden nodes"]),
        ("Tolerance windows", "Tolerance window per signal",
         ["161 points from u = −2 to +2, others at median", "Worst-cavity Cpk(u), σ² = σ$_{CV}$² + s(u)²",
          "Window: connected range with Cpk ≥ 1.33", "Confirmed: 1st to 99th percentile of data",
          "Extrapolated: ≤ one data-range width"]),
        ("Tolerance windows", "Joint window and trade-off",
         ["Joint window: intersection of GD and TF", "Shared signals: best setting per",
          "characteristic and maximin balance", "Comparison with the set-up tolerance ±1"]),
        ("Evaluation", "Joint assessment",
         ["Monte Carlo, 20,000 random settings", "All signals vary at the same time",
          "Set-up tolerance vs. AKAN windows", "10 repeats check the number of draws"]),
        ("Evaluation", "Material-lot resampling study",
         ["64 (GD) or 32 (TF) shots per training set", "Spread over 1, 2, 4 or 8 material lots",
          "20 sets each, steps 3 to 6 rerun", "Judged on later lots: error, Cpk forecast,",
          "window agreement and coverage"]),
    ]
    head = 9.4
    sketch = []
    for i, (phase, title, lines) in enumerate(cards):
        r, c = divmod(i, 3)
        x0, y0 = xs0[c], ys0[r]
        ax.add_patch(Rectangle((x0, y0), w, h, fc="white", ec=INK2, lw=0.6, zorder=1))
        ax.plot([x0, x0 + w], [y0 + h - head] * 2, color=G_MID, lw=0.4, zorder=1.5)
        yc = y0 + h - head / 2
        ax.add_patch(Circle((x0 + 4.0, yc), 2.15, fc=INK, ec="none", zorder=2))
        ax.text(x0 + 4.0, yc, str(i + 1), color="white", ha="center", va="center",
                fontsize=6.8, fontweight="bold", zorder=3)
        ax.text(x0 + 7.6, y0 + h - 2.6, phase.upper(), ha="left", va="center", fontsize=5.2,
                color=INK2, zorder=3)
        ax.text(x0 + 7.6, y0 + h - 6.3, title, ha="left", va="center", fontsize=7.6, fontweight="bold",
                color=INK, zorder=3)
        for k, line in enumerate(lines):
            ax.text(x0 + 2.6, y0 + h - 28.4 - k * 3.75, line, ha="left", va="center", fontsize=6.6,
                    color=INK, zorder=3)
        sketch.append((x0 + 2.6, y0 + h - head - 13.2, w - 5.2, 10.5))   # x, y, width, height

    # 1  shots over material lots
    x, y, ww, hh = sketch[0]
    for L in range(6):
        lx = x + L * ww / 6
        if L % 2 == 0:
            ax.add_patch(Rectangle((lx, y), ww / 6, hh, fc=G_PALE, ec="none", zorder=1.8))
        lvl = y + hh * (0.35 + 0.3 * np.sin(1.7 * L + 0.4))
        px = lx + np.linspace(0.6, ww / 6 - 0.6, 9)
        ax.scatter(px, lvl + rng.normal(0, 0.8, 9), s=1.8, color=INK2, lw=0, zorder=2)
    ax.text(x + ww, y - 1.5, "material lots →", fontsize=5.8, ha="right", va="center", color=INK2)
    # 2  histogram with outliers
    x, y, ww, hh = sketch[1]
    centers = np.linspace(-2.2, 2.2, 15)
    bw = ww * 0.62 / 15
    bx0 = x + ww * 0.19
    for k, cc in enumerate(centers):
        ax.add_patch(Rectangle((bx0 + k * bw, y), bw * 0.86, hh * 0.9 * np.exp(-cc ** 2 / 1.1),
                               fc=G_LIGHT, ec="none", zorder=2))
    for xx in (bx0 - 2.0, bx0 + 15 * bw + 2.0):
        ax.plot([xx, xx], [y, y + hh * 0.75], color=INK2, lw=0.6, ls=(0, (2, 1.5)), zorder=2)
    for xx in (x + 1.5, x + ww - 1.2, x + ww - 3.0):
        ax.add_patch(Circle((xx, y + 1.0), 0.6, fc=ACCENT, ec="none", zorder=2))
    # 3  permutation importance
    x, y, ww, hh = sketch[2]
    imp = [1.0, 0.72, 0.5, 0.33, 0.12, 0.08, 0.05]
    bh = hh / len(imp)
    for k, v in enumerate(imp):
        ax.add_patch(Rectangle((x + 4, y + hh - (k + 1) * bh + 0.22), (ww - 6) * v, bh - 0.44,
                               fc=ACCENT if k < 4 else G_LIGHT, ec="none", zorder=2))
    ax.plot([x + 2.5, x + ww], [y + hh - 4 * bh] * 2, color=INK2, lw=0.5, ls=(0, (2, 1.5)), zorder=2)
    ax.text(x + ww, y + hh - 4 * bh + 1.1, "80%", fontsize=5.8, ha="right", va="center", color=INK2)
    # 4  one curve per signal
    x, y, ww, hh = sketch[3]
    t = np.linspace(0, 1, 40)
    shapes = [0.5 + 0.4 * np.tanh(4 * (t - 0.5)), 0.85 - 0.7 * t ** 2, 0.5 + 0.35 * np.sin(5 * t)]
    pw = ww * 0.21
    for k, sh in enumerate(shapes):
        px = x + k * (pw + ww * 0.09)
        ax.add_patch(Rectangle((px, y), pw, hh, fc="white", ec=G_MID, lw=0.4, zorder=1.8))
        ax.plot(px + 0.8 + t * (pw - 1.6), y + 1 + sh * (hh - 2), color=ACCENT, lw=1.0, zorder=2)
        ax.text(px + pw / 2, y - 1.5, f"φ$_{k + 1}$", fontsize=6.0, ha="center", va="center", color=INK2)
        ax.text(px + pw + ww * 0.045, y + hh / 2, "+" if k < 2 else "=", fontsize=7.5, ha="center",
                va="center", color=INK2)
    ax.text(x + ww - 1.5, y + hh / 2, "ŷ", fontsize=8.5, ha="center", va="center", color=INK)
    # 5  cross-validation grouped by material lot
    x, y, ww, hh = sketch[4]
    cw, ch = ww / 8, hh / 4
    for fi in range(4):
        for L in range(8):
            ax.add_patch(Rectangle((x + L * cw + 0.3, y + hh - (fi + 1) * ch + 0.35), cw - 0.6, ch - 0.7,
                                   fc=ACCENT if L // 2 == fi else G_LIGHT, ec="none", zorder=2))
    ax.text(x + ww, y - 1.5, "held-out material lots per fold", fontsize=5.8, ha="right", va="center",
            color=INK2)
    # 6  capability profile and window
    x, y, ww, hh = sketch[5]
    t = np.linspace(0, 1, 80)
    cp = 0.25 + 0.75 * (1 - 3.2 * (t - 0.42) ** 2)
    lo_d, hi_d = 0.3, 0.6
    ax.add_patch(Rectangle((x + lo_d * ww, y + 2.6), (hi_d - lo_d) * ww, hh - 2.6, fc=G_PALE, ec="none",
                           zorder=1.8))
    yy = y + 3.0 + cp * (hh - 3.0)
    ins = (t >= lo_d) & (t <= hi_d)
    ax.plot(x + t * ww, yy, color=ACCENT, lw=0.7, ls=(0, (2, 1.2)), zorder=2)
    ax.plot(x + t[ins] * ww, yy[ins], color=ACCENT, lw=1.3, zorder=2.1)
    thr = y + 3.0 + 0.55 * (hh - 3.0)
    ax.plot([x, x + ww], [thr, thr], color=INK, lw=0.5, zorder=2)
    ok = cp >= 0.55
    a, b = t[ok][0], t[ok][-1]
    ax.add_patch(Rectangle((x + a * ww, y), (b - a) * ww, 1.6, fc="white", ec=ACCENT, lw=0.4,
                           hatch="//////", zorder=2))
    ax.add_patch(Rectangle((x + lo_d * ww, y), (hi_d - lo_d) * ww, 1.6, fc=ACCENT, ec=ACCENT, lw=0.4,
                           zorder=2.1))
    ax.text(x + ww, thr + 1.3, "1.33", fontsize=5.8, ha="right", va="center", color=INK)
    # 7  joint window
    x, y, ww, hh = sketch[6]
    rh = hh / 3
    bars = [("GD", 0.10, 0.70, G_MID), ("TF", 0.30, 0.95, G_MID), ("Joint", 0.30, 0.70, ACCENT)]
    for k, (name, a, b, col) in enumerate(bars):
        yy = y + hh - (k + 1) * rh
        ax.add_patch(Rectangle((x + 9, yy + 0.6), ww - 9, rh - 1.2, fc=G_PALE, ec="none", zorder=1.8))
        ax.add_patch(Rectangle((x + 9 + a * (ww - 9), yy + 0.6), (b - a) * (ww - 9), rh - 1.2, fc=col,
                               ec="none", zorder=2))
        ax.text(x + 7.5, yy + rh / 2, name, fontsize=6.0, ha="right", va="center", color=INK2)
    # 8  Monte Carlo
    x, y, ww, hh = sketch[7]
    sw = hh * 1.9
    sx0 = x + (ww - sw) / 2
    ax.add_patch(Rectangle((sx0, y), sw, hh, fc="none", ec=G_MID, lw=0.5, zorder=2))
    pts = rng.rand(230, 2)
    inn = (pts[:, 0] > 0.3) & (pts[:, 0] < 0.66) & (pts[:, 1] > 0.25) & (pts[:, 1] < 0.7)
    ax.scatter(sx0 + pts[:, 0] * sw, y + pts[:, 1] * hh, s=1.1, lw=0, zorder=2,
               color=np.where(inn, ACCENT, G_MID))
    ax.add_patch(Rectangle((sx0 + 0.3 * sw, y + 0.25 * hh), 0.36 * sw, 0.45 * hh, fc="none", ec=INK,
                           lw=0.6, ls=(0, (2, 1.2)), zorder=2.2))
    # 9  material-lot resampling
    x, y, ww, hh = sketch[8]
    rh = hh / 4
    for k, nlots in enumerate((1, 2, 4, 8)):
        yy = y + hh - (k + 1) * rh
        segw = (ww - 6) / nlots
        for L in range(nlots):
            ax.add_patch(Rectangle((x + 6 + L * segw, yy + 0.45), segw - 0.4, rh - 0.9,
                                   fc=G_LIGHT if L % 2 == 0 else INK2, ec="none", zorder=2))
        ax.text(x + 4.6, yy + rh / 2, str(nlots), fontsize=6.0, ha="right", va="center", color=INK2)

    ak = dict(arrowstyle="-|>", color=INK2, lw=0.6, mutation_scale=6, shrinkA=0, shrinkB=0)
    for r in range(3):
        for c in range(2):
            ym = ys0[r] + h / 2
            ax.annotate("", xy=(xs0[c + 1] - 0.6, ym), xytext=(xs0[c] + w + 0.6, ym), arrowprops=ak)
    for r in range(2):
        xa, xb = xs0[2] + w / 2, xs0[0] + w / 2
        ym = (ys0[r] + ys0[r + 1] + h) / 2
        ax.plot([xa, xa, xb], [ys0[r] - 0.5, ym, ym], color=INK2, lw=0.6)
        ax.annotate("", xy=(xb, ys0[r + 1] + h + 0.6), xytext=(xb, ym), arrowprops=ak)

    ob_h = 11.0
    oy = ys0[2] - gy - ob_h + 1.5
    outs = [(xs0[0], xs0[1] + w, "Output 1: set-up sheet review",
             "Per signal: tighten the limit, keep it, or confirm an untested range by trials"),
            (xs0[2], xs0[2] + w, "Output 2: data requirement", "Material lots needed for a reliable window")]
    for xa, xb, t1, t2 in outs:
        ax.add_patch(Rectangle((xa, oy), xb - xa, ob_h, fc=G_PALE, ec=INK2, lw=0.6))
        ax.text(xa + 2.6, oy + ob_h - 3.4, t1, fontsize=7.6, fontweight="bold", va="center", color=INK)
        ax.text(xa + 2.6, oy + 3.3, t2, fontsize=6.6, va="center", color=INK)
    for c in range(3):
        xm = xs0[c] + w / 2
        ax.annotate("", xy=(xm, oy + ob_h + 0.6), xytext=(xm, ys0[2] - 0.5), arrowprops=ak)
    save(fig, "Fig1_Framework")


def lot_order(lots):
    return sorted(lots, key=lambda v: float(v) if v.replace(".", "", 1).isdigit() else 0.0)


def fig_lots(D, eta):
    fig, axes = plt.subplots(1, 2, figsize=(190 * MM, 66 * MM), sharey=True)
    fig.subplots_adjust(wspace=0.06)
    for i, key in enumerate(("GD", "TF")):
        ax = axes[i]
        d = D[key]
        y = d[Y].values.astype(float)
        y = y - pd.Series(y).groupby(d[CAV].values).transform("mean").values + y.mean()
        z = (y - y.mean()) / y.std()
        lots = lot_order(d[LOT].unique())
        bp = ax.boxplot([z[d[LOT].values == L] for L in lots], widths=0.62, patch_artist=True,
                        showfliers=False, medianprops=dict(color="white", lw=1.1),
                        whiskerprops=dict(color="#8a8984", lw=0.6), capprops=dict(color="#8a8984", lw=0.6))
        for b in bp["boxes"]:
            b.set(facecolor=CHAR_COLOR[key], edgecolor="none", alpha=0.9)
        ax.axhline(0, color="#8a8984", lw=0.6, zorder=0)
        ax.set_xticks(range(1, len(lots) + 1))
        ax.set_xticklabels([str(j + 1) for j in range(len(lots))], fontsize=6.5)
        ax.set_xlabel("Material lot (ordered by lot number)")
        ax.set_title(f"({'ab'[i]}) {CHARACTERISTICS[key]['name']}, material-lot means explain "
                     f"{100 * eta[key]:.0f}%", loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Standardized value, cavity offsets removed")
    save(fig, "Fig3_MaterialLots")


def fig_range(D, cs, cands_all):
    pooled = pd.concat([D[k].drop_duplicates(SHOT) for k in D])
    rows = []
    for f in cands_all:
        x = pd.to_numeric(pooled[f], errors="coerce").dropna().values
        lo, hi = cs.to_coded(np.percentile(x, SUPPORT_PCT), f)
        rows.append((f, float(lo), float(hi)))
    rows.sort(key=lambda r: r[2] - r[1])
    fig, ax = plt.subplots(figsize=(90 * MM, (20 + 3.6 * len(rows)) * MM))
    for j, (f, lo, hi) in enumerate(rows):
        ax.add_patch(Rectangle((-1, j - 0.34), 2, 0.68, color=C_SETUP, lw=0))
        ax.add_patch(Rectangle((lo, j - 0.34), max(hi - lo, 0.012), 0.68, color="#52514e", lw=0))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label(r[0]) for r in rows], fontsize=6.5)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("Set-up sheet units (set-up tolerance = ±1)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color=C_SETUP), Rectangle((0, 0), 1, 1, color="#52514e")],
              labels=["Set-up tolerance", "Production, 1st to 99th percentile"], loc="upper center",
              bbox_to_anchor=(0.4, -0.07 - 1.0 / len(rows)), ncol=1, fontsize=6.5)
    save(fig, "Fig2_RangeUsed")


def fig_cpk_curves(REF, W, cs):
    J = W[W.characteristic == "Joint"].set_index("signal")
    signals = list(dict.fromkeys(f for k in ("GD", "TF") for f in REF[k]["selected"]))
    n = len(signals)
    ncol = 4 if n > 6 else 3
    nrow = int(math.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(190 * MM, (46 * nrow + 12) * MM), squeeze=False)
    fig.subplots_adjust(wspace=0.36, hspace=0.75)
    for idx, (ax, f) in enumerate(zip(axes.ravel(), signals)):
        r = J.loc[f]
        ax.axvspan(-1, 1, color=C_SETUP, lw=0, zorder=0)
        ax.axvspan(r.support_lo, r.support_hi, color=C_DATA, lw=0, zorder=0, alpha=0.75)
        if np.isfinite(r.win_lo):
            ax.add_patch(Rectangle((r.win_lo, 0), r.win_hi - r.win_lo, 0.055,
                                   transform=ax.get_xaxis_transform(), color=C_WIN_X, lw=0))
            ax.add_patch(Rectangle((r.conf_lo, 0), r.conf_hi - r.conf_lo, 0.055,
                                   transform=ax.get_xaxis_transform(), color=C_WIN, lw=0))
        top = 2.0
        for key in ("GD", "TF"):
            M = REF[key]
            if f not in M["selected"]:
                continue
            c = np.clip(curve(M, f, cs)["cpk"], 0, None)
            s_lo, s_hi = M["support"][f]
            a_lo, a_hi = M["assess"][f]
            ins = (U >= s_lo) & (U <= s_hi)
            ext = (U >= a_lo) & (U <= a_hi)
            ax.plot(U[ext], c[ext], color=CHAR_COLOR[key], lw=0.9, ls=(0, (3, 2)))
            ax.plot(U[ins], c[ins], color=CHAR_COLOR[key], lw=1.9)
            top = max(top, float(np.nanmax(c[ext])) * 1.15)
        ax.axhline(CPK_TARGET, color=C_BAD, lw=0.8)
        ax.set_ylim(0, top)
        ax.set_xlim(-2.0, 2.0)
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_title(f"({chr(97 + idx)}) {label(f)}", loc="left", fontsize=7.4)
        ax.set_xlabel("Set-up sheet units", fontsize=7)
        ax.set_ylabel("Predicted Cpk", fontsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    handles = [Line2D([], [], color=C_GD, lw=1.9), Line2D([], [], color=C_TF, lw=1.9),
               Line2D([], [], color=C_TEXT2, lw=0.9, ls=(0, (3, 2))), Line2D([], [], color=C_BAD, lw=0.8),
               Rectangle((0, 0), 1, 1, color=C_SETUP), Rectangle((0, 0), 1, 1, color=C_DATA),
               Rectangle((0, 0), 1, 1, color=C_WIN), Rectangle((0, 0), 1, 1, color=C_WIN_X)]
    fig.legend(handles, ["Gear diameter", "Tensile force", "Extrapolated", "Cpk = 1.33", "Set-up tolerance",
                         "Data range", "Joint window, confirmed", "Joint window, extrapolated"],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=6.6,
               handlelength=1.8, columnspacing=1.4)
    fig.subplots_adjust(top=1 - 0.32 / nrow)
    save(fig, "Fig4_CpkCurves")


def _num(v):
    return f"{v:+.2f}".replace("-", "−")


def fig_windows(W):
    J = W[W.characteristic == "Joint"].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(120 * MM, (18 + 9.5 * len(J)) * MM))
    for j, r in J.iterrows():
        ax.add_patch(Rectangle((-1, j - 0.36), 2, 0.72, color=C_SETUP, lw=0))
        ax.add_patch(Rectangle((r.support_lo, j - 0.36), r.support_hi - r.support_lo, 0.72,
                               color=C_DATA, lw=0))
        if np.isfinite(r.win_lo):
            ax.add_patch(Rectangle((r.win_lo, j - 0.13), r.win_hi - r.win_lo, 0.26, color=C_WIN_X, lw=0))
            ax.add_patch(Rectangle((r.conf_lo, j - 0.13), r.conf_hi - r.conf_lo, 0.26, color=C_WIN, lw=0))
            for side, val in (("limit_lo", r.win_lo), ("limit_hi", r.win_hi)):
                if r[side] == "capability":
                    ax.plot([val, val], [j - 0.36, j + 0.36], color=C_BAD, lw=1.5, solid_capstyle="butt")
        ax.text(2.1, j + 0.17, r.short, va="center", ha="left", fontsize=6.8, color=C_TEXT, clip_on=False)
        ax.text(2.1, j - 0.2, f"Confirmed {_num(r.conf_lo)} to {_num(r.conf_hi)}, "
                f"full {_num(r.win_lo)} to {_num(r.win_hi)}",
                va="center", ha="left", fontsize=6.2, color=C_TEXT2, clip_on=False)
    ax.set_yticks(range(len(J)))
    ax.set_yticklabels([f"{label(f)} ({u.replace('+', ', ')})" for f, u in zip(J.signal, J.used_by)],
                       fontsize=7)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-0.7, len(J) - 0.3)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.axvline(0, color="#8a8984", lw=0.6)
    ax.set_xlabel("Set-up sheet units (set value = 0, set-up tolerance = ±1)")
    ax.grid(visible=False)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color=C_SETUP), Rectangle((0, 0), 1, 1, color=C_DATA),
                       Rectangle((0, 0), 1, 1, color=C_WIN), Rectangle((0, 0), 1, 1, color=C_WIN_X),
                       Line2D([], [], color=C_BAD, lw=1.5)],
              labels=["Set-up tolerance", "Data range", "Window, confirmed", "Window, extrapolated",
                      "Capability limit (Cpk = 1.33)"],
              loc="upper center", bbox_to_anchor=(0.5, -0.45 / len(J) - 0.1), ncol=3, fontsize=6.5)
    save(fig, "Fig5_JointWindows")


def fig_lot_study(S):
    fig, axes = plt.subplots(2, 2, figsize=(190 * MM, 136 * MM))
    fig.subplots_adjust(wspace=0.28, hspace=0.74, bottom=0.11)
    panels = [("error_ratio", "Error ratio on later lots", "(a) Prediction error on later lots", 1.0, "{:.2f}"),
              ("gap_pred", "Predicted minus observed Cpk", "(b) Capability forecast for later lots", 0.0,
               "{:+.2f}"),
              ("window_agreement", "Window agreement (0 to 1)", "(c) Agreement with the all-lot windows", None,
               "{:.2f}"),
              ("coverage_new", "Later shots inside the window", "(d) Coverage of later production", None,
               "{:.0%}")]
    ks = sorted(S["lots"].unique())
    for ax, (col, ylab, title, ref, fmt) in zip(axes.ravel(), panels):
        for j, key in enumerate(("GD", "TF")):
            g = S[S.characteristic == key].groupby("lots")[col]
            med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
            x = np.arange(len(ks)) + (j - 0.5) * 0.16
            ax.vlines(x, q1.values, q3.values, color=CHAR_COLOR[key], lw=2.4, alpha=0.35)
            ax.plot(x, med.values, "-o", color=CHAR_COLOR[key], lw=1.4, ms=4.5,
                    label=CHARACTERISTICS[key]["name"], mec="white", mew=0.7, zorder=3)
            # medians printed under the axis
            for xi, v in zip(np.arange(len(ks)), med.values):
                ax.text(xi, -0.2 - 0.085 * j, fmt.format(v).replace("-", "−"), transform=ax.get_xaxis_transform(),
                        ha="center", va="center", fontsize=6.4, color=CHAR_COLOR[key], clip_on=False)
            ax.text(-0.5, -0.2 - 0.085 * j, key, transform=ax.get_xaxis_transform(), ha="right", va="center",
                    fontsize=6.4, color=CHAR_COLOR[key], fontweight="bold", clip_on=False)
            if col == "gap_pred":
                gt = S[S.characteristic == key].groupby("lots")["gap_training"].median()
                ax.plot(x, gt.values, ls=(0, (2.5, 1.5)), marker="o", color=CHAR_COLOR[key], lw=0.9, ms=3.6,
                        mfc="white", mew=0.9, zorder=2,
                        label=f"{CHARACTERISTICS[key]['name']}, without model")
        if ref is not None:
            ax.axhline(ref, color="#8a8984", lw=0.8, zorder=0)
        if col == "coverage_new":
            ax.set_ylim(-0.03, 1.05)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        if col == "window_agreement":
            ax.set_ylim(-0.03, 1.05)
        gd2 = S[(S.characteristic == "GD") & (S.lots == 2)]
        if col in ("window_agreement", "coverage_new") and len(gd2):
            share = float((gd2.cpk_pred < CPK_TARGET).mean())
            ax.text(0.02, 0.98, f"Gear diameter with two material lots: no window\nin {share:.0%} of the training sets",
                    transform=ax.transAxes, fontsize=6.2, color=C_TEXT2, ha="left", va="top")
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlim(-0.5, len(ks) - 0.5)
        ax.set_xlabel("Material lots in the training data")
        ax.xaxis.set_label_coords(0.5, -0.37)
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0, 0].legend(loc="upper right")
    h, lab = axes[0, 1].get_legend_handles_labels()
    axes[0, 1].legend([h[1], h[3]], [lab[1], lab[3]], loc="upper right", fontsize=6.4)
    save(fig, "Fig6_LotResampling")


def curve_distance(c, ref_mean, ref_support, scale):
    """RMS distance between a training-set curve and the all-lot curve over
    the part of the data range that both cover."""
    s_lo, s_hi = c["support"]
    m = (U >= max(s_lo, ref_support[0])) & (U <= min(s_hi, ref_support[1]))
    if m.sum() < 2:
        return np.nan
    return float(np.sqrt(np.mean((np.array(c["mean"])[m] - ref_mean[m]) ** 2))) * scale


def fig_example_curves(CURVES, REF, cs):
    fig, axes = plt.subplots(2, 2, figsize=(190 * MM, 118 * MM), sharey="row")
    fig.subplots_adjust(wspace=0.1, hspace=0.62)
    C_FLAT = "#a8a69e"
    stats_rows = []
    for row, key in enumerate(("GD", "TF")):
        ref = REF[key]
        f0 = ref["selected"][0]
        ref_c = curve(ref, f0, cs)
        unit = CHARACTERISTICS[key]["unit"]
        scale = 1000.0 if unit == "mm" else 1.0
        yunit = "µm" if unit == "mm" else unit
        base = float(np.interp(0.0, U, ref_c["mean"]))
        solid = []
        for col, k in enumerate((1, 8)):
            ax = axes[row, col]
            ax.axvspan(-1, 1, color=C_SETUP, lw=0, zorder=0)
            sets = [c for c in CURVES[key] if c["lots"] == k]
            for c in sets:
                m = (np.array(c["mean"]) - base) * scale
                s_lo, s_hi = c["support"]
                ins = (U >= s_lo) & (U <= s_hi)
                sel = c.get("selected", True)
                ax.plot(U[ins], m[ins], color=CHAR_COLOR[key] if sel else C_FLAT,
                        lw=1.1 if sel else 0.9, alpha=0.8 if sel else 0.9, zorder=2 if sel else 1)
                solid.extend(m[ins].tolist())
            r = (ref_c["mean"] - base) * scale
            s_lo, s_hi = ref["support"][f0]
            a_lo, a_hi = ref["assess"][f0]
            ins = (U >= s_lo) & (U <= s_hi)
            ext = (U >= a_lo) & (U <= a_hi)
            ax.plot(U[ext], r[ext], color=C_TEXT, lw=0.9, ls=(0, (3, 2)), zorder=3)
            ax.plot(U[ins], r[ins], color=C_TEXT, lw=2.0, zorder=3)
            solid.extend(r[ext].tolist())
            n_sel = sum(c.get("selected", True) for c in sets)
            dist = np.nanmedian([curve_distance(c, ref_c["mean"], (s_lo, s_hi), scale) for c in sets])
            levels = []
            for c in sets:
                ins_c = (U >= c["support"][0]) & (U <= c["support"][1])
                levels.append(float(np.mean((np.array(c["mean"])[ins_c] - base) * scale)))
            stats_rows.append(dict(characteristic=key, signal=f0, lots=k, sets=len(sets), selected=n_sel,
                                   median_distance=dist, level_span=max(levels) - min(levels), unit=yunit))
            ax.text(0.02, 0.04, f"Signal selected in {n_sel} of {len(sets)} sets\n"
                    f"Median distance to all-lot curve: {dist:.0f} {yunit}",
                    transform=ax.transAxes, fontsize=6.4, color=C_TEXT2, ha="left", va="bottom",
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2), zorder=4)
            ax.set_xlim(-2.0, 2.0)
            ax.set_xticks([-2, -1, 0, 1, 2])
            ax.set_xlabel(f"{label(f0)} (set-up sheet units)")
            name = CHARACTERISTICS[key]["name"]
            ax.set_title(f"({'abcd'[2 * row + col]}) {name}, training data from "
                         f"{'one material lot' if k == 1 else 'eight material lots'}", loc="left")
        lo_, hi_ = min(solid), max(solid)
        pad = 0.18 * (hi_ - lo_)
        axes[row, 0].set_ylim(lo_ - 1.9 * pad, hi_ + pad)
        axes[row, 0].set_ylabel(f"Change of predicted mean ({yunit})")
    handles = [Line2D([], [], color=C_GD, lw=1.1), Line2D([], [], color=C_TF, lw=1.1),
               Line2D([], [], color=C_FLAT, lw=0.9), Line2D([], [], color=C_TEXT, lw=2.0),
               Line2D([], [], color=C_TEXT, lw=0.9, ls=(0, (3, 2))), Rectangle((0, 0), 1, 1, color=C_SETUP)]
    fig.legend(handles, ["Training set, signal selected (GD)", "Training set, signal selected (TF)",
                         "Training set, signal not selected", "All 18 material lots",
                         "All 18 material lots, extrapolated", "Set-up tolerance"],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=6.8)
    fig.subplots_adjust(top=0.86)
    save(fig, "Fig7_LearnedCurves")
    pd.DataFrame(stats_rows).to_csv(os.path.join(OUT_DIR, "tables", "Table_LearnedCurves.csv"), index=False)


def draw_figures(D, ETA, cs, cands_all, S, CURVES, REF, W):
    fig_workflow()
    fig_range(D, cs, cands_all)
    fig_lots(D, ETA)
    fig_cpk_curves(REF, W, cs)
    fig_windows(W)
    fig_lot_study(S)
    fig_example_curves(CURVES, REF, cs)


def load_figure_data():
    with open(os.path.join(OUT_DIR, "figure_data.pkl"), "rb") as fh:
        FD = pickle.load(fh)
    # prefer the csv if it is there, so a lot study from another computer can be dropped in
    path = os.path.join(OUT_DIR, "tables", "Table_LotStudy_AllRuns.csv")
    if os.path.exists(path):
        FD["S"] = pd.read_csv(path)
    return FD


# --- Main ---------------------------------------------------------------------

def main():
    global N_DRAWS, LOTS_IN_TRAINING, EPOCHS, DATA_DIR, OUT_DIR
    ap = argparse.ArgumentParser(description="Process tolerance windows with an additive KAN")
    ap.add_argument("--data", default=DATA_DIR, help="folder with the input files (default: data)")
    ap.add_argument("--out", default=OUT_DIR, help="folder for the results (default: results)")
    ap.add_argument("--quick", action="store_true", help="short test run with fewer epochs and training sets")
    ap.add_argument("--draws", type=int, default=None, help="random training sets per number of material lots")
    ap.add_argument("--env", action="store_true", help="print the software environment and stop")
    ap.add_argument("--figures", action="store_true",
                    help="redraw all figures from <out>/figure_data.pkl without training")
    args = ap.parse_args()
    DATA_DIR, OUT_DIR = os.path.abspath(args.data), os.path.abspath(args.out)
    if args.quick:
        N_DRAWS, LOTS_IN_TRAINING, EPOCHS = 3, [1, 8], 600
    if args.draws:
        N_DRAWS = args.draws
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    ENV = environment()
    if args.env:
        print(json.dumps(ENV, indent=2))
        return
    for sub in ("tables", "figures"):
        os.makedirs(os.path.join(OUT_DIR, sub), exist_ok=True)
    if args.figures:
        draw_figures(**load_figure_data())
        print("Figures redrawn in", os.path.join(OUT_DIR, "figures"))
        return

    t_start = time.time()
    log("Process tolerance windows with an additive Kolmogorov-Arnold network (AKAN)")
    log("Environment: " + json.dumps(ENV))
    with open(os.path.join(OUT_DIR, "environment.txt"), "w") as fh:
        fh.write(json.dumps(ENV, indent=2) + "\n")
    spec = read_spec()
    D, INFO = {}, {}
    for key in CHARACTERISTICS:
        D[key], INFO[key] = load_characteristic(key)
        log(f"  {key}: {INFO[key]}")
    pooled = pd.concat([D[k].drop_duplicates(SHOT) for k in D], ignore_index=True)
    cs = CodedSpace(pooled)
    CANDS = {k: candidate_signals(D[k], cs) for k in D}
    cands_all = sorted(set(CANDS["GD"]) | set(CANDS["TF"]))
    ETA = {k: eta_squared_lot(D[k]) for k in D}

    # how much of each set-up tolerance production actually used (Fig. 2)
    rng_rows = []
    for f in cands_all:
        x = pd.to_numeric(pooled.drop_duplicates(SHOT)[f], errors="coerce").dropna().values
        lo, hi = cs.to_coded(np.percentile(x, SUPPORT_PCT), f)
        rng_rows.append(dict(signal=f, label=label(f), type=signal_type(f), data_lo=float(lo), data_hi=float(hi),
                             share_of_setup_band=float((min(hi, 1) - max(lo, -1)) / 2),
                             shots_outside_setup=float(np.mean(np.abs(cs.to_coded(x, f)) > 1))))
    RANGE = pd.DataFrame(rng_rows).sort_values("share_of_setup_band")
    RANGE.to_csv(os.path.join(OUT_DIR, "tables", "Table_RangeUsed.csv"), index=False)
    N = dict(environment=ENV, info=INFO, eta_lot=ETA, range_used=RANGE.to_dict("records"),
             candidates={k: len(v) for k, v in CANDS.items()}, cpk_target=CPK_TARGET,
             budget={k: v["budget"] for k, v in CHARACTERISTICS.items()})

    # reference models on all material lots
    REF, rows_ref, rows_rank = {}, [], []
    for key in D:
        lsl, usl = spec[key]
        log(f"Reference model {key} on all {D[key][LOT].nunique()} material lots")
        M = build_model(D[key], CANDS[key], lsl, usl, cs)
        REF[key] = M
        # two-layer KAN on the same signals, only as a check of the additive form
        deep = build_model(D[key], CANDS[key], lsl, usl, cs, hidden=(4,), selected=M["selected"])
        y_obs_cpk = observed_cpk(D[key], lsl, usl)
        shots_per_lot = D[key].groupby(LOT)[SHOT].nunique()
        rows_ref.append(dict(characteristic=key, name=CHARACTERISTICS[key]["name"],
                             parts=INFO[key]["parts"], shots=INFO[key]["shots"], lots=INFO[key]["lots"],
                             shots_per_lot_min=int(shots_per_lot.min()),
                             shots_per_lot_median=float(shots_per_lot.median()),
                             shots_per_lot_max=int(shots_per_lot.max()),
                             spec="two-sided" if (lsl is not None and usl is not None) else "lower limit only",
                             eta_lot=ETA[key], cpk_observed=y_obs_cpk, candidates=len(CANDS[key]),
                             after_filter=M["n_after_filter"], selected="|".join(M["selected"]),
                             rmse_lot_cv=M["sigma"], rmse_lot_cv_twolayer=deep["sigma"],
                             cpk_pred_op=cpk_at_operating_point(M)))
        rk = M["ranking"].copy()
        rk.insert(0, "characteristic", key)
        rows_rank.append(rk)
        log(f"  selected {M['selected']}, lot-CV RMSE {M['sigma']:.4g}, "
            f"two-layer RMSE {deep['sigma']:.4g}, Cpk observed {y_obs_cpk:.2f}")
    T_ref = pd.DataFrame(rows_ref)
    T_ref.to_csv(os.path.join(OUT_DIR, "tables", "Table_Datasets_and_Models.csv"), index=False)
    pd.concat(rows_rank).to_csv(os.path.join(OUT_DIR, "tables", "Table_SignalRanking.csv"), index=False)

    # windows per characteristic
    rows_w = []
    for key in D:
        M = REF[key]
        for f in M["selected"]:
            w = window(M, f, cs)
            rows_w.append(dict(characteristic=key, signal=f, label=label(f), type=signal_type(f),
                               support_lo=M["support"][f][0], support_hi=M["support"][f][1],
                               assess_lo=w["assess_lo"], assess_hi=w["assess_hi"],
                               op=M["op_coded"][f], win_lo=w["lo"], win_hi=w["hi"],
                               conf_lo=w["conf_lo"], conf_hi=w["conf_hi"],
                               limit_lo=w["limit_lo"], limit_hi=w["limit_hi"],
                               cpk_at_minus1=w["cpk_m1"], cpk_at_plus1=w["cpk_p1"],
                               cpk_min_in_data=w["cpk_min_data"]))
    W = pd.DataFrame(rows_w)

    # joint window = intersection over the characteristics that use the signal
    joint = []
    for f in dict.fromkeys(W.signal):
        s = W[W.signal == f].reset_index(drop=True)
        i_lo, i_hi = int(s.win_lo.fillna(np.inf).idxmax()), int(s.win_hi.fillna(-np.inf).idxmin())
        lo, hi = s.win_lo.max(), s.win_hi.min()
        if s.win_lo.isna().any() or not (np.isfinite(lo) and np.isfinite(hi)) or lo > hi:
            lo = hi = np.nan
        lim_lo, lim_hi = s.limit_lo[i_lo], s.limit_hi[i_hi]
        slo, shi = s.support_lo.max(), s.support_hi.min()
        clo, chi = (max(lo, slo), min(hi, shi)) if np.isfinite(lo) else (np.nan, np.nan)
        if not np.isfinite(lo):
            rec = "No capable range found"
        else:
            parts = []
            if lim_lo == "capability" and lo > -1 + 1e-9:
                parts.append(f"lower limit to {lo:+.2f}")
            if lim_hi == "capability" and hi < 1 - 1e-9:
                parts.append(f"upper limit to {hi:+.2f}")
            open_ends = []
            if lim_lo == "evidence" and lo > -1 + 1e-9:
                open_ends.append(f"below {lo:+.2f}")
            if lim_hi == "evidence" and hi < 1 - 1e-9:
                open_ends.append(f"above {hi:+.2f}")
            if parts:
                rec = "Tighten " + " and ".join(parts)
            elif open_ends:
                rec = "Keep, untested " + " and ".join(open_ends)
            elif clo <= -1 + 1e-9 and chi >= 1 - 1e-9:
                rec = "Keep, data cover the tolerance"
            else:
                rec = "Keep, edges extrapolated"
        joint.append(dict(characteristic="Joint", signal=f, label=label(f), type=signal_type(f),
                          used_by="+".join(s.characteristic), support_lo=slo, support_hi=shi,
                          win_lo=lo, win_hi=hi, conf_lo=clo, conf_hi=chi, limit_lo=lim_lo, limit_hi=lim_hi,
                          cpk_at_minus1=s.cpk_at_minus1.min(), cpk_at_plus1=s.cpk_at_plus1.min(),
                          data_share_of_setup=max(0.0, min(shi, 1) - max(slo, -1)) / 2,
                          recommendation=rec, short=short_rec(rec)))
    W = pd.concat([W, pd.DataFrame(joint)], ignore_index=True)
    W.to_csv(os.path.join(OUT_DIR, "tables", "Table_Windows_Coded.csv"), index=False)

    # the same windows in machine units, for use at the machine. This file holds
    # real set-up values, so keep it private if your set-up sheet is confidential.
    mu_rows = []
    for _, r in W[W.characteristic == "Joint"].iterrows():
        f, i = r.signal, cs.info[r.signal]

        def conv(u, f=f):
            return float(cs.from_coded(u, f)) if np.isfinite(u) else np.nan

        mu_rows.append(dict(signal=f, label=label(f), setup_sheet=i["sheet"], setup_min=i["tol_min"],
                            setup_max=i["tol_max"], center=i["nominal"], data_min=conv(r.support_lo),
                            data_max=conv(r.support_hi), window_min=conv(r.win_lo), window_max=conv(r.win_hi),
                            confirmed_min=conv(r.conf_lo), confirmed_max=conv(r.conf_hi),
                            lower_end_set_by=r.limit_lo, upper_end_set_by=r.limit_hi,
                            recommendation=r.recommendation))
    pd.DataFrame(mu_rows).to_csv(os.path.join(OUT_DIR, "tables", "Windows_MachineUnits.csv"), index=False)

    # joint assessment: all selected signals vary at the same time
    rng = np.random.RandomState(RANDOM_STATE)
    Jw = W[W.characteristic == "Joint"].set_index("signal")

    def scenarios(M):
        return {
            "Set-up tolerance, all signals": {f: (-1.0, 1.0) for f in M["selected"]},
            "AKAN window, confirmed segment": {f: (Jw.loc[f, "conf_lo"], Jw.loc[f, "conf_hi"])
                                               for f in M["selected"]},
            "AKAN window, including extrapolated segment": {f: (Jw.loc[f, "win_lo"], Jw.loc[f, "win_hi"])
                                                            for f in M["selected"]},
        }

    mc_rows = []
    for key in D:
        M = REF[key]
        mc_rows.append(dict(characteristic=key, scenario="Current production (measured)",
                            cpk_worst_cavity=observed_cpk(D[key], *spec[key])))
        for name, wins in scenarios(M).items():
            mc_rows.append(dict(characteristic=key, scenario=name, cpk_worst_cavity=monte_carlo(M, wins, cs, rng)))
    MC = pd.DataFrame(mc_rows)
    MC.to_csv(os.path.join(OUT_DIR, "tables", "Table_JointCheck.csv"), index=False)
    log("Joint check\n" + MC.to_string(index=False))

    # is the number of Monte Carlo draws large enough? repeat with fresh seeds
    chk_rows = []
    for key in D:
        M = REF[key]
        for name, wins in scenarios(M).items():
            for n_draw in MC_CHECK_SIZES:
                vals = [monte_carlo(M, wins, cs, np.random.RandomState(1000 + i_rep), n_draw)
                        for i_rep in range(MC_CHECK_REPEATS)]
                chk_rows.append(dict(characteristic=key, scenario=name, draws=n_draw, repeats=MC_CHECK_REPEATS,
                                     cpk_mean=float(np.mean(vals)), cpk_sd=float(np.std(vals, ddof=1)),
                                     cpk_range=float(np.max(vals) - np.min(vals))))
    MCC = pd.DataFrame(chk_rows)
    MCC.to_csv(os.path.join(OUT_DIR, "tables", "Table_MonteCarloDraws.csv"), index=False)
    log("Monte Carlo draws check\n" + MCC.round(4).to_string(index=False))

    TO = tradeoff(REF, Jw, cs)
    TO.to_csv(os.path.join(OUT_DIR, "tables", "Table_TradeOff.csv"), index=False)
    log("Trade-off on shared signals\n" + TO.round(3).to_string(index=False))

    # material-lot resampling study
    S_all, CURVES = [], {}
    for key in D:
        log(f"Material-lot resampling study {key}: {CHARACTERISTICS[key]['budget']} shots per training set, "
            f"material lots {LOTS_IN_TRAINING}, {N_DRAWS} random training sets each")
        S, cv = lot_study(key, D[key], CANDS[key], spec[key], cs, REF[key], N_DRAWS, LOTS_IN_TRAINING)
        S_all.append(S)
        CURVES[key] = cv
    S = pd.concat(S_all, ignore_index=True)
    S.to_csv(os.path.join(OUT_DIR, "tables", "Table_LotStudy_AllRuns.csv"), index=False)

    def q1(s):
        return s.quantile(0.25)

    def q3(s):
        return s.quantile(0.75)

    agg = S.groupby(["characteristic", "lots"]).agg(
        runs=("draw", "count"), shots_per_lot=("shots_per_lot", "first"),
        rmse_new_median=("rmse_new", "median"),
        error_ratio_median=("error_ratio", "median"), error_ratio_q1=("error_ratio", q1),
        error_ratio_q3=("error_ratio", q3),
        coverage_q1=("coverage_new", q1), coverage_q3=("coverage_new", q3),
        cpk_pred_q1=("cpk_pred", q1), cpk_pred_q3=("cpk_pred", q3),
        cpk_training_median=("cpk_training", "median"), cpk_pred_median=("cpk_pred", "median"),
        cpk_new_median=("cpk_new", "median"), gap_pred_median=("gap_pred", "median"),
        gap_pred_q1=("gap_pred", q1), gap_pred_q3=("gap_pred", q3),
        gap_training_median=("gap_training", "median"),
        agreement_median=("window_agreement", "median"),
        agreement_q1=("window_agreement", q1), agreement_q3=("window_agreement", q3),
        coverage_median=("coverage_new", "median")).reset_index()
    agg.to_csv(os.path.join(OUT_DIR, "tables", "Table_LotStudy_Summary.csv"), index=False)
    log("Material-lot resampling summary\n" + agg.round(3).to_string(index=False))

    FD = dict(D=D, ETA=ETA, cs=cs, cands_all=cands_all, S=S, CURVES=CURVES, REF=REF, W=W)
    with open(os.path.join(OUT_DIR, "figure_data.pkl"), "wb") as fh:
        pickle.dump(FD, fh)
    draw_figures(**FD)

    # every number quoted in the paper, in one file
    N.update(reference=T_ref.to_dict("records"), windows=W.to_dict("records"),
             joint_check=MC.to_dict("records"), mc_draws_check=MCC.to_dict("records"),
             tradeoff=TO.to_dict("records"), lot_study=agg.to_dict("records"),
             runtime_min=(time.time() - t_start) / 60)
    with open(os.path.join(OUT_DIR, "manuscript_numbers.json"), "w") as fh:
        json.dump(N, fh, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else o)
    with open(os.path.join(OUT_DIR, "run_log.txt"), "w") as fh:
        fh.write("\n".join(LOG))
    log(f"Finished in {(time.time() - t_start) / 60:.1f} min. Results in {OUT_DIR}")


if __name__ == "__main__":
    main()
