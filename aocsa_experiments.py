"""
Experiments for AOCSA paper (Complete & Corrected Version).

Features:
- 13 classical benchmark functions F1..F13, D = 30
- Algorithms: CSA (base), PSO, GWO, WOA, HHO, AOCSA
- Ablation: CSA, CSA+OBL, CSA+Adaptive, AOCSA (including direct AOCSA vs CSA+OBL test)
- Equal budget: MAX_FES = N * T_NOMINAL = 30,000 evaluations for every run
- Effective horizon adjustment (T_eff) for OBL variants so adaptive schedules reach final bounds
- Holm-Bonferroni multiple-testing correction on Wilcoxon signed-rank p-values
- Saves tables.txt, raw_results.csv, and convergence_curves.png in 'results/'
"""

import os
import csv
import time
import itertools
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import wilcoxon
from scipy.special import gamma

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# ----------------------------------------------------------------------------
# Experimental configuration
# ----------------------------------------------------------------------------
D = 30
N = 30
T_NOMINAL = 1000
MAX_FES = N * T_NOMINAL          # 30,000 evaluations for all algorithms
RUNS = 30
P_OBL = 0.1                      # OBL probability during run
FL_RNG = (0.5, 2.0)              # adaptive flight-length range
AP_RNG = (0.05, 0.9)             # adaptive awareness-probability range
ALPHA = 0.05

RESULTS_DIR = "results"
CONV_FIDS = [1, 5, 9, 13]        # functions for convergence plots
CONV_POINTS = 100                # checkpoints along MAX_FES

# ----------------------------------------------------------------------------
# 1. Benchmark functions F1..F13 (classical set, D = 30)
# ----------------------------------------------------------------------------
def f1(x):   # Sphere
    return np.sum(x ** 2)

def f2(x):   # Schwefel 2.22
    a = np.abs(x)
    return np.sum(a) + np.prod(a)

def f3(x):   # Schwefel 1.2
    return np.sum(np.cumsum(x) ** 2)

def f4(x):   # Schwefel 2.21
    return np.max(np.abs(x))

def f5(x):   # Rosenbrock
    return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1.0) ** 2)

def f6(x):   # Step
    return np.sum(np.floor(x + 0.5) ** 2)

def f7(x):   # Quartic with noise
    i = np.arange(1, len(x) + 1)
    return np.sum(i * x ** 4) + np.random.random()

def f8(x):   # Schwefel 2.26
    return np.sum(-x * np.sin(np.sqrt(np.abs(x))))

def f9(x):   # Rastrigin
    return np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x) + 10.0)

def f10(x):  # Ackley
    n = len(x)
    return (-20.0 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / n))
            - np.exp(np.sum(np.cos(2.0 * np.pi * x)) / n) + 20.0 + np.e)

def f11(x):  # Griewank
    i = np.arange(1, len(x) + 1)
    return np.sum(x ** 2) / 4000.0 - np.prod(np.cos(x / np.sqrt(i))) + 1.0

def _u(x, a, k, m):
    return np.where(x > a, k * (x - a) ** m,
                    np.where(x < -a, k * (-x - a) ** m, 0.0))

def f12(x):  # Penalized 1
    n = len(x)
    y = 1.0 + (x + 1.0) / 4.0
    term = (10.0 * np.sin(np.pi * y[0]) ** 2
            + np.sum((y[:-1] - 1.0) ** 2 * (1.0 + 10.0 * np.sin(np.pi * y[1:]) ** 2))
            + (y[-1] - 1.0) ** 2)
    return np.pi / n * term + np.sum(_u(x, 10.0, 100.0, 4))

def f13(x):  # Penalized 2
    term = (np.sin(3.0 * np.pi * x[0]) ** 2
            + np.sum((x[:-1] - 1.0) ** 2 * (1.0 + np.sin(3.0 * np.pi * x[1:]) ** 2))
            + (x[-1] - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * x[-1]) ** 2))
    return 0.1 * term + np.sum(_u(x, 5.0, 100.0, 4))

BENCH = {
    1:  ("Sphere",        f1,  -100.0,  100.0, 0.0),
    2:  ("Schwefel2.22",  f2,   -10.0,   10.0, 0.0),
    3:  ("Schwefel1.2",   f3,  -100.0,  100.0, 0.0),
    4:  ("Schwefel2.21",  f4,  -100.0,  100.0, 0.0),
    5:  ("Rosenbrock",    f5,   -30.0,   30.0, 0.0),
    6:  ("Step",          f6,  -100.0,  100.0, 0.0),
    7:  ("Quartic+noise", f7,    -1.28,   1.28, 0.0),
    8:  ("Schwefel2.26",  f8,  -500.0,  500.0, -418.9829 * D),
    9:  ("Rastrigin",     f9,    -5.12,   5.12, 0.0),
    10: ("Ackley",        f10,  -32.0,   32.0, 0.0),
    11: ("Griewank",      f11, -600.0,  600.0, 0.0),
    12: ("Penalized1",    f12,  -50.0,   50.0, 0.0),
    13: ("Penalized2",    f13,  -50.0,   50.0, 0.0),
}

# ----------------------------------------------------------------------------
# 2. Equal-budget wrapper + convergence tracker
# ----------------------------------------------------------------------------
class _BudgetExhausted(Exception):
    pass

class Budget:
    """Counts evaluations, records convergence checkpoints, stops at MAX_FES."""
    def __init__(self, f, max_fes, fmin, record_curve=False):
        self.f = f
        self.max = max_fes
        self.fmin = fmin
        self.n = 0
        self.best = np.inf
        self.record_curve = record_curve
        if record_curve:
            self.step = max_fes // CONV_POINTS
            self.curve = []

    def __call__(self, x):
        if self.n >= self.max:
            raise _BudgetExhausted
        self.n += 1
        v = float(self.f(x))
        if v < self.best:
            self.best = v
        if self.record_curve and (self.n % self.step == 0):
            self.curve.append(max(self.best - self.fmin, 1e-300))
        return v

# ----------------------------------------------------------------------------
# 3. Algorithms
# ----------------------------------------------------------------------------
def csa_core(ev, rng, lo, hi, adaptive, obl):
    fl_min, fl_max = FL_RNG
    ap_min, ap_max = AP_RNG

    # Effective iteration horizon accounts for extra OBL evaluations per generation
    evals_per_gen = N * (1.0 + (P_OBL if obl else 0.0))
    init_evals = (2 * N) if obl else N
    t_eff = max(1.0, (MAX_FES - init_evals) / evals_per_gen)

    X = rng.uniform(lo, hi, (N, D))
    if obl:
        XX = np.vstack([X, lo + hi - X])
        fx = np.array([ev(x) for x in XX])
        idx = np.argsort(fx)[:N]
        X, fit = XX[idx].copy(), fx[idx].copy()
    else:
        fit = np.array([ev(x) for x in X])
    M, mfit = X.copy(), fit.copy()

    for t in itertools.count():
        r = min(t / t_eff, 1.0)
        if adaptive:
            fl = fl_min + (fl_max - fl_min) * (1.0 - r)
            AP = ap_min + (ap_max - ap_min) * r
        else:
            fl, AP = 2.0, 0.1

        Xn = np.empty_like(X)
        for i in range(N):
            j = rng.integers(N)
            if rng.random() >= AP:
                Xn[i] = X[i] + rng.random() * fl * (M[j] - X[i])
            else:
                Xn[i] = rng.uniform(lo, hi, D)
        Xn = np.clip(Xn, lo, hi)

        for i in range(N):
            fn = ev(Xn[i])
            if fn < fit[i]:
                X[i] = Xn[i]
                fit[i] = fn
            if obl and rng.random() < P_OBL:
                xo = np.clip(lo + hi - X[i], lo, hi)
                fo = ev(xo)
                if fo < fit[i]:
                    X[i] = xo
                    fit[i] = fo
            if fit[i] < mfit[i]:
                M[i] = X[i].copy()
                mfit[i] = fit[i]

def pso(ev, rng, lo, hi, w=0.7, c1=1.5, c2=1.5):
    vmax = 0.2 * (hi - lo)
    X = rng.uniform(lo, hi, (N, D))
    V = rng.uniform(-vmax, vmax, (N, D))
    pf = np.array([ev(x) for x in X])
    P = X.copy()
    k = np.argmin(pf)
    g, gf = P[k].copy(), pf[k]
    for _ in itertools.count():
        r1 = rng.random((N, D))
        r2 = rng.random((N, D))
        V = np.clip(w * V + c1 * r1 * (P - X) + c2 * r2 * (g - X), -vmax, vmax)
        X = np.clip(X + V, lo, hi)
        for i in range(N):
            fi = ev(X[i])
            if fi < pf[i]:
                pf[i] = fi
                P[i] = X[i].copy()
        k = np.argmin(pf)
        if pf[k] < gf:
            gf, g = pf[k], P[k].copy()

def gwo(ev, rng, lo, hi):
    X = rng.uniform(lo, hi, (N, D))
    fit = np.array([ev(x) for x in X])
    for t in itertools.count():
        idx = np.argsort(fit)
        leaders = [X[idx[0]].copy(), X[idx[1]].copy(), X[idx[2]].copy()]
        a = 2.0 - 2.0 * min(t / T_NOMINAL, 1.0)
        for i in range(N):
            cands = []
            for L in leaders:
                A = 2.0 * a * rng.random(D) - a
                C = 2.0 * rng.random(D)
                cands.append(L - A * np.abs(C * L - X[i]))
            X[i] = np.clip(np.mean(cands, axis=0), lo, hi)
            fit[i] = ev(X[i])

def woa(ev, rng, lo, hi, b=1.0):
    X = rng.uniform(lo, hi, (N, D))
    fit = np.array([ev(x) for x in X])
    k = np.argmin(fit)
    Xb, fb = X[k].copy(), fit[k]
    for t in itertools.count():
        a = 2.0 - 2.0 * min(t / T_NOMINAL, 1.0)
        for i in range(N):
            r = rng.random()
            A = 2.0 * a * r - a
            C = 2.0 * rng.random()
            p = rng.random()
            l = rng.uniform(-1.0, 1.0)
            if p < 0.5:
                if abs(A) < 1.0:
                    Xn = Xb - A * np.abs(C * Xb - X[i])
                else:
                    Xr = X[rng.integers(N)]
                    Xn = Xr - A * np.abs(C * Xr - X[i])
            else:
                Xn = np.abs(Xb - X[i]) * np.exp(b * l) * np.cos(2.0 * np.pi * l) + Xb
            X[i] = np.clip(Xn, lo, hi)
            fit[i] = ev(X[i])
            if fit[i] < fb:
                fb, Xb = fit[i], X[i].copy()

def _levy(rng, dim, beta=1.5):
    sigma = (gamma(1 + beta) * np.sin(np.pi * beta / 2)
             / (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0.0, sigma, dim)
    v = rng.normal(0.0, 1.0, dim)
    return 0.01 * u / np.abs(v) ** (1 / beta)

def hho(ev, rng, lo, hi):
    X = rng.uniform(lo, hi, (N, D))
    fit = np.array([ev(x) for x in X])
    k = np.argmin(fit)
    Xr, fr = X[k].copy(), fit[k]
    for t in itertools.count():
        Xmean = X.mean(axis=0)
        for i in range(N):
            E0 = 2.0 * rng.random() - 1.0
            E = 2.0 * E0 * (1.0 - min(t / T_NOMINAL, 1.0))
            J = 2.0 * (1.0 - rng.random())
            dive = False
            if abs(E) >= 1.0:
                if rng.random() >= 0.5:
                    Xrand = X[rng.integers(N)]
                    Xn = Xrand - rng.random() * np.abs(Xrand - 2.0 * rng.random() * X[i])
                else:
                    Xn = (Xr - Xmean) - rng.random() * (lo + rng.random() * (hi - lo))
            else:
                r = rng.random()
                dX = Xr - X[i]
                if r >= 0.5 and abs(E) >= 0.5:
                    Xn = dX - E * np.abs(J * Xr - X[i])
                elif r >= 0.5 and abs(E) < 0.5:
                    Xn = Xr - E * np.abs(dX)
                elif r < 0.5 and abs(E) >= 0.5:
                    Xn = Xr - E * np.abs(J * Xr - X[i])
                    dive = True
                else:
                    Xn = Xr - E * np.abs(J * Xr - Xmean)
                    dive = True
            if dive:
                Y = np.clip(Xn, lo, hi)
                fy = ev(Y)
                Z = np.clip(Y + rng.random(D) * _levy(rng, D), lo, hi)
                fz = ev(Z)
                Xn, fn = (Y, fy) if fy < fz else (Z, fz)
            else:
                Xn = np.clip(Xn, lo, hi)
                fn = ev(Xn)
            if fn < fit[i]:
                X[i], fit[i] = Xn, fn
            if fit[i] < fr:
                fr, Xr = fit[i], X[i].copy()

ALGS = {
    "CSA":          lambda ev, rng, lo, hi: csa_core(ev, rng, lo, hi, adaptive=False, obl=False),
    "CSA+OBL":      lambda ev, rng, lo, hi: csa_core(ev, rng, lo, hi, adaptive=False, obl=True),
    "CSA+Adaptive": lambda ev, rng, lo, hi: csa_core(ev, rng, lo, hi, adaptive=True,  obl=False),
    "AOCSA":        lambda ev, rng, lo, hi: csa_core(ev, rng, lo, hi, adaptive=True,  obl=True),
    "PSO":          lambda ev, rng, lo, hi: pso(ev, rng, lo, hi),
    "GWO":          lambda ev, rng, lo, hi: gwo(ev, rng, lo, hi),
    "WOA":          lambda ev, rng, lo, hi: woa(ev, rng, lo, hi),
    "HHO":          lambda ev, rng, lo, hi: hho(ev, rng, lo, hi),
}

MAIN = ["CSA", "PSO", "GWO", "WOA", "HHO", "AOCSA"]
BASE = ["CSA", "PSO", "GWO", "WOA", "HHO"]
ABL = ["CSA", "CSA+OBL", "CSA+Adaptive", "AOCSA"]
ALL = MAIN + ["CSA+OBL", "CSA+Adaptive"]

# ----------------------------------------------------------------------------
# 4. Worker
# ----------------------------------------------------------------------------
def run_one(task):
    alg, fid, seed = task
    name, f, lo, hi, fmin = BENCH[fid]
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    rec = (fid in CONV_FIDS) and (alg in MAIN)
    budget = Budget(f, MAX_FES, fmin, record_curve=rec)
    t0 = time.perf_counter()
    try:
        ALGS[alg](budget, rng, lo, hi)
    except _BudgetExhausted:
        pass
    dt = time.perf_counter() - t0
    curve = budget.curve if rec else None
    return alg, fid, seed, max(budget.best - fmin, 0.0), dt, curve

# ----------------------------------------------------------------------------
# 5. Statistics, Holm-Bonferroni correction, and reporting
# ----------------------------------------------------------------------------
def cell(arr):
    arr = np.asarray(arr)
    return f"{np.mean(arr):.2e} ± {np.std(arr, ddof=1):.2e}"

def wilcoxon_p(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if np.all(a == b):
        return 1.0
    try:
        return float(wilcoxon(a, b, zero_method="zsplit").pvalue)
    except ValueError:
        return 1.0

def holm_adjust(pvals):
    """Apply Holm-Bonferroni step-down correction to a list of p-values."""
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adjusted = [0.0] * m
    prev = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, max(prev, (m - rank) * p))
        adjusted[orig_idx] = adj
        prev = adj
    return adjusted

def sign_of(a, b):
    ma, mb = np.mean(a), np.mean(b)
    if ma < mb:
        return "+"
    if ma > mb:
        return "-"
    return "="

def fmt_p_val(p, a, b):
    star = "*" if p < ALPHA else ""
    return f"{p:.2e}{star} ({sign_of(a, b)})"

def render(title, header, rows):
    allrows = [header] + rows
    w = [max(len(str(r[i])) for r in allrows) for i in range(len(header))]
    lines = [f"\n### {title}",
             " | ".join(str(h).ljust(w[i]) for i, h in enumerate(header)),
             "-+-".join("-" * x for x in w)]
    for r in rows:
        lines.append(" | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))
    return "\n".join(lines)

def build_report(store, times, total_time):
    out = []
    out.append("=" * 85)
    out.append("تنظیمات نهایی آزمایش (با تصحیح Holm-Bonferroni و افق تکرار مؤثر)")
    out.append(f"ابعاد D = {D} | جمعیت N = {N} | بودجه ارزیابی یکسان = {MAX_FES}")
    out.append(f"تعداد اجرای مستقل = {RUNS} (seed = 0..{RUNS-1}) | P_OBL = {P_OBL}")
    out.append(f"بازه fl = {FL_RNG} | بازه AP = {AP_RNG} | سطح معناداری α = {ALPHA}")
    out.append(f"زمان کل اجرای آزمایش‌ها: {total_time/60:.1f} دقیقه")
    out.append("=" * 85)

    # Table 1: Comparison with rivals
    rows = [[f"F{fid}"] + [cell(store[(a, fid)]) for a in MAIN] for fid in BENCH]
    out.append(render("جدول ۱: مقایسه با رقبا — Mean ± Std خطا", ["تابع"] + MAIN, rows))

    # Table 2: Wilcoxon AOCSA vs rivals WITH Holm-Bonferroni correction across 65 tests
    pairs = [(fid, b) for fid in BENCH for b in BASE]
    raw_ps = [wilcoxon_p(store[("AOCSA", fid)], store[(b, fid)]) for fid, b in pairs]
    adj_ps = holm_adjust(raw_ps)
    adj_map = {pair: adj for pair, adj in zip(pairs, adj_ps)}

    rows = []
    for fid in BENCH:
        A = store[("AOCSA", fid)]
        row = [f"F{fid}"] + [fmt_p_val(adj_map[(fid, b)], A, store[(b, fid)]) for b in BASE]
        rows.append(row)
    hdr = ["تابع"] + [f"AOCSA vs {b}" for b in BASE]
    out.append(render("جدول ۲: آزمون ویلکاکسون با تصحیح چندگانه Holm-Bonferroni (* یعنی p_adj < 0.05)", hdr, rows))

    # Table 3: Ablation means
    rows = [[f"F{fid}"] + [cell(store[(a, fid)]) for a in ABL] for fid in BENCH]
    out.append(render("جدول ۳: مطالعه آبلیشن — Mean ± Std خطا", ["تابع"] + ABL, rows))

    # Table 4: Ablation Wilcoxon tests (including direct AOCSA vs CSA+OBL) with Holm correction
    abl_comps = [
        ("CSA+OBL", "CSA"),
        ("CSA+Adaptive", "CSA"),
        ("AOCSA", "CSA"),
        ("AOCSA", "CSA+OBL"),
    ]
    abl_pairs = [(fid, v1, v2) for fid in BENCH for (v1, v2) in abl_comps]
    abl_raw = [wilcoxon_p(store[(v1, fid)], store[(v2, fid)]) for fid, v1, v2 in abl_pairs]
    abl_adj = holm_adjust(abl_raw)
    abl_map = {p: a for p, a in zip(abl_pairs, abl_adj)}

    rows = []
    for fid in BENCH:
        row = [f"F{fid}"] + [
            fmt_p_val(abl_map[(fid, v1, v2)], store[(v1, fid)], store[(v2, fid)])
            for (v1, v2) in abl_comps
        ]
        rows.append(row)
    out.append(render("جدول ۴: آزمون ویلکاکسون مطالعه آبلیشن با تصحیح Holm-Bonferroni",
                      ["تابع", "CSA+OBL vs CSA", "CSA+Adaptive vs CSA", "AOCSA vs CSA", "AOCSA vs CSA+OBL"], rows))

    # Table 5: Runtime
    rows = []
    for fid in BENCH:
        rows.append([f"F{fid}"] +
                    [f"{np.mean(times[(a, fid)]):.3f} ± {np.std(times[(a, fid)], ddof=1):.3f}"
                     for a in ALL])
    avg_row = ["میانگین"] + [f"{np.mean([np.mean(times[(a, fid)]) for fid in BENCH]):.3f}"
                             for a in ALL]
    rows.append(avg_row)
    out.append(render("جدول ۵: زمان اجرای هر اجرا (ثانیه) — Mean ± Std", ["تابع"] + ALL, rows))

    return "\n".join(out)

def save_raw(res, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["algorithm", "function", "seed", "error", "runtime_sec"])
        for alg, fid, seed, err, dt, _ in res:
            w.writerow([alg, f"F{fid}", seed, f"{err:.6e}", f"{dt:.4f}"])

def plot_convergence(curves, path):
    if not HAS_MPL:
        print("کتابخانه matplotlib نصب نیست؛ نمودار رسم نشد.")
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.ravel()
    fes_axis = np.linspace(MAX_FES / CONV_POINTS, MAX_FES, CONV_POINTS)
    styles = {
        "CSA":   ("--", "gray"),
        "PSO":   ("-.", "tab:blue"),
        "GWO":   (":",  "tab:green"),
        "WOA":   ("-.", "tab:orange"),
        "HHO":   ("--", "tab:purple"),
        "AOCSA": ("-",  "tab:red"),
    }
    for idx, fid in enumerate(CONV_FIDS):
        ax = axes[idx]
        name = BENCH[fid][0]
        for alg in MAIN:
            arr = np.array(curves[(alg, fid)])
            mean_c = np.mean(arr, axis=0)
            ls, col = styles[alg]
            lw = 2.2 if alg == "AOCSA" else 1.4
            ax.semilogy(fes_axis, mean_c, linestyle=ls, color=col, linewidth=lw, label=alg)
        ax.set_title(f"F{fid} ({name})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Function Evaluations (FEs)")
        ax.set_ylabel("Mean Best Error (log scale)")
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

# ----------------------------------------------------------------------------
# 6. Main
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)

    tasks = [(a, fid, s) for a in ALL for fid in BENCH for s in range(RUNS)]
    print(f"در حال اجرای {len(tasks)} آزمایش موازی ...")

    t0 = time.perf_counter()
    workers = max(1, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(run_one, tasks, chunksize=4))
    total = time.perf_counter() - t0

    store = defaultdict(list)
    times = defaultdict(list)
    curves = defaultdict(list)
    for alg, fid, seed, err, dt, curve in res:
        store[(alg, fid)].append(err)
        times[(alg, fid)].append(dt)
        if curve is not None:
            curves[(alg, fid)].append(curve)

    report = build_report(store, times, total)
    print(report)

    with open(os.path.join(RESULTS_DIR, "tables.txt"), "w", encoding="utf-8") as fh:
        fh.write(report)
    save_raw(res, os.path.join(RESULTS_DIR, "raw_results.csv"))
    plot_convergence(curves, os.path.join(RESULTS_DIR, "convergence_curves.png"))
    print(f"\nهمه خروجی‌ها در پوشه «{RESULTS_DIR}» ذخیره شدند.")