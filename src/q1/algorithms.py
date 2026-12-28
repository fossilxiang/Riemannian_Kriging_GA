"""
Algorithms for Expensive Black-Box Optimization on Riemannian Manifolds.

All 6 methods operate under IDENTICAL true function evaluation (FE) budgets
and STRICT manifold feasibility, returning an exact per-FE anytime convergence
trace of length `budget`:

  1. P-GA     : Projected Vanilla GA (ambient SBX + polynomial mutation -> project)
  2. R-GA     : Intrinsic Riemannian GA (geodesic crossover + tangent mutation, no surrogate)
  3. RBF-SAEA : Cubic RBF Surrogate-Assisted EA (Regis & Shoemaker style, projected)
  4. EK-GA    : Euclidean Kriging-Assisted GA (ambient Matérn-3/2 GP + same EI/LCB infill + projection)
  5. RBO      : Riemannian Bayesian Optimization (sequential q=1 strictly-PD Riemannian GP + EI)
  6. RK-EA    : Proposed Intrinsic Riemannian Kriging-Assisted Evolutionary Algorithm
                (strictly-PD Spectral/Log-Euclidean/ARD-Product GP + geodesic crossover &
                 multi-scale tangent mutation + adaptive batch EI/LCB portfolio prescreening)

Also provides configurable ablation hooks inside `run_rk_ea(...)` for:
  - kernel_mode ('riemannian_spectral', 'euclidean', 'naive_geodesic')
  - operator_mode ('riemannian', 'ambient')
  - infill_mode ('adaptive_batch', 'ei', 'lcb', 'mean')
  - batch_size q in {1, 2, 4, 8}
  - spectral_L in {8, 15, 25, 35}
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import time
import numpy as np
from scipy.linalg import solve, LinAlgError
from scipy.spatial.distance import cdist
from scipy.stats import norm

from src.q1.manifolds import Manifold
from src.q1.kernels import RiemannianGP
from src.q1.benchmarks import BenchmarkProblem


@dataclass
class RunResult:
    algorithm: str
    benchmark: str
    seed: int
    best_y: float
    best_x: np.ndarray
    history: np.ndarray      # shape (budget,) best-so-far after each true FE
    n_evals: int
    wall_time: float
    extra: Dict[str, float]


# ═══════════════════════════════════════════════════════════════════════
#  Shared Acquisition & Evolutionary Operator Utilities
# ═══════════════════════════════════════════════════════════════════════

def expected_improvement(
    mu: np.ndarray,
    sigma: np.ndarray,
    f_best: float,
    xi: float = 0.01,
) -> np.ndarray:
    """Expected Improvement for minimization."""
    sigma_safe = np.maximum(sigma, 1e-12)
    imp = f_best - mu - xi
    z = imp / sigma_safe
    ei = imp * norm.cdf(z) + sigma_safe * norm.pdf(z)
    ei = np.where(sigma <= 1e-12, 0.0, ei)
    return np.maximum(ei, 0.0)


def ambient_sbx_and_poly_mutation(
    parents1: np.ndarray,
    parents2: np.ndarray,
    bounds: np.ndarray,
    rng: np.random.Generator,
    pc: float = 0.85,
    pm: Optional[float] = None,
    eta_c: float = 15.0,
    eta_m: float = 15.0,
) -> np.ndarray:
    """Vectorized SBX crossover + polynomial mutation in ambient R^D."""
    N, D = parents1.shape
    if pm is None:
        pm = 1.0 / max(D, 1)

    child = parents1.copy()
    do_cx = rng.random(N) < pc
    if np.any(do_cx):
        p1 = parents1[do_cx]
        p2 = parents2[do_cx]
        mask = (rng.random(p1.shape) < 0.5) & (np.abs(p1 - p2) > 1e-12)
        u = rng.random(p1.shape)
        beta = np.where(
            u <= 0.5,
            (2.0 * u) ** (1.0 / (eta_c + 1.0)),
            (1.0 / (2.0 * np.maximum(1.0 - u, 1e-12))) ** (1.0 / (eta_c + 1.0)),
        )
        c_new = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
        child_cx = np.where(mask, c_new, p1)
        child[do_cx] = child_cx

    # Polynomial mutation
    m_mask = rng.random((N, D)) < pm
    u = rng.random((N, D))
    delta = np.where(
        u < 0.5,
        (2.0 * u) ** (1.0 / (eta_m + 1.0)) - 1.0,
        1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta_m + 1.0)),
    )
    span = (bounds[:, 1] - bounds[:, 0])[None, :]
    child = child + np.where(m_mask, delta * span, 0.0)
    return np.clip(child, bounds[:, 0][None, :], bounds[:, 1][None, :])


def riemannian_offspring(
    manifold: Manifold,
    elites: np.ndarray,
    archive_X: np.ndarray,
    n_offspring: int,
    progress: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate intrinsic manifold offspring via Geodesic SBX + multi-scale tangent mutation.

    Combines three complementary intrinsic search regimes (dimension-normalized so
    tangent perturbation norms remain calibrated from d=2 up to d=10+):
      1. Geodesic SBX crossover between elites + fine tangent jitter (45%)
      2. Multi-scale log-spaced local tangent mutation around top elites (40%)
      3. Global manifold exploration: uniform + geodesic bridge to archive (15%)
    """
    n_el = len(elites)
    # Dimension-normalized step scale: expected norm of tangent vector ~ scale
    d_eff = float(max(manifold.intrinsic_dim, 1))
    norm_unit = manifold.diameter / (np.sqrt(d_eff) * 2.0)

    n1 = int(0.45 * n_offspring)
    n2 = int(0.40 * n_offspring)
    n3 = n_offspring - n1 - n2

    parts = []
    # 1. Intrinsic Geodesic SBX Crossover between elites
    if n1 > 0:
        idx1 = rng.integers(0, n_el, size=n1)
        idx2 = rng.integers(0, n_el, size=n1)
        p1, p2 = elites[idx1], elites[idx2]
        eta_c = 10.0
        u = rng.random(n1)
        beta = np.where(
            u <= 0.5,
            (2.0 * u) ** (1.0 / (eta_c + 1.0)),
            (1.0 / (2.0 * np.maximum(1.0 - u, 1e-12))) ** (1.0 / (eta_c + 1.0)),
        )
        t_sbx = np.clip(0.5 * (1.0 - beta), -0.3, 1.3)
        # Randomly flip direction so offspring cluster near both p1 and p2
        flip = rng.random(n1) < 0.5
        t_sbx = np.where(flip, 1.0 - t_sbx, t_sbx)
        c1 = manifold.geodesic_interp(p1, p2, t_sbx)
        fine_std = norm_unit * (0.04 * (1.0 - 0.85 * progress) + 0.002)
        parts.append(manifold.exp_map(c1, manifold.random_tangent(c1, std=fine_std, rng=rng)))

    # 2. Multi-scale local tangent mutation (ultra-fine, fine, medium, coarse)
    if n2 > 0:
        scales = [
            norm_unit * (0.004 + 0.008 * (1.0 - progress)),  # ultra-fine local exploitation
            norm_unit * (0.020 + 0.040 * (1.0 - progress)),  # fine neighborhood
            norm_unit * (0.080 + 0.140 * (1.0 - progress)),  # medium basin hopping
            norm_unit * (0.250 + 0.250 * (1.0 - progress)),  # coarse global jump
        ]
        chunk = max(1, n2 // len(scales))
        rem = n2
        for s_idx, sc in enumerate(scales):
            cnt = chunk if s_idx < len(scales) - 1 else rem
            if cnt <= 0:
                continue
            rem -= cnt
            top_k = min(n_el, 3 if s_idx == 0 else (5 if s_idx == 1 else n_el))
            base = elites[rng.integers(0, top_k, size=cnt)]
            parts.append(manifold.exp_map(base, manifold.random_tangent(base, std=sc, rng=rng)))

    # 3. Global manifold exploration (uniform + geodesic bridge to archive)
    if n3 > 0:
        n3_a = n3 // 2
        n3_b = n3 - n3_a
        if n3_a > 0:
            parts.append(manifold.random_uniform(n3_a, rng))
        if n3_b > 0:
            p1 = elites[rng.integers(0, n_el, size=n3_b)]
            p2 = archive_X[rng.integers(0, len(archive_X), size=n3_b)]
            t = rng.uniform(0.1, 0.9, size=n3_b)
            c3 = manifold.geodesic_interp(p1, p2, t)
            parts.append(manifold.exp_map(c3, manifold.random_tangent(c3, std=0.12 * norm_unit, rng=rng)))

    return manifold.project(np.vstack(parts))


def _record_trace(y_vals: np.ndarray, trace: List[float], best_so_far: float, budget: int) -> float:
    for v in y_vals:
        if len(trace) >= budget:
            break
        if v < best_so_far:
            best_so_far = float(v)
        trace.append(best_so_far)
    return best_so_far


# ═══════════════════════════════════════════════════════════════════════
#  1. Projected Vanilla GA (P-GA)
# ═══════════════════════════════════════════════════════════════════════

def run_p_ga(problem: BenchmarkProblem, seed: int) -> RunResult:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    m = problem.manifold
    bounds = m.ambient_bounds()
    budget = problem.budget
    pop_size = max(12, min(20, problem.n_init))
    n_elite = max(2, pop_size // 5)

    pop = m.maximin_sample(pop_size, rng)
    fit = problem.evaluate(pop)
    trace: List[float] = []
    best_y = _record_trace(fit, trace, np.inf, budget)
    best_x = pop[int(np.argmin(fit))].copy()

    while len(trace) < budget:
        order = np.argsort(fit)
        elites = pop[order[:n_elite]]
        elites_fit = fit[order[:n_elite]]

        n_off = min(pop_size - n_elite, budget - len(trace))
        # Binary tournament selection
        i1 = rng.integers(0, pop_size, size=(n_off, 2))
        w1 = np.where(fit[i1[:, 0]] <= fit[i1[:, 1]], i1[:, 0], i1[:, 1])
        i2 = rng.integers(0, pop_size, size=(n_off, 2))
        w2 = np.where(fit[i2[:, 0]] <= fit[i2[:, 1]], i2[:, 0], i2[:, 1])

        off = ambient_sbx_and_poly_mutation(pop[w1], pop[w2], bounds, rng)
        off = m.project(off)
        off_fit = problem.evaluate(off)
        best_y = _record_trace(off_fit, trace, best_y, budget)

        idx_b = int(np.argmin(off_fit))
        if off_fit[idx_b] <= best_y + 1e-15:
            best_x = off[idx_b].copy()

        # Merge elites + offspring
        if len(off) == pop_size - n_elite:
            pop = np.vstack([elites, off])
            fit = np.concatenate([elites_fit, off_fit])

    return RunResult("P-GA", problem.name, seed, float(trace[-1]), best_x,
                     np.array(trace[:budget]), len(trace), time.perf_counter() - t0, {})


# ═══════════════════════════════════════════════════════════════════════
#  2. Intrinsic Riemannian GA (R-GA, No Surrogate)
# ═══════════════════════════════════════════════════════════════════════

def run_r_ga(problem: BenchmarkProblem, seed: int) -> RunResult:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    m = problem.manifold
    budget = problem.budget
    pop_size = max(12, min(20, problem.n_init))
    n_elite = max(2, pop_size // 5)

    pop = m.maximin_sample(pop_size, rng)
    fit = problem.evaluate(pop)
    trace: List[float] = []
    best_y = _record_trace(fit, trace, np.inf, budget)
    best_x = pop[int(np.argmin(fit))].copy()
    d_scale = m.diameter / np.sqrt(max(m.intrinsic_dim, 1))

    while len(trace) < budget:
        progress = len(trace) / budget
        order = np.argsort(fit)
        elites = pop[order[:n_elite]]
        elites_fit = fit[order[:n_elite]]

        n_off = min(pop_size - n_elite, budget - len(trace))
        i1 = rng.integers(0, pop_size, size=(n_off, 2))
        w1 = np.where(fit[i1[:, 0]] <= fit[i1[:, 1]], i1[:, 0], i1[:, 1])
        i2 = rng.integers(0, pop_size, size=(n_off, 2))
        w2 = np.where(fit[i2[:, 0]] <= fit[i2[:, 1]], i2[:, 0], i2[:, 1])

        t_cx = rng.uniform(-0.2, 1.2, size=n_off)
        off = m.geodesic_interp(pop[w1], pop[w2], t_cx)
        mut_std = d_scale * (0.28 * (1.0 - 0.8 * progress) + 0.02)
        off = m.exp_map(off, m.random_tangent(off, std=mut_std, rng=rng))
        off_fit = problem.evaluate(off)
        best_y = _record_trace(off_fit, trace, best_y, budget)

        idx_b = int(np.argmin(off_fit))
        if off_fit[idx_b] <= best_y + 1e-15:
            best_x = off[idx_b].copy()

        if len(off) == pop_size - n_elite:
            pop = np.vstack([elites, off])
            fit = np.concatenate([elites_fit, off_fit])

    return RunResult("R-GA", problem.name, seed, float(trace[-1]), best_x,
                     np.array(trace[:budget]), len(trace), time.perf_counter() - t0, {})


# ═══════════════════════════════════════════════════════════════════════
#  3. Cubic RBF Surrogate-Assisted EA (RBF-SAEA, Regis & Shoemaker style)
# ═══════════════════════════════════════════════════════════════════════

class _CubicRBF:
    """Thin-plate / Cubic RBF surrogate with linear polynomial tail in ambient R^D."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> '_CubicRBF':
        self.X_ = X.copy()
        self.y_mean_ = float(np.mean(y))
        self.y_std_ = float(np.std(y)) if np.std(y) > 1e-12 else 1.0
        yn = (y - self.y_mean_) / self.y_std_
        n, d = X.shape
        D = cdist(X, X, metric='euclidean')
        Phi = D ** 3
        P = np.hstack([np.ones((n, 1)), X])
        A = np.zeros((n + d + 1, n + d + 1), dtype=np.float64)
        A[:n, :n] = Phi + 1e-6 * np.eye(n)
        A[:n, n:] = P
        A[n:, :n] = P.T
        A[n:, n:] = 1e-6 * np.eye(d + 1)
        rhs = np.concatenate([yn, np.zeros(d + 1)])
        try:
            sol = solve(A, rhs, assume_a='sym')
        except LinAlgError:
            sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
        self.w_ = sol[:n]
        self.c_ = sol[n:]
        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        D = cdist(X_test, self.X_, metric='euclidean')
        Phi = D ** 3
        P = np.hstack([np.ones((len(X_test), 1)), X_test])
        yn = Phi @ self.w_ + P @ self.c_
        return yn * self.y_std_ + self.y_mean_


def run_rbf_saea(problem: BenchmarkProblem, seed: int, batch_size: int = 4) -> RunResult:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    m = problem.manifold
    bounds = m.ambient_bounds()
    budget = problem.budget
    n_init = problem.n_init

    X = m.maximin_sample(n_init, rng)
    y = problem.evaluate(X)
    trace: List[float] = []
    best_y = _record_trace(y, trace, np.inf, budget)
    rbf = _CubicRBF()
    # Cycling distance-merit weights (Regis & Shoemaker MSRBF pattern)
    w_cycle = [0.95, 0.80, 0.50, 0.25]

    while len(trace) < budget:
        progress = len(trace) / budget
        rbf.fit(X, y)

        # Generate projected ambient EA candidates
        order = np.argsort(y)
        n_el = min(10, len(X))
        elites = X[order[:n_el]]
        n_cand = 160
        p1 = elites[rng.integers(0, n_el, size=n_cand)]
        p2 = X[rng.integers(0, len(X), size=n_cand)]
        cand = ambient_sbx_and_poly_mutation(p1, p2, bounds, rng)
        # Also add local Gaussian perturbations around best
        n_loc = 60
        best_rep = np.repeat(X[order[:min(3, len(X))]], n_loc // min(3, len(X)), axis=0)
        sigma_loc = 0.2 * (1.0 - 0.85 * progress) + 0.01
        cand_loc = best_rep + rng.normal(0.0, sigma_loc, size=best_rep.shape)
        cand_rand = m.random_uniform(40, rng)
        C = m.project(np.vstack([cand, cand_loc, cand_rand]))

        pred = rbf.predict(C)
        q = min(batch_size, budget - len(trace))
        selected = []
        ref_X = X.copy()
        for j in range(q):
            d_min = np.min(cdist(C, ref_X, metric='euclidean'), axis=1)
            # Normalize pred and distance to [0, 1]
            p_rng = max(np.ptp(pred), 1e-12)
            d_rng = max(np.ptp(d_min), 1e-12)
            v_pred = (pred - np.min(pred)) / p_rng
            v_dist = (np.max(d_min) - d_min) / d_rng
            w_f = w_cycle[j % len(w_cycle)]
            score = w_f * v_pred + (1.0 - w_f) * v_dist
            # Mask duplicates
            score = np.where(d_min < 1e-6, np.inf, score)
            idx = int(np.argmin(score))
            selected.append(C[idx])
            ref_X = np.vstack([ref_X, C[idx:idx + 1]])

        X_new = m.project(np.array(selected))
        y_new = problem.evaluate(X_new)
        X = np.vstack([X, X_new])
        y = np.concatenate([y, y_new])
        best_y = _record_trace(y_new, trace, best_y, budget)

    best_idx = int(np.argmin(y))
    return RunResult("RBF-SAEA", problem.name, seed, float(trace[-1]), X[best_idx].copy(),
                     np.array(trace[:budget]), len(trace), time.perf_counter() - t0, {})


# ═══════════════════════════════════════════════════════════════════════
#  4 & 6. Unified Kriging-Assisted EA Core (Powers RK-EA, EK-GA, & Ablations)
# ═══════════════════════════════════════════════════════════════════════

def run_kriging_ea(
    problem: BenchmarkProblem,
    seed: int,
    algo_name: str = "RK-EA",
    kernel_mode: str = "riemannian_spectral",
    operator_mode: str = "riemannian",
    infill_mode: str = "adaptive_batch",
    batch_size: int = 4,
    spectral_L: int = 25,
    nu: float = 1.5,
    n_inner_gens: int = 4,
) -> RunResult:
    """Intrinsic Riemannian Kriging-Assisted Evolutionary Algorithm (and EK-GA / ablations)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    m = problem.manifold
    bounds = m.ambient_bounds()
    budget = problem.budget
    n_init = problem.n_init

    # 1. Geodesic maximin space-filling initial design
    X = m.maximin_sample(n_init, rng)
    y = problem.evaluate(X)
    trace: List[float] = []
    best_y = _record_trace(y, trace, np.inf, budget)

    jitter_log: List[float] = []
    n_gp_fits = 0
    min_sep = 1e-4 * m.diameter
    prev_log_params = None

    while len(trace) < budget:
        progress = len(trace) / budget

        # 2. Fit GP surrogate (warm-started after first fit for >5x speedup)
        do_opt = (prev_log_params is None) or (n_gp_fits % 2 == 0)
        gp = RiemannianGP(
            manifold=m,
            kernel_mode=kernel_mode,
            nu=nu,
            spectral_L=spectral_L,
            n_restarts=3 if prev_log_params is None else 1,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        gp.fit(X, y, init_log_params=prev_log_params, optimize_hypers=do_opt)
        prev_log_params = gp.best_log_params_
        n_gp_fits += 1
        jitter_log.append(gp.jitter_used_)

        # 3. Surrogate-guided multi-generation inner evolutionary search on M
        order = np.argsort(y)
        n_el = min(12, len(X))
        pop = X[order[:n_el]].copy()
        pool_list = []

        for inner in range(n_inner_gens):
            if operator_mode == "riemannian":
                cand = riemannian_offspring(m, pop, X, 90, progress, rng)
            else:
                p1 = pop[rng.integers(0, len(pop), size=55)]
                p2 = X[rng.integers(0, len(X), size=55)]
                cand = ambient_sbx_and_poly_mutation(p1, p2, bounds, rng)
                # Also local ambient Gaussian perturbations around elites for fair local search
                n_loc = 20
                loc_b = pop[rng.integers(0, min(4, len(pop)), size=n_loc)]
                sig = 0.15 * (1.0 - 0.8 * progress) + 0.01
                cand_loc = np.clip(loc_b + rng.normal(0.0, sig, size=loc_b.shape),
                                   bounds[:, 0][None, :], bounds[:, 1][None, :])
                cand = m.project(np.vstack([cand, cand_loc, m.random_uniform(15, rng)]))

            mu_c, sd_c = gp.predict(cand, return_std=True)
            pool_list.append((cand, mu_c, sd_c))

            # Advance inner population by LCB (balances exploitation + uncertainty)
            beta_inner = 1.2 * (1.0 - progress) + 0.15
            lcb_c = mu_c - beta_inner * sd_c
            top_in = np.argsort(lcb_c)[:n_el]
            pop = cand[top_in]

        # Combine all inner-EA evaluated candidates
        C = np.vstack([p[0] for p in pool_list])
        mu = np.concatenate([p[1] for p in pool_list])
        sd = np.concatenate([p[2] for p in pool_list])

        # 4. Select batch of q infill points with minimum geodesic separation
        q = min(batch_size, budget - len(trace))
        f_best = float(np.min(y))
        ei = expected_improvement(mu, sd, f_best, xi=0.005 * max(float(np.std(y)), 1e-6))
        beta_sched = 0.2 + 1.8 * 0.5 * (1.0 + np.cos(np.pi * progress))  # cosine 2.0 -> 0.2

        # Compute distance to archive
        if kernel_mode == 'euclidean':
            D_arch = cdist(C, X, metric='euclidean')
        else:
            D_arch = m.pairwise_dist(C, X)
        min_d_arch = np.min(D_arch, axis=1)

        selected_idx: List[int] = []
        selected_pts: List[np.ndarray] = []

        for j in range(q):
            valid = min_d_arch > min_sep
            if selected_pts:
                sel_arr = np.array(selected_pts)
                d_sel = cdist(C, sel_arr) if kernel_mode == 'euclidean' else m.pairwise_dist(C, sel_arr)
                min_d_sel = np.min(d_sel, axis=1)
                # Enforce diversity within batch (geodesic repulsion radius shrinks with progress)
                batch_sep = m.diameter * (0.08 * (1.0 - 0.7 * progress) + 0.005)
                valid = valid & (min_d_sel > batch_sep)
                if not np.any(valid):
                    valid = min_d_sel > min_sep
            if not np.any(valid):
                valid = np.ones(len(C), dtype=bool)
                for idx_used in selected_idx:
                    valid[idx_used] = False

            if infill_mode == "adaptive_batch":
                # Portfolio: [0]=EI, [1]=A-LCB, [2]=Greedy Mean, [3+]=Explorative LCB/EI
                role = j % 4
                if role == 0:
                    scores = np.where(valid, ei, -np.inf)
                    pick = int(np.argmax(scores))
                elif role == 1:
                    lcb = mu - beta_sched * sd
                    scores = np.where(valid, lcb, np.inf)
                    pick = int(np.argmin(scores))
                elif role == 2:
                    scores = np.where(valid, mu, np.inf)
                    pick = int(np.argmin(scores))
                else:
                    lcb_exp = mu - (1.5 * beta_sched + 0.5) * sd
                    scores = np.where(valid, lcb_exp, np.inf)
                    pick = int(np.argmin(scores))
            elif infill_mode == "ei":
                scores = np.where(valid, ei, -np.inf)
                pick = int(np.argmax(scores))
            elif infill_mode == "lcb":
                lcb = mu - beta_sched * sd
                scores = np.where(valid, lcb, np.inf)
                pick = int(np.argmin(scores))
            elif infill_mode == "mean":
                scores = np.where(valid, mu, np.inf)
                pick = int(np.argmin(scores))
            else:
                raise ValueError(f"Unknown infill_mode: {infill_mode}")

            selected_idx.append(pick)
            selected_pts.append(C[pick])

        X_new = m.project(np.array(selected_pts))
        y_new = problem.evaluate(X_new)
        X = np.vstack([X, X_new])
        y = np.concatenate([y, y_new])
        best_y = _record_trace(y_new, trace, best_y, budget)

    best_idx = int(np.argmin(y))
    return RunResult(
        algorithm=algo_name,
        benchmark=problem.name,
        seed=seed,
        best_y=float(trace[-1]),
        best_x=X[best_idx].copy(),
        history=np.array(trace[:budget]),
        n_evals=len(trace),
        wall_time=time.perf_counter() - t0,
        extra={
            'n_gp_fits': float(n_gp_fits),
            'mean_jitter': float(np.mean(jitter_log)) if jitter_log else 0.0,
            'max_jitter': float(np.max(jitter_log)) if jitter_log else 0.0,
        },
    )


def run_ek_ga(problem: BenchmarkProblem, seed: int) -> RunResult:
    """Euclidean Kriging-Assisted GA (ambient Matérn GP + projected ambient GA + same EI/LCB)."""
    return run_kriging_ea(
        problem, seed,
        algo_name="EK-GA",
        kernel_mode="euclidean",
        operator_mode="ambient",
        infill_mode="adaptive_batch",
        batch_size=4,
    )


def run_rk_ea(problem: BenchmarkProblem, seed: int) -> RunResult:
    """Proposed Intrinsic Riemannian Kriging-Assisted Evolutionary Algorithm (RK-EA)."""
    return run_kriging_ea(
        problem, seed,
        algo_name="RK-EA",
        kernel_mode="riemannian_spectral",
        operator_mode="riemannian",
        infill_mode="adaptive_batch",
        batch_size=4,
    )


# ═══════════════════════════════════════════════════════════════════════
#  5. Riemannian Bayesian Optimization (RBO, Jaquier et al. IJRR 2020 style)
# ═══════════════════════════════════════════════════════════════════════

def run_rbo(problem: BenchmarkProblem, seed: int) -> RunResult:
    """Sequential (q=1) Riemannian Bayesian Optimization with strictly PD GP + EI.

    Maximizes EI on M using multi-start random + local Riemannian tangent pattern search
    (matching standard RBO methodology without population-based geodesic crossover).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    m = problem.manifold
    budget = problem.budget
    n_init = problem.n_init

    X = m.maximin_sample(n_init, rng)
    y = problem.evaluate(X)
    trace: List[float] = []
    best_y = _record_trace(y, trace, np.inf, budget)
    d_scale = m.diameter / np.sqrt(max(m.intrinsic_dim, 1))
    n_gp_fits = 0
    prev_log_params = None

    while len(trace) < budget:
        progress = len(trace) / budget
        # Refit hyperparameters every 5 sequential BO steps (standard BO acceleration)
        do_opt = (prev_log_params is None) or (n_gp_fits % 5 == 0)
        gp = RiemannianGP(
            manifold=m,
            kernel_mode="riemannian_spectral",
            nu=1.5,
            spectral_L=25,
            n_restarts=2 if prev_log_params is None else 1,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        gp.fit(X, y, init_log_params=prev_log_params, optimize_hypers=do_opt)
        prev_log_params = gp.best_log_params_
        n_gp_fits += 1

        # Multi-start Riemannian acquisition search (random global + local tangent restarts)
        f_best = float(np.min(y))
        order = np.argsort(y)
        top_pts = X[order[:min(6, len(X))]]

        cand_glob = m.random_uniform(150, rng)
        base_loc = top_pts[rng.integers(0, len(top_pts), size=90)]
        std_loc = d_scale * (0.25 * (1.0 - 0.75 * progress) + 0.02)
        cand_loc = m.exp_map(base_loc, m.random_tangent(base_loc, std=std_loc, rng=rng))
        C = np.vstack([cand_glob, cand_loc])

        mu, sd = gp.predict(C, return_std=True)
        ei = expected_improvement(mu, sd, f_best, xi=0.005 * max(float(np.std(y)), 1e-6))

        # 2-step local tangent refinement around top-4 EI starts
        top4 = C[np.argsort(ei)[-4:]]
        for step_s in (0.08 * d_scale, 0.02 * d_scale):
            reps = np.repeat(top4, 15, axis=0)
            C_ref = m.exp_map(reps, m.random_tangent(reps, std=step_s, rng=rng))
            mu_r, sd_r = gp.predict(C_ref, return_std=True)
            ei_r = expected_improvement(mu_r, sd_r, f_best, xi=0.005 * max(float(np.std(y)), 1e-6))
            C = np.vstack([C, C_ref])
            ei = np.concatenate([ei, ei_r])
            top4 = C[np.argsort(ei)[-4:]]

        # Avoid exact duplicate
        D_arch = m.pairwise_dist(C, X)
        min_d = np.min(D_arch, axis=1)
        ei_valid = np.where(min_d > 1e-4 * m.diameter, ei, -1.0)
        pick = int(np.argmax(ei_valid))

        x_new = m.project(C[pick:pick + 1])
        y_new = problem.evaluate(x_new)
        X = np.vstack([X, x_new])
        y = np.concatenate([y, y_new])
        best_y = _record_trace(y_new, trace, best_y, budget)

    best_idx = int(np.argmin(y))
    return RunResult(
        algorithm="RBO",
        benchmark=problem.name,
        seed=seed,
        best_y=float(trace[-1]),
        best_x=X[best_idx].copy(),
        history=np.array(trace[:budget]),
        n_evals=len(trace),
        wall_time=time.perf_counter() - t0,
        extra={'n_gp_fits': float(n_gp_fits)},
    )


ALGORITHMS = {
    "P-GA": run_p_ga,
    "R-GA": run_r_ga,
    "RBF-SAEA": run_rbf_saea,
    "EK-GA": run_ek_ga,
    "RBO": run_rbo,
    "RK-EA": run_rk_ea,
}
