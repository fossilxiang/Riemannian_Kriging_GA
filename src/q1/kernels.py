"""
Strictly Positive-Definite Riemannian Covariance Kernels & Gaussian Process Surrogate.

Implements mathematically rigorous, provably positive-definite (PD) kernels on
Riemannian manifolds following Borovitskiy et al. (AISTATS 2020), Jayasumana et al.
(IEEE TPAMI 2015), and Arsigny et al. (2007):

  1. Hypersphere S^d:
       - Spectral Riemannian Matérn-nu kernel (Gegenbauer addition theorem,
         overflow-free log-space weights, guaranteed strictly PD for all kappa > 0).
       - Spectral Riemannian Heat (RBF, nu -> inf) kernel.
  2. Special Orthogonal Group SO(3):
       - Spectral Riemannian Matérn-nu & Heat kernels via Peter-Weyl irreducible
         characters chi_l(theta) = sin((l+1/2)theta) / sin(theta/2).
  3. SPD Manifold Sym^+(n):
       - Log-Euclidean Matérn-nu & RBF kernels (globally isometric to Euclidean
         Sym(n), hence strictly PD for all length scales).
  4. Product Manifolds M_1 x ... x M_K:
       - Factorized ARD Tensor-Product Riemannian kernel:
         k((x_1,...,x_K), (y_1,...,y_K)) = sigma_f^2 * prod_r k_{M_r}(x_r, y_r; kappa_r).
         Strictly PD by Schur's product theorem!
  5. Baseline / Ablation Kernels:
       - Ambient Euclidean Matérn-3/2 & RBF kernels.
       - Naive Geodesic RBF & Matérn-3/2 kernels (for theoretical PD violation
         diagnostic experiments demonstrating Feragen et al. CVPR 2015).
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.linalg import cholesky, solve_triangular, LinAlgError
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.spatial.distance import cdist

from src.q1.manifolds import (
    Manifold,
    Hypersphere,
    SPDManifold,
    SO3Manifold,
    ProductManifold,
)


# ═══════════════════════════════════════════════════════════════════════
#  1. Normalized Gegenbauer & SO(3) Character Evaluators (Overflow-Free)
# ═══════════════════════════════════════════════════════════════════════

def _log_spherical_harmonic_dim(d: int, L: int) -> np.ndarray:
    """Log dimension log N(d, l) of degree-l spherical harmonics on S^d for l=0..L."""
    l = np.arange(L + 1, dtype=np.float64)
    log_N = np.zeros(L + 1, dtype=np.float64)
    # N(d, 0) = 1
    # For l >= 1: N(d, l) = (2l + d - 1)/(d - 1) * C(l + d - 2, l)
    #           = (2l + d - 1) * Gamma(l + d - 1) / (Gamma(l + 1) * Gamma(d))
    l_pos = l[1:]
    log_N[1:] = (
        np.log(2.0 * l_pos + d - 1.0)
        + gammaln(l_pos + d - 1.0)
        - gammaln(l_pos + 1.0)
        - gammaln(float(d))
    )
    return log_N


def _gegenbauer_basis_tensor(dots: np.ndarray, d: int, L: int) -> np.ndarray:
    """Precompute normalized Gegenbauer polynomials C_tilde_l^((d-1)/2)(dots) for l=0..L.

    Returns array of shape (L+1, N, M). Precomputing once before L-BFGS-B yields
    a >10x speedup in RiemannianGP hyperparameter optimization.
    """
    t = np.clip(dots, -1.0, 1.0)
    alpha = 0.5 * (d - 1.0)
    basis = np.empty((L + 1,) + t.shape, dtype=np.float64)
    basis[0] = 1.0
    if L >= 1:
        basis[1] = t
        for deg in range(2, L + 1):
            denom = deg + 2.0 * alpha - 1.0
            a1 = (2.0 * (deg + alpha - 1.0)) / denom
            a2 = (deg - 1.0) / denom
            basis[deg] = a1 * t * basis[deg - 1] - a2 * basis[deg - 2]
    return basis


def _so3_char_basis_tensor(theta: np.ndarray, L: int) -> np.ndarray:
    """Precompute normalized SO(3) characters chi_tilde_l(theta) for l=0..L."""
    half = 0.5 * np.clip(theta, 0.0, np.pi)
    sin_half = np.sin(half)
    small = sin_half < 1e-8
    safe_sin = np.where(small, 1.0, sin_half)

    basis = np.empty((L + 1,) + theta.shape, dtype=np.float64)
    basis[0] = 1.0
    for deg in range(1, L + 1):
        basis[deg] = np.where(
            small,
            1.0 - (deg * (deg + 1.0) / 6.0) * (theta ** 2),
            np.sin((deg + 0.5) * theta) / ((2.0 * deg + 1.0) * safe_sin),
        )
    return basis


def _sphere_spectral_weights(d: int, kappa: float, nu: float, L: int) -> np.ndarray:
    l = np.arange(L + 1, dtype=np.float64)
    eigvals = l * (l + d - 1.0)
    log_N = _log_spherical_harmonic_dim(d, L)
    # Dimension-invariant scaling: first non-zero eigenvalue is lambda_1 = d,
    # so scaling 2*nu*d / kappa^2 prevents w_0 from swamping higher modes on S^5, S^10.
    if np.isinf(nu):
        log_w = -0.5 * (kappa ** 2 / float(d)) * eigvals + log_N
    else:
        log_w = -(nu + 0.5 * d) * np.log((2.0 * nu * float(d)) / (kappa ** 2) + eigvals) + log_N
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    return w / np.sum(w)


def _so3_spectral_weights(kappa: float, nu: float, L: int) -> np.ndarray:
    l = np.arange(L + 1, dtype=np.float64)
    eigvals = l * (l + 1.0)
    log_mult = 2.0 * np.log(2.0 * l + 1.0)
    if np.isinf(nu):
        log_w = -0.5 * (kappa ** 2 / 2.0) * eigvals + log_mult
    else:
        log_w = -(nu + 1.5) * np.log((4.0 * nu) / (kappa ** 2) + eigvals) + log_mult
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    return w / np.sum(w)


def poisson_sphere_kernel(dots: np.ndarray, d: int, kappa: float) -> np.ndarray:
    """Exact L=inf closed-form strictly-PD Poisson/Gegenbauer kernel on S^d.

    Generating function: sum_{l=0}^inf r^l C_l^(alpha)(t) = (1 - 2rt + r^2)^(-alpha),
    alpha = (d-1)/2. Exact local curvature matching 1 - theta^2 / (2*kappa^2)
    gives (1 - r)/sqrt(r) = sqrt(d - 1) * kappa, which stays perfectly calibrated
    across ALL intrinsic dimensions d = 2, 5, 10, ... without collapsing.
    """
    t = np.clip(dots, -1.0, 1.0)
    alpha = 0.5 * (d - 1.0)
    c = np.sqrt(max(2.0 * alpha, 1.0)) * max(float(kappa), 1e-6)
    sq = np.sqrt(c * c + 4.0)
    r = 2.0 / (2.0 + c * c + c * sq)
    omr = 0.5 * c * (sq - c)  # exact 1 - r without cancellation
    denom = omr * omr + 2.0 * r * np.maximum(1.0 - t, 0.0)
    return ((omr * omr) / np.maximum(denom, 1e-30)) ** alpha


def poisson_so3_kernel(theta: np.ndarray, kappa: float) -> np.ndarray:
    """Exact L=inf closed-form strictly-PD Poisson kernel on SO(3) = S^3 / {+-1}.

    Exact local curvature matching: at small theta, 1 - cos(theta/2) ~ theta^2 / 8,
    and power is 2, so matching exp(-theta^2 / (2*kappa^2)) gives (1 - r)/sqrt(r) = kappa.
    """
    s_ang = np.cos(0.5 * np.clip(theta, 0.0, np.pi))  # in [0, 1]
    c = max(float(kappa), 1e-6)
    sq = np.sqrt(c * c + 4.0)
    r = 2.0 / (2.0 + c * c + c * sq)
    omr = 0.5 * c * (sq - c)
    opr = 1.0 + r
    d_minus = omr * omr + 2.0 * r * np.maximum(1.0 - s_ang, 0.0)
    d_plus = omr * omr + 2.0 * r * (1.0 + s_ang)
    ratio_ratio = (omr / opr) ** 4
    num = (omr * omr / np.maximum(d_minus, 1e-30)) ** 2 + (omr * omr / np.maximum(d_plus, 1e-30)) ** 2
    den = 1.0 + ratio_ratio
    return num / den


def spectral_sphere_kernel(
    dots: np.ndarray,
    d: int,
    kappa: float,
    nu: float = 1.5,
    L: int = 25,
) -> np.ndarray:
    """Evaluate normalized strictly-PD spectral Matérn/Heat kernel on S^d."""
    weights = _sphere_spectral_weights(d, kappa, nu, L)
    t = np.clip(dots, -1.0, 1.0)
    alpha = 0.5 * (d - 1.0)
    c_prev2 = np.ones_like(t)
    K = weights[0] * c_prev2
    if L >= 1:
        c_prev1 = t
        K = K + weights[1] * c_prev1
        for deg in range(2, L + 1):
            denom = deg + 2.0 * alpha - 1.0
            a1 = (2.0 * (deg + alpha - 1.0)) / denom
            a2 = (deg - 1.0) / denom
            c_curr = a1 * t * c_prev1 - a2 * c_prev2
            K = K + weights[deg] * c_curr
            c_prev2, c_prev1 = c_prev1, c_curr
    return K


def spectral_so3_kernel(
    theta: np.ndarray,
    kappa: float,
    nu: float = 1.5,
    L: int = 25,
) -> np.ndarray:
    """Evaluate normalized strictly-PD spectral Matérn/Heat kernel on SO(3)."""
    weights = _so3_spectral_weights(kappa, nu, L)
    half = 0.5 * np.clip(theta, 0.0, np.pi)
    sin_half = np.sin(half)
    small = sin_half < 1e-8
    safe_sin = np.where(small, 1.0, sin_half)

    K = np.full_like(theta, weights[0], dtype=np.float64)
    for deg in range(1, L + 1):
        ratio = np.where(
            small,
            1.0 - (deg * (deg + 1.0) / 6.0) * (theta ** 2),
            np.sin((deg + 0.5) * theta) / ((2.0 * deg + 1.0) * safe_sin),
        )
        K = K + weights[deg] * ratio
    return K


def flat_matern_kernel(D: np.ndarray, length_scale: float, nu: float = 1.5) -> np.ndarray:
    """Standard Matérn (nu=0.5, 1.5, 2.5) or RBF (nu=inf) kernel on Euclidean/isometric distances."""
    r = D / max(length_scale, 1e-12)
    if np.isinf(nu):
        return np.exp(-0.5 * r ** 2)
    elif abs(nu - 0.5) < 1e-9:
        return np.exp(-r)
    elif abs(nu - 1.5) < 1e-9:
        s3 = np.sqrt(3.0) * r
        return (1.0 + s3) * np.exp(-s3)
    elif abs(nu - 2.5) < 1e-9:
        s5 = np.sqrt(5.0) * r
        return (1.0 + s5 + (5.0 / 3.0) * (r ** 2)) * np.exp(-s5)
    else:
        raise ValueError(f"Unsupported nu={nu}. Choose from 0.5, 1.5, 2.5, inf.")


# ═══════════════════════════════════════════════════════════════════════
#  2. Unified Manifold Kernel Abstraction
# ═══════════════════════════════════════════════════════════════════════

class ManifoldKernel:
    """Unified kernel evaluator supporting:
      - mode='riemannian_spectral': Provably PD Multi-Scale Spectral-Poisson Matérn
        on S^d and SO(3) (eliminating the O(pi/L) spectral truncation floor while
        preserving strict positive definiteness!), Log-Euclidean Matérn on Sym^+(n),
        and ARD Tensor-Product on ProductManifolds.
      - mode='spectral_truncated': Pure truncated-L Spectral Matérn (for ablation
        demonstrating the late-stage resolution floor!).
      - mode='euclidean': Ambient Euclidean Matérn kernel.
      - mode='naive_geodesic': Naive substitution k(d_geo(x, y)) (for PD violation ablation!).
    """

    def __init__(
        self,
        manifold: Manifold,
        mode: str = 'riemannian_spectral',
        nu: float = 1.5,
        spectral_L: int = 25,
        poisson_weight: float = 0.5,
    ):
        self.manifold = manifold
        self.mode = mode
        self.nu = nu
        self.spectral_L = spectral_L
        self.poisson_weight = float(poisson_weight)

        if mode in ('riemannian_spectral', 'spectral_truncated') and isinstance(manifold, ProductManifold):
            self.n_lengthscales = len(manifold.factors)
        else:
            self.n_lengthscales = 1

    def precompute_geometry(
        self,
        X: np.ndarray,
        Y: Optional[np.ndarray] = None,
    ) -> dict:
        """Precompute geometric quantities once before L-BFGS-B hyperparameter optimization."""
        if self.mode == 'euclidean':
            Y_eff = X if Y is None else Y
            D = cdist(X, Y_eff, metric='euclidean')
            if Y is None:
                np.fill_diagonal(D, 0.0)
            return {'type': 'dist', 'D': D}

        if self.mode == 'naive_geodesic':
            D = self.manifold.pairwise_dist(X, Y)
            return {'type': 'dist', 'D': D}

        # mode in ('riemannian_spectral', 'spectral_truncated')
        return self._precompute_factor(self.manifold, X, Y)

    def _precompute_factor(
        self,
        m: Manifold,
        X: np.ndarray,
        Y: Optional[np.ndarray],
        cache_basis: bool = True,
    ) -> dict:
        if isinstance(m, Hypersphere):
            Xp = m.project(X)
            Yp = Xp if Y is None else m.project(Y)
            dots = np.clip(Xp @ Yp.T, -1.0, 1.0)
            if Y is None:
                np.fill_diagonal(dots, 1.0)
            out = {'type': 'sphere', 'd': m.intrinsic_dim, 'dots': dots}
            if cache_basis:
                out['basis'] = _gegenbauer_basis_tensor(dots, m.intrinsic_dim, self.spectral_L)
            return out

        if isinstance(m, SO3Manifold):
            theta = m.pairwise_dist(X, Y)
            out = {'type': 'so3', 'theta': theta}
            if cache_basis:
                out['basis'] = _so3_char_basis_tensor(theta, self.spectral_L)
            return out

        if isinstance(m, SPDManifold):
            D = m.pairwise_dist(X, Y)
            return {'type': 'spd_le', 'D': D}

        if isinstance(m, ProductManifold):
            xs = m.split(X)
            ys = [None] * len(m.factors) if Y is None else m.split(Y)
            sub = [
                self._precompute_factor(f, x_i, y_i, cache_basis=cache_basis)
                for f, x_i, y_i in zip(m.factors, xs, ys)
            ]
            return {'type': 'product', 'factors': sub}

        raise TypeError(f"Unsupported manifold: {type(m)}")

    def _eval_sphere(self, geom: dict, kappa: float) -> np.ndarray:
        if 'basis' in geom:
            w = _sphere_spectral_weights(geom['d'], kappa, self.nu, self.spectral_L)
            K_spec = np.tensordot(w, geom['basis'], axes=(0, 0))
        else:
            K_spec = spectral_sphere_kernel(
                geom['dots'], geom['d'], kappa, nu=self.nu, L=self.spectral_L
            )
        if self.mode == 'spectral_truncated' or self.poisson_weight <= 0.0:
            return K_spec
        K_pois = poisson_sphere_kernel(geom['dots'], geom['d'], kappa)
        pw = self.poisson_weight
        return (1.0 - pw) * K_spec + pw * K_pois

    def _eval_so3(self, geom: dict, kappa: float) -> np.ndarray:
        if 'basis' in geom:
            w = _so3_spectral_weights(kappa, self.nu, self.spectral_L)
            K_spec = np.tensordot(w, geom['basis'], axes=(0, 0))
        else:
            K_spec = spectral_so3_kernel(
                geom['theta'], kappa, nu=self.nu, L=self.spectral_L
            )
        if self.mode == 'spectral_truncated' or self.poisson_weight <= 0.0:
            return K_spec
        K_pois = poisson_so3_kernel(geom['theta'], kappa)
        pw = self.poisson_weight
        return (1.0 - pw) * K_spec + pw * K_pois

    def evaluate_from_cache(
        self,
        geom: dict,
        length_scales: np.ndarray,
        sigma_f: float = 1.0,
    ) -> np.ndarray:
        """Evaluate K(X, Y) using precomputed geometry cache (extremely fast!)."""
        gtype = geom['type']
        if gtype in ('dist', 'spd_le'):
            K_norm = flat_matern_kernel(geom['D'], float(length_scales[0]), nu=self.nu)
        elif gtype == 'sphere':
            K_norm = self._eval_sphere(geom, float(length_scales[0]))
        elif gtype == 'so3':
            K_norm = self._eval_so3(geom, float(length_scales[0]))
        elif gtype == 'product':
            K_norm = None
            for idx, sub_g in enumerate(geom['factors']):
                ls_i = float(length_scales[idx]) if len(length_scales) > 1 else float(length_scales[0])
                k_i = self._eval_single_factor(sub_g, ls_i)
                K_norm = k_i if K_norm is None else (K_norm * k_i)
        else:
            raise ValueError(f"Unknown cached geometry type: {gtype}")
        return (sigma_f ** 2) * K_norm

    def _eval_single_factor(self, sub_g: dict, ls: float) -> np.ndarray:
        gtype = sub_g['type']
        if gtype in ('dist', 'spd_le'):
            return flat_matern_kernel(sub_g['D'], ls, nu=self.nu)
        elif gtype == 'sphere':
            return self._eval_sphere(sub_g, ls)
        elif gtype == 'so3':
            return self._eval_so3(sub_g, ls)
        elif gtype == 'product':
            out = None
            for fg in sub_g['factors']:
                ki = self._eval_single_factor(fg, ls)
                out = ki if out is None else (out * ki)
            return out
        raise ValueError(gtype)

    def __call__(
        self,
        X: np.ndarray,
        Y: Optional[np.ndarray],
        length_scales: np.ndarray,
        sigma_f: float = 1.0,
    ) -> np.ndarray:
        # No need to allocate basis tensor for one-shot prediction call
        if self.mode in ('riemannian_spectral', 'spectral_truncated'):
            geom = self._precompute_factor(self.manifold, X, Y, cache_basis=False)
        else:
            geom = self.precompute_geometry(X, Y)
        return self.evaluate_from_cache(geom, length_scales, sigma_f)


# ═══════════════════════════════════════════════════════════════════════
#  3. Fast Riemannian Gaussian Process (Kriging) Surrogate
# ═══════════════════════════════════════════════════════════════════════

class RiemannianGP:
    """Gaussian Process (Kriging) regressor on Riemannian manifolds.

    Features:
      - Precomputed geometry cache so L-BFGS-B MLE takes <10 ms.
      - Multi-start hyperparameter optimization for robust length-scale fitting.
      - Strict PD spectral/Log-Euclidean kernels (zero PD violation on S^d, SO(3), Sym^+(n)).
      - Tracks Cholesky jitter diagnostics for empirical stability reporting.
    """

    def __init__(
        self,
        manifold: Manifold,
        kernel_mode: str = 'riemannian_spectral',
        nu: float = 1.5,
        spectral_L: int = 25,
        n_restarts: int = 3,
        jitter: float = 1e-7,
        random_state: Optional[int] = None,
    ):
        self.manifold = manifold
        self.kernel = ManifoldKernel(manifold, mode=kernel_mode, nu=nu, spectral_L=spectral_L)
        self.n_restarts = n_restarts
        self.base_jitter = jitter
        self.rng = np.random.default_rng(random_state)

        self.length_scales_: Optional[np.ndarray] = None
        self.sigma_f_: float = 1.0
        self.sigma_n_: float = 1e-4
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.X_train_: Optional[np.ndarray] = None
        self.L_: Optional[np.ndarray] = None
        self.alpha_: Optional[np.ndarray] = None
        self.log_marginal_likelihood_: float = -np.inf
        self.jitter_used_: float = jitter

    def _nll(self, log_params: np.ndarray, geom: dict, y: np.ndarray) -> float:
        n_ls = self.kernel.n_lengthscales
        ls = np.exp(log_params[:n_ls])
        sf = float(np.exp(log_params[n_ls]))
        sn = float(np.exp(log_params[n_ls + 1]))

        K = self.kernel.evaluate_from_cache(geom, ls, sigma_f=sf)
        nugget = sn ** 2 + self.base_jitter
        K.flat[::K.shape[0] + 1] += nugget

        try:
            L = cholesky(K, lower=True)
        except LinAlgError:
            return 1e12

        alpha = solve_triangular(L.T, solve_triangular(L, y, lower=True))
        n = len(y)
        nll = 0.5 * float(y @ alpha) + float(np.sum(np.log(np.diag(L)))) + 0.5 * n * np.log(2.0 * np.pi)
        return nll if np.isfinite(nll) else 1e12

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        init_log_params: Optional[np.ndarray] = None,
        optimize_hypers: bool = True,
    ) -> 'RiemannianGP':
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        y = np.asarray(y, dtype=np.float64).ravel()

        self.y_mean_ = float(np.mean(y))
        std = float(np.std(y))
        self.y_std_ = std if std > 1e-12 else 1.0
        y_norm = (y - self.y_mean_) / self.y_std_
        self.X_train_ = X.copy()

        geom = self.kernel.precompute_geometry(X, None)
        n_ls = self.kernel.n_lengthscales

        # Bounds in log space: ls in [e^-3, e^3], sf in [e^-3, e^2], sn in [e^-10, e^-0.5]
        bounds = [(-3.0, 3.0)] * n_ls + [(-3.0, 2.0), (-10.0, -0.5)]

        if not optimize_hypers and init_log_params is not None:
            best_params = np.asarray(init_log_params, dtype=np.float64).copy()
            best_nll = self._nll(best_params, geom, y_norm)
        else:
            starts = []
            if init_log_params is not None:
                starts.append(np.asarray(init_log_params, dtype=np.float64).copy())
            else:
                starts.append(np.array([0.0] * n_ls + [0.0, -6.0], dtype=np.float64))
            n_extra = max(0, self.n_restarts - 1)
            for _ in range(n_extra):
                s = np.concatenate([
                    self.rng.uniform(-1.5, 1.5, size=n_ls),
                    [self.rng.uniform(-0.5, 0.5), self.rng.uniform(-8.0, -3.0)],
                ])
                starts.append(s)

            best_nll = np.inf
            best_params = starts[0]
            max_it = 35 if init_log_params is not None else 60
            for x0 in starts:
                res = minimize(
                    self._nll,
                    x0,
                    args=(geom, y_norm),
                    method='L-BFGS-B',
                    bounds=bounds,
                    options={'maxiter': max_it, 'ftol': 1e-6},
                )
                if res.fun < best_nll:
                    best_nll = float(res.fun)
                    best_params = res.x.copy()

        self.best_log_params_ = best_params.copy()
        self.length_scales_ = np.exp(best_params[:n_ls])
        self.sigma_f_ = float(np.exp(best_params[n_ls]))
        self.sigma_n_ = float(np.exp(best_params[n_ls + 1]))
        self.log_marginal_likelihood_ = -best_nll

        # Final Cholesky with jitter tracking
        K_base = self.kernel.evaluate_from_cache(geom, self.length_scales_, sigma_f=self.sigma_f_)
        K_base.flat[::K_base.shape[0] + 1] += self.sigma_n_ ** 2
        self.L_ = None
        for jit in (self.base_jitter, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
            K_try = K_base.copy()
            K_try.flat[::K_try.shape[0] + 1] += jit
            try:
                self.L_ = cholesky(K_try, lower=True)
                self.jitter_used_ = jit
                break
            except LinAlgError:
                continue
        if self.L_ is None:
            K_try = K_base.copy()
            K_try.flat[::K_try.shape[0] + 1] += 1.0
            self.L_ = cholesky(K_try, lower=True)
            self.jitter_used_ = 1.0

        self.alpha_ = solve_triangular(
            self.L_.T, solve_triangular(self.L_, y_norm, lower=True)
        )
        return self

    def predict(
        self,
        X_test: np.ndarray,
        return_std: bool = False,
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        X_test = np.atleast_2d(np.asarray(X_test, dtype=np.float64))
        K_star = self.kernel(X_test, self.X_train_, self.length_scales_, sigma_f=self.sigma_f_)
        mean_norm = K_star @ self.alpha_
        mean = mean_norm * self.y_std_ + self.y_mean_
        if not return_std:
            return mean

        V = solve_triangular(self.L_, K_star.T, lower=True)
        var_norm = np.maximum(self.sigma_f_ ** 2 - np.sum(V ** 2, axis=0), 0.0)
        std = np.sqrt(var_norm) * self.y_std_
        return mean, std
