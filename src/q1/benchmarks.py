"""
Comprehensive Q1 SCI Benchmark Suite for Expensive Optimization on Riemannian Manifolds.

18 diverse benchmark problems spanning 5 categories:
  Group I  (9 problems) : Hyperspheres S^2, S^5, S^10 (low, medium, high intrinsic dim)
  Group II (4 problems) : SPD Matrix Manifolds Sym^+(3) [d=6] and Sym^+(4) [d=10]
  Group III(2 problems) : Special Orthogonal Group SO(3) [d=3, ambient=9]
  Group IV (1 problem)  : Heterogeneous Product Manifold S^2 x Sym^+(3) [d=8]
  Group V  (2 problems) : Real-World Engineering Applications:
                          (1) Robotic Orientation & Cartesian Impedance Stiffness
                              Optimization on SO(3) x Sym^+(3) [d=9]
                          (2) Spherical Satellite/Sensor Constellation Placement
                              on (S^2)^4 [d=8]

CRITICAL FIX OVER LEGACY CODE:
  Every objective function ALWAYS projects its input onto the manifold before
  evaluating, guaranteeing 100% strict manifold feasibility for ALL algorithms
  and eliminating the off-manifold cheating bug present in legacy vMF experiments.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List
import numpy as np

from src.q1.manifolds import (
    Manifold,
    Hypersphere,
    SPDManifold,
    SO3Manifold,
    ProductManifold,
)


@dataclass
class BenchmarkProblem:
    name: str
    short_label: str
    group: str
    manifold: Manifold
    fn: Callable[[np.ndarray], np.ndarray]
    f_opt: float
    budget: int
    n_init: int
    description: str

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """Strictly project onto manifold before evaluation (fairness invariant)."""
        X_proj = self.manifold.project(X)
        vals = np.asarray(self.fn(X_proj), dtype=np.float64).ravel()
        return vals


# ═══════════════════════════════════════════════════════════════════════
#  Helper: Intrinsic Tangent-Space Coordinate Construction
# ═══════════════════════════════════════════════════════════════════════

def _sphere_tangent_basis(x_star: np.ndarray) -> np.ndarray:
    """Return an orthonormal basis U of shape (d+1, d) for T_{x_star} S^d."""
    d_amb = len(x_star)
    x_star = x_star / np.linalg.norm(x_star)
    # Build Householder / QR completion deterministically
    M = np.eye(d_amb)
    # Put x_star as first column, pivot away from parallel basis vector
    idx = int(np.argmax(np.abs(x_star)))
    cols = [x_star] + [M[:, i] for i in range(d_amb) if i != idx]
    A = np.column_stack(cols)
    Q, _ = np.linalg.qr(A)
    return Q[:, 1:]  # shape (d+1, d), orthonormal columns orthogonal to x_star


def _make_sphere_geodesic_ackley(d: int, seed: int = 101) -> Callable[[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    m = Hypersphere(d)
    x_star = m.random_uniform(1, rng)
    U = _sphere_tangent_basis(x_star[0])  # (d+1, d)

    def fn(X: np.ndarray) -> np.ndarray:
        base = np.broadcast_to(x_star, X.shape)
        V = m.log_map(base, X)  # tangent vectors at x_star
        z = (V @ U) * (3.5 / np.pi) * np.sqrt(d)  # intrinsic tangent coords scaled
        a, b, c = 20.0, 0.2, 2.0 * np.pi
        t1 = -a * np.exp(-b * np.sqrt(np.mean(z ** 2, axis=1)))
        t2 = -np.exp(np.mean(np.cos(c * z), axis=1))
        return t1 + t2 + a + np.e

    return fn


def _make_sphere_geodesic_rastrigin(d: int, seed: int = 102) -> Callable[[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    m = Hypersphere(d)
    x_star = m.random_uniform(1, rng)
    U = _sphere_tangent_basis(x_star[0])

    def fn(X: np.ndarray) -> np.ndarray:
        base = np.broadcast_to(x_star, X.shape)
        V = m.log_map(base, X)
        z = (V @ U) * 2.5  # range roughly [-2.5*pi, 2.5*pi]
        return 10.0 * d + np.sum(z ** 2 - 10.0 * np.cos(2.0 * np.pi * z), axis=1)

    return fn


def _make_sphere_geodesic_rosenbrock(d: int, seed: int = 103) -> Callable[[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    m = Hypersphere(d)
    x_star = m.random_uniform(1, rng)
    U = _sphere_tangent_basis(x_star[0])

    def fn(X: np.ndarray) -> np.ndarray:
        base = np.broadcast_to(x_star, X.shape)
        V = m.log_map(base, X)
        # Shift by +1 so minimum is at V = 0 (i.e. x = x_star) where u = 1
        u = 1.0 + (V @ U) * 1.5
        return np.sum(100.0 * (u[:, 1:] - u[:, :-1] ** 2) ** 2 + (1.0 - u[:, :-1]) ** 2, axis=1)

    return fn


def _make_sphere_vmf_mixture(d: int, n_modes: int = 5, seed: int = 104) -> Callable[[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    m = Hypersphere(d)
    centers = m.maximin_sample(n_modes, rng)
    # One dominant global mode + several strong deceptive local modes
    kappas = np.linspace(6.0, 12.0, n_modes)
    kappas[0] = 14.0
    weights = np.full(n_modes, 0.6 / max(n_modes - 1, 1))
    weights[0] = 0.4

    def fn(X: np.ndarray) -> np.ndarray:
        # Strictly normalized X is guaranteed by BenchmarkProblem.evaluate
        dots = np.clip(X @ centers.T, -1.0, 1.0)  # (N, n_modes)
        # Log-sum-exp for exact numerical stability: -log(sum w_k exp(kappa_k * (x^T c_k - 1)))
        # At x = c_0 (with kappa_0 >> others), value approaches -log(w_0) ~ 0.916
        scaled = kappas[None, :] * (dots - 1.0) + np.log(weights)[None, :]
        max_s = np.max(scaled, axis=1, keepdims=True)
        lse = max_s[:, 0] + np.log(np.sum(np.exp(scaled - max_s), axis=1))
        return -lse

    return fn


def _make_s2_geodesic_target() -> Callable[[np.ndarray], np.ndarray]:
    target = np.array([[1.0, 1.0, 1.0]]) / np.sqrt(3.0)
    m = Hypersphere(2)

    def fn(X: np.ndarray) -> np.ndarray:
        return m.pairwise_dist(X, target).ravel()

    return fn


def _make_s2_harmonic_y4() -> Callable[[np.ndarray], np.ndarray]:
    def fn(X: np.ndarray) -> np.ndarray:
        theta = np.arctan2(np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2), X[:, 2])
        phi = np.arctan2(X[:, 1], X[:, 0])
        x = np.cos(theta)
        P4 = (35.0 * x ** 4 - 30.0 * x ** 2 + 3.0) / 8.0
        val = (
            P4
            + 0.35 * np.cos(phi) * np.sqrt(np.maximum(1.0 - x ** 2, 0.0)) * (7.0 * x ** 3 - 3.0 * x) / 4.0
            + 0.20 * np.cos(2.0 * phi) * (1.0 - x ** 2) * (7.0 * x ** 2 - 1.0) / 4.0
        )
        return 2.0 - val

    return fn


# ═══════════════════════════════════════════════════════════════════════
#  Group II: SPD Manifold Sym^+(n) Benchmarks
# ═══════════════════════════════════════════════════════════════════════

def _make_spd_frechet_mean(n: int = 3, seed: int = 201) -> Callable[[np.ndarray], np.ndarray]:
    """Weighted AIRM Fréchet mean objective on Sym^+(n): f(X) = sum w_k d_AIRM^2(X, A_k)."""
    rng = np.random.default_rng(seed)
    m_airm = SPDManifold(n=n, log_bound=2.0, metric='airm')
    anchors = m_airm.random_uniform(6, rng)
    weights = rng.dirichlet(np.ones(6))

    def fn(X: np.ndarray) -> np.ndarray:
        D = m_airm.pairwise_dist(X, anchors)  # (N, 6)
        return np.sum(weights[None, :] * (D ** 2), axis=1)

    return fn


def _make_spd_log_ackley(n: int = 3, seed: int = 202) -> Callable[[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    m = SPDManifold(n=n, log_bound=2.0, metric='log_euclidean')
    x_star = m.random_uniform(1, rng)
    L_star = m.mat_log(x_star)

    def fn(X: np.ndarray) -> np.ndarray:
        z = (m.mat_log(X) - L_star) * 1.5
        a, b, c = 20.0, 0.2, 2.0 * np.pi
        t1 = -a * np.exp(-b * np.sqrt(np.mean(z ** 2, axis=1)))
        t2 = -np.exp(np.mean(np.cos(c * z), axis=1))
        return t1 + t2 + a + np.e

    return fn


def _make_spd_log_rastrigin(n: int = 3, seed: int = 203) -> Callable[[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    m = SPDManifold(n=n, log_bound=2.0, metric='log_euclidean')
    x_star = m.random_uniform(1, rng)
    L_star = m.mat_log(x_star)
    dim = m.intrinsic_dim

    def fn(X: np.ndarray) -> np.ndarray:
        z = (m.mat_log(X) - L_star) * 1.2
        return 10.0 * dim + np.sum(z ** 2 - 10.0 * np.cos(2.0 * np.pi * z), axis=1)

    return fn


def _make_spd_log_rosenbrock(n: int = 4, seed: int = 204) -> Callable[[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    m = SPDManifold(n=n, log_bound=2.0, metric='log_euclidean')
    x_star = m.random_uniform(1, rng)
    L_star = m.mat_log(x_star)

    def fn(X: np.ndarray) -> np.ndarray:
        u = 1.0 + (m.mat_log(X) - L_star) * 0.9
        return np.sum(100.0 * (u[:, 1:] - u[:, :-1] ** 2) ** 2 + (1.0 - u[:, :-1]) ** 2, axis=1)

    return fn


# ═══════════════════════════════════════════════════════════════════════
#  Group III: Special Orthogonal Group SO(3) Benchmarks
# ═══════════════════════════════════════════════════════════════════════

def _make_so3_wahba_multimodal(seed: int = 301) -> Callable[[np.ndarray], np.ndarray]:
    """Multimodal rotational alignment / orientation energy on SO(3)."""
    rng = np.random.default_rng(seed)
    m = SO3Manifold()
    targets = m.maximin_sample(4, rng)
    weights = np.array([1.0, 0.72, 0.65, 0.55])
    widths = np.array([0.55, 0.50, 0.45, 0.45])

    def fn(X: np.ndarray) -> np.ndarray:
        D = m.pairwise_dist(X, targets)  # (N, 4)
        # Smooth multimodal potential with global minimum at targets[0]
        wells = np.sum(weights[None, :] * np.exp(-0.5 * (D / widths[None, :]) ** 2), axis=1)
        # Add mild quadratic geodesic pull toward targets[0]
        return 2.0 - wells + 0.15 * (D[:, 0] ** 2)

    return fn


def _make_so3_geodesic_ackley(seed: int = 302) -> Callable[[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    m = SO3Manifold()
    R_star = m.random_uniform(1, rng)

    def fn(X: np.ndarray) -> np.ndarray:
        base = np.broadcast_to(R_star, X.shape)
        w = m.log_map(base, X) * 1.6  # (N, 3) in so(3)
        a, b, c = 20.0, 0.2, 2.0 * np.pi
        t1 = -a * np.exp(-b * np.sqrt(np.mean(w ** 2, axis=1)))
        t2 = -np.exp(np.mean(np.cos(c * w), axis=1))
        return t1 + t2 + a + np.e

    return fn


# ═══════════════════════════════════════════════════════════════════════
#  Group IV: Product Manifold S^2 x Sym^+(3) Benchmark
# ═══════════════════════════════════════════════════════════════════════

def _make_product_s2_spd3_coupled(seed: int = 401) -> Callable[[np.ndarray], np.ndarray]:
    """Non-separable coupled objective on S^2 x Sym^+(3):
    Minimizes directional Rayleigh stiffness mismatch + geodesic tracking + multimodal ripple.
    """
    rng = np.random.default_rng(seed)
    s2 = Hypersphere(2)
    spd = SPDManifold(3, log_bound=2.0)
    prod = ProductManifold([s2, spd])

    x_star = s2.random_uniform(1, rng)
    A_star = spd.random_uniform(1, rng)
    L_star = spd.mat_log(A_star)

    def fn(X: np.ndarray) -> np.ndarray:
        x_s2, x_spd = prod.split(X)
        d_s2 = s2.pairwise_dist(x_s2, x_star).ravel()
        d_spd = np.linalg.norm(spd.mat_log(x_spd) - L_star, axis=1)
        # Cross-manifold coupling: directional compliance x^T A^{-1} x should match target
        M = spd.vec_to_mat(x_spd)  # (N, 3, 3)
        M_star = spd.vec_to_mat(A_star)[0]
        quad_x = np.einsum('ni,nij,nj->n', x_s2, M, x_s2)
        quad_star = float(x_star[0] @ M_star @ x_star[0])
        coupling = (np.log(np.maximum(quad_x, 1e-6)) - np.log(quad_star)) ** 2
        ripple = 0.4 * (1.0 - np.cos(3.0 * d_s2) * np.cos(2.0 * d_spd))
        return 1.2 * (d_s2 ** 2) + 0.6 * (d_spd ** 2) + 1.5 * coupling + ripple

    return fn


# ═══════════════════════════════════════════════════════════════════════
#  Group V: Real-World Engineering Problems (2 Problems)
# ═══════════════════════════════════════════════════════════════════════

def _make_eng_robotic_impedance(seed: int = 501) -> Callable[[np.ndarray], np.ndarray]:
    """Engineering Problem 1: Robotic Contact Manipulation Orientation & Impedance Stiffness.

    Search space: SO(3) x Sym^+(3) [intrinsic dim = 3 + 6 = 9, ambient = 15].
    Inspired by Jaquier et al. (IJRR 2020) robotic stiffness & orientation optimization.
    A 6-DOF robot arm performs peg-in-hole / surface polishing under anisotropic external
    disturbance forces F_k (k=1..5) and must choose:
      - End-effector tool orientation R in SO(3) aligning the tool axis with surface normal n_0
        and keyway tangent t_0;
      - Cartesian stiffness ellipsoid K in Sym^+(3) (expressed in world frame via R K_local R^T)
        that resists lateral disturbances while staying compliant along the contact normal
        and minimizing control energy tr(K) + alpha * ||log(K) - log(K_nom)||_F^2.
    """
    rng = np.random.default_rng(seed)
    so3 = SO3Manifold()
    spd = SPDManifold(3, log_bound=1.8)
    prod = ProductManifold([so3, spd])

    R_target = so3.random_uniform(1, rng)
    R_target_mat = so3.vec_to_mat(R_target)[0]

    # Desired compliance along tool z-axis (low stiffness ~0.4) and high stiffness laterally (~3.0, 2.5)
    K_tool_des = np.diag([3.0, 2.5, 0.45])
    # World-frame desired stiffness = R_target @ K_tool_des @ R_target^T
    K_world_des = R_target_mat @ K_tool_des @ R_target_mat.T
    K_world_des_vec = spd.mat_to_vec(K_world_des[None, :, :])
    L_des = spd.mat_log(K_world_des_vec)

    # Anisotropic disturbance forces in world frame
    F_dist = rng.normal(0.0, 1.0, size=(6, 3))
    F_dist /= np.linalg.norm(F_dist, axis=1, keepdims=True)
    # Desired steady-state displacement delta_k = K_world_des^{-1} F_k
    K_des_inv = np.linalg.inv(K_world_des)
    delta_des = (K_des_inv @ F_dist.T).T  # (6, 3)

    def fn(X: np.ndarray) -> np.ndarray:
        x_R, x_K = prod.split(X)
        d_R = so3.pairwise_dist(x_R, R_target).ravel()
        R_mats = so3.vec_to_mat(x_R)
        K_mats = spd.vec_to_mat(x_K)

        # Effective stiffness rotated by orientation error: K_eff = R K R^T? No, K is already in world frame,
        # while tool alignment error induces parasitic torque proportional to ||(R - R_target) e_3||.
        # Compute compliance tracking error under disturbances:
        # delta = K^{-1} F_k
        K_inv = np.linalg.inv(K_mats)  # (N, 3, 3)
        # delta: (N, 6, 3)
        delta = np.einsum('nij,kj->nki', K_inv, F_dist)
        track_err = np.mean(np.sum((delta - delta_des[None, :, :]) ** 2, axis=2), axis=1)

        # Tool frame stiffness anisotropy regularization (coupled R and K!)
        K_in_tool = np.einsum('nji,njk,nkl->nil', R_mats, K_mats, R_mats)
        # Penalize off-diagonal cross-coupling in tool frame + log-distance to desired eigenvalues
        off_diag = (
            K_in_tool[:, 0, 1] ** 2 + K_in_tool[:, 0, 2] ** 2 + K_in_tool[:, 1, 2] ** 2
        )
        # Orientation + compliance + coupling cost
        orient_cost = 2.0 * (d_R ** 2) + 0.25 * (1.0 - np.cos(4.0 * d_R))
        stiff_reg = 0.3 * np.sum((spd.mat_log(x_K) - L_des) ** 2, axis=1)
        return orient_cost + 3.0 * track_err + 0.4 * off_diag + stiff_reg

    return fn


def _make_eng_spherical_sensor_constellation(n_sensors: int = 4, seed: int = 502) -> Callable[[np.ndarray], np.ndarray]:
    """Engineering Problem 2: Spherical Satellite / Directional Sensor Placement on (S^2)^4.

    Search space: (S^2)^4 [intrinsic dim = 8, ambient = 12].
    Optimize positions of 4 directional sensors on the unit sphere to simultaneously:
      1. Minimize worst-case geodesic coverage distance to 12 strategic ground stations
         (weighted coverage quality);
      2. Maintain mutual anti-interference separation (Thomson-like Riesz repulsive energy).
    """
    rng = np.random.default_rng(seed)
    s2 = Hypersphere(2)
    prod = ProductManifold([s2] * n_sensors)
    # 12 ground stations distributed quasi-uniformly on S^2
    stations = s2.maximin_sample(12, rng)
    station_weights = rng.uniform(0.7, 1.3, size=12)
    station_weights /= np.sum(station_weights)

    def fn(X: np.ndarray) -> np.ndarray:
        sensors_list = prod.split(X)  # list of n_sensors arrays of shape (N, 3)
        N = X.shape[0]
        # Stack to (N, n_sensors, 3)
        S = np.stack(sensors_list, axis=1)

        # 1. Coverage cost: each station served by nearest sensor on S^2
        # dots: (N, n_sensors, 12)
        dots_st = np.clip(np.einsum('nkd,md->nkm', S, stations), -1.0, 1.0)
        d_st = np.arccos(dots_st)
        min_d_per_station = np.min(d_st, axis=1)  # (N, 12)
        coverage_cost = np.sum(min_d_per_station * station_weights[None, :], axis=1)

        # 2. Repulsive interference energy between sensor pairs: sum_{a<b} 1 / (d_geo(s_a, s_b) + 0.15)
        repulse = np.zeros(N, dtype=np.float64)
        for a in range(n_sensors):
            for b in range(a + 1, n_sensors):
                cab = np.clip(np.sum(S[:, a, :] * S[:, b, :], axis=1), -1.0, 1.0)
                dab = np.arccos(cab)
                repulse += 1.0 / (dab + 0.15)

        return 3.0 * coverage_cost + 0.12 * repulse

    return fn


# ═══════════════════════════════════════════════════════════════════════
#  Registry of All 18 Q1 Benchmark Problems
# ═══════════════════════════════════════════════════════════════════════

def get_q1_benchmarks() -> Dict[str, BenchmarkProblem]:
    """Return ordered dictionary of all 18 benchmark problems."""
    specs = [
        # ── Group I: Hypersphere S^d (Low, Medium, High Dim) ──
        BenchmarkProblem(
            name="S2_GeodesicTarget", short_label="$S^2$-GeoTarget",
            group="Sphere (Low-D)", manifold=Hypersphere(2),
            fn=_make_s2_geodesic_target(), f_opt=0.0, budget=120, n_init=15,
            description="Pure geodesic distance to target on S^2 (unimodal).",
        ),
        BenchmarkProblem(
            name="S2_HarmonicY4", short_label="$S^2$-Harmonic",
            group="Sphere (Low-D)", manifold=Hypersphere(2),
            fn=_make_s2_harmonic_y4(), f_opt=0.95, budget=120, n_init=15,
            description="Degree-4 spherical harmonic superposition on S^2.",
        ),
        BenchmarkProblem(
            name="S2_vMF_Mixture", short_label="$S^2$-vMF",
            group="Sphere (Low-D)", manifold=Hypersphere(2),
            fn=_make_sphere_vmf_mixture(2, n_modes=5, seed=104), f_opt=0.916, budget=120, n_init=15,
            description="5-mode von Mises-Fisher negative log-density on S^2.",
        ),
        BenchmarkProblem(
            name="S2_GeoAckley", short_label="$S^2$-Ackley",
            group="Sphere (Low-D)", manifold=Hypersphere(2),
            fn=_make_sphere_geodesic_ackley(2, seed=101), f_opt=0.0, budget=120, n_init=15,
            description="Intrinsic tangent-space Ackley on S^2 (multimodal).",
        ),
        BenchmarkProblem(
            name="S5_GeoAckley", short_label="$S^5$-Ackley",
            group="Sphere (Mid-D)", manifold=Hypersphere(5),
            fn=_make_sphere_geodesic_ackley(5, seed=111), f_opt=0.0, budget=180, n_init=24,
            description="Intrinsic tangent-space Ackley on S^5 (d=5).",
        ),
        BenchmarkProblem(
            name="S5_GeoRastrigin", short_label="$S^5$-Rastrigin",
            group="Sphere (Mid-D)", manifold=Hypersphere(5),
            fn=_make_sphere_geodesic_rastrigin(5, seed=112), f_opt=0.0, budget=180, n_init=24,
            description="Intrinsic tangent-space Rastrigin on S^5 (highly multimodal).",
        ),
        BenchmarkProblem(
            name="S5_vMF_Mixture", short_label="$S^5$-vMF",
            group="Sphere (Mid-D)", manifold=Hypersphere(5),
            fn=_make_sphere_vmf_mixture(5, n_modes=6, seed=114), f_opt=0.916, budget=180, n_init=24,
            description="6-mode von Mises-Fisher mixture on S^5.",
        ),
        BenchmarkProblem(
            name="S10_GeoAckley", short_label="$S^{10}$-Ackley",
            group="Sphere (High-D)", manifold=Hypersphere(10),
            fn=_make_sphere_geodesic_ackley(10, seed=121), f_opt=0.0, budget=250, n_init=36,
            description="High-dimensional intrinsic Ackley on S^10 (d=10).",
        ),
        BenchmarkProblem(
            name="S10_GeoRosenbrock", short_label="$S^{10}$-Rosenbrock",
            group="Sphere (High-D)", manifold=Hypersphere(10),
            fn=_make_sphere_geodesic_rosenbrock(10, seed=123), f_opt=0.0, budget=250, n_init=36,
            description="High-dimensional non-separable Rosenbrock valley on S^10.",
        ),
        # ── Group II: SPD Matrix Manifold Sym^+(n) ──
        BenchmarkProblem(
            name="SPD3_FrechetMean", short_label="$\\text{Sym}^+(3)$-Fr\\'echet",
            group="SPD Manifold", manifold=SPDManifold(3, log_bound=2.0),
            fn=_make_spd_frechet_mean(3, seed=201), f_opt=0.0, budget=180, n_init=24,
            description="Weighted AIRM Fréchet mean on Sym^+(3) (d=6).",
        ),
        BenchmarkProblem(
            name="SPD3_LogAckley", short_label="$\\text{Sym}^+(3)$-Ackley",
            group="SPD Manifold", manifold=SPDManifold(3, log_bound=2.0),
            fn=_make_spd_log_ackley(3, seed=202), f_opt=0.0, budget=180, n_init=24,
            description="Log-Euclidean Ackley on Sym^+(3) (d=6).",
        ),
        BenchmarkProblem(
            name="SPD3_LogRastrigin", short_label="$\\text{Sym}^+(3)$-Rastrigin",
            group="SPD Manifold", manifold=SPDManifold(3, log_bound=2.0),
            fn=_make_spd_log_rastrigin(3, seed=203), f_opt=0.0, budget=180, n_init=24,
            description="Log-Euclidean Rastrigin on Sym^+(3) (d=6, strongly multimodal).",
        ),
        BenchmarkProblem(
            name="SPD4_LogRosenbrock", short_label="$\\text{Sym}^+(4)$-Rosenbrock",
            group="SPD Manifold", manifold=SPDManifold(4, log_bound=2.0),
            fn=_make_spd_log_rosenbrock(4, seed=204), f_opt=0.0, budget=250, n_init=36,
            description="Log-Euclidean Rosenbrock valley on Sym^+(4) (d=10).",
        ),
        # ── Group III: Special Orthogonal Group SO(3) ──
        BenchmarkProblem(
            name="SO3_WahbaMultiModal", short_label="$SO(3)$-Wahba",
            group="Rotation Group", manifold=SO3Manifold(),
            fn=_make_so3_wahba_multimodal(seed=301), f_opt=1.0, budget=120, n_init=16,
            description="Multimodal 3D orientation alignment energy on SO(3).",
        ),
        BenchmarkProblem(
            name="SO3_GeoAckley", short_label="$SO(3)$-Ackley",
            group="Rotation Group", manifold=SO3Manifold(),
            fn=_make_so3_geodesic_ackley(seed=302), f_opt=0.0, budget=120, n_init=16,
            description="Intrinsic Lie-algebra Ackley on SO(3).",
        ),
        # ── Group IV: Product Manifold ──
        BenchmarkProblem(
            name="Prod_S2xSPD3_Coupled", short_label="$S^2{\\times}\\text{Sym}^+(3)$",
            group="Product Manifold",
            manifold=ProductManifold([Hypersphere(2), SPDManifold(3, log_bound=2.0)]),
            fn=_make_product_s2_spd3_coupled(seed=401), f_opt=0.0, budget=220, n_init=30,
            description="Coupled directional-stiffness multimodal objective on S^2 x Sym^+(3) (d=8).",
        ),
        # ── Group V: Real-World Engineering Applications ──
        BenchmarkProblem(
            name="Eng_RoboticImpedance", short_label="Eng: Robot-$SO(3){\\times}\\text{Sym}^+(3)$",
            group="Engineering",
            manifold=ProductManifold([SO3Manifold(), SPDManifold(3, log_bound=1.8)]),
            fn=_make_eng_robotic_impedance(seed=501), f_opt=0.0, budget=220, n_init=32,
            description="Robotic end-effector orientation & Cartesian impedance stiffness tuning (d=9).",
        ),
        BenchmarkProblem(
            name="Eng_SensorConstellation", short_label="Eng: Sensors-$(S^2)^4$",
            group="Engineering",
            manifold=ProductManifold([Hypersphere(2)] * 4),
            fn=_make_eng_spherical_sensor_constellation(n_sensors=4, seed=502),
            f_opt=0.0, budget=220, n_init=30,
            description="4-satellite spherical coverage & anti-interference constellation on (S^2)^4 (d=8).",
        ),
    ]
    return {p.name: p for p in specs}
