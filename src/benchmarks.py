"""
Benchmark functions defined on Riemannian manifolds.

Each function takes points on a manifold (as numpy arrays in the ambient
coordinate representation) and returns a scalar fitness for minimization.

Includes:
  1. Sphere (S²): spherical-Ackley, spherical-Rastrigin
  2. SPD manifold (Sym⁺(3)): eigenvalue-based objectives
  3. Euclidean wrapper: standard Ackley / Rastrigin for baseline comparison
"""

import numpy as np
import geomstats.backend as gs
from geomstats.geometry.hypersphere import Hypersphere
from geomstats.geometry.spd_matrices import SPDMatrices, SPDLogEuclideanMetric


# ═══════════════════════════════════════════════════════════════════════
#  Sphere (S²) Benchmarks
# ═══════════════════════════════════════════════════════════════════════

def spherical_ackley(X: np.ndarray) -> np.ndarray:
    """Ackley function evaluated on S².

    Maps S² points (θ, φ) → R. The function is defined on the 2D parameter
    space (spherical coordinates) so standard Ackley applies.
    X shape: (n, 3) where each row is a point on S² (x, y, z).
    """
    # Convert to spherical coordinates
    theta = np.arctan2(np.sqrt(X[:, 0]**2 + X[:, 1]**2), X[:, 2])  # [0, π]
    phi = np.arctan2(X[:, 1], X[:, 0])  # [-π, π]

    # Parameterize: map to [-4, 4]² for Ackley
    x = 4.0 * (theta / np.pi)  # [0, 4]
    y = 4.0 * (phi / np.pi)    # [-4, 4]

    n = len(X)
    a, b, c = 20, 0.2, 2 * np.pi
    sum1 = np.sum(x[:, None] * np.ones((n, 2)) if x.ndim == 1 else x, axis=1)
    
    # Scale for 2D
    d = 2.0
    term1 = -a * np.exp(-b * np.sqrt((x**2 + y**2) / d))
    term2 = -np.exp((np.cos(c * x) + np.cos(c * y)) / d)
    return term1 + term2 + a + np.e


def spherical_rastrigin(X: np.ndarray) -> np.ndarray:
    """Rastrigin function on S²."""
    theta = np.arctan2(np.sqrt(X[:, 0]**2 + X[:, 1]**2), X[:, 2])
    phi = np.arctan2(X[:, 1], X[:, 0])

    x = 5.12 * (theta / np.pi)
    y = 5.12 * (phi / np.pi)

    d = 2.0
    return 10 * d + (x**2 - 10 * np.cos(2 * np.pi * x)) + \
           (y**2 - 10 * np.cos(2 * np.pi * y))


def spherical_rosenbrock(X: np.ndarray) -> np.ndarray:
    """Rosenbrock valley on S²."""
    theta = np.arctan2(np.sqrt(X[:, 0]**2 + X[:, 1]**2), X[:, 2])
    phi = np.arctan2(X[:, 1], X[:, 0])

    x = 2.0 * (theta / np.pi) - 1  # [-1, 1]
    y = 2.0 * (phi / np.pi)       # [-2, 2]

    return 100 * (y - x**2)**2 + (1 - x)**2


# ═══════════════════════════════════════════════════════════════════════
#  Native Sphere (S²) Benchmarks
#  These are genuinely defined on S², not Euclidean functions mapped
#  to spherical coordinates. The geodesic distance matters directly.
# ═══════════════════════════════════════════════════════════════════════

def spherical_harmonic_n4(X: np.ndarray) -> np.ndarray:
    """Spherical harmonic Y₄₀(θ, φ) approximation on S².

    Uses a sum of degree-4 spherical harmonics. This is a genuinely
    S²-native function — the landscape is defined by the sphere's
    intrinsic geometry.

    f(θ, φ) = Σ_{m=-4}^{4} a_m · Y₄ₘ(θ, φ)
    with hot spot near θ=π/3, φ=0.
    """
    theta = np.arctan2(np.sqrt(X[:, 0]**2 + X[:, 1]**2), X[:, 2])
    phi = np.arctan2(X[:, 1], X[:, 0])

    # Simplified real spherical harmonics: sum of cos/sin terms
    # Mimics Y₄₀ with some Y₄₁, Y₄₂ mixing
    x = np.cos(theta)
    # Legendre P₄(x) = (35x⁴ - 30x² + 3)/8
    P4 = (35 * x**4 - 30 * x**2 + 3) / 8
    # Add azimuthal variation
    result = P4 + 0.3 * np.cos(phi) * np.sqrt(1-x**2) * (7*x**3 - 3*x) / 4 \
             + 0.15 * np.cos(2*phi) * (1-x**2) * (7*x**2 - 1) / 4
    # Shift and scale for positive minimization
    return 5.0 - result  # minimize to find the hot spot


def spherical_vmf_mixture(X: np.ndarray) -> np.ndarray:
    """Mixture of von Mises-Fisher distributions on S².

    Creates a complex multimodal landscape with 5 peaks at different
    locations. The objective is to minimize (find the highest density
    peak), so f = -log(p(x)).

    Native S² function where geodesic distance directly determines
    the function value through the vMF density: p(x) ∝ exp(κ·μᵀx).
    """
    # Five cluster centers on S²
    centers = np.array([
        [0.0, 0.0, 1.0],        # north pole
        [0.0, 1.0, 0.0],        # equator
        [1.0, 0.0, 0.0],
        [-0.5, -0.5, 0.7071],
        [0.7071, -0.5, 0.5],
    ])
    kappas = np.array([10.0, 8.0, 6.0, 12.0, 7.0])
    weights = np.array([0.3, 0.2, 0.2, 0.15, 0.15])

    n = X.shape[0]
    result = np.zeros(n)
    for i in range(n):
        xi = X[i]
        log_prob = 0.0
        for c, k, w in zip(centers, kappas, weights):
            cos_dist = np.dot(xi, c)
            # vMF log-density: log C_p(k) + k * cos_dist
            # For p=3 (S²): C_p(k) = k / (2π * (e^k - e^{-k}))
            log_C = np.log(k / (2 * np.pi * (np.exp(k) - np.exp(-k)) + 1e-15))
            log_prob += w * np.exp(log_C + k * cos_dist)
        result[i] = -np.log(log_prob + 1e-15)
    return result


def spherical_geodesic_target(X: np.ndarray) -> np.ndarray:
    """Geodesic distance to a target point on S².

    The simplest native S² function: f(x) = d_geo(x, x*).
    The minimum is at the target point. This purely geometric function
    should show the clearest advantage of Riemannian vs Euclidean
    distance in the surrogate kernel, because the landscape IS the
    geodesic distance.
    """
    target = np.array([0.577, 0.577, 0.577])  # ~(1/√3, 1/√3, 1/√3)
    target = target / np.linalg.norm(target)

    # Geodesic distance on S²: arccos(dot product)
    cos_angle = np.clip(X @ target, -1.0, 1.0)
    return np.arccos(cos_angle)


# ═══════════════════════════════════════════════════════════════════════
#  SPD Manifold (Sym⁺(3)) Benchmarks
# ═══════════════════════════════════════════════════════════════════════

def _spd_to_params(SPD_points: np.ndarray) -> np.ndarray:
    """Extract eigenvalues from SPD matrices as feature vectors."""
    n = SPD_points.shape[0]
    params = np.zeros((n, 3))
    for i in range(n):
        mat = SPD_points[i].reshape(3, 3)
        eigvals = np.linalg.eigvalsh(mat)
        params[i] = np.log(eigvals + 1e-10)  # log-eigenvalues
    return params


def spd_ackley(SPD_points: np.ndarray) -> np.ndarray:
    """Ackley defined on eigenvalues of SPD matrices."""
    params = _spd_to_params(SPD_points)
    d = 3.0
    a, b, c = 20, 0.2, 2 * np.pi
    term1 = -a * np.exp(-b * np.sqrt(np.sum(params**2, axis=1) / d))
    term2 = -np.exp(np.sum(np.cos(c * params), axis=1) / d)
    return term1 + term2 + a + np.e


def spd_condition_number(SPD_points: np.ndarray) -> np.ndarray:
    """Minimize condition number λ_max / λ_min of SPD matrices.

    Ideal: condition number = 1 (all eigenvalues equal).
    """
    n = SPD_points.shape[0]
    values = np.zeros(n)
    for i in range(n):
        mat = SPD_points[i].reshape(3, 3)
        eigvals = np.linalg.eigvalsh(mat)
        values[i] = eigvals[-1] / max(eigvals[0], 1e-12)
    return values


def spd_logdet_entropy(SPD_points: np.ndarray) -> np.ndarray:
    """Negative log-det as a measure of 'size' of the SPD matrix.

    -log(det(M)) — minimize to maximize determinant (spread of eigenvalues).
    """
    n = SPD_points.shape[0]
    values = np.zeros(n)
    for i in range(n):
        mat = SPD_points[i].reshape(3, 3)
        values[i] = -np.log(np.linalg.det(mat) + 1e-12)
    return values


# ═══════════════════════════════════════════════════════════════════════
#  Euclidean Benchmarks (Baseline)
# ═══════════════════════════════════════════════════════════════════════

def euclidean_ackley(X: np.ndarray) -> np.ndarray:
    """Standard Ackley function in Rⁿ."""
    X = np.asarray(X)
    n, d = X.shape
    a, b, c = 20, 0.2, 2 * np.pi
    sum1 = np.sum(X**2, axis=1)
    sum2 = np.sum(np.cos(c * X), axis=1)
    term1 = -a * np.exp(-b * np.sqrt(sum1 / d))
    term2 = -np.exp(sum2 / d)
    return term1 + term2 + a + np.e


def euclidean_rastrigin(X: np.ndarray) -> np.ndarray:
    """Standard Rastrigin function in Rⁿ."""
    X = np.asarray(X)
    n, d = X.shape
    return 10 * d + np.sum(X**2 - 10 * np.cos(2 * np.pi * X), axis=1)


def euclidean_rosenbrock(X: np.ndarray) -> np.ndarray:
    """Standard Rosenbrock function in Rⁿ."""
    X = np.asarray(X)
    return np.sum(100 * (X[:, 1:] - X[:, :-1]**2)**2 + (1 - X[:, :-1])**2, axis=1)


# ═══════════════════════════════════════════════════════════════════════
#  Benchmark Registry
# ═══════════════════════════════════════════════════════════════════════

BENCHMARKS = {
    # Sphere (S²) benchmarks — dim=3
    'sphere_ackley': {
        'fn': spherical_ackley,
        'manifold': 'sphere',
        'manifold_kwargs': {'dim': 2},
        'bounds': np.array([[-1, 1], [-1, 1], [-1, 1]]),
        'd': 3,
    },
    'sphere_rastrigin': {
        'fn': spherical_rastrigin,
        'manifold': 'sphere',
        'manifold_kwargs': {'dim': 2},
        'bounds': np.array([[-1, 1], [-1, 1], [-1, 1]]),
        'd': 3,
    },
    'sphere_rosenbrock': {
        'fn': spherical_rosenbrock,
        'manifold': 'sphere',
        'manifold_kwargs': {'dim': 2},
        'bounds': np.array([[-1, 1], [-1, 1], [-1, 1]]),
        'd': 3,
    },
    # SPD (Sym⁺(3)) benchmarks — dim=9 (3x3 matrices)
    'spd_ackley': {
        'fn': spd_ackley,
        'manifold': 'spd',
        'manifold_kwargs': {'n': 3},
        'bounds': np.array([[-1, 1]] * 9),
        'd': 9,
    },
    'spd_condition': {
        'fn': spd_condition_number,
        'manifold': 'spd',
        'manifold_kwargs': {'n': 3},
        'bounds': np.array([[-1, 1]] * 9),
        'd': 9,
    },
    'spd_logdet': {
        'fn': spd_logdet_entropy,
        'manifold': 'spd',
        'manifold_kwargs': {'n': 3},
        'bounds': np.array([[-1, 1]] * 9),
        'd': 9,
    },
    # Euclidean baselines — dim=3
    'euclidean_ackley': {
        'fn': euclidean_ackley,
        'manifold': 'euclidean',
        'manifold_kwargs': {},
        'bounds': np.array([[-4, 4]] * 3),
        'd': 3,
    },
    'euclidean_rastrigin': {
        'fn': euclidean_rastrigin,
        'manifold': 'euclidean',
        'manifold_kwargs': {},
        'bounds': np.array([[-5.12, 5.12]] * 3),
        'd': 3,
    },
    # Native S² benchmarks — genuinely on the sphere
    'sphere_harmonic_n4': {
        'fn': spherical_harmonic_n4,
        'manifold': 'sphere',
        'manifold_kwargs': {'dim': 2},
        'bounds': np.array([[-1, 1], [-1, 1], [-1, 1]]),
        'd': 3,
    },
    'sphere_vmf_mixture': {
        'fn': spherical_vmf_mixture,
        'manifold': 'sphere',
        'manifold_kwargs': {'dim': 2},
        'bounds': np.array([[-1, 1], [-1, 1], [-1, 1]]),
        'd': 3,
    },
    'sphere_geodesic_target': {
        'fn': spherical_geodesic_target,
        'manifold': 'sphere',
        'manifold_kwargs': {'dim': 2},
        'bounds': np.array([[-1, 1], [-1, 1], [-1, 1]]),
        'd': 3,
    },
}


def list_benchmarks() -> list:
    return list(BENCHMARKS.keys())