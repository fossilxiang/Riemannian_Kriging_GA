"""
RiemannianKriging: Gaussian Process Regression on Riemannian Manifolds

Uses geodesic distance (via geomstats) instead of Euclidean distance
in the covariance kernel, enabling GP-based surrogate modeling on
non-Euclidean spaces like spheres (S²) and SPD manifolds (Sym⁺(n)).

Key idea: k(x, x') = σ² * K( d_geo(x, x') / ℓ )
where d_geo is the geodesic distance on the manifold.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cholesky, solve_triangular, LinAlgError
from scipy.spatial.distance import cdist as euclidean_cdist
from typing import Callable, Optional, Tuple, Union
import warnings


# ─── Available Manifolds ────────────────────────────────────────────────
def get_manifold(name: str, **kwargs):
    """Get a geomstats manifold and its geodesic metric by name.

    Parameters
    ----------
    name : str
        One of 'euclidean', 'sphere', 'spd', 'hyperbolic'

    Returns
    -------
    manifold : object or None (for Euclidean)
    metric : callable or None
        metric_dist(x, y) -> float. For Euclidean, this is None (use scipy cdist).
    """
    if name == 'euclidean':
        return None, None  # handled by fallback Euclidean distance

    import geomstats.backend as gs
    from geomstats.geometry.hypersphere import Hypersphere
    from geomstats.geometry.spd_matrices import SPDMatrices, SPDLogEuclideanMetric
    from geomstats.geometry.poincare_ball import PoincareBall

    name = name.lower()

    if name == 'sphere':
        dim = kwargs.get('dim', 2)
        manifold = Hypersphere(dim=dim)
        metric = manifold.metric
        return manifold, metric

    elif name == 'spd':
        n = kwargs.get('n', 3)
        manifold = SPDMatrices(n=n)
        metric = SPDLogEuclideanMetric(space=manifold)
        return manifold, metric

    elif name == 'hyperbolic':
        dim = kwargs.get('dim', 2)
        manifold = PoincareBall(dim=dim)
        metric = manifold.metric
        return manifold, metric

    else:
        raise ValueError(f"Unknown manifold: {name}. "
                         "Choose from: 'euclidean', 'sphere', 'spd', 'hyperbolic'")


def pairwise_geodesic_distance(X, manifold, metric) -> np.ndarray:
    """Compute pairwise geodesic distance matrix for points on a manifold.

    geomstats 2.8.0 broadcasting bug: metric.dist(X, Y) with batched inputs
    returns wrong shapes. Use explicit double loop for correctness.

    Parameters
    ----------
    X : np.ndarray of shape (n_points, ...)
    manifold : geomstats manifold object or None
    metric : geomstats metric object or None

    Returns
    -------
    D : np.ndarray of shape (n_points, n_points)
        Symmetric geodesic distance matrix.
    """
    n = X.shape[0]
    if manifold is None:
        return euclidean_cdist(X.reshape(n, -1), X.reshape(n, -1), metric='euclidean')

    import geomstats.backend as gs
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(metric.dist(gs.array(X[i:i+1]), gs.array(X[j:j+1])))
            D[i, j] = D[j, i] = d
    return D


# ─── Kernel Functions ──────────────────────────────────────────────────
def kernel_rbf(d: np.ndarray, length_scale: float = 1.0) -> np.ndarray:
    """Squared exponential (RBF) kernel on normalized distances."""
    return np.exp(-0.5 * (d / length_scale) ** 2)


def kernel_matern32(d: np.ndarray, length_scale: float = 1.0) -> np.ndarray:
    """Matérn kernel with ν = 3/2."""
    r = d / length_scale
    return (1.0 + np.sqrt(3.0) * r) * np.exp(-np.sqrt(3.0) * r)


def kernel_matern52(d: np.ndarray, length_scale: float = 1.0) -> np.ndarray:
    """Matérn kernel with ν = 5/2."""
    r = d / length_scale
    return (1.0 + np.sqrt(5.0) * r + (5.0 / 3.0) * r ** 2) * np.exp(-np.sqrt(5.0) * r)


def kernel_exponential(d: np.ndarray, length_scale: float = 1.0) -> np.ndarray:
    """Exponential (Ornstein-Uhlenbeck) kernel."""
    return np.exp(-d / length_scale)


KERNEL_MAP = {
    'rbf': kernel_rbf,
    'matern32': kernel_matern32,
    'matern52': kernel_matern52,
    'exponential': kernel_exponential,
}


# ─── Riemannian Kriging (Gaussian Process) ──────────────────────────────
class RiemannianKriging:
    """Gaussian Process regression using geodesic distance on a manifold.

    Parameters
    ----------
    manifold_name : str
        'euclidean', 'sphere', 'spd', 'hyperbolic'
    kernel : str
        'rbf', 'matern32', 'matern52', 'exponential'
    length_scale : float
        Initial length scale hyperparameter.
    sigma_f : float
        Signal standard deviation.
    sigma_n : float
        Noise standard deviation (nugget).
    manifold_kwargs : dict
        Extra args for geomstats manifold (e.g., dim, n).
    normalize_y : bool
        Whether to normalize target values to zero mean.
    optimizer : str or None
        'l-bfgs-b' for MLE optimization, None to skip.
    random_state : int or None
    """

    def __init__(
        self,
        manifold_name: str = 'sphere',
        kernel: str = 'matern32',
        length_scale: float = 1.0,
        sigma_f: float = 1.0,
        sigma_n: float = 1e-6,
        jitter: float = 1e-8,
        manifold_kwargs: Optional[dict] = None,
        normalize_y: bool = True,
        optimizer: Optional[str] = 'l-bfgs-b',
        random_state: Optional[int] = None,
    ):
        self.manifold_name = manifold_name
        self.kernel_name = kernel
        self.length_scale = length_scale
        self.sigma_f = sigma_f
        self.sigma_n = sigma_n
        self.jitter = jitter
        self.manifold_kwargs = manifold_kwargs or {}
        self.normalize_y = normalize_y
        self.optimizer = optimizer
        self.random_state = random_state

        self._manifold = None
        self._metric = None
        self._kernel_fn = KERNEL_MAP[kernel]
        self._n_spd = None  # SPD matrix dimension, set during fit

        # Fitted state
        self.X_train_ = None
        self.y_train_ = None
        self.y_mean_ = 0.0
        self.y_std_ = 1.0
        self.L_ = None      # Cholesky of K(X, X) + σ²I
        self.alpha_ = None  # K⁻¹ y
        self.log_likelihood_ = -np.inf

    def _reshape_X(self, X: np.ndarray) -> np.ndarray:
        """Reshape flat vectors to manifold-native format if needed."""
        if self.manifold_name == 'spd' and X.ndim == 2 and X.shape[1] == 9:
            n = X.shape[0]
            X_reshaped = np.zeros((n, 3, 3))
            for i in range(n):
                L = np.zeros((3, 3))
                idx = 0
                for row in range(3):
                    for col in range(3):
                        if row > col:
                            L[row, col] = X[i, idx]
                        elif row == col:
                            L[row, col] = np.exp(X[i, idx])
                        idx += 1
                X_reshaped[i] = L @ L.T + 1e-6 * np.eye(3)
            return X_reshaped
        return X

    def _get_kernel_matrix(self, D: np.ndarray) -> np.ndarray:
        """Build covariance matrix from distance matrix."""
        K = self._kernel_fn(D, self.length_scale)
        K = self.sigma_f ** 2 * K
        # Add noise + jitter on diagonal
        nugget = self.sigma_n ** 2 + self.jitter
        K.flat[::K.shape[0] + 1] += nugget
        return K

    def _negative_log_likelihood(self, params: np.ndarray, D: np.ndarray, y: np.ndarray) -> float:
        """Negative log marginal likelihood for optimization."""
        ls, sf, sn = np.exp(params)
        K = sf ** 2 * self._kernel_fn(D, ls)
        nugget = sn ** 2 + self.jitter
        K.flat[::K.shape[0] + 1] += nugget

        try:
            L = cholesky(K, lower=True)
        except LinAlgError:
            return 1e12

        alpha = solve_triangular(L.T, solve_triangular(L, y, lower=True))
        n = len(y)
        nll = 0.5 * y @ alpha + np.sum(np.log(np.diag(L))) + 0.5 * n * np.log(2 * np.pi)
        return float(nll)

    def _stable_cholesky(self, K: np.ndarray) -> np.ndarray:
        """Cholesky decomposition with escalating jitter fallback.

        Tries increasing jitter values if the matrix is not positive definite.
        """
        base_jitter = self.jitter
        for factor in [1, 10, 100, 1000, 10000]:
            try:
                K_fixed = K.copy()
                nugget = base_jitter * factor
                K_fixed.flat[::K.shape[0] + 1] += nugget - self.jitter  # replace jitter
                return cholesky(K_fixed, lower=True)
            except LinAlgError:
                continue
        # Last resort: heavy jitter
        K_fixed = K.copy()
        K_fixed.flat[::K.shape[0] + 1] += 1e-2
        return cholesky(K_fixed, lower=True)

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RiemannianKriging':
        """Fit the Gaussian process to training data.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input points on the manifold.
        y : np.ndarray of shape (n_samples,)
            Target values.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        n = len(X)

        # Initialize manifold
        self._manifold, self._metric = get_manifold(
            self.manifold_name, **self.manifold_kwargs
        )

        # Normalize targets
        if self.normalize_y:
            self.y_mean_ = y.mean()
            self.y_std_ = y.std() if y.std() > 1e-12 else 1.0
            y_norm = (y - self.y_mean_) / self.y_std_
        else:
            self.y_mean_ = 0.0
            self.y_std_ = 1.0
            y_norm = y.copy()

        # Reshape for manifold (e.g. SPD flat → matrix)
        X_manifold = self._reshape_X(X)
        self.X_train_ = X
        self.y_train_ = y_norm

        # Compute distance matrix
        D = pairwise_geodesic_distance(X_manifold, self._manifold, self._metric)
        self._D_train_ = D

        # Optimize hyperparameters
        if self.optimizer == 'l-bfgs-b':
            initial_params = np.log([
                max(self.length_scale, 1e-6),
                max(self.sigma_f, 1e-6),
                max(self.sigma_n, 1e-6),
            ])
            bounds = [(-5, 5), (-5, 5), (-10, 0)]  # ln bounds

            result = minimize(
                self._negative_log_likelihood,
                initial_params,
                args=(D, y_norm),
                method='L-BFGS-B',
                bounds=bounds,
                options={'maxiter': 200, 'ftol': 1e-8},
            )

            if result.success:
                ls, sf, sn = np.exp(result.x)
                self.length_scale = ls
                self.sigma_f = sf
                self.sigma_n = sn
                self.log_likelihood_ = -result.fun

        # Build final covariance matrix
        K = self._get_kernel_matrix(D)
        self.L_ = self._stable_cholesky(K)
        self.alpha_ = solve_triangular(
            self.L_.T,
            solve_triangular(self.L_, y_norm, lower=True)
        )

        return self

    def predict(self, X_test: np.ndarray, return_std: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Predict at test points.

        Parameters
        ----------
        X_test : np.ndarray of shape (n_test, n_features)
        return_std : bool

        Returns
        -------
        y_mean : np.ndarray of shape (n_test,)
        y_std : np.ndarray of shape (n_test,), optional
        """
        if self.X_train_ is None:
            raise RuntimeError("Model must be fitted before prediction.")

        X_test = np.asarray(X_test, dtype=np.float64)
        n_test = X_test.shape[0]
        n_train = len(self.X_train_)

        # Reshape test points for manifold
        X_test_manifold = self._reshape_X(X_test)
        X_train_manifold = self._reshape_X(self.X_train_)

        # Compute cross distances
        import geomstats.backend as gs

        if self._manifold is None:
            D_cross = euclidean_cdist(
                X_test.reshape(n_test, -1),
                self.X_train_.reshape(n_train, -1),
                metric='euclidean'
            )
        else:
            D_cross = np.zeros((n_test, n_train), dtype=np.float64)
            for i in range(n_test):
                for j in range(n_train):
                    d = float(self._metric.dist(
                        gs.array(X_test_manifold[i:i+1]),
                        gs.array(X_train_manifold[j:j+1])
                    ))
                    D_cross[i, j] = d

        # K(X_test, X_train)
        K_star = self.sigma_f ** 2 * self._kernel_fn(D_cross, self.length_scale)

        # Mean: K_star @ alpha
        y_mean = K_star @ self.alpha_
        y_mean = y_mean * self.y_std_ + self.y_mean_

        if not return_std:
            return y_mean

        # Variance: K(X_test, X_test) - K_star @ K⁻¹ @ K_starᵀ
        # Use the Cholesky for efficient solve
        V = solve_triangular(self.L_, K_star.T, lower=True)  # L⁻¹ K_starᵀ
        K_self = np.ones(n_test) * self.sigma_f ** 2  # k(x, x) = σ²
        y_var = K_self - np.sum(V ** 2, axis=0)
        y_var = np.maximum(y_var, 0.0)  # numerical safety
        y_std = np.sqrt(y_var) * self.y_std_

        return y_mean, y_std


# ─── Utility ────────────────────────────────────────────────────────────
def sample_on_manifold(manifold_name: str, n: int = 100, **kwargs) -> np.ndarray:
    """Uniformly sample points on a manifold (for initialization/testing).

    Parameters
    ----------
    manifold_name : str
    n : int
    kwargs : passed to get_manifold

    Returns
    -------
    X : np.ndarray of shape (n, dim)
    """
    manifold, _ = get_manifold(manifold_name, **kwargs)

    if manifold is None:
        # Euclidean
        dim = kwargs.get('dim', 2)
        rng = np.random.default_rng(42)
        return rng.uniform(-1, 1, size=(n, dim))

    # geomstats' random_uniform
    if hasattr(manifold, 'random_uniform'):
        return np.array(manifold.random_uniform(n))
    elif hasattr(manifold, 'random_point'):
        return np.array(manifold.random_point(n))
    else:
        raise ValueError(f"Manifold {manifold_name} has no sampling method")


if __name__ == '__main__':
    # Quick smoke test
    import matplotlib.pyplot as plt

    # 1D Euclidean test (simple sanity check)
    rng = np.random.default_rng(0)
    X_train = rng.uniform(-3, 3, size=(20, 1))
    y_train = np.sin(X_train[:, 0]) + 0.05 * rng.normal(size=20)

    gp = RiemannianKriging(
        manifold_name='euclidean',
        kernel='matern32',
        optimizer='l-bfgs-b',
    )
    gp.fit(X_train, y_train)
    print(f"Trained: ℓ={gp.length_scale:.4f}, σ_f={gp.sigma_f:.4f}, σ_n={gp.sigma_n:.4f}")
    print(f"Log-likelihood: {gp.log_likelihood_:.2f}")

    X_test = np.linspace(-4, 4, 200).reshape(-1, 1)
    y_mean, y_std = gp.predict(X_test, return_std=True)

    plt.figure(figsize=(10, 4))
    plt.plot(X_train, y_train, 'ro', label='Training')
    plt.plot(X_test, y_mean, 'b-', label='Mean')
    plt.fill_between(X_test[:, 0], y_mean - 1.96*y_std, y_mean + 1.96*y_std,
                     alpha=0.2, color='b', label='95% CI')
    plt.title('RiemannianKriging — Euclidean (Smoke Test)')
    plt.legend()
    plt.savefig('analysis/figures/smoke_test_euclidean.png', dpi=150)
    plt.close()
    print("Smoke test complete → analysis/figures/smoke_test_euclidean.png")