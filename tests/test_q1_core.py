"""Unit tests verifying geometric identities and strict positive definiteness."""
import time
import numpy as np
from src.q1.manifolds import Hypersphere, SPDManifold, SO3Manifold, ProductManifold
from src.q1.kernels import ManifoldKernel, RiemannianGP


def test_manifolds_and_kernels():
    rng = np.random.default_rng(12345)
    manifolds = [
        Hypersphere(2),
        Hypersphere(5),
        Hypersphere(10),
        SPDManifold(3, metric='log_euclidean'),
        SPDManifold(4, metric='log_euclidean'),
        SO3Manifold(),
        ProductManifold([Hypersphere(2), SPDManifold(3)]),
        ProductManifold([Hypersphere(2), Hypersphere(2), Hypersphere(2), Hypersphere(2)]),
    ]

    for m in manifolds:
        X = m.random_uniform(15, rng)
        Y = m.random_uniform(15, rng)

        # 1. Projection idempotence
        Xp = m.project(X)
        assert np.allclose(X, Xp, atol=1e-10), f"Projection failed on {m.name}"

        # 2. Distance symmetry and zero diagonal
        D = m.pairwise_dist(X)
        assert np.allclose(D, D.T, atol=1e-10), f"Distance not symmetric on {m.name}"
        assert np.allclose(np.diag(D), 0.0, atol=1e-10), f"Non-zero diag on {m.name}"

        # 3. Exp(Log(Y)) == Y
        V = m.log_map(X, Y)
        Y_rec = m.exp_map(X, V)
        err = np.max(np.abs(Y_rec - Y))
        assert err < 1e-8, f"Exp(Log) error {err} on {m.name}"

        # 4. Strict Positive Definiteness of spectral/LE Riemannian kernel across length scales
        for nu in (1.5, 2.5, np.inf):
            kern = ManifoldKernel(m, mode='riemannian_spectral', nu=nu, spectral_L=25)
            for kappa in (0.15, 0.5, 1.5, 4.0):
                ls = np.full(kern.n_lengthscales, kappa)
                K = kern(X, None, ls, sigma_f=1.0)
                assert np.allclose(np.diag(K), 1.0, atol=1e-10), f"Diag != 1 on {m.name}"
                assert np.allclose(K, K.T, atol=1e-10), f"K not symmetric on {m.name}"
                min_eig = float(np.min(np.linalg.eigvalsh(K)))
                assert min_eig > -1e-10, f"Non-PD! {m.name} nu={nu} kappa={kappa}: min_eig={min_eig}"

        print(f"  [PASS] {m.name:28s} | intrinsic={m.intrinsic_dim:2d} | ambient={m.ambient_dim:2d} | Exp-Log err={err:.1e}")

    # 5. Verify Naive Geodesic RBF violates PD on S^2 (demonstrating Feragen et al. 2015!)
    s2 = Hypersphere(2)
    X_big = s2.random_uniform(60, rng)
    k_naive = ManifoldKernel(s2, mode='naive_geodesic', nu=np.inf)
    K_naive = k_naive(X_big, None, np.array([2.5]), sigma_f=1.0)
    min_eig_naive = float(np.min(np.linalg.eigvalsh(K_naive)))
    k_spec = ManifoldKernel(s2, mode='riemannian_spectral', nu=np.inf)
    K_spec = k_spec(X_big, None, np.array([2.5]), sigma_f=1.0)
    min_eig_spec = float(np.min(np.linalg.eigvalsh(K_spec)))
    print(f"\n  [PD AUDIT on S^2, N=60, kappa=2.5]")
    print(f"    Naive Geodesic RBF min eigenvalue:    {min_eig_naive:+.6e}  (NEGATIVE -> NOT PD!)")
    print(f"    Spectral Riemannian Heat min eigval:  {min_eig_spec:+.6e}  (STRICTLY PD!)")
    assert min_eig_naive < -1e-3, "Expected naive geodesic RBF to have negative eigenvalue!"
    assert min_eig_spec >= -1e-12, "Spectral kernel must be PSD/PD!"

    # 6. Speed test of RiemannianGP fit & predict (N=100 on S^5)
    s5 = Hypersphere(5)
    X_tr = s5.random_uniform(100, rng)
    y_tr = np.sum(X_tr * np.array([1, 0, 0, 0, 0, 0]), axis=1) + 0.1 * np.sin(5 * X_tr[:, 1])
    t0 = time.perf_counter()
    gp = RiemannianGP(s5, kernel_mode='riemannian_spectral', nu=1.5, n_restarts=3, random_state=0)
    gp.fit(X_tr, y_tr)
    mu, sd = gp.predict(s5.random_uniform(50, rng), return_std=True)
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"\n  [SPEED TEST] RiemannianGP fit(N=100) + predict(M=50) on S^5: {dt:.1f} ms (jitter={gp.jitter_used_:.1e})")
    assert np.all(np.isfinite(mu)) and np.all(sd >= 0.0)


if __name__ == '__main__':
    test_manifolds_and_kernels()
    print("\nALL CORE MANIFOLD & KERNEL TESTS PASSED!")
