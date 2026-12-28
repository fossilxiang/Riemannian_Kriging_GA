"""
Experiment runner for Riemannian Kriging GA benchmarks.

Compares three strategies across multiple benchmark functions:
  1. Vanilla GA (no surrogate)
  2. Euclidean Kriging GA (surrogate with Euclidean distance)
  3. Riemannian Kriging GA (surrogate with geodesic distance)

Runs n_trials per configuration and saves results to data/processed/.
"""

import os
import sys
import json
import numpy as np
import time
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ga_agent import SurrogateAssistedGA, run_ga_comparison
from src.benchmarks import BENCHMARKS, list_benchmarks

RESULTS_DIR = Path(__file__).parent.parent / 'data' / 'processed'


def get_wrapped_objective(bench_name: str, manifold_name: str):
    """Wrap benchmark function with SPD point construction if needed."""
    cfg = BENCHMARKS[bench_name]

    if manifold_name == 'spd':
        def wrapped(X_flat: np.ndarray) -> np.ndarray:
            """Reconstruct SPD matrices from flat vectors."""
            n = X_flat.shape[0]
            mats = np.zeros((n, 9))
            for i in range(n):
                # Build lower-triangular with diagonal exponentiated
                L = np.zeros((3, 3))
                idx = 0
                for row in range(3):
                    for col in range(3):
                        if row > col:
                            L[row, col] = X_flat[i, idx]
                        elif row == col:
                            L[row, col] = np.exp(X_flat[i, idx])  # ensure positive diagonal
                        idx += 1
                SPD = L @ L.T + 1e-6 * np.eye(3)
                mats[i] = SPD.ravel()
            return cfg['fn'](mats)
    else:
        wrapped = cfg['fn']

    return wrapped


def run_single_benchmark(
    bench_name: str,
    n_trials: int = 10,
    pop_size: int = 50,
    n_generations: int = 50,
    n_initial: int = 20,
    top_k_frac: float = 0.1,
    verbose: bool = True,
) -> dict:
    """Run all three strategies on a single benchmark.

    Strategies:
      - 'none': vanilla GA
      - 'euclidean_kriging': Euclidean Kriging surrogate
      - 'riemannian_kriging': Riemannian Kriging surrogate (geodesic dist)
    """
    cfg = BENCHMARKS[bench_name]
    bounds = cfg['bounds']
    manifold = cfg['manifold']
    manifold_kwargs = cfg['manifold_kwargs']

    if verbose:
        print(f"\n{'#'*60}")
        print(f"# Benchmark: {bench_name} (manifold={manifold}, d={cfg['d']})")
        print(f"{'#'*60}")

    objective = get_wrapped_objective(bench_name, manifold)

    # ── Strategy 1: Vanilla GA ──
    if verbose:
        print("\n>>> Vanilla GA (no surrogate)")

    vanilla_results = {
        'best_fitness': [],
        'n_evaluations': [],
        'convergence': [],
        'time': [],
    }

    for trial in range(n_trials):
        seed = trial * 100
        t0 = time.time()
        ga = SurrogateAssistedGA(
            objective_fn=objective,
            bounds=bounds,
            manifold_name='euclidean',
            surrogate_strategy='none',
            pop_size=pop_size,
            n_generations=n_generations,
            n_initial=0,
            random_state=seed,
            verbose=False,
        )
        best_X, best_y = ga.run()
        elapsed = time.time() - t0
        vanilla_results['best_fitness'].append(float(best_y))
        vanilla_results['n_evaluations'].append(int(ga.n_total_evaluations))
        vanilla_results['convergence'].append([float(v) for v in ga.history['best_fitness']])
        vanilla_results['time'].append(float(elapsed))

    # ── Strategy 2: Euclidean Kriging GA ──
    if verbose:
        print("\n>>> Euclidean Kriging GA")

    euclidean_results = {
        'best_fitness': [],
        'n_evaluations': [],
        'convergence': [],
        'time': [],
    }

    for trial in range(n_trials):
        seed = trial * 100 + 1
        t0 = time.time()
        ga = SurrogateAssistedGA(
            objective_fn=objective,
            bounds=bounds,
            manifold_name='euclidean',
            surrogate_strategy='topk',
            pop_size=pop_size,
            n_generations=n_generations,
            n_initial=n_initial,
            top_k_frac=top_k_frac,
            random_state=seed,
            verbose=False,
        )
        best_X, best_y = ga.run()
        elapsed = time.time() - t0
        euclidean_results['best_fitness'].append(float(best_y))
        euclidean_results['n_evaluations'].append(int(ga.n_total_evaluations))
        euclidean_results['convergence'].append([float(v) for v in ga.history['best_fitness']])
        euclidean_results['time'].append(float(elapsed))

    # ── Strategy 3: Riemannian Kriging GA ──
    if verbose:
        print(f"\n>>> Riemannian Kriging GA ({manifold})")

    riemannian_results = {
        'best_fitness': [],
        'n_evaluations': [],
        'convergence': [],
        'time': [],
    }

    for trial in range(n_trials):
        seed = trial * 100 + 2
        t0 = time.time()
        ga = SurrogateAssistedGA(
            objective_fn=objective,
            bounds=bounds,
            manifold_name=manifold,
            manifold_kwargs=manifold_kwargs,
            surrogate_strategy='topk',
            pop_size=pop_size,
            n_generations=n_generations,
            n_initial=n_initial,
            top_k_frac=top_k_frac,
            random_state=seed,
            verbose=False,
        )
        best_X, best_y = ga.run()
        elapsed = time.time() - t0
        riemannian_results['best_fitness'].append(float(best_y))
        riemannian_results['n_evaluations'].append(int(ga.n_total_evaluations))
        riemannian_results['convergence'].append([float(v) for v in ga.history['best_fitness']])
        riemannian_results['time'].append(float(elapsed))

    # ── Aggregate ──
    results = {
        'benchmark': bench_name,
        'manifold': manifold,
        'dim': cfg['d'],
        'vanilla_ga': vanilla_results,
        'euclidean_kriging': euclidean_results,
        'riemannian_kriging': riemannian_results,
        'config': {
            'n_trials': n_trials,
            'pop_size': pop_size,
            'n_generations': n_generations,
            'n_initial': n_initial,
            'top_k_frac': top_k_frac,
        },
    }

    # Print summary
    if verbose:
        print(f"\n{'─'*60}")
        print(f"Results: {bench_name}")
        print(f"{'─'*60}")
        for name, res in [('Vanilla GA', vanilla_results),
                          ('Euclidean Kriging', euclidean_results),
                          ('Riemannian Kriging', riemannian_results)]:
            fit = np.array(res['best_fitness'])
            evals = np.array(res['n_evaluations'])
            tm = np.array(res['time'])
            print(f"  {name:25s}: best={fit.mean():.4f}±{fit.std():.4f}  "
                  f"evals={evals.mean():.0f}  time={tm.mean():.1f}s")

    return results


def run_all_benchmarks(benchmarks: list = None, n_trials: int = 10, **kwargs):
    """Run all benchmarks and save results."""
    if benchmarks is None:
        benchmarks = list_benchmarks()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_results = {}

    for bench_name in benchmarks:
        try:
            results = run_single_benchmark(bench_name, n_trials=n_trials, verbose=True, **kwargs)
            all_results[bench_name] = results

            # Save individual
            out = RESULTS_DIR / f"{bench_name}_results.json"
            with open(out, 'w') as f:
                json.dump(results, f, indent=2, cls=_NumpyEncoder)
            print(f"  → Saved to {out}")
        except Exception as e:
            print(f"  ✗ ERROR on {bench_name}: {e}")
            import traceback
            traceback.print_exc()

    # Save combined
    combined = RESULTS_DIR / 'all_results.json'
    with open(combined, 'w') as f:
        json.dump(all_results, f, indent=2, cls=_NumpyEncoder)
    print(f"\nAll results saved to {combined}")

    return all_results


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


if __name__ == '__main__':
    import sys
    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    pop_size = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    n_gen = int(sys.argv[3]) if len(sys.argv) > 3 else 40

    all_benchmarks = [
        # Original benchmarks (for continuity)
        'sphere_ackley', 'sphere_rastrigin',
        'euclidean_ackley', 'euclidean_rastrigin',
        # Native S² benchmarks (geometry matters here!)
        'sphere_harmonic_n4', 'sphere_vmf_mixture', 'sphere_geodesic_target',
    ]

    print(f"Running {n_trials} trials, pop={pop_size}, gens={n_gen}, top_k_frac=0.2")
    print(f"Benchmarks ({len(all_benchmarks)}): {all_benchmarks}")

    results = run_all_benchmarks(
        benchmarks=all_benchmarks,
        n_trials=n_trials,
        pop_size=pop_size,
        n_generations=n_gen,
        top_k_frac=0.2,
        n_initial=25,
    )

    print("\nDone!")