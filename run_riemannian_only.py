"""Rerun only Riemannian Kriging strategy on sphere benchmarks."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ['PYTHONUNBUFFERED'] = '1'

from src.benchmarks import BENCHMARKS
from src.ga_agent import SurrogateAssistedGA

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'processed')

def replace_riemannian_in_results(results, riemannian_data):
    """Replace the riemannian_kriging key in existing results."""
    results['riemannian_kriging'] = riemannian_data
    return results

# Sphere benchmarks that need Riemannian re-run
for name in ['sphere_ackley', 'sphere_rastrigin', 'sphere_harmonic_n4', 'sphere_vmf_mixture', 'sphere_geodesic_target']:
    cfg = BENCHMARKS[name]
    fn = cfg['fn']
    bounds = cfg['bounds']
    manifold = cfg['manifold']
    mkwargs = cfg['manifold_kwargs']
    
    print(f"\n##### {name} — Riemannian only #####", flush=True)
    
    riemannian = {'best_fitness': [], 'n_evaluations': [], 'convergence': [], 'time': []}
    
    for trial in range(20):
        seed = trial * 100 + 2
        t0 = time.time()
        ga = SurrogateAssistedGA(fn, bounds, manifold, surrogate_strategy='topk',
                                 pop_size=40, n_generations=40,
                                 n_initial=25, top_k_frac=0.2,
                                 random_state=seed, verbose=False,
                                 manifold_kwargs=mkwargs)
        bx, by = ga.run()
        elapsed = time.time() - t0
        riemannian['best_fitness'].append(float(by))
        riemannian['n_evaluations'].append(int(ga.n_total_evaluations))
        riemannian['convergence'].append([float(v) for v in ga.history['best_fitness']])
        riemannian['time'].append(float(elapsed))
        if (trial + 1) % 5 == 0:
            print(f"  trial {trial+1}/20 done ({elapsed:.0f}s this trial)", flush=True)
    
    # Load existing results and replace Riemannian portion
    path = os.path.join(RESULTS_DIR, f"{name}_results.json")
    if os.path.exists(path):
        with open(path) as f:
            results = json.load(f)
        results['riemannian_kriging'] = riemannian
    else:
        results = {'benchmark': name, 'riemannian_kriging': riemannian}
    
    with open(path, 'w') as f:
        json.dump(results, f, indent=2)
    
    fits = np.array(riemannian['best_fitness'])
    evals = np.array(riemannian['n_evaluations'])
    print(f"  ✓ {name}: {fits.mean():.4f}±{fits.std():.4f}  evals={evals.mean():.0f}  time={sum(riemannian['time']):.0f}s", flush=True)

print("\nAll Riemannian re-runs done!", flush=True)