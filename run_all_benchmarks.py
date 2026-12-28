"""
Run full benchmark suite sequentially, saving results per benchmark.
Run this directly: python3 run_all_benchmarks.py
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ['PYTHONUNBUFFERED'] = '1'

from src.run_benchmark import run_single_benchmark
from src.benchmarks import BENCHMARKS

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'processed')
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Config ──
N_TRIALS = 20
POP_SIZE = 40
N_GEN = 40
TOP_K = 0.2
N_INITIAL = 25

# ── Benchmarks ──
BENCH_LIST = [
    'euclidean_ackley', 'euclidean_rastrigin',
    'sphere_ackley', 'sphere_rastrigin',
    'sphere_harmonic_n4', 'sphere_vmf_mixture', 'sphere_geodesic_target',
]

print(f"Running {N_TRIALS} trials x {len(BENCH_LIST)} benchmarks")
print(f"pop={POP_SIZE}, gen={N_GEN}, top_k={TOP_K}, n_init={N_INITIAL}")
print("=" * 60)

all_results = {}

for i, bench_name in enumerate(BENCH_LIST):
    print(f"\n{'#'*60}")
    print(f"# [{i+1}/{len(BENCH_LIST)}] {bench_name}")
    print(f"{'#'*60}")
    sys.stdout.flush()

    t0 = time.time()
    try:
        result = run_single_benchmark(
            bench_name,
            n_trials=N_TRIALS,
            pop_size=POP_SIZE,
            n_generations=N_GEN,
            top_k_frac=TOP_K,
            n_initial=N_INITIAL,
            verbose=True,
        )
        elapsed = time.time() - t0

        # Save individual
        path = os.path.join(RESULTS_DIR, f"{bench_name}_results.json")
        with open(path, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"  ✓ Saved ({elapsed:.0f}s)")

        all_results[bench_name] = result

    except Exception as e:
        print(f"  ✗ ERROR: {e}")
        import traceback
        traceback.print_exc()

    sys.stdout.flush()

# Save combined
combined_path = os.path.join(RESULTS_DIR, 'all_results.json')
with open(combined_path, 'w') as f:
    json.dump(all_results, f, indent=2)
print(f"\nAll results saved to {combined_path}")

# Print summary
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
for bench_name in all_results:
    data = all_results[bench_name]
    print(f"\n--- {bench_name} ---")
    for strat in ['vanilla_ga', 'euclidean_kriging', 'riemannian_kriging']:
        fits = data[strat]['best_fitness']
        evals = data[strat]['n_evaluations']
        n = len(fits)
        mean_f = sum(fits)/n
        std_f = (sum((f-mean_f)**2 for f in fits)/n)**0.5
        mean_e = sum(evals)/n
        label = strat.replace('_', ' ').title()
        print(f"  {label:25s}: {mean_f:.4f}±{std_f:.4f}  evals={mean_e:.0f}  n={n}")

print("\nDone!")