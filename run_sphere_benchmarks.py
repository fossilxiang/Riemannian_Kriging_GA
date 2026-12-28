"""Rerun all sphere benchmarks with manifold projection fix."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.run_benchmark import run_single_benchmark

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'processed')
os.makedirs(RESULTS_DIR, exist_ok=True)

# Only re-run sphere benchmarks (Euclidean baselines are fine as-is)
BENCH_LIST = [
    'sphere_ackley', 'sphere_rastrigin',
    'sphere_harmonic_n4', 'sphere_vmf_mixture', 'sphere_geodesic_target',
]

for bench_name in BENCH_LIST:
    print(f"\n##### {bench_name} #####", flush=True)
    t0 = time.time()
    try:
        result = run_single_benchmark(
            bench_name, n_trials=20, pop_size=40,
            n_generations=40, top_k_frac=0.2, n_initial=25, verbose=True,
        )
        path = os.path.join(RESULTS_DIR, f"{bench_name}_results.json")
        with open(path, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"  ✓ Saved ({time.time()-t0:.0f}s)", flush=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"  ✗ ERROR: {e}", flush=True)

print("\nAll done!", flush=True)