# Plan B Preserved Baseline & Future Application Roadmap

As requested, the original Plan B prototype files have been preserved untouched for future application-oriented extensions:

- `src/riemannian_kriging.py` — Original geomstats-based `RiemannianKriging` wrapper.
- `src/ga_agent.py` — Original `SurrogateAssistedGA` implementation.
- `src/benchmarks.py` — Original benchmark functions.
- `src/run_benchmark.py` — Original runner script.
- `data/processed/*` — Original preliminary experiment JSON files.
- `paper/main_v1_legacy.tex` — Backup of the initial draft manuscript prior to the Plan A Q1 overhaul.

## Key Lessons & Fixes to Port into Future Plan B Application Work
1. **Strict Manifold Feasibility**: Ensure all baseline algorithms project candidates onto the target manifold before objective evaluation (fixing the `sphere_vmf_mixture` off-manifold artifact).
2. **Vectorized Geodesic & Spectral Kernels**: Reuse `src/q1/manifolds.py` and `src/q1/kernels.py` to avoid `geomstats 2.8.0` Python double-loop overhead (~48s/trial -> <1s/trial) and guarantee strict positive definiteness on positively curved spaces.
3. **Domain-Specific Application Hooks**: Extend `ProductManifold` and `BenchmarkProblem` to real industrial CAD/FEM/CFD simulators, multi-objective Pareto manifold optimization (MOEA/D on manifolds), or noisy physical experiments with heteroscedastic Riemannian Kriging.
