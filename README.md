# Intrinsic Riemannian Kriging-Assisted Evolutionary Optimization (RK-EA)

Official code, benchmark suite, raw experimental checkpoints, statistical analysis scripts, and manuscript source for:

> **Intrinsic Riemannian Kriging-Assisted Evolutionary Optimization with Provably Positive-Definite Multi-Scale Manifold Kernels**  
> Xiang Hua (ORCID: [0000-0001-8485-9063](https://orcid.org/0000-0001-8485-9063))  
> Yangtze University, China (`xianghua@yangtzeu.edu.cn`)  
> *Preprint formatted for Swarm and Evolutionary Computation (Elsevier)*

---

## Key Highlights

- **Provably Strictly Positive-Definite Manifold Kernels** (`src/q1/kernels.py`):
  - Dimension-calibrated **Multi-Scale Spectral–Poisson Kernels** on hyperspheres $S^d$ ($d=2,5,10$) and the special orthogonal group $\mathrm{SO}(3)$, eliminating both naive geodesic PD violations (**0.0%** vs. up to **80.0%** for naive geodesic RBF) and the $\mathcal{O}(\pi/L)$ spectral truncation resolution floor.
  - Strictly PD Log-Euclidean Matérn kernels on $\mathrm{Sym}^+(n)$ and factorized ARD tensor-product kernels on heterogeneous product manifolds.
  - Precomputed spectral basis tensor caching for **4.7×** end-to-end GP fit-plus-predict acceleration ($593.2\text{ ms} \to 126.8\text{ ms}$ at $N=100$ on $S^5$).
- **Pure Vectorized Riemannian Manifolds Engine** (`src/q1/manifolds.py`): Closed-form geodesic distances, exponential/logarithmic maps, projections, and geodesic maximin sampling for $S^d$, $\mathrm{Sym}^+(n)$, $\mathrm{SO}(3)$, and arbitrary product manifolds (>35× faster than loop-based `geomstats 2.8.0` on $S^2$).
- **Intrinsic Geodesic Evolutionary Operators & Adaptive Batch Portfolio** (`src/q1/algorithms.py`): Geodesic Simulated Binary Crossover (G-SBX), dimension-calibrated 4-tier tangent-space mutation, surrogate-guided inner EA, and adaptive batch portfolio infill (EI + cosine-annealed LCB + greedy exploitation + explorative LCB with geodesic repulsion).
- **18-Problem Manifold Benchmark Suite** (`src/q1/benchmarks.py`): Covers $S^2, S^5, S^{10}$, $\mathrm{Sym}^+(3), \mathrm{Sym}^+(4)$, $\mathrm{SO}(3)$, $S^2 \times \mathrm{Sym}^+(3)$, plus two engineering applications (*Robotic Orientation & Cartesian Impedance Stiffness Optimization* on $\mathrm{SO}(3)\times\mathrm{Sym}^+(3)$ and *Spherical Satellite/Sensor Constellation Placement* on $(S^2)^4$), evaluated under strictly equal true FE budgets and enforced manifold projection.

---

## Main Empirical Summary

Across 18 benchmarks × 6 algorithms × 20 independent trials (Friedman $\chi^2 = 63.97, p = 1.83 \times 10^{-12}$):

| Algorithm | Avg. Friedman Rank | RK-EA W / T / L (Holm–MWU) | Median Norm. IQR | Mean Time / Trial |
| :--- | :---: | :---: | :---: | :---: |
| **RK-EA (Ours)** | **1.89** | — | **0.0231** | 5.91 s |
| EK-GA | 2.44 | 7 / 6 / 5 | 0.0311 | 1.92 s |
| RBO | 2.78 | **13 / 5 / 0** | 0.0436 | 10.93 s |
| RBF-SAEA | 3.00 | 10 / 3 / 5 | 0.1406 | 0.30 s |
| R-GA | 5.00 | 17 / 1 / 0 | 0.4116 | 0.04 s |
| P-GA | 5.89 | 18 / 0 / 0 | 1.0000 | 0.03 s |

- Sweeps **1.00 average rank** across all SPD (4/4), Product (1/1), and Engineering (2/2) problems, cutting optimization error by **6–173×** relative to EK-GA and **16.8–49×** relative to RBO.
- Saves **80.7%** of true FEs relative to P-GA (**72.1%** relative to R-GA) and runs **1.85× faster** than sequential RBO.

---

## Repository Structure

```text
Riemannian_Kriging_GA/
├── src/
│   ├── q1/                         # Main RK-EA framework (Plan A, SWEVO paper)
│   │   ├── manifolds.py            # Vectorized S^d, Sym^+(n), SO(3), ProductManifold
│   │   ├── kernels.py              # Multi-Scale Spectral-Poisson, Log-Euclidean, ARD kernels & GP
│   │   ├── benchmarks.py           # 18 manifold benchmarks (incl. 2 engineering problems)
│   │   └── algorithms.py           # RK-EA + 5 baselines (P-GA, R-GA, RBF-SAEA, EK-GA, RBO)
│   └── *.py                        # Preserved prototype lineage (Plan B)
├── experiments/
│   └── run_q1_suite.py             # Parallel runner: Main (18x6x20), PD Audit, Ablation, Sensitivity
├── analysis/
│   └── q1_analysis.py              # Nonparametric stats (Friedman/Nemenyi/Holm-MWU/BF) & 7 paper figures
├── tests/
│   └── test_q1_core.py             # Geometric identities & strict PD unit tests
├── data/
│   ├── q1_results/                 # Complete raw JSON checkpoints & statistical_summary.json
│   └── processed/                  # Legacy prototype results
├── paper/
│   ├── main.tex                    # Elsevier elsarticle (Swarm and Evolutionary Computation) source
│   ├── main.pdf                    # Compiled 14-page SWEVO camera-ready PDF
│   ├── highlights.txt              # Elsevier Highlights (<= 85 chars per bullet)
│   ├── figures/                    # 7 publication figures (PDF + 300 DPI PNG)
│   └── tables/                     # 5 auto-generated LaTeX tables
└── docs/
    ├── plan_B_roadmap.md           # Preserved Plan B roadmap
    └── peer_review/                # Pre-submission peer-review audit artifacts
```

---

## Quick Start & Reproduction

```bash
pip install -r requirements.txt

# 1. Verify geometric identities, Exp/Log accuracy, and strict PD kernels
PYTHONPATH=. python tests/test_q1_core.py

# 2. Reproduce all 4 experiments (PD audit, 18-benchmark main suite, 9-variant ablation, sensitivity)
#    Checkpoints are loaded automatically if data/q1_results/ is present; remove JSONs to rerun from scratch.
PYTHONPATH=. python experiments/run_q1_suite.py all 6

# 3. Regenerate all statistical summaries, LaTeX tables, and 7 publication figures
PYTHONPATH=. python analysis/q1_analysis.py
```

---

## Citation

If you use this codebase or benchmark suite in your research, please cite:

```bibtex
@article{hua2026rkea,
  title   = {Intrinsic Riemannian Kriging-Assisted Evolutionary Optimization with Provably Positive-Definite Multi-Scale Manifold Kernels},
  author  = {Hua, Xiang},
  journal = {Swarm and Evolutionary Computation},
  year    = {2026},
  note    = {Preprint; code available at https://github.com/fossilxiang/Riemannian\_Kriging\_GA}
}
```

## License

This project is released under the [MIT License](LICENSE).
