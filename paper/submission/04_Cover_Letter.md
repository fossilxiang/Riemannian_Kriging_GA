**Date:** December 28, 2026

**To:**  
The Editors-in-Chief  
*Swarm and Evolutionary Computation*  
Elsevier

**Subject:** Submission of Full-Length Original Research Manuscript  
**Manuscript Title:** *Intrinsic Riemannian Kriging-Assisted Evolutionary Optimization with Provably Positive-Definite Multi-Scale Manifold Kernels*  
**Author:** Xiang Hua (ORCID: 0000-0001-8485-9063), Yangtze University, China (`xianghua@yangtzeu.edu.cn`)

Dear Editors-in-Chief,

I am pleased to submit the original research manuscript entitled **"Intrinsic Riemannian Kriging-Assisted Evolutionary Optimization with Provably Positive-Definite Multi-Scale Manifold Kernels"** for consideration as a Full Length Article in *Swarm and Evolutionary Computation*.

Surrogate-assisted evolutionary algorithms (SAEAs) are a flagship research area of *Swarm and Evolutionary Computation*, yet existing Kriging-assisted evolutionary frameworks overwhelmingly assume flat Euclidean search spaces. Many high-impact engineering and scientific optimization problems—such as robotic orientation and Cartesian impedance stiffness tuning, diffusion-tensor covariance estimation, and spherical sensor constellation design—intrinsically inhabit non-Euclidean Riemannian manifolds ($S^d$, $\mathrm{Sym}^+(n)$, $\mathrm{SO}(3)$, and heterogeneous product spaces).

Directly extending Euclidean SAEAs to curved spaces exposes three fundamental theoretical and algorithmic pitfalls that we formally diagnose and resolve in this work:

1. **Provably Strictly Positive-Definite Multi-Scale Manifold Kernels:** We empirically demonstrate across 400 random Gram matrices that naively plugging geodesic distances into radial kernels violates positive definiteness on up to 80.0% of matrices on $S^2$ and 69.0% on $\mathrm{SO}(3)$ (and even the geodesic exponential kernel violates PD on 10.0% of $\mathrm{SO}(3)$ matrices), while finite-$L$ truncated spectral kernels suffer an $\mathcal{O}(\pi/L)$ local resolution floor and high-dimensional mode collapse. We introduce dimension-calibrated **Multi-Scale Spectral–Poisson** kernels (with exact $L=\infty$ closed-form Poisson completion), Log-Euclidean Matérn kernels on $\mathrm{Sym}^+(n)$, and factorized ARD tensor-product kernels, proving strict positive definiteness for all length scales (Theorem 1) and achieving a 4.7× end-to-end GP fitting speedup via spectral basis caching (Proposition 1).
2. **Intrinsic Geodesic Evolutionary Operators and Adaptive Batch Portfolio:** We integrate Geodesic Simulated Binary Crossover (G-SBX) and dimension-calibrated four-tier tangent-space mutation inside a surrogate-guided inner evolutionary loop paired with a diverse batch portfolio infill criterion (EI, cosine-annealed LCB, greedy exploitation, and explorative LCB with geodesic repulsion).
3. **Rigorous Equal-Budget Benchmarking and Open Reproducibility:** Across 18 manifold benchmarks (intrinsic dimensions $d \in [2, 10]$) including two realistic engineering problems under strictly equal true function evaluation budgets and enforced manifold feasibility, our proposed **RK-EA** attains the top overall Friedman rank (**1.89**, $p = 1.83 \times 10^{-12}$) against five baselines including sequential Riemannian Bayesian Optimization (**RBO**, 13 wins / 5 ties / 0 losses), reduces errors by **6–173×** on SPD, product, and robotic manifolds while transparently analyzing chordal parity on pure embedded spheres $S^d$, saves **80.7%** of function evaluations relative to projected GA, delivers the tightest trial-to-trial stability (median normalized IQR 0.0231), and runs **1.85× faster** than sequential RBO. All code, raw experimental JSON checkpoints, and figure/table scripts are openly available at https://github.com/fossilxiang/Riemannian_Kriging_GA.

**Editorial Confirmations:**
- This manuscript represents original work that has not been published previously and is not under consideration for publication elsewhere.
- The submission has been approved by the sole author, who has no competing financial interests or personal relationships that could have influenced this work.
- No human participants or animal subjects were involved in this computational study.
- During manuscript preparation and code engineering, AI-assisted tools were used strictly under full author supervision for language polishing, LaTeX formatting, and local deterministic quality auditing; the author verified all mathematical derivations, software implementations, experimental outputs, and claims, and takes full responsibility for the content in accordance with Elsevier's AI policy.

Thank you very much for your time and consideration. I look forward to your editorial assessment.

Sincerely,

**Xiang Hua**  
Yangtze University, China  
Email: `xianghua@yangtzeu.edu.cn`  
ORCID: `0000-0001-8485-9063`
