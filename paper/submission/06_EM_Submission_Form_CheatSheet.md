# Editorial Manager Submission Cheat Sheet — *Swarm and Evolutionary Computation*

**Submission Portal:** https://www.editorialmanager.com/swevo/  
**Journal Homepage:** https://www.sciencedirect.com/journal/swarm-and-evolutionary-computation

---

## Step 1: Article Type
- Select: **`Full Length Article`**

---

## Step 2: Files to Attach (Ready in `paper/submission/`)
| EM File Item Type | File to Upload | Notes |
| :--- | :--- | :--- |
| **Cover Letter** | `04_Cover_Letter.docx` | Addressed to Editors-in-Chief; includes Elsevier policy confirmations & AI disclosure. |
| **Highlights (for review)** | `03_Highlights.docx` | 5 bullets, each strictly 80–84 characters ($\le 85$ char limit verified). |
| **Manuscript** | `01_Manuscript.pdf` *(or upload `02_LaTeX_Source_Bundle.zip` / flat files inside `latex_flat/` if EM requests source)* | 14-page SWEVO `elsarticle` PDF; flat LaTeX bundle test-compiled cleanly with 0 errors. |
| **Declaration of Interest Statement** | `05_Declaration_of_Interest.docx` | Standard Elsevier no-conflict statement. |

> **Tip on LaTeX upload in Editorial Manager:** Under Elsevier's *"Your Paper Your Way"*, uploading `01_Manuscript.pdf` as **Manuscript** is accepted for initial review. If you prefer Editorial Manager to compile from LaTeX source directly, upload all files inside `paper/submission/latex_flat/` (`manuscript.tex` as *Manuscript* and `fig1_geometry_concept.pdf` ... `fig7_sensitivity.pdf` as *Figure*), or upload `02_LaTeX_Source_Bundle.zip` if supported.

---

## Step 3: Copy-Paste Metadata Fields

### Full Title
```text
Intrinsic Riemannian Kriging-Assisted Evolutionary Optimization with Provably Positive-Definite Multi-Scale Manifold Kernels
```

### Abstract (246 words — strictly <= 250 words)
```text
Expensive black-box optimization problems in robotics, vision, and sensor placement frequently reside on non-Euclidean Riemannian manifolds—including hyperspheres S^d, symmetric positive definite (SPD) cones Sym^+(n), special orthogonal groups SO(3), and product manifolds. Extending Kriging surrogate-assisted evolutionary algorithms (SAEAs) to curved domains faces three core barriers: (i) substituting geodesic distance into Euclidean radial kernels violates positive definiteness (PD) on positively curved manifolds, causing Cholesky instability; (ii) finite-L spectral kernels suffer from an O(pi/L) angular resolution floor and high-dimensional mode collapse; and (iii) ambient Euclidean variation operators distort intrinsic trajectories. We propose the Intrinsic Riemannian Kriging-Assisted Evolutionary Algorithm (RK-EA), unifying three components: (1) provably strictly PD Multi-Scale Spectral–Poisson kernels on S^d and SO(3) (with dimension-invariant scaling and exact L = infinity Poisson completion), Log-Euclidean Matérn kernels on Sym^+(n), and factorized ARD tensor-product kernels on product spaces; (2) intrinsic geodesic SBX crossover and dimension-calibrated multi-scale tangent mutation; and (3) a surrogate-guided inner Riemannian EA with an adaptive batch portfolio (EI, cosine-annealed LCB, greedy exploitation, and geodesic repulsion). Across a 400-matrix PD audit and 18 equal-budget benchmarks (d in [2, 10]) including two engineering problems, RK-EA achieves 0.0% PD violation (vs. up to 80.0% for naive geodesic RBF), ranks first overall (Friedman 1.89, p = 1.83e-12) with zero losses against Riemannian Bayesian Optimization (RBO, 13/5/0), cuts error by 6–173x on SPD and product/robotic manifolds while remaining competitive on embedded spheres S^d, saves 80.7% of function evaluations over projected GA, achieves the lowest dispersion (median normalized IQR 0.0231), and runs 1.85x faster than RBO.
```

### Keywords (enter individually)
1. `Surrogate-assisted evolutionary algorithms`
2. `Riemannian manifolds`
3. `Gaussian processes`
4. `Positive-definite manifold kernels`
5. `Geodesic evolutionary operators`
6. `Expensive black-box optimization`

### Classifications (Recommended)
- `Surrogate-assisted evolutionary optimization`
- `Evolutionary algorithms`
- `Continuous optimization`
- `Engineering optimization`

### Author & CRediT Information
- **First Name:** `Xiang` | **Last Name:** `Hua`
- **Affiliation:** `Yangtze University, China`
- **Email:** `xianghua@yangtzeu.edu.cn`
- **ORCID:** `0000-0001-8485-9063`
- **Corresponding Author:** Yes
- **CRediT Roles:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Writing – original draft, Writing – review & editing, Visualization.

### Data & Code Availability Statement
```text
All source code (vectorized manifold engine, provably PD kernel library, 18-problem benchmark suite, and six optimization algorithms), raw experimental JSON checkpoints, and figure/table generation scripts are publicly available at https://github.com/fossilxiang/Riemannian_Kriging_GA.
```

### Declaration of Generative AI and AI-Assisted Technologies (Elsevier Questionnaire)
```text
During the preparation of this work, the author used AI-assisted coding and writing tools to support language polishing, LaTeX formatting, and local deterministic consistency verification. After using these tools, the author reviewed, verified, and edited all mathematical proofs, code implementations, experimental data, and text, and takes full responsibility for the content of the published article.
```

---

## Step 4: Suggested Potential Reviewers (Verify Current Institutional Emails Before Entering)
*Select 3–5 international experts without conflicts of interest; confirm their latest institutional emails from their official faculty/Google Scholar pages before submitting:*

1. **Prof. Yaochu Jin** — Westlake University / Bielefeld University (Expert in Surrogate-Assisted Evolutionary Computation; seminal SWEVO & IEEE TEVC author).
2. **Prof. Handing Wang** — Xidian University (Expert in Data-Driven & Surrogate-Assisted Evolutionary Optimization).
3. **Dr. Noémie Jaquier** — Karlsruhe Institute of Technology (KIT) / KTH (Pioneer of Riemannian Bayesian Optimization on $S^d$, $\mathrm{SO}(3)$, and $\mathrm{Sym}^+(n)$ for robotics).
4. **Dr. Viacheslav Borovitskiy** — ETH Zürich (Leading theorist on Matérn Gaussian Processes on Riemannian manifolds and Lie groups).
5. **Prof. Nicolas Boumal** — EPFL (Author of *An Introduction to Optimization on Smooth Manifolds*; expert in manifold optimization).
