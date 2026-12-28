# Peer-review working draft — SWEVO-PRE-SUBMISSION-2026-001

> Private working document. Human review, policy checks, and factual verification are required. This pre-submission assessment was prepared locally at the author's request for target journal *Swarm and Evolutionary Computation* (Elsevier).

## Intake record

- Reviewer capacity: `author_requested_reader`
- Peer-review model: `single_anonymized`
- Declared processing plan: `local_deterministic_tools`

# Comments to authors

## Evidence-bounded summary

The manuscript presents the **Intrinsic Riemannian Kriging-Assisted Evolutionary Algorithm (RK-EA)** for expensive black-box optimization on four Riemannian manifold families ($S^d$, $\mathrm{Sym}^+(n)$, $\mathrm{SO}(3)$, and heterogeneous product manifolds). The proposed framework integrates (1) dimension-calibrated Multi-Scale Spectral--Poisson, Log-Euclidean, and factorized ARD tensor-product GP kernels, (2) intrinsic geodesic SBX crossover (G-SBX) and dimension-normalized multi-scale tangent-space mutation, and (3) a surrogate-guided inner evolutionary loop paired with an adaptive batch portfolio infill strategy. The empirical evaluation comprises a 400-matrix positive-definiteness (PD) audit, 18 benchmark problems (including two engineering applications) across six algorithms under equal true function evaluation (FE) budgets, a 9-variant ablation study, and batch/truncation sensitivity analyses.

## Strengths

- **Rigorous diagnosis and resolution of the positive-definiteness barrier (Section 3.2, Section 6.1, Table 1, Fig. 2):** The 400-matrix PD audit documents up to 80.0% PD violations for naive geodesic RBF on $S^2$ and 10.0% violations even for the geodesic exponential kernel on $\mathrm{SO}(3)$, motivating the provably strictly PD Multi-Scale Spectral--Poisson kernel (Theorem 1, 0.0% violations).
- **Fair equal-FE benchmarking with strict manifold feasibility (Section 5.2, Table 2, Fig. 3--4):** All six algorithms—including sequential RBO sharing the identical Riemannian GP kernel and EK-GA sharing the identical adaptive batch portfolio—operate under identical true FE budgets and enforced manifold projection prior to evaluation.
- **Strong empirical gains on curved matrix, Lie-group, and product spaces (Section 6.2, Table 2--3):** RK-EA attains the top Friedman rank (1.89, $p = 1.83\times 10^{-12}$), achieves 13 wins / 5 ties / 0 losses against RBO, sweeps SPD (4/4), product (1/1), and engineering (2/2) benchmarks with 6--173$\times$ lower error than EK-GA, reduces trial-to-trial dispersion (median normalized IQR 0.0231), and runs 1.85$\times$ faster than sequential RBO.
- **Balanced geometric analysis (Section 6.2.3, Section 7):** The manuscript candidly analyzes why ambient chordal Kriging remains competitive on pure embedded spheres $S^d$ while deteriorating substantially on $\mathrm{Sym}^+(n)$ and heterogeneous product spaces.

## Major comments

### Major comment M1

- Location: Section 4.1.2 (Eq. 12), Section 4.1.3 (line 211), and Theorem 1 Proof Sketch.
- Observation: The symbol $\kappa$ is overloaded in Section 4.1.3 as both the flat Mat\'ern shape function $\kappa_{\text{Mat\'ern}-\nu}(\cdot)$ and the length-scale parameter $\kappa$. In addition, Eq. (12) states $c = \kappa$ on $\mathrm{SO}(3)$ without showing the brief small-angle curvature-matching derivation from $1 - \cos(\theta/2) \approx \theta^2/8$.
- Evidence or criterion: Mathematical notation consistency and self-contained reproducibility of covariance kernel definitions.
- Why it matters: Overloaded notation creates implementation ambiguity and invites immediate mathematical clarity critiques during *Swarm and Evolutionary Computation* peer review.
- Requested action: Replace the flat Mat\'ern shape symbol with $\psi_\nu(\cdot)$, include the one-line small-angle curvature matching derivation yielding $c = \kappa$ on $\mathrm{SO}(3)$, and explicitly state the antipodally symmetrized Peter--Weyl series in Theorem 1's proof sketch.

### Major comment M2

- Location: Section 5.2, Table 2 caption, and Section 6.2.4 (`S2-Harmonic`).
- Observation: Table 2's caption labels symbol `=` as "statistically equivalent" based on a nonsignificant Mann--Whitney $U$ test ($p \ge 0.05$). Moreover, Table 2 bolds the lowest arithmetic mean while Mann--Whitney $U$ tests rank/median stochastic dominance, causing `RBF-SAEA` on $S^2$-Harmonic to appear in bold (`0.994`) while carrying a `+` marker favoring RK-EA's tighter median (`0.993517`).
- Evidence or criterion: Nonparametric statistical reporting standards (a nonsignificant $p$-value does not establish formal statistical equivalence without an equivalence margin; ASA statement on $p$-values).
- Why it matters: Calling nonsignificant differences "equivalent" is a common statistical objection in Q1 evolutionary computation reviews, and readers scanning Table 2 need immediate clarity distinguishing bold (mean) from $+/=/-$ (rank/median).
- Requested action: Replace "equivalent" with "not significantly different" in Table 2's caption, add an explicit footnote clarifying bold (arithmetic mean) versus $+/=/-$ (rank/median stochastic dominance under Mann--Whitney $U$), and disclose the exact per-trial shared initial-design seed scheme (`1000 + 97t`) in Section 5.2.

### Major comment M3

- Location: Section 4.2--4.3, Section 5.2, and End Matter.
- Observation: Exact hyperparameters for all baselines (P-GA/R-GA population size and SBX/mutation parameters, RBF-SAEA cycling merit weights, RBO multi-start candidate budgets, RK-EA L-BFGS-B log-parameter bounds and warm-start refit cadence) and exact software/hardware versions are incomplete or dispersed; mandatory Elsevier *Swarm and Evolutionary Computation* elements (Highlights, CRediT authorship contribution, Declaration of competing interest, Data/Code availability) are absent.
- Evidence or criterion: *Swarm and Evolutionary Computation* Guide for Authors and computational reproducibility standards (`reproducibility.code_environment_parameters`, `reproducibility.data_materials_access`).
- Why it matters: Missing consolidated parameter tables and publisher-required declarations prevent independent replication and fail journal technical screening.
- Requested action: Add a consolidated Table of Algorithmic Hyperparameters and Experimental Settings, state software/hardware versions (Python 3.14.4, NumPy 2.4.5, SciPy 1.17.1), migrate to the `elsarticle` format with Highlights ($\le 85$ characters per bullet), and add CRediT, Competing Interest, and Data/Code Availability sections.

### Major comment M4

- Location: Section 4.1 (Proposition 1), Abstract, and Section 6.3 (`CLAIM-002`, `CLAIM-003`, `CLAIM-005`).
- Observation: Proposition 1 asserts "$>10\times$" acceleration of MLE hyperparameter tuning, whereas the verified end-to-end GP fit-plus-predict timing (`test_q1_core.py`, $N=100$ on $S^5$) measures a $4.7\times$ reduction ($593.2\text{ ms} \to 126.8\text{ ms}$); only the isolated per-iteration kernel contraction inside L-BFGS-B exceeds $10\times$. In addition, the Abstract reports 6--173$\times$ gains on SPD/product/robotics manifolds without noting competitive parity with ambient chordal Kriging on pure embedded spheres $S^d$.
- Evidence or criterion: Claim--evidence alignment between formal statements and measured outputs.
- Why it matters: Unqualified speedup figures or omitting known boundary conditions in the Abstract draw avoidable skepticism from referees.
- Requested action: Revise Proposition 1 to state both the per-iteration kernel contraction benefit and the measured $4.7\times$ end-to-end GP fit speedup ($593\text{ ms} \to 127\text{ ms}$), explicitly qualify the `geomstats 2.8.0` runtime reference as CPU pairwise double-loop evaluation, and add one balanced clause in the Abstract and Conclusion noting embedded-sphere parity.

## Minor comments

### Minor comment m1

- Location: Document preamble, title block, and bibliography (`paper/main.tex`).
- Observation: The manuscript uses the generic `article` class with placeholder anonymous metadata and author-year citations rather than Elsevier's `elsarticle` (`5p,times,twocolumn`) numbered citation format (`[1]`) used by *Swarm and Evolutionary Computation*.
- Evidence or criterion: Target journal house style (*Swarm and Evolutionary Computation*, Elsevier).
- Why it matters: Aligning layout, author metadata (including ORCID), and numbered references avoids editorial desk return.
- Requested action: Reformat to `elsarticle` (`final,5p,times,twocolumn`, `\biboptions{numbers,sort&compress}`), set `\journal{Swarm and Evolutionary Computation}`, and populate author details (Xiang Hua, `xianghua@yangtzeu.edu.cn`, ORCID `0000-0001-8485-9063`, Yangtze University).

### Minor comment m2

- Location: Section 4.2 (Eq. 16) and Section 6.2.
- Observation: The explicit linear annealing expressions for the multi-scale tangent perturbation tiers $c_1(\rho), \dots, c_4(\rho)$ and the analytical global optimum $f_{\text{opt}} \approx -\ln(0.4) = 0.9163$ of the vMF mixture benchmarks are omitted.
- Evidence or criterion: Reproducibility of mutation schedules and interpretability of absolute fitness values.
- Why it matters: Providing the exact annealing formulas enables exact replication, and stating $f_{\text{opt}} \approx 0.9163$ clarifies that RK-EA's $0.916 \pm 1.05\times 10^{-6}$ on $S^2$-vMF attains near-exact global optimality.
- Requested action: Specify the linear annealing formulas in Section 4.2 and note $f_{\text{opt}} \approx 0.9163$ in Section 6.2.

## Methods, statistics, and reproducibility

The experimental design (18 benchmarks across 4 manifold families + 2 engineering applications under strictly equal FE budgets and enforced manifold projection) and nonparametric statistical pipeline (Friedman + Nemenyi CD, Holm--Bonferroni Mann--Whitney $U$, Brown--Forsythe variance tests) are methodologically sound. The primary gaps identified—statistical equivalence wording in Table 2, missing consolidated hyperparameter table, missing software/seed provenance details, and missing Elsevier end-matter declarations—are all directly remediable via targeted manuscript revisions without requiring new experiments.

## Ethics, transparency, figures, tables, and citations

No human or animal subjects are involved. All 7 figures and 4 tables are consistent with saved JSON checkpoints, with zero overfull margins and 46 verified bibliographic references (zero uncited or undefined entries). Adding explicit CRediT, Competing Interest, and Data/Code Availability sections will complete transparency compliance.

## Limitations of this review

This pre-submission review was conducted locally on the author's manuscript, code, and experiment outputs without external hardware-in-the-loop robotic validation or independent external peer reviewers.

# Confidential comments to editor

## Reviewer disclosures

- Conflicts and editor clearance: None identified (`none_identified`); author-requested pre-submission review.
- Competence limits or specialist review needed: No specialist review outside evolutionary computation and Gaussian process modeling is required; physical robotic hardware validation lies outside the current computational benchmark scope.
- Assistance or tools used and required disclosure: Local deterministic `peer-review` skill validation scripts (`validate_review_intake.py`, `validate_claim_evidence.py`, `audit_statistics_reproducibility.py`, `lint_review.py`) were executed locally to verify intake, claim--evidence alignment, statistical completeness, and review structure.
- Confidentiality or retention issue: None; all files remain strictly local in `docs/peer_review/`.

## Editorial-process or integrity concerns

None identified. All 18 benchmark results and 400-matrix PD audit records reconcile with the local JSON checkpoints without selective reporting.
