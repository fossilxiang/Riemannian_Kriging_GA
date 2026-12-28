"""
Q1 SCI Statistical Analysis & Publication-Grade Figure/Table Generator.

Reads all results from data/q1_results/ and generates:
  1. Rigorous non-parametric statistics:
       - Wilcoxon rank-sum tests with Holm-Bonferroni correction (Win/Tie/Loss +/=/−)
       - Friedman omnibus test + Nemenyi post-hoc Critical Difference (CD)
       - Brown-Forsythe / Levene variance stability tests & CV/IQR dispersion metrics
       - Sample-efficiency speedup (FEs-to-target comparisons)
  2. LaTeX tables saved to paper/tables/:
       - tab_main_results.tex (all 18 benchmarks x 6 algorithms, Mean +- Std, Holm-Wilcoxon markers, Friedman ranks)
       - tab_kernel_audit.tex (PD violation rates, worst lambda_min, surrogate R^2)
       - tab_ablation.tex (9 ablation variants across 6 diverse manifolds)
       - tab_stability_runtime.tex (IQR/dispersion, Levene p-values, wall-clock overhead)
  3. 6+ publication-grade figures (300 DPI PNG + vector PDF) saved to paper/figures/.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from scipy.stats import friedmanchisquare, mannwhitneyu, levene, rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "q1_results"
FIG_DIR = ROOT / "paper" / "figures"
TAB_DIR = ROOT / "paper" / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

# Publication typography & colorblind-safe Okabe-Ito palette
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})

ALGO_ORDER = ["P-GA", "R-GA", "RBF-SAEA", "EK-GA", "RBO", "RK-EA"]
ALGO_COLORS = {
    "P-GA": "#999999",
    "R-GA": "#E69F00",
    "RBF-SAEA": "#56B4E9",
    "EK-GA": "#009E73",
    "RBO": "#CC79A7",
    "RK-EA": "#D55E00",  # bold vermilion for proposed method
}
ALGO_STYLES = {
    "P-GA": ":",
    "R-GA": "-.",
    "RBF-SAEA": "--",
    "EK-GA": "--",
    "RBO": "-.",
    "RK-EA": "-",
}
ALGO_LW = {
    "P-GA": 1.3,
    "R-GA": 1.4,
    "RBF-SAEA": 1.5,
    "EK-GA": 1.7,
    "RBO": 1.7,
    "RK-EA": 2.3,
}

BENCH_ORDER = [
    "S2_GeodesicTarget", "S2_HarmonicY4", "S2_vMF_Mixture", "S2_GeoAckley",
    "S5_GeoAckley", "S5_GeoRastrigin", "S5_vMF_Mixture",
    "S10_GeoAckley", "S10_GeoRosenbrock",
    "SPD3_FrechetMean", "SPD3_LogAckley", "SPD3_LogRastrigin", "SPD4_LogRosenbrock",
    "SO3_WahbaMultiModal", "SO3_GeoAckley",
    "Prod_S2xSPD3_Coupled",
    "Eng_RoboticImpedance", "Eng_SensorConstellation",
]


def load_main_results() -> Dict[str, dict]:
    out = {}
    for b in BENCH_ORDER:
        p = DATA_DIR / f"bench_{b}.json"
        if p.exists():
            with open(p) as f:
                out[b] = json.load(f)
    return out


def holm_bonferroni(pvals: List[float], alpha: float = 0.05) -> List[bool]:
    m = len(pvals)
    idx = np.argsort(pvals)
    reject = [False] * m
    for rank, orig_i in enumerate(idx):
        thresh = alpha / (m - rank)
        if pvals[orig_i] <= thresh:
            reject[orig_i] = True
        else:
            break
    return reject


def _fmt_num(val: float) -> str:
    av = abs(val)
    if av == 0.0:
        return "0.000"
    if av >= 100.0:
        return f"{val:.1f}"
    if av >= 10.0:
        return f"{val:.2f}"
    if av >= 0.01:
        return f"{val:.3f}"
    return f"{val:.2e}"


# ═══════════════════════════════════════════════════════════════════════
#  1. Main Benchmark Statistics & LaTeX Table
# ═══════════════════════════════════════════════════════════════════════

def analyze_main_results(data: Dict[str, dict]) -> dict:
    benches = [b for b in BENCH_ORDER if b in data]
    n_b = len(benches)
    n_a = len(ALGO_ORDER)

    # Rank matrix (n_b, n_a) based on mean best_y (1 = best)
    rank_mat = np.zeros((n_b, n_a))
    wtl = {a: {"win": 0, "tie": 0, "loss": 0} for a in ALGO_ORDER if a != "RK-EA"}
    bench_stats = {}

    for bi, b in enumerate(benches):
        d = data[b]
        means = [float(np.mean(d["algorithms"][a]["best_y"])) for a in ALGO_ORDER]
        stds = [float(np.std(d["algorithms"][a]["best_y"], ddof=1)) for a in ALGO_ORDER]
        meds = [float(np.median(d["algorithms"][a]["best_y"])) for a in ALGO_ORDER]
        iqrs = [float(np.percentile(d["algorithms"][a]["best_y"], 75) -
                      np.percentile(d["algorithms"][a]["best_y"], 25)) for a in ALGO_ORDER]
        rank_mat[bi] = rankdata(means)

        # Pairwise Mann-Whitney U (RK-EA vs each baseline) with Holm correction
        rk_vals = np.array(d["algorithms"]["RK-EA"]["best_y"])
        baselines = [a for a in ALGO_ORDER if a != "RK-EA"]
        raw_p = []
        for a in baselines:
            bv = np.array(d["algorithms"][a]["best_y"])
            try:
                _, pval = mannwhitneyu(rk_vals, bv, alternative="two-sided")
            except ValueError:
                pval = 1.0
            raw_p.append(float(pval))
        sig = holm_bonferroni(raw_p, alpha=0.05)

        markers = {}
        for a, pval, is_sig in zip(baselines, raw_p, sig):
            bv = np.array(d["algorithms"][a]["best_y"])
            if is_sig:
                if np.median(rk_vals) < np.median(bv):
                    markers[a] = "+"  # RK-EA significantly better
                    wtl[a]["win"] += 1
                elif np.median(rk_vals) > np.median(bv):
                    markers[a] = "-"  # baseline significantly better
                    wtl[a]["loss"] += 1
                else:
                    if np.mean(rk_vals) < np.mean(bv):
                        markers[a] = "+"
                        wtl[a]["win"] += 1
                    else:
                        markers[a] = "-"
                        wtl[a]["loss"] += 1
            else:
                markers[a] = "="
                wtl[a]["tie"] += 1

        # Levene / Brown-Forsythe variance test (RK-EA vs EK-GA)
        ek_vals = np.array(d["algorithms"]["EK-GA"]["best_y"])
        try:
            lev_stat, lev_p = levene(rk_vals, ek_vals, center="median")
        except Exception:
            lev_stat, lev_p = 0.0, 1.0

        bench_stats[b] = {
            "means": dict(zip(ALGO_ORDER, means)),
            "stds": dict(zip(ALGO_ORDER, stds)),
            "medians": dict(zip(ALGO_ORDER, meds)),
            "iqrs": dict(zip(ALGO_ORDER, iqrs)),
            "ranks": dict(zip(ALGO_ORDER, rank_mat[bi].tolist())),
            "markers": markers,
            "pvals": dict(zip(baselines, raw_p)),
            "levene_rk_vs_ek_p": float(lev_p),
            "times": {a: float(np.mean(d["algorithms"][a]["wall_time"])) for a in ALGO_ORDER},
        }

    # Friedman test across all 18 benchmarks
    avg_ranks = dict(zip(ALGO_ORDER, np.mean(rank_mat, axis=0).tolist()))
    f_stat, f_p = friedmanchisquare(*[rank_mat[:, j] for j in range(n_a)])
    # Nemenyi Critical Difference at alpha=0.05 for k=6 (q_alpha = 2.850)
    q_alpha_6 = 2.850
    cd_05 = q_alpha_6 * np.sqrt(n_a * (n_a + 1) / (6.0 * n_b))

    # Group-level average ranks
    groups = {}
    for bi, b in enumerate(benches):
        g = data[b]["group"]
        groups.setdefault(g, []).append(rank_mat[bi])
    group_ranks = {g: dict(zip(ALGO_ORDER, np.mean(v, axis=0).tolist())) for g, v in groups.items()}

    summary = {
        "n_benchmarks": n_b,
        "friedman_stat": float(f_stat),
        "friedman_p": float(f_p),
        "nemenyi_cd_05": float(cd_05),
        "avg_ranks": avg_ranks,
        "group_ranks": group_ranks,
        "wtl_rk_ea_vs_baselines": wtl,
        "per_benchmark": bench_stats,
    }
    with open(DATA_DIR / "statistical_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Generate LaTeX Table 1 (Main Results)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Optimization performance (mean $\pm$ std over 20 independent trials under identical true FE budgets $B$). Symbols $+$, $=$, $-$ denote that \textbf{RK-EA} is statistically superior, not significantly different, or inferior to the corresponding baseline in rank/median stochastic dominance under the two-sided Mann--Whitney $U$ test with Holm--Bonferroni correction ($\alpha=0.05$). Lowest arithmetic mean per problem is in \textbf{bold} (note: on $S^2$-Harmonic, RK-EA attains a lower median than RBF-SAEA and RBO despite a higher mean due to 2--3 secondary-lobe trials; see Section~\ref{sec:exp-main}).}",
        r"\label{tab:main-results}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"\textbf{Problem} & $d$ & $B$ & \textbf{P-GA} & \textbf{R-GA} & \textbf{RBF-SAEA} & \textbf{EK-GA} & \textbf{RBO} & \textbf{RK-EA (Ours)} \\",
        r"\midrule",
    ]
    prev_group = None
    for b in benches:
        d = data[b]
        st = bench_stats[b]
        if d["group"] != prev_group:
            if prev_group is not None:
                lines.append(r"\midrule")
            lines.append(rf"\multicolumn{{9}}{{l}}{{\textit{{{d['group']}}}}} \\")
            prev_group = d["group"]

        best_a = min(ALGO_ORDER, key=lambda a: st["means"][a])
        row_cells = [d["short_label"], str(d["intrinsic_dim"]), str(d["budget"])]
        for a in ALGO_ORDER:
            m_str = _fmt_num(st["means"][a])
            s_str = _fmt_num(st["stds"][a])
            mk = "" if a == "RK-EA" else f" $^{{{st['markers'][a]}}}$"
            cell = f"{m_str}$\\pm${s_str}{mk}"
            if a == best_a:
                cell = rf"\textbf{{{m_str}$\pm${s_str}}}{mk}"
            row_cells.append(cell)
        lines.append(" & ".join(row_cells) + r" \\")

    lines.append(r"\midrule")
    wtl_cells = [r"W / T / L (RK-EA vs.)", "--", "--"]
    for a in ALGO_ORDER:
        if a == "RK-EA":
            wtl_cells.append("--")
        else:
            w = wtl[a]
            wtl_cells.append(f"{w['win']}/{w['tie']}/{w['loss']}")
    lines.append(" & ".join(wtl_cells) + r" \\")

    rk_cells = [r"\textbf{Avg. Friedman Rank}", "--", "--"]
    best_r = min(avg_ranks.values())
    for a in ALGO_ORDER:
        rv = avg_ranks[a]
        rk_cells.append(rf"\textbf{{{rv:.2f}}}" if abs(rv - best_r) < 1e-9 else f"{rv:.2f}")
    lines.append(" & ".join(rk_cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TAB_DIR / "tab_main_results.tex").write_text("\n".join(lines), encoding="utf-8")

    print("\n=== MAIN STATISTICAL SUMMARY ===")
    print(f"Friedman chi2 = {f_stat:.3f}, p = {f_p:.3e}, Nemenyi CD(0.05) = {cd_05:.3f}")
    for a in ALGO_ORDER:
        extra = "" if a == "RK-EA" else f" | RK-EA W/T/L = {wtl[a]['win']}/{wtl[a]['tie']}/{wtl[a]['loss']}"
        print(f"  {a:10s} | Avg Rank = {avg_ranks[a]:.2f}{extra}")
    return summary


# ═══════════════════════════════════════════════════════════════════════
#  2. Figures Generation
# ═══════════════════════════════════════════════════════════════════════

def make_fig1_geometry_concept():
    """Fig 1: Conceptual contrast of chordal vs geodesic geometry & Spectral-Poisson covariance on S^2."""
    from src.q1.manifolds import Hypersphere
    from src.q1.kernels import ManifoldKernel

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))

    # Panel A: Chordal vs Geodesic distance distortion on S^d
    theta = np.linspace(0, np.pi, 300)
    d_chord = 2.0 * np.sin(0.5 * theta)
    ax = axes[0]
    ax.plot(theta, theta, color="#D55E00", lw=2.2, label=r"Geodesic $d_{S^d}(\theta)=\theta$")
    ax.plot(theta, d_chord, color="#009E73", lw=2.0, ls="--", label=r"Ambient Chord $2\sin(\theta/2)$")
    ax.fill_between(theta, d_chord, theta, color="#D55E00", alpha=0.12, label="Metric Distortion")
    ax.set_xlabel(r"Geodesic Angle $\theta$ (rad)")
    ax.set_ylabel("Pairwise Distance")
    ax.set_title("(a) Geodesic vs. Ambient Distance on $S^d$")
    ax.set_xticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
    ax.set_xticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Kernel profile comparison at small length scale (kappa=0.12) on S^5
    # showing the O(pi/L) spectral truncation ringing vs our Multi-Scale Spectral-Poisson kernel!
    m5 = Hypersphere(5)
    p0 = np.zeros((1, 6)); p0[0, 0] = 1.0
    ang = np.linspace(0, np.pi, 300)
    pts = np.zeros((len(ang), 6))
    pts[:, 0] = np.cos(ang); pts[:, 1] = np.sin(ang)

    k_trunc = ManifoldKernel(m5, mode="spectral_truncated", nu=1.5, spectral_L=25)
    k_ms = ManifoldKernel(m5, mode="riemannian_spectral", nu=1.5, spectral_L=25)
    k_naive = ManifoldKernel(m5, mode="naive_geodesic", nu=1.5)

    ax = axes[1]
    ax.plot(ang, k_ms(p0, pts, np.array([0.12])).ravel(), color="#D55E00", lw=2.2, label="Multi-Scale Spec.-Poisson (Ours)")
    ax.plot(ang, k_trunc(p0, pts, np.array([0.12])).ravel(), color="#0072B2", lw=1.8, ls="--", label=r"Truncated Spectral ($L=25$)")
    ax.plot(ang, k_naive(p0, pts, np.array([0.12])).ravel(), color="#999999", lw=1.4, ls=":", label="Naive Geodesic Mat3/2 (Non-PD)")
    ax.set_xlim(0, 1.0)
    ax.set_xlabel(r"Geodesic Angle $\theta$ (rad)")
    ax.set_ylabel(r"Normalized Covariance $k(\theta)$")
    ax.set_title(r"(b) Fine-Scale Resolution on $S^5$ ($\kappa=0.12$)")
    ax.legend(frameon=False, loc="upper right")

    # Panel C: Log-Euclidean vs Frobenius distortion on Sym^+(3) eigenvalues
    lam = np.logspace(-1, 1, 200)
    d_le = np.abs(np.log(lam))
    d_frob = np.abs(lam - 1.0)
    ax = axes[2]
    ax.plot(lam, d_le, color="#D55E00", lw=2.2, label=r"Log-Euclidean $|\log\lambda|$")
    ax.plot(lam, d_frob, color="#009E73", lw=2.0, ls="--", label=r"Ambient Frobenius $|\lambda - 1|$")
    ax.set_xscale("log")
    ax.set_xlabel(r"Eigenvalue $\lambda$ (relative to $I$)")
    ax.set_ylabel(r"Distance to Identity $I$")
    ax.set_title(r"(c) Symmetry on $\mathrm{Sym}^+(n)$: $\lambda$ vs. $\lambda^{-1}$")
    ax.legend(frameon=False, loc="upper left")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_geometry_concept.{ext}")
    plt.close(fig)


def make_fig2_kernel_audit():
    audit_path = DATA_DIR / "exp2_kernel_audit.json"
    if not audit_path.exists():
        return
    with open(audit_path) as f:
        audit = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))

    # Panel A & B: min eigenvalue vs kappa on S^2 and SO(3)
    k_styles = {
        "Naive Geo. RBF": ("#CC79A7", "--", "o"),
        "Naive Geo. Mat3/2": ("#E69F00", "-.", "s"),
        "Geo. Exp (Mat1/2)": ("#56B4E9", ":", "^"),
        "Euclidean Mat3/2": ("#009E73", "--", "v"),
        "Spectral Riem. Mat3/2 (Ours)": ("#D55E00", "-", "D"),
    }
    for ax_i, m_lab in enumerate(["S^2", "SO(3)"]):
        ax = axes[ax_i]
        ax.axhline(0.0, color="black", lw=1.0, ls="-", alpha=0.6)
        for rec in audit["pd_audit"]:
            if rec["manifold"] == m_lab and rec["kernel"] in k_styles:
                c, ls, mk = k_styles[rec["kernel"]]
                kappas = [float(k) for k in rec["per_kappa"].keys()]
                mins = [rec["per_kappa"][str(k)]["worst_min_eig"] for k in kappas]
                ax.plot(kappas, mins, color=c, ls=ls, marker=mk, ms=4, lw=1.8, label=rec["kernel"])
        ax.set_xlabel(r"Length Scale $\kappa$")
        ax.set_ylabel(r"Worst $\lambda_{\min}(K)$")
        ax.set_title(f"({'ab'[ax_i]}) Positive Definiteness Audit on ${m_lab}$")
        ax.set_ylim(-0.80, 0.25)
        if ax_i == 0:
            ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none",
                      fontsize=7.3, loc="lower left")

    # Panel C: Held-out surrogate R^2 across 6 manifolds
    ax = axes[2]
    benches = ["S2_vMF_Mixture", "S5_GeoAckley", "S10_GeoAckley",
               "SPD3_FrechetMean", "SO3_WahbaMultiModal", "Prod_S2xSPD3_Coupled"]
    short_b = [r"$S^2$-vMF", r"$S^5$-Ack", r"$S^{10}$-Ack", r"SPD3-Fr", r"$SO(3)$-W", r"$S^2{\times}$SPD"]
    k_order = ["Euclidean Mat3/2", "Naive Geo. Mat3/2", "Spectral Riem. Mat3/2 (Ours)"]
    k_cols = ["#009E73", "#E69F00", "#D55E00"]
    x = np.arange(len(benches))
    w = 0.26
    lookup = {(r["benchmark"], r["kernel"]): r for r in audit["surrogate_accuracy"]}
    for ki, kl in enumerate(k_order):
        vals = [lookup[(b, kl)]["r2_mean"] for b in benches]
        errs = [lookup[(b, kl)]["r2_std"] for b in benches]
        ax.bar(x + (ki - 1) * w, vals, w, yerr=errs, capsize=2, color=k_cols[ki],
               edgecolor="black", lw=0.4, label=kl)
    ax.set_xticks(x)
    ax.set_xticklabels(short_b, rotation=22, ha="right")
    ax.set_ylabel(r"Held-out Predictive $R^2$")
    ax.set_title(r"(c) Surrogate Accuracy ($R^2$, 10-trial mean)")
    ax.set_ylim(0.0, 1.15)
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none",
              fontsize=7.3, loc="lower left")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_kernel_pd_audit.{ext}")
    plt.close(fig)

    # Save LaTeX Table 2 (Kernel PD Audit)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Positive-definiteness (PD) audit across 100 random Gram matrices ($N=60$, $\kappa \in [0.2, 5.0]$) on positively curved manifolds. Non-zero violation rates and negative $\lambda_{\min}(K)$ confirm that naive geodesic substitution fails mathematical validity.}",
        r"\label{tab:pd-audit}",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"\textbf{Manifold} & \textbf{Kernel} & \textbf{PD Viol. (\%)} & \textbf{Worst $\lambda_{\min}(K)$} \\",
        r"\midrule",
    ]
    prev_m = None
    for rec in audit["pd_audit"]:
        if rec["manifold"] in ("S^2", "S^10", "SO(3)") and rec["kernel"] in (
            "Naive Geo. RBF", "Naive Geo. Mat3/2", "Geo. Exp (Mat1/2)", "Spectral Riem. Mat3/2 (Ours)"
        ):
            if prev_m is not None and rec["manifold"] != prev_m:
                lines.append(r"\midrule")
            prev_m = rec["manifold"]
            m_tex = rec["manifold"].replace("S^10", "S^{10}")
            kname = rec["kernel"].replace("Spectral Riem. Mat3/2 (Ours)", r"\textbf{Multi-Scale Spec.-Pois. (Ours)}")
            vstr = f"{rec['violation_rate_pct']:.1f}"
            estr = f"{rec['worst_min_eig']:+.3e}"
            if "Ours" in kname:
                vstr = rf"\textbf{{{vstr}}}"
                estr = rf"\textbf{{{estr}}}"
            lines.append(f"${m_tex}$ & {kname} & {vstr} & {estr} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / "tab_kernel_audit.tex").write_text("\n".join(lines), encoding="utf-8")


def make_fig3_convergence_grid(data: Dict[str, dict]):
    """Fig 3: 3x3 Anytime Convergence Curves (Median + IQR) vs True Function Evaluations."""
    selected = [
        ("S2_vMF_Mixture", False),
        ("S5_GeoAckley", True),
        ("S10_GeoRosenbrock", True),
        ("SPD3_FrechetMean", True),
        ("SPD3_LogAckley", True),
        ("SPD4_LogRosenbrock", True),
        ("SO3_WahbaMultiModal", False),
        ("Prod_S2xSPD3_Coupled", True),
        ("Eng_RoboticImpedance", True),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(11.8, 8.6))
    for ax, (bname, use_log) in zip(axes.flat, selected):
        if bname not in data:
            continue
        d = data[bname]
        fe = np.arange(1, d["budget"] + 1)
        for a in ALGO_ORDER:
            H = np.array(d["algorithms"][a]["history"])  # (n_trials, budget)
            med = np.median(H, axis=0)
            q25 = np.percentile(H, 25, axis=0)
            q75 = np.percentile(H, 75, axis=0)
            if use_log:
                med = np.maximum(med, 1e-5)
                q25 = np.maximum(q25, 1e-5)
                q75 = np.maximum(q75, 1e-5)
            ax.plot(fe, med, color=ALGO_COLORS[a], ls=ALGO_STYLES[a], lw=ALGO_LW[a], label=a)
            ax.fill_between(fe, q25, q75, color=ALGO_COLORS[a], alpha=0.11)
        if use_log:
            ax.set_yscale("log")
        clean_title = d["short_label"].replace(r"Fr\'echet", "Fréchet")
        ax.set_title(f"{clean_title} ($d={d['intrinsic_dim']}$)")
        ax.set_xlabel("True Function Evaluations (FEs)")
        ax.set_ylabel("Best Fitness (Median $\\pm$ IQR)")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=9.5)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_convergence_grid.{ext}")
    plt.close(fig)


def make_fig4_cd_and_group_ranks(summary: dict):
    """Fig 4: Critical Difference (CD) diagram + Per-Group Average Rank Heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Horizontal Friedman Rank + Nemenyi CD visualization
    ax = axes[0]
    avg_ranks = summary["avg_ranks"]
    cd = summary["nemenyi_cd_05"]
    sorted_algos = sorted(ALGO_ORDER, key=lambda a: avg_ranks[a])
    ranks = [avg_ranks[a] for a in sorted_algos]
    y_pos = np.arange(len(sorted_algos))
    colors = [ALGO_COLORS[a] for a in sorted_algos]

    bars = ax.barh(y_pos, ranks, height=0.55, color=colors, edgecolor="black", lw=0.6, alpha=0.9)
    ax.axvline(ranks[0] + cd, color="#D55E00", ls="--", lw=1.4,
               label=f"Nemenyi CD threshold ({ranks[0]:.2f} + {cd:.2f} = {ranks[0]+cd:.2f})")
    for i, r in enumerate(ranks):
        ax.text(r + 0.08, i, f"{r:.2f}", va="center", fontsize=8.5,
                fontweight="bold" if i == 0 else "normal")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_algos, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Average Friedman Rank across 18 Benchmarks (Lower is Better)")
    ax.set_xlim(0, 6.45)
    ax.set_title(f"(a) Friedman Rank Test ($\\chi^2={summary['friedman_stat']:.1f}, p={summary['friedman_p']:.1e}$)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none",
              loc="upper right", fontsize=8.0)

    # Panel B: Per-Group Average Rank Heatmap
    ax = axes[1]
    group_order = [
        "Sphere (Low-D)", "Sphere (Mid-D)", "Sphere (High-D)",
        "SPD Manifold", "Rotation Group", "Product Manifold", "Engineering",
    ]
    present_g = [g for g in group_order if g in summary["group_ranks"]]
    mat = np.array([[summary["group_ranks"][g][a] for a in ALGO_ORDER] for g in present_g])
    im = ax.imshow(mat, cmap="YlGnBu_r", aspect="auto", vmin=1.0, vmax=6.0)
    ax.set_xticks(np.arange(len(ALGO_ORDER)))
    ax.set_xticklabels(ALGO_ORDER, rotation=22, ha="right")
    ax.set_yticks(np.arange(len(present_g)))
    ax.set_yticklabels(present_g)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_c = "white" if val < 2.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_c,
                    fontsize=8.0, fontweight="bold" if val == np.min(mat[i]) else "normal")
    ax.set_title("(b) Average Rank by Manifold Category")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Mean Rank", fontsize=8.5)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_cd_and_ranks.{ext}")
    plt.close(fig)


def make_fig5_stability_and_runtime(data: Dict[str, dict], summary: dict):
    """Fig 5: Stability (Normalized IQR Dispersion) & Computational Overhead Comparison."""
    benches = [b for b in BENCH_ORDER if b in data]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.6))

    # Panel A: Normalized Trial-to-Trial Dispersion (IQR / max-IQR per benchmark) across 18 problems
    ax = axes[0]
    norm_iqrs = {a: [] for a in ALGO_ORDER}
    for b in benches:
        iqrs = [summary["per_benchmark"][b]["iqrs"][a] for a in ALGO_ORDER]
        denom = max(max(iqrs), 1e-12)
        for a, v in zip(ALGO_ORDER, iqrs):
            norm_iqrs[a].append(v / denom)

    bp = ax.boxplot(
        [norm_iqrs[a] for a in ALGO_ORDER],
        tick_labels=ALGO_ORDER,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", lw=1.6),
    )
    for patch, a in zip(bp["boxes"], ALGO_ORDER):
        patch.set_facecolor(ALGO_COLORS[a])
        patch.set_alpha(0.75)
    ax.set_ylabel("Normalized Trial-to-Trial IQR (Lower = More Stable)")
    ax.set_title("(a) Solution Stability Across All 18 Benchmarks")
    ax.tick_params(axis="x", rotation=15)

    # Panel B: Wall-Clock Surrogate Runtime per Trial across Manifold Families
    ax = axes[1]
    rep_benches = [
        ("S2_vMF_Mixture", r"$S^2$"),
        ("S5_GeoAckley", r"$S^5$"),
        ("S10_GeoAckley", r"$S^{10}$"),
        ("SPD3_LogAckley", r"$\mathrm{Sym}^+(3)$"),
        ("SO3_GeoAckley", r"$SO(3)$"),
        ("Eng_RoboticImpedance", r"$SO(3){\times}\mathrm{Sym}^+$"),
    ]
    x = np.arange(len(rep_benches))
    w = 0.25
    for ki, a in enumerate(["EK-GA", "RBO", "RK-EA"]):
        vals = [summary["per_benchmark"][b]["times"][a] for b, _ in rep_benches]
        ax.bar(x + (ki - 1) * w, vals, w, color=ALGO_COLORS[a], edgecolor="black", lw=0.4, label=a)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in rep_benches], rotation=18, ha="right")
    ax.set_ylabel("Mean Wall-Clock Time per Trial (s)")
    ax.set_title("(b) Surrogate Overhead: RK-EA vs. Sequential RBO")
    ax.legend(frameon=False, loc="upper left")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_stability_runtime.{ext}")
    plt.close(fig)


def make_fig6_ablation():
    abl_path = DATA_DIR / "exp3_ablation.json"
    if not abl_path.exists():
        return
    with open(abl_path) as f:
        abl = json.load(f)

    benches = list(abl.keys())
    short_b = {
        "S2_vMF_Mixture": r"$S^2$-vMF",
        "S5_GeoAckley": r"$S^5$-Ackley",
        "S10_GeoAckley": r"$S^{10}$-Ackley",
        "SPD3_LogAckley": r"$\mathrm{Sym}^+(3)$-Ack",
        "SO3_WahbaMultiModal": r"$SO(3)$-Wahba",
        "Eng_RoboticImpedance": r"Robot-$SO(3){\times}\mathrm{Sym}^+$",
    }

    # Two-panel figure: (a) Kernel & Operator 2x2 + Naive/Truncated; (b) Infill Strategy
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.8))

    panel_a_vars = [
        ("V1_EucK_AmbOp", "Euc.K + Amb.Op", "#009E73"),
        ("V2_EucK_RiemOp", "Euc.K + Riem.Op", "#56B4E9"),
        ("V3_RiemK_AmbOp", "Riem.K + Amb.Op", "#E69F00"),
        ("V4_NaiveGeoK_RiemOp", "NaiveGeo.K + Riem.Op", "#CC79A7"),
        ("V5_SpecTrunc_RiemOp", "TruncSpec.K + Riem.Op", "#0072B2"),
        ("V9_RKEA_Full", "RK-EA Full (Ours)", "#D55E00"),
    ]
    panel_b_vars = [
        ("V6_RKEA_Mean", "Greedy Mean", "#999999"),
        ("V7_RKEA_EI", "Pure EI", "#56B4E9"),
        ("V8_RKEA_LCB", "Adaptive LCB", "#009E73"),
        ("V9_RKEA_Full", "Adaptive Batch Portfolio (Ours)", "#D55E00"),
    ]

    # Plot average normalized rank across the 6 ablation benchmarks
    for ax, vlist, title in [
        (axes[0], panel_a_vars, "(a) Kernel Geometry & Evolutionary Operator Ablation"),
        (axes[1], panel_b_vars, "(b) Infill / Acquisition Strategy Ablation"),
    ]:
        present = [(k, lbl, col) for k, lbl, col in vlist if k in abl[benches[0]]]
        rk_mat = np.zeros((len(benches), len(present)))
        for bi, b in enumerate(benches):
            ms = [float(np.mean(abl[b][k]["best_y"])) for k, _, _ in present]
            rk_mat[bi] = rankdata(ms)
        avg_r = np.mean(rk_mat, axis=0)
        y_pos = np.arange(len(present))
        ax.barh(y_pos, avg_r, height=0.58, color=[c for _, _, c in present],
                edgecolor="black", lw=0.5, alpha=0.9)
        for i, r in enumerate(avg_r):
            ax.text(r + 0.08, i, f"{r:.2f}", va="center", fontsize=8.5,
                    fontweight="bold" if r == np.min(avg_r) else "normal")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([lbl for _, lbl, _ in present])
        ax.invert_yaxis()
        ax.set_xlabel("Average Rank across 6 Manifold Benchmarks (Lower is Better)")
        ax.set_xlim(0, len(present) + 0.8)
        ax.set_title(title)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig6_ablation.{ext}")
    plt.close(fig)

    # Generate LaTeX Table 3 (Ablation)
    v_all = [
        ("V1_EucK_AmbOp", "Euc.K + Amb.Op"),
        ("V2_EucK_RiemOp", "Euc.K + Riem.Op"),
        ("V3_RiemK_AmbOp", "Riem.K + Amb.Op"),
        ("V4_NaiveGeoK_RiemOp", "NaiveGeo.K + Riem.Op"),
        ("V5_SpecTrunc_RiemOp", "TruncSpec.K + Riem.Op"),
        ("V6_RKEA_Mean", "RK-EA (Mean)"),
        ("V7_RKEA_EI", "RK-EA (EI)"),
        ("V8_RKEA_LCB", "RK-EA (A-LCB)"),
        ("V9_RKEA_Full", r"\textbf{RK-EA (Full)}"),
    ]
    v_present = [(k, lbl) for k, lbl in v_all if k in abl[benches[0]]]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Ablation study (mean $\pm$ std over 15 trials) dissecting kernel positive definiteness, spectral-Poisson completion, intrinsic geodesic operators, and adaptive batch infill across six diverse manifold benchmarks.}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{l" + "c" * len(benches) + r"c}",
        r"\toprule",
        r"\textbf{Variant} & " + " & ".join(short_b.get(b, b) for b in benches) + r" & \textbf{Avg. Rank} \\",
        r"\midrule",
    ]
    rk_all = np.zeros((len(benches), len(v_present)))
    best_per_b = {}
    for bi, b in enumerate(benches):
        ms = [float(np.mean(abl[b][k]["best_y"])) for k, _ in v_present]
        rk_all[bi] = rankdata(ms)
        best_per_b[b] = v_present[int(np.argmin(ms))][0]

    for vi, (k, lbl) in enumerate(v_present):
        cells = [lbl]
        for b in benches:
            vals = abl[b][k]["best_y"]
            m_s = _fmt_num(float(np.mean(vals)))
            s_s = _fmt_num(float(np.std(vals, ddof=1)))
            cell = rf"\textbf{{{m_s}$\pm${s_s}}}" if k == best_per_b[b] else f"{m_s}$\\pm${s_s}"
            cells.append(cell)
        ar = float(np.mean(rk_all[:, vi]))
        cells.append(rf"\textbf{{{ar:.2f}}}" if ar == np.min(np.mean(rk_all, axis=0)) else f"{ar:.2f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TAB_DIR / "tab_ablation.tex").write_text("\n".join(lines), encoding="utf-8")


def make_fig7_sensitivity():
    sens_path = DATA_DIR / "exp4_sensitivity.json"
    if not sens_path.exists():
        return
    with open(sens_path) as f:
        sens = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.6))

    # Panel A: Batch size q sensitivity (normalized fitness + runtime on twin axis)
    ax = axes[0]
    qs = [1, 2, 4, 8]
    b_q = [("S5_GeoAckley", r"$S^5$-Ackley", "#0072B2"),
           ("SPD3_LogAckley", r"$\mathrm{Sym}^+(3)$-Ackley", "#009E73"),
           ("Eng_RoboticImpedance", r"Robot Impedance", "#D55E00")]
    lines_l = []
    for b, lbl, col in b_q:
        if b not in sens:
            continue
        ys = [float(np.mean(sens[b][f"q={q}"]["best_y"])) for q in qs]
        ln, = ax.plot(qs, ys, marker="o", lw=2.0, color=col, label=lbl)
        lines_l.append(ln)
    ax.set_xticks(qs)
    ax.set_xlabel("Batch Infill Size $q$")
    ax.set_ylabel("Mean Final Fitness (Lower is Better)")
    ax.set_yscale("log")
    ax.set_title("(a) Sensitivity to Batch Infill Size $q$")

    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    if "Eng_RoboticImpedance" in sens:
        ts = [float(np.mean(sens["Eng_RoboticImpedance"][f"q={q}"]["wall_time"])) for q in qs]
        ln2, = ax2.plot(qs, ts, color="#555555", ls="--", marker="s", lw=1.5, label="Wall-Time (Robot)")
        lines_l.append(ln2)
        ax2.set_ylabel("Wall-Clock Time (s)", color="#555555")
        ax2.tick_params(axis="y", colors="#555555")
    ax.legend(handles=lines_l, frameon=True, facecolor="white", framealpha=0.9,
              edgecolor="none", loc="upper right", fontsize=7.8)

    # Panel B: Spectral truncation order L sensitivity
    ax = axes[1]
    Ls = [5, 10, 20, 30]
    b_L = [("S2_vMF_Mixture", r"$S^2$-vMF", "#0072B2"),
           ("S5_GeoAckley", r"$S^5$-Ackley", "#009E73"),
           ("SO3_WahbaMultiModal", r"$SO(3)$-Wahba", "#D55E00")]
    for b, lbl, col in b_L:
        if b not in sens:
            continue
        ys = [float(np.mean(sens[b][f"L={L}"]["best_y"])) for L in Ls]
        stds = [float(np.std(sens[b][f"L={L}"]["best_y"], ddof=1)) / np.sqrt(12) for L in Ls]
        ax.errorbar(Ls, ys, yerr=stds, marker="D", capsize=3, lw=2.0, color=col, label=lbl)
    ax.set_xticks(Ls)
    ax.set_xlabel("Spectral Truncation Order $L$")
    ax.set_ylabel("Mean Final Fitness $\\pm$ SE")
    ax.set_title("(b) Robustness to Spectral Order $L$ (Poisson-Completed)")
    ax.legend(frameon=False, loc="best")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig7_sensitivity.{ext}")
    plt.close(fig)


def print_paper_facts(data: Dict[str, dict], summary: dict):
    print("\n=== DETAILED FACTS FOR PAPER ===")
    print("Group Ranks:")
    for g, r in summary["group_ranks"].items():
        print(f"  {g:18s}: " + " | ".join(f"{k}:{v:.2f}" for k, v in r.items()))

    print("\nS2_HarmonicY4 mean vs median:")
    sh = summary["per_benchmark"]["S2_HarmonicY4"]
    for a in ALGO_ORDER:
        print(f"  {a:10s}: mean={sh['means'][a]:.6f}, med={sh['medians'][a]:.6f}, iqr={sh['iqrs'][a]:.2e}")

    # Stability & Runtime
    benches = [b for b in BENCH_ORDER if b in data]
    norm_iqr_by_algo = {a: [] for a in ALGO_ORDER}
    times_by_algo = {a: [] for a in ALGO_ORDER}
    lev_sig_rk_better = 0
    for b in benches:
        st = summary["per_benchmark"][b]
        iqrs = [st["iqrs"][a] for a in ALGO_ORDER]
        mx = max(max(iqrs), 1e-12)
        for a, v in zip(ALGO_ORDER, iqrs):
            norm_iqr_by_algo[a].append(v / mx)
            times_by_algo[a].append(st["times"][a])
        if st["levene_rk_vs_ek_p"] < 0.05 and st["stds"]["RK-EA"] < st["stds"]["EK-GA"]:
            lev_sig_rk_better += 1

    print("\nMedian Normalized IQR across 18 benchmarks:")
    for a in ALGO_ORDER:
        print(f"  {a:10s}: median_norm_IQR={np.median(norm_iqr_by_algo[a]):.4f}, mean_norm_IQR={np.mean(norm_iqr_by_algo[a]):.4f}, mean_time={np.mean(times_by_algo[a]):.2f}s")
    print(f"  Levene/Brown-Forsythe significant variance reduction (RK-EA < EK-GA, p<0.05): {lev_sig_rk_better}/18")
    print(f"  Runtime ratio RBO / RK-EA = {np.mean(times_by_algo['RBO']) / np.mean(times_by_algo['RK-EA']):.2f}x")

    # Sample-efficiency speedup: FEs needed by RK-EA to beat P-GA's FINAL budget median!
    print("\nSample-Efficiency Speedup (FEs for RK-EA median to beat P-GA / R-GA final median):")
    fe_ratios_pga, fe_ratios_rga = [], []
    for b in benches:
        d = data[b]
        B = d["budget"]
        pga_final = float(np.median(d["algorithms"]["P-GA"]["best_y"]))
        rga_final = float(np.median(d["algorithms"]["R-GA"]["best_y"]))
        rk_med_curve = np.median(np.array(d["algorithms"]["RK-EA"]["history"]), axis=0)
        idx_p = np.where(rk_med_curve <= pga_final)[0]
        idx_r = np.where(rk_med_curve <= rga_final)[0]
        fe_p = int(idx_p[0] + 1) if len(idx_p) else B
        fe_r = int(idx_r[0] + 1) if len(idx_r) else B
        fe_ratios_pga.append(1.0 - fe_p / B)
        fe_ratios_rga.append(1.0 - fe_r / B)
        print(f"  {b:24s} (B={B:3d}): beat P-GA at FE={fe_p:3d} ({100*(1-fe_p/B):4.1f}% saved) | beat R-GA at FE={fe_r:3d} ({100*(1-fe_r/B):4.1f}% saved)")
    print(f"  Mean FE savings vs P-GA: {100*np.mean(fe_ratios_pga):.1f}% | vs R-GA: {100*np.mean(fe_ratios_rga):.1f}%")

    # Sensitivity summary
    sens_path = DATA_DIR / "exp4_sensitivity.json"
    if sens_path.exists():
        sens = json.load(open(sens_path))
        print("\nSensitivity Summary:")
        for b, vs in sens.items():
            parts = [f"{k}={np.mean(v['best_y']):.4f}({np.mean(v['wall_time']):.1f}s)" for k, v in vs.items()]
            print(f"  {b:22s}: " + " | ".join(parts))

    # Build Table 4: Stability & Computational Efficiency Summary
    rep_benches = [
        "S2_vMF_Mixture", "S5_GeoAckley", "S10_GeoRosenbrock",
        "SPD3_LogAckley", "SPD4_LogRosenbrock", "SO3_WahbaMultiModal",
        "Prod_S2xSPD3_Coupled", "Eng_RoboticImpedance",
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Stability (interquartile range, IQR), variance equality test (Brown--Forsythe $p$-value, RK-EA vs.\ EK-GA), sample-efficiency FE savings relative to P-GA, and mean per-trial wall-clock runtime (s) across representative manifolds.}",
        r"\label{tab:stability-runtime}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Problem} & \textbf{EK-GA IQR} & \textbf{RBO IQR} & \textbf{RK-EA IQR} & \textbf{BF $p$-val} & \textbf{FE Saving} & \textbf{RBO Time (s)} & \textbf{RK-EA Time (s)} \\",
        r"\midrule",
    ]
    for b in rep_benches:
        d = data[b]
        st = summary["per_benchmark"][b]
        B = d["budget"]
        pga_final = float(np.median(d["algorithms"]["P-GA"]["best_y"]))
        rk_med_curve = np.median(np.array(d["algorithms"]["RK-EA"]["history"]), axis=0)
        idx_p = np.where(rk_med_curve <= pga_final)[0]
        fe_p = int(idx_p[0] + 1) if len(idx_p) else B
        sav = 100.0 * (1.0 - fe_p / B)
        iqr_ek, iqr_rbo, iqr_rk = st["iqrs"]["EK-GA"], st["iqrs"]["RBO"], st["iqrs"]["RK-EA"]
        best_iqr = min(iqr_ek, iqr_rbo, iqr_rk)
        def _b(v):
            s = _fmt_num(v)
            return rf"\textbf{{{s}}}" if abs(v - best_iqr) <= 1e-12 else s
        pv = st["levene_rk_vs_ek_p"]
        pstr = f"{pv:.2e}" if pv < 0.001 else f"{pv:.3f}"
        lines.append(
            f"{d['short_label']} & {_b(iqr_ek)} & {_b(iqr_rbo)} & {_b(iqr_rk)} & {pstr} & {sav:.1f}\\% & "
            f"{st['times']['RBO']:.2f} & \\textbf{{{st['times']['RK-EA']:.2f}}} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TAB_DIR / "tab_stability_runtime.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    make_fig1_geometry_concept()
    make_fig2_kernel_audit()
    data = load_main_results()
    if data:
        summary = analyze_main_results(data)
        make_fig3_convergence_grid(data)
        make_fig4_cd_and_group_ranks(summary)
        make_fig5_stability_and_runtime(data, summary)
        print_paper_facts(data, summary)
    make_fig6_ablation()
    make_fig7_sensitivity()
    print(f"\nAll figures saved to {FIG_DIR}")
    print(f"All LaTeX tables saved to {TAB_DIR}")


if __name__ == "__main__":
    main()
