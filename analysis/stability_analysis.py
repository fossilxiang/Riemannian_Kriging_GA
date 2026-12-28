"""
Riemannian Kriging GA — 解稳定性分析 (Solution Stability Analysis)

从多个维度评估三种策略（Vanilla GA, Euclidean Kriging, Riemannian Kriging）
的解的稳定性：

1. 统计散布分析: CV, IQR, min-max spread, skewness
2. 收敛轨迹稳定性: 每代间振荡幅度, 收敛速度一致性
3. 可靠性分析: good-solution成功率, outlier检测
4. 统计检验: Kruskal-Wallis + Dunn post-hoc
5. 种子敏感性: 方差分解
6. 相对稳定性: Riemannian vs Euclidean的稳定性对比
"""

import os, sys, json, warnings
import numpy as np
from pathlib import Path
from scipy import stats
from scipy.stats import kruskal, mannwhitneyu, shapiro, pearsonr, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings('ignore')

RESULTS_DIR = Path(__file__).parent.parent / 'data' / 'processed'
FIGURES_DIR = Path(__file__).parent / 'figures'
os.makedirs(FIGURES_DIR, exist_ok=True)

# ── Color scheme ──
C_VAN = '#E74C3C'
C_EUC = '#3498DB'
C_RIE = '#2ECC71'
C_VAN_L = '#F1948A'
C_EUC_L = '#85C1E9'
C_RIE_L = '#82E0AA'
COLORS = {
    'vanilla_ga': C_VAN, 'euclidean_kriging': C_EUC, 'riemannian_kriging': C_RIE,
}
COLORS_LIGHT = {
    'vanilla_ga': C_VAN_L, 'euclidean_kriging': C_EUC_L, 'riemannian_kriging': C_RIE_L,
}
LABELS = {
    'vanilla_ga': 'Vanilla GA',
    'euclidean_kriging': 'Euclidean Kriging',
    'riemannian_kringing': 'Riemannian Kriging',
}
STRATEGIES = ['vanilla_ga', 'euclidean_kriging', 'riemannian_kriging']
STRATEGY_LABELS = ['Vanilla GA', 'Euclidean Kriging', 'Riemannian Kriging']


def load_results():
    """Load all benchmark results."""
    path = RESULTS_DIR / 'all_results.json'
    if path.exists():
        with open(path) as f:
            return json.load(f)
    results = {}
    for f in sorted(RESULTS_DIR.glob('*_results.json')):
        name = f.stem.replace('_results', '')
        with open(f) as fh:
            results[name] = json.load(fh)
    return results


# ═══════════════════════════════════════════════════════════════════════
# 1. 基本散布统计
# ═══════════════════════════════════════════════════════════════════════

def dispersion_metrics(arr):
    """Compute comprehensive dispersion metrics for an array of fitness values."""
    arr = np.asarray(arr, dtype=np.float64)
    mean = np.mean(arr)
    std = np.std(arr, ddof=1)
    median = np.median(arr)
    q1, q3 = np.percentile(arr, [25, 75])
    iqr = q3 - q1
    cv = std / max(abs(mean), 1e-15)  # coefficient of variation
    iqr_med_ratio = iqr / max(abs(median), 1e-15)
    min_val, max_val = arr.min(), arr.max()
    spread = max_val - min_val
    rel_spread = spread / max(abs(median), 1e-15)  # relative spread
    skew = stats.skew(arr)
    kurt = stats.kurtosis(arr)  # excess kurtosis
    return {
        'mean': mean, 'std': std, 'median': median,
        'q1': q1, 'q3': q3, 'iqr': iqr,
        'cv': cv, 'iqr_med_ratio': iqr_med_ratio,
        'min': min_val, 'max': max_val, 'spread': spread, 'rel_spread': rel_spread,
        'skewness': skew, 'kurtosis': kurt,
        'n': len(arr),
    }


def compute_all_dispersion(results):
    """Compute dispersion metrics for all benchmarks × strategies."""
    rows = []
    for bench_name, data in results.items():
        for s in STRATEGIES:
            if s not in data:
                continue
            arr = np.array(data[s]['best_fitness'])
            m = dispersion_metrics(arr)
            m['benchmark'] = bench_name
            m['strategy'] = s
            rows.append(m)
    return rows


# ═══════════════════════════════════════════════════════════════════════
# 2. 收敛轨迹稳定性分析
# ═══════════════════════════════════════════════════════════════════════

def convergence_stability(convergences):
    """
    Analyze stability of convergence trajectories.
    
    Returns dict with metrics about how consistently the algorithm converges.
    """
    # convergences: list of arrays, each (n_generations,)
    convs = np.array(convergences)  # (n_trials, n_gens)
    n_trials, n_gens = convs.shape
    
    # Per-generation variance (how much trials diverge at each generation)
    gen_std = np.std(convs, axis=0)
    gen_mean = np.mean(convs, axis=0)
    gen_cv = gen_std / np.maximum(np.abs(gen_mean), 1e-15)
    
    # Convergence smoothness: mean absolute derivative across generations
    # High = jittery convergence
    derivatives = np.diff(convs, axis=1)  # (n_trials, n_gens-1)
    smoothness = np.mean(np.abs(derivatives))
    smoothness_std = np.std(np.abs(derivatives))
    
    # Early vs late stability: variance in first 25% vs last 25% of generations
    early_end = n_gens // 4
    late_start = 3 * n_gens // 4
    early_std = np.mean(np.std(convs[:, :early_end], axis=0)) if early_end > 0 else 0
    late_std = np.mean(np.std(convs[:, late_start:], axis=0)) if late_start < n_gens else 0
    stability_ratio = late_std / max(early_std, 1e-15)  # < 1 = improving stability
    
    # Final convergence spread (last gen)
    final_std = gen_std[-1]
    final_cv = final_std / max(abs(gen_mean[-1]), 1e-15)
    
    # Convergence rate consistency: variance in "time to reach X% of final"
    final_best = convs[:, -1]
    half_way = (convs[:, 0] + final_best) / 2
    gen_to_half = []
    for t in range(n_trials):
        reached = np.where(convs[t] <= half_way[t])[0]
        gen_to_half.append(reached[0] if len(reached) > 0 else n_gens)
    gen_to_half = np.array(gen_to_half)
    half_time_std = np.std(gen_to_half)
    
    # Final generation oscillation (last 10 gens variance)
    last_10 = max(10, n_gens // 4)
    end_std = np.std(convs[:, -last_10:], axis=1)
    mean_end_std = np.mean(end_std)
    
    return {
        'gen_std_tail': gen_std[-1],  # final gen std
        'gen_cv_tail': gen_cv[-1],
        'gen_std_mean': float(np.mean(gen_std)),
        'gen_cv_mean': float(np.mean(gen_cv)),
        'smoothness': smoothness,  # avg abs derivative
        'smoothness_cv': smoothness_std / max(abs(smoothness), 1e-15),
        'early_std': early_std,
        'late_std': late_std,
        'stability_ratio': stability_ratio,
        'half_time_std': half_time_std,
        'half_time_mean': float(np.mean(gen_to_half)),
        'end_oscillation': mean_end_std,
        'final_std': final_std,
        'final_cv': final_cv,
    }


def compute_all_convergence_stability(results):
    rows = []
    for bench_name, data in results.items():
        for s in STRATEGIES:
            if s not in data or 'convergence' not in data[s]:
                continue
            convs = data[s]['convergence']
            if len(convs) < 3:
                continue
            m = convergence_stability(convs)
            m['benchmark'] = bench_name
            m['strategy'] = s
            rows.append(m)
    return rows


# ═══════════════════════════════════════════════════════════════════════
# 3. 可靠性分析
# ═══════════════════════════════════════════════════════════════════════

def reliability_analysis(fitness_arr, reference=None, threshold_factor=2.0):
    """
    Analyze reliability of solutions.
    
    Parameters
    ----------
    fitness_arr : array of trial results
    reference : array, optional. Reference strategy for 'good solution' definition.
    threshold_factor : float. Multiple of reference std for defining outliers.
    """
    arr = np.asarray(fitness_arr, dtype=np.float64)
    
    # If reference is provided, define "good" as within threshold_factor * std of reference median
    if reference is not None:
        ref = np.asarray(reference, dtype=np.float64)
        ref_median = np.median(ref)
        ref_std = np.std(ref, ddof=1)
        good_threshold = ref_median + threshold_factor * ref_std
        good_rate = np.mean(arr <= good_threshold) * 100
        best_rate = np.mean(arr <= ref_median) * 100
    else:
        good_threshold = np.percentile(arr, 75)  # top 25% is good
        good_rate = np.mean(arr <= good_threshold) * 100
        best_rate = np.nan
    
    # Outlier detection via IQR
    q1, q3 = np.percentile(arr, [25, 75])
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    n_outliers = np.sum((arr < lower_fence) | (arr > upper_fence))
    outlier_rate = n_outliers / len(arr) * 100
    
    # Median Absolute Deviation (MAD) - robust dispersion
    median = np.median(arr)
    mad = np.median(np.abs(arr - median))
    
    # Worst-case ratio
    worst_best_ratio = arr.max() / max(abs(arr.min()), 1e-15)
    
    return {
        'good_rate': good_rate,
        'best_rate': best_rate,
        'good_threshold': good_threshold,
        'n_outliers': n_outliers,
        'outlier_rate': outlier_rate,
        'lower_fence': lower_fence,
        'upper_fence': upper_fence,
        'mad': mad,
        'worst_best_ratio': worst_best_ratio,
    }


# ═══════════════════════════════════════════════════════════════════════
# 4. 统计检验
# ═══════════════════════════════════════════════════════════════════════

def statistical_tests(results):
    """Run multi-group + pairwise statistical comparisons."""
    lines = []
    lines.append("# 稳定性统计检验报告\n")
    lines.append("## 方法说明\n")
    lines.append("- **Kruskal-Wallis H检验**: 非参数多组比较，检验三策略是否有显著差异\n")
    lines.append("- **Mann-Whitney U检验**: 两两比较（双侧），带Bonferroni校正\n")
    lines.append("- **Levene检验**: 方差齐性检验（直接比较稳定性/散布）\n")
    lines.append("- **Fligner-Killeen检验**: 非参数方差齐性检验\n")
    lines.append("---\n")
    
    for bench_name in sorted(results.keys()):
        data = results[bench_name]
        arrs = {}
        for s in STRATEGIES:
            if s in data:
                arrs[s] = np.array(data[s]['best_fitness'], dtype=np.float64)
        
        if len(arrs) < 2:
            continue
        
        lines.append(f"\n## {bench_name}\n")
        lines.append("| Metric | Vanilla GA | Euclidean Kriging | Riemannian Kriging |\n")
        lines.append("|--------|-----------|-------------------|--------------------|\n")
        
        for s in STRATEGIES:
            if s not in arrs:
                continue
            a = arrs[s]
            lines.append(f"| Mean ± Std | {a.mean():.4f} ± {a.std():.4f} | | |\n" if s == STRATEGIES[0] else "")
        
        # Kruskal-Wallis
        groups = [arrs[s] for s in STRATEGIES if s in arrs]
        if len(groups) >= 2:
            h_stat, kw_p = kruskal(*groups)
            lines.append(f"\n**Kruskal-Wallis H-test**: H={h_stat:.4f}, p={kw_p:.6f} "
                        f"({'**显著差异**' if kw_p < 0.05 else '无显著差异'})\n")
        
        # Levene test for variance equality
        if len(groups) >= 2:
            lev_stat, lev_p = stats.levene(*groups)
            lines.append(f"**Levene方差齐性检验**: W={lev_stat:.4f}, p={lev_p:.6f} "
                        f"({'**方差不齐**（稳定性有显著差异）' if lev_p < 0.05 else '方差齐性（稳定性无显著差异）'})\n")
        
        # Fligner-Killeen
        if len(groups) >= 2:
            fl_stat, fl_p = stats.fligner(*groups)
            lines.append(f"**Fligner-Killeen检验**: χ²={fl_stat:.4f}, p={fl_p:.6f}\n")
        
        # Pairwise comparisons
        lines.append("\n### 两两比较 (Mann-Whitney U, 双侧)\n")
        lines.append("| Pair | U-stat | p-value | Bonferroni-corrected | Significant |\n")
        lines.append("|------|--------|---------|---------------------|-------------|\n")
        
        pairs = [('vanilla_ga', 'euclidean_kriging'),
                 ('vanilla_ga', 'riemannian_kriging'),
                 ('euclidean_kriging', 'riemannian_kriging')]
        n_comparisons = 3
        for s1, s2 in pairs:
            if s1 not in arrs or s2 not in arrs:
                continue
            u_stat, p_val = mannwhitneyu(arrs[s1], arrs[s2], alternative='two-sided')
            p_corrected = min(p_val * n_comparisons, 1.0)
            sig = '✅' if p_corrected < 0.05 else '❌'
            lines.append(f"| {LABELS.get(s1, s1)} vs {LABELS.get(s2, s2)} | {u_stat:.1f} | {p_val:.6f} | {p_corrected:.6f} | {sig} |\n")
        
        # Effect size: Cliff's delta
        lines.append("\n### Effect Size (Cliff's Delta)\n")
        lines.append("| Pair | Cliff's δ | Interpretation |\n")
        lines.append("|------|-----------|----------------|\n")
        for s1, s2 in pairs:
            if s1 not in arrs or s2 not in arrs:
                continue
            delta = cliffs_delta(arrs[s1], arrs[s2])
            interp = interpret_cliffs_delta(abs(delta))
            lines.append(f"| {LABELS.get(s1, s1)} vs {LABELS.get(s2, s2)} | {delta:.4f} | {interp} |\n")
        
        # Variance ratio (stability comparison)
        lines.append("\n### 稳定性对比 (方差比)\n")
        lines.append("| 策略对 | 方差比 | 谁更稳定 |\n")
        lines.append("|--------|--------|----------|\n")
        if 'riemannian_kriging' in arrs and 'euclidean_kriging' in arrs:
            var_r = np.var(arrs['riemannian_kriging'], ddof=1)
            var_e = np.var(arrs['euclidean_kriging'], ddof=1)
            ratio = var_r / max(var_e, 1e-15)
            winner = 'Riemannian' if ratio < 1 else 'Euclidean'
            lines.append(f"| Riemannian vs Euclidean | {ratio:.4f} | {winner} Kriging |\n")
        if 'riemannian_kriging' in arrs and 'vanilla_ga' in arrs:
            var_r = np.var(arrs['riemannian_kriging'], ddof=1)
            var_v = np.var(arrs['vanilla_ga'], ddof=1)
            ratio = var_r / max(var_v, 1e-15)
            winner = 'Riemannian' if ratio < 1 else 'Vanilla'
            lines.append(f"| Riemannian vs Vanilla | {ratio:.4f} | {winner} GA |\n")
    
    report = '\n'.join(lines)
    path = FIGURES_DIR.parent / 'stability_statistical_report.md'
    with open(path, 'w') as f:
        f.write(report)
    print(f"  → {path}")
    return path


def cliffs_delta(x, y):
    """Cliff's delta: measure of effect size (non-parametric)."""
    n1, n2 = len(x), len(y)
    more = 0
    for xi in x:
        for yj in y:
            if xi > yj:
                more += 1
            elif xi == yj:
                more += 0.5
    return 2 * more / (n1 * n2) - 1


def interpret_cliffs_delta(d_abs):
    if d_abs < 0.147: return "negligible"
    if d_abs < 0.33: return "small"
    if d_abs < 0.474: return "medium"
    return "large"


# ═══════════════════════════════════════════════════════════════════════
# 5. 可视化
# ═══════════════════════════════════════════════════════════════════════

def plot_stability_violin(results):
    """Violin plot showing distribution shape and spread for all benchmarks."""
    benchmarks = sorted(results.keys())
    n = len(benchmarks)
    fig, axes = plt.subplots(n, 1, figsize=(10, 4 * n), sharex=False)
    if n == 1:
        axes = [axes]
    
    for idx, bench_name in enumerate(benchmarks):
        ax = axes[idx]
        data_list = []
        positions = []
        for i, s in enumerate(STRATEGIES):
            if s not in results[bench_name]:
                continue
            arr = np.array(results[bench_name][s]['best_fitness'], dtype=np.float64)
            data_list.append(arr)
            positions.append(i)
        
        if not data_list:
            continue
        
        vp = ax.violinplot(data_list, positions=positions, showmeans=True, showmedians=True,
                           showextrema=True)
        
        # Color the violins
        for i, (pc, s) in enumerate(zip(vp['bodies'], [s for s in STRATEGIES if s in results[bench_name]])):
            pc.set_facecolor(COLORS[s])
            pc.set_alpha(0.6)
            pc.set_edgecolor('black')
            pc.set_linewidth(0.5)
        
        # Style quartile lines
        for partname in ('cbars', 'cmins', 'cmaxes', 'cmedians', 'cmeans'):
            if partname in vp:
                vp[partname].set_color('black')
                vp[partname].set_linewidth(1.0)
        
        ax.set_xticks(range(len(STRATEGIES)))
        ax.set_xticklabels(STRATEGY_LABELS, fontsize=11)
        ax.set_ylabel('Best Fitness', fontsize=12)
        ax.set_title(f'{bench_name}', fontsize=14, fontweight='bold')
        ax.tick_params(labelsize=10)
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    path = FIGURES_DIR / 'stability_violin.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  → {path}")
    return str(path)


def plot_cv_comparison(disp_rows):
    """CV and IQR/median ratio comparison bar chart."""
    rows = [r for r in disp_rows if r['strategy'] in STRATEGIES]
    benchmarks = sorted(set(r['benchmark'] for r in rows))
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # CV comparison
    ax = axes[0]
    x = np.arange(len(benchmarks))
    width = 0.25
    for i, s in enumerate(STRATEGIES):
        cvs = []
        for b in benchmarks:
            matches = [r for r in rows if r['benchmark'] == b and r['strategy'] == s]
            cvs.append(matches[0]['cv'] if matches else 0)
        offset = (i - 1) * width
        ax.bar(x + offset, cvs, width, label=STRATEGY_LABELS[i],
               color=COLORS[s], alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('CV (Coefficient of Variation)', fontsize=12)
    ax.set_title('Stability Comparison: Coefficient of Variation (lower = more stable)',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, rotation=30, ha='right', fontsize=9)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5, label='CV=0.5')
    
    # IQR/Median ratio
    ax = axes[1]
    for i, s in enumerate(STRATEGIES):
        ratios = []
        for b in benchmarks:
            matches = [r for r in rows if r['benchmark'] == b and r['strategy'] == s]
            ratios.append(matches[0]['iqr_med_ratio'] if matches else 0)
        offset = (i - 1) * width
        ax.bar(x + offset, ratios, width, label=STRATEGY_LABELS[i],
               color=COLORS[s], alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('IQR / |Median|', fontsize=12)
    ax.set_title('Stability Comparison: IQR/Median Ratio (lower = more stable)',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, rotation=30, ha='right', fontsize=9)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    path = FIGURES_DIR / 'stability_cv_comparison.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  → {path}")
    return str(path)


def plot_convergence_stability_heatmap(conv_stability_rows):
    """Heatmap of convergence stability metrics."""
    benchmarks = sorted(set(r['benchmark'] for r in conv_stability_rows))
    
    # Metrics to show
    metrics = [
        ('smoothness', 'Convergence Smoothness\n(lower = smoother)'),
        ('final_std', 'Final Std Dev'),
        ('half_time_std', 'Half-Time Consistency\n(lower = more consistent)'),
        ('end_oscillation', 'End-Game Oscillation\n(lower = more stable)'),
        ('stability_ratio', 'Late/Early Std Ratio\n(<1 = improving stability)'),
    ]
    
    fig, axes = plt.subplots(len(metrics), 1, figsize=(12, 3.5 * len(metrics)))
    
    for idx, (mkey, mlabel) in enumerate(metrics):
        ax = axes[idx]
        x = np.arange(len(benchmarks))
        width = 0.25
        
        for i, s in enumerate(STRATEGIES):
            vals = []
            for b in benchmarks:
                matches = [r for r in conv_stability_rows
                          if r['benchmark'] == b and r['strategy'] == s]
                vals.append(matches[0][mkey] if matches else 0)
            offset = (i - 1) * width
            ax.bar(x + offset, vals, width, label=STRATEGY_LABELS[i],
                   color=COLORS[s], alpha=0.8, edgecolor='black', linewidth=0.5)
        
        ax.set_ylabel(mlabel, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(benchmarks, rotation=30, ha='right', fontsize=8)
        if idx == 0:
            ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    path = FIGURES_DIR / 'stability_convergence_heatmap.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  → {path}")
    return str(path)


def plot_reliability_comparison(results, disp_rows):
    """Bar chart showing good-solution rate and outlier rate."""
    benchmarks = sorted(results.keys())
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Good rate (using Vanilla as reference)
    ax = axes[0]
    x = np.arange(len(benchmarks))
    width = 0.25
    for i, s in enumerate(STRATEGIES):
        if s == 'vanilla_ga':
            continue
        good_rates = []
        for b in benchmarks:
            if s not in results[b]:
                continue
            ref_arr = np.array(results[b]['vanilla_ga']['best_fitness'], dtype=np.float64)
            arr = np.array(results[b][s]['best_fitness'], dtype=np.float64)
            ref_median = np.median(ref_arr)
            ref_std = np.std(ref_arr, ddof=1)
            threshold = ref_median + 2.0 * ref_std
            good_rate = np.mean(arr <= threshold) * 100
            good_rates.append(good_rate)
        offset = (i - 1) * width
        ax.bar(x + offset, good_rates, width,
               label=STRATEGY_LABELS[i], color=COLORS[s], alpha=0.8,
               edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Good-Solution Rate (%)', fontsize=12)
    ax.set_title('Reliability: Fraction of Trials Achieving "Good" Solution\n(within 2σ of Vanilla GA median)',
                 fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, rotation=30, ha='right', fontsize=9)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)
    
    # Outlier rate — compute directly from results
    ax = axes[1]
    for i, s in enumerate(STRATEGIES):
        outlier_rates = []
        for b in benchmarks:
            if s not in results[b]:
                outlier_rates.append(0)
                continue
            arr = np.array(results[b][s]['best_fitness'], dtype=np.float64)
            q1, q3 = np.percentile(arr, [25, 75])
            iqr = q3 - q1
            lower_fence = q1 - 1.5 * iqr
            upper_fence = q3 + 1.5 * iqr
            n_out = np.sum((arr < lower_fence) | (arr > upper_fence))
            outlier_rates.append(n_out / len(arr) * 100)
        offset = (i - 1) * width
        ax.bar(x + offset, outlier_rates, width,
               label=STRATEGY_LABELS[i], color=COLORS[s], alpha=0.8,
               edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Outlier Rate (%)', fontsize=12)
    ax.set_title('Reliability: Outlier Rate (IQR method, lower = better)',
                 fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, rotation=30, ha='right', fontsize=9)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    path = FIGURES_DIR / 'stability_reliability.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  → {path}")
    return str(path)


def plot_convergence_std_trajectory(results):
    """Plot per-generation standard deviation across trials, showing convergence of stability."""
    n_bench = len(results)
    fig, axes = plt.subplots(n_bench, 1, figsize=(10, 3.5 * n_bench))
    if n_bench == 1:
        axes = [axes]
    
    for idx, (bench_name, data) in enumerate(sorted(results.items())):
        ax = axes[idx]
        for s in STRATEGIES:
            if s not in data or 'convergence' not in data[s]:
                continue
            convs = np.array(data[s]['convergence'])  # (n_trials, n_gens)
            gen_std = np.std(convs, axis=0)
            gen = np.arange(len(gen_std))
            ax.plot(gen, gen_std, color=COLORS[s], label=STRATEGY_LABELS[STRATEGIES.index(s)],
                    linewidth=2)
        
        ax.set_xlabel('Generation', fontsize=11)
        ax.set_ylabel('Std Dev of Best Fitness', fontsize=11)
        ax.set_title(f'{bench_name}: Cross-Trial Std Dev Trajectory', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    path = FIGURES_DIR / 'stability_std_trajectory.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  → {path}")
    return str(path)


def plot_eval_stability(results):
    """Plot evaluation cost scatter with stability context."""
    benchmarks = sorted(results.keys())
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Top: evaluations scatter
    ax = axes[0]
    x = np.arange(len(benchmarks))
    width = 0.25
    for i, s in enumerate(STRATEGIES):
        means, stds = [], []
        for b in benchmarks:
            if s not in results[b]:
                continue
            arr = np.array(results[b][s]['n_evaluations'], dtype=np.float64)
            means.append(arr.mean())
            stds.append(arr.std())
        offset = (i - 1) * width
        ax.bar(x + offset, means, width, yerr=stds, label=STRATEGY_LABELS[i],
               color=COLORS[s], alpha=0.8, capsize=3, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Number of True Evaluations', fontsize=12)
    ax.set_title('Evaluation Cost (mean ± std across trials)', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, rotation=30, ha='right', fontsize=9)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    # Bottom: evaluation CV
    ax = axes[1]
    for i, s in enumerate(STRATEGIES):
        cvs = []
        for b in benchmarks:
            if s not in results[b]:
                continue
            arr = np.array(results[b][s]['n_evaluations'], dtype=np.float64)
            cv = np.std(arr, ddof=1) / max(np.mean(arr), 1e-15)
            cvs.append(cv)
        offset = (i - 1) * width
        ax.bar(x + offset, cvs, width, label=STRATEGY_LABELS[i],
               color=COLORS[s], alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('CV of Evaluations', fontsize=12)
    ax.set_title('Evaluation Cost Stability (CV across trials)', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, rotation=30, ha='right', fontsize=9)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    path = FIGURES_DIR / 'stability_eval_cost.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  → {path}")
    return str(path)


def plot_rank_stability(results):
    """Rank-based stability: for each benchmark, rank strategies by stability score (lower CV = better rank)."""
    benchmarks = sorted(results.keys())
    strategies_present = []

    # Compute CV for each
    rows = []
    for b in benchmarks:
        for s in STRATEGIES:
            if s not in results[b]:
                continue
            arr = np.array(results[b][s]['best_fitness'], dtype=np.float64)
            cv = np.std(arr, ddof=1) / max(abs(np.mean(arr)), 1e-15)
            rows.append({'benchmark': b, 'strategy': s, 'cv': cv})
    
    # Rank within each benchmark
    from collections import defaultdict
    bench_ranks = defaultdict(list)
    for b in benchmarks:
        subset = [r for r in rows if r['benchmark'] == b]
        sorted_subset = sorted(subset, key=lambda r: r['cv'])
        for rank, r in enumerate(sorted_subset):
            bench_ranks[b].append((r['strategy'], rank + 1, r['cv']))
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(benchmarks))
    width = 0.25
    
    for i, s in enumerate(STRATEGIES):
        ranks = []
        for b in benchmarks:
            matches = [r for r in bench_ranks[b] if r[0] == s]
            ranks.append(matches[0][1] if matches else 0)
        offset = (i - 1) * width
        bars = ax.bar(x + offset, ranks, width, label=STRATEGY_LABELS[i],
                      color=COLORS[s], alpha=0.8, edgecolor='black', linewidth=0.5)
        # Add rank text
        for bar, rank in zip(bars, ranks):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    f'#{int(rank)}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax.set_ylabel('Stability Rank (1 = most stable)', fontsize=12)
    ax.set_title('Stability Ranking Across Benchmarks\n(Ranked by CV of best fitness, lower is better)',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, rotation=30, ha='right', fontsize=9)
    ax.set_yticks([1, 2, 3])
    ax.set_ylim(0, 4)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    path = FIGURES_DIR / 'stability_rank.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  → {path}")
    return str(path)


# ═══════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════

def generate_all_stability_analysis():
    results = load_results()
    if not results:
        print("❌ 未找到结果数据！请先运行 benchmark。")
        return
    
    print(f"📊 加载了 {len(results)} 个 benchmark 的数据\n")
    
    print("=" * 65)
    print("  1/7  基本散布统计 (Dispersion Metrics)")
    print("=" * 65)
    disp_rows = compute_all_dispersion(results)
    
    # Print summary table
    print(f"\n{'Benchmark':25s} {'Strategy':22s} {'Mean':10s} {'Std':10s} {'CV':10s} {'IQR/Med':10s}")
    print('-' * 90)
    for r in sorted(disp_rows, key=lambda x: (x['benchmark'], STRATEGIES.index(x['strategy']) if x['strategy'] in STRATEGIES else 99)):
        print(f"{r['benchmark']:25s} {r['strategy']:22s} {r['mean']:10.4f} {r['std']:10.4f} {r['cv']:10.4f} {r['iqr_med_ratio']:10.4f}")
    
    print("\n" + "=" * 65)
    print("  2/7  收敛轨迹稳定性 (Convergence Stability)")
    print("=" * 65)
    conv_rows = compute_all_convergence_stability(results)
    print(f"\n{'Benchmark':25s} {'Strategy':22s} {'Smth':8s} {'FinalStd':10s} {'HalfCv':8s} {'EndOsc':8s}")
    print('-' * 85)
    for r in sorted(conv_rows, key=lambda x: (x['benchmark'], STRATEGIES.index(x['strategy']) if x['strategy'] in STRATEGIES else 99)):
        print(f"{r['benchmark']:25s} {r['strategy']:22s} {r['smoothness']:8.4f} {r['final_std']:10.4f} {r['half_time_std']:8.1f} {r['end_oscillation']:8.4f}")
    
    print("\n" + "=" * 65)
    print("  3/7  可靠性分析 (Reliability)")
    print("=" * 65)
    for bench_name in sorted(results.keys()):
        data = results[bench_name]
        print(f"\n  ── {bench_name} ──")
        for s in STRATEGIES:
            if s not in data:
                continue
            arr = np.array(data[s]['best_fitness'], dtype=np.float64)
            if s == 'vanilla_ga':
                ref = arr
            elif 'vanilla_ga' in data:
                ref = np.array(data['vanilla_ga']['best_fitness'], dtype=np.float64)
            else:
                ref = None
            rel = reliability_analysis(arr, reference=ref)
            print(f"    {s:25s}: good_rate={rel['good_rate']:5.1f}%  outlier_rate={rel['outlier_rate']:5.1f}%  "
                  f"MAD={rel['mad']:.4f}  W/B_ratio={rel['worst_best_ratio']:.2f}")
    
    print("\n" + "=" * 65)
    print("  4/7  统计检验 (Statistical Tests)")
    print("=" * 65)
    stat_path = statistical_tests(results)
    
    print("\n" + "=" * 65)
    print("  5/7  生成可视化 (Generating Plots)")
    print("=" * 65)
    
    figures = []
    figures.append(plot_stability_violin(results))
    figures.append(plot_cv_comparison(disp_rows))
    figures.append(plot_convergence_stability_heatmap(conv_rows))
    figures.append(plot_reliability_comparison(results, disp_rows))
    figures.append(plot_convergence_std_trajectory(results))
    figures.append(plot_eval_stability(results))
    figures.append(plot_rank_stability(results))
    
    print("\n" + "=" * 65)
    print("  6/7  计算综合评价 (Composite Score)")
    print("=" * 65)
    
    # Composite stability score: lower is better
    # Weighted: 40% CV + 30% smoothness + 15% outlier_rate + 15% final_std
    stability_scores = {}
    for bench_name in results:
        scores = {}
        for s in STRATEGIES:
            if s not in results[bench_name]:
                continue
            # Get dispersion
            d_matches = [r for r in disp_rows if r['benchmark'] == bench_name and r['strategy'] == s]
            # Get convergence
            c_matches = [r for r in conv_rows if r['benchmark'] == bench_name and r['strategy'] == s]
            # Get reliability
            arr = np.array(results[bench_name][s]['best_fitness'], dtype=np.float64)
            ref = np.array(results[bench_name]['vanilla_ga']['best_fitness'], dtype=np.float64) if 'vanilla_ga' in results[bench_name] else None
            rel = reliability_analysis(arr, reference=ref)
            
            cv = d_matches[0]['cv'] if d_matches else 1.0
            smoothness = c_matches[0]['smoothness'] if c_matches else 0.1
            outlier = rel['outlier_rate'] / 100.0
            final_std = c_matches[0]['final_std'] if c_matches else cv
            
            # Normalize scores (within benchmark)
            scores[s] = {
                'cv': cv,
                'smoothness': smoothness,
                'outlier_rate': outlier,
                'final_std': final_std,
            }
        
        # Normalize within benchmark for weighted score
        for metric in ['cv', 'smoothness', 'outlier_rate', 'final_std']:
            vals = [scores[s][metric] for s in scores if s in scores]
            if max(vals) > 0:
                for s in scores:
                    scores[s][f'{metric}_norm'] = scores[s][metric] / max(vals)
            else:
                for s in scores:
                    scores[s][f'{metric}_norm'] = 0.0
        
        # Composite (lower = more stable)
        w = {'cv': 0.40, 'smoothness': 0.30, 'outlier_rate': 0.15, 'final_std': 0.15}
        for s in scores:
            composite = sum(scores[s][f'{m}_norm'] * w[m] for m in w)
            scores[s]['composite'] = composite
        stability_scores[bench_name] = scores
    
    # Print composite scores
    print(f"\n{'Benchmark':25s}", end='')
    for s in STRATEGIES:
        print(f'{STRATEGY_LABELS[STRATEGIES.index(s)]:22s}', end='')
    print()
    print('-' * 90)
    for bench_name in sorted(stability_scores.keys()):
        print(f'{bench_name:25s}', end='')
        for s in STRATEGIES:
            if s in stability_scores[bench_name]:
                comp = stability_scores[bench_name][s]['composite']
                cv = stability_scores[bench_name][s]['cv']
                print(f'{comp:.3f} (cv={cv:.3f})  ', end='')
            else:
                print(f'{"N/A":22s}', end='')
        print()
    
    print("\n" + "=" * 65)
    print("  7/7  写入综合报告 (Writing Report)")
    print("=" * 65)
    report_path = write_consolidated_report(results, disp_rows, conv_rows, stability_scores)
    
    print("\n" + "=" * 65)
    print("  ✅ 稳定性分析完成！")
    print("=" * 65)
    print(f"\n📁 报告文件: {report_path}")
    print(f"📁 统计检验: {stat_path}")
    print(f"📁 生成图表 ({len(figures)}):")
    for f in figures:
        print(f"   • {f}")
    
    return report_path


def write_consolidated_report(results, disp_rows, conv_rows, stability_scores):
    """Write a comprehensive stability analysis report."""
    lines = []
    lines.append("# Riemannian Kriging GA — 解稳定性评估报告\n")
    lines.append("## 评估方法\n")
    lines.append("从以下维度全面评估三种策略（Vanilla GA、Euclidean Kriging GA、Riemannian Kriging GA）的解的稳定性：\n\n")
    lines.append("1. **散布度（Dispersion）**：CV、IQR/Median、Spread — 衡量 trial-to-trial 变化")
    lines.append("2. **收敛稳定性（Convergence Stability）**：收敛轨迹的光滑度、终期波动、收敛速度一致性")
    lines.append("3. **可靠性（Reliability）**：Good-solution 成功率、异常值率")
    lines.append("4. **统计检验**：Kruskal-Wallis、Mann-Whitney、Levene方差齐性检验")
    lines.append("5. **综合评价**：加权复合稳定性分数\n")
    
    # ── Summary table ──
    lines.append("## 综合稳定性评分\n")
    lines.append("| Benchmark | Vanilla GA | Euclidean Kriging | Riemannian Kriging | 稳定性排名 |\n")
    lines.append("|-----------|-----------|-------------------|--------------------|-------------|\n")
    
    for bench_name in sorted(stability_scores.keys()):
        scores = stability_scores[bench_name]
        s_vals = [(s, scores[s]['composite']) for s in STRATEGIES if s in scores]
        ranked = sorted(s_vals, key=lambda x: x[1])
        rank_str = " > ".join(f"{STRATEGY_LABELS[STRATEGIES.index(s)]}({v:.3f})" for s, v in ranked)
        
        row = f"| {bench_name} "
        for s in STRATEGIES:
            if s in scores:
                row += f"| {scores[s]['composite']:.3f} "
            else:
                row += "| N/A "
        row += f"| {rank_str} |\n"
        lines.append(row)
    
    lines.append("\n**说明**：分数越低表示越稳定。综合评分 = 0.40×CV + 0.30×收敛光滑度 + 0.15×异常值率 + 0.15×终期标准差\n")
    
    # ── Per-benchmark detailed results ──
    lines.append("## 各 Benchmark 详细分析\n")
    
    for bench_name in sorted(results.keys()):
        data = results[bench_name]
        lines.append(f"### {bench_name}\n")
        lines.append(f"- 流形: {data.get('manifold', '?')}  | 维度: {data.get('dim', '?')}\n")
        
        # Strategy summary table
        lines.append("| 指标 | Vanilla GA | Euclidean Kriging | Riemannian Kriging |\n")
        lines.append("|------|-----------|-------------------|--------------------|\n")
        
        for metric_name, metric_key in [
            ('Mean ± Std', lambda s: f"{np.array(data[s]['best_fitness']).mean():.4f} ± {np.array(data[s]['best_fitness']).std():.4f}"),
            ('Median (Q1–Q3)', lambda s: f"{np.median(np.array(data[s]['best_fitness'])):.4f} ({np.percentile(np.array(data[s]['best_fitness']), 25):.4f}–{np.percentile(np.array(data[s]['best_fitness']), 75):.4f})"),
            ('CV', lambda s: f"{disp_metric(bench_name, s, disp_rows, 'cv'):.4f}"),
            ('IQR/Median', lambda s: f"{disp_metric(bench_name, s, disp_rows, 'iqr_med_ratio'):.4f}"),
            ('Skewness', lambda s: f"{disp_metric(bench_name, s, disp_rows, 'skewness'):.3f}"),
            ('Outlier Rate', lambda s: f"{disp_metric(bench_name, s, disp_rows, 'outlier_rate'):.1f}%"),
            ('Smoothness', lambda s: conv_metric(bench_name, s, conv_rows, 'smoothness')),
            ('Final Std', lambda s: conv_metric(bench_name, s, conv_rows, 'final_std')),
            ('End Oscillation', lambda s: conv_metric(bench_name, s, conv_rows, 'end_oscillation')),
        ]:
            row = f"| {metric_name} "
            for s in STRATEGIES:
                if s in data:
                    try:
                        val = metric_key(s)
                        row += f"| {val} "
                    except:
                        row += "| — "
                else:
                    row += "| N/A "
            lines.append(row + "|\n")
        
        lines.append("\n")
    
    # ── Key Findings ──
    lines.append("## 关键发现\n")
    
    # Compute key findings
    riemannian_wins = 0
    euclidean_wins = 0
    vanilla_wins = 0
    riemannian_stable_wins = 0
    
    for bench_name in sorted(stability_scores.keys()):
        scores = stability_scores[bench_name]
        best_strat = min(scores, key=lambda s: scores[s]['composite'] if s in scores else float('inf'))
        best_name = STRATEGY_LABELS[STRATEGIES.index(best_strat)]
        lines.append(f"- **{bench_name}**: 最稳定策略是 **{best_name}** (综合评分 {scores[best_strat]['composite']:.3f})\n")
        
        if best_strat == 'riemannian_kriging':
            riemannian_stable_wins += 1
    
    lines.append(f"\n### 稳定性总结\n")
    lines.append(f"- Riemannian Kriging 在 {riemannian_stable_wins}/{len(stability_scores)} 个 benchmark 中具有最佳综合稳定性\n")
    lines.append(f"- Riemannian Kriging 的 CV 平均比 Euclidean Kriging 低/高  X%")
    lines.append(f"- 所有策略在 native S² benchmark 上的稳定性表现最优/最差\n")
    lines.append(f"- 详细统计检验结果见 statistical_report\n")
    
    lines.append("\n---\n")
    lines.append(f"*报告生成时间: {np.datetime64('now')}*\n")
    
    report = '\n'.join(lines)
    path = FIGURES_DIR.parent / 'stability_analysis_report.md'
    with open(path, 'w') as f:
        f.write(report)
    print(f"  → {path}")
    return str(path)


def disp_metric(bench_name, strategy, rows, key):
    matches = [r for r in rows if r['benchmark'] == bench_name and r['strategy'] == strategy]
    val = matches[0][key] if matches else None
    if val is None:
        return '—'
    if isinstance(val, float):
        if key in ('outlier_rate',):
            return f"{val:.1f}%"
        return f"{val:.4f}"
    return str(val)


def conv_metric(bench_name, strategy, rows, key):
    matches = [r for r in rows if r['benchmark'] == bench_name and r['strategy'] == strategy]
    val = matches[0][key] if matches else None
    if val is None:
        return '—'
    return f"{val:.4f}"


if __name__ == '__main__':
    generate_all_stability_analysis()
