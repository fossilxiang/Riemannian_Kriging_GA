"""
Analysis notebook: visualize and compare GA optimization results.

Generates:
1. Convergence plots (best fitness vs generation) for all strategies
2. Bar charts comparing final fitness across strategies
3. Function evaluation savings comparison
4. Statistical test summary
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.benchmarks import BENCHMARKS

RESULTS_DIR = Path(__file__).parent.parent / 'data' / 'processed'
FIGURES_DIR = Path(__file__).parent / 'figures'

sns.set_style('darkgrid')
sns.set_context('paper')
COLORS = {'vanilla_ga': '#E74C3C', 'euclidean_kriging': '#3498DB', 'riemannian_kriging': '#2ECC71'}

os.makedirs(FIGURES_DIR, exist_ok=True)


def load_results() -> dict:
    """Load all benchmark results."""
    path = RESULTS_DIR / 'all_results.json'
    if not path.exists():
        # Try individual files
        results = {}
        for f in sorted(RESULTS_DIR.glob('*_results.json')):
            name = f.stem.replace('_results', '')
            with open(f) as fh:
                results[name] = json.load(fh)
        return results
    with open(path) as f:
        return json.load(f)


def plot_convergence(results: dict, bench_name: str):
    """Plot convergence curves for all strategies."""
    data = results[bench_name]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    for strategy, label, color in [
        ('vanilla_ga', 'Vanilla GA', COLORS['vanilla_ga']),
        ('euclidean_kriging', 'Euclidean Kriging GA', COLORS['euclidean_kriging']),
        ('riemannian_kriging', 'Riemannian Kriging GA', COLORS['riemannian_kriging']),
    ]:
        convs = np.array(data[strategy]['convergence'])  # (n_trials, n_generations)
        mean = convs.mean(axis=0)
        std = convs.std(axis=0)
        gen = np.arange(len(mean))
        
        ax.plot(gen, mean, color=color, label=label, linewidth=2)
        ax.fill_between(gen, mean - std, mean + std, color=color, alpha=0.15)
    
    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Best Fitness (minimization)', fontsize=12)
    ax.set_title(f'Convergence: {bench_name}', fontsize=14)
    ax.legend(fontsize=11)
    ax.tick_params(labelsize=10)
    
    path = FIGURES_DIR / f'convergence_{bench_name}.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  → {path}')
    return str(path)


def plot_bar_comparison(results: dict):
    """Bar chart comparing final best fitness across benchmarks."""
    benchmarks = list(results.keys())
    strategies = ['vanilla_ga', 'euclidean_kriging', 'riemannian_kriging']
    labels = ['Vanilla GA', 'Euclidean Kriging', 'Riemannian Kriging']
    colors = [COLORS[s] for s in strategies]
    
    n = len(benchmarks)
    x = np.arange(n)
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(max(10, n * 1.2), 6))
    
    for i, (strategy, label, color) in enumerate(zip(strategies, labels, colors)):
        means = []
        stds = []
        for b in benchmarks:
            arr = np.array(results[b][strategy]['best_fitness'])
            means.append(arr.mean())
            stds.append(arr.std())
        
        offset = (i - 1) * width
        bars = ax.bar(x + offset, means, width, yerr=stds, label=label,
                      color=color, alpha=0.85, capsize=3, error_kw={'linewidth': 1.5})
    
    ax.set_xlabel('Benchmark', fontsize=12)
    ax.set_ylabel('Best Fitness (lower is better)', fontsize=12)
    ax.set_title('GA Optimization Results Comparison', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, rotation=30, ha='right', fontsize=9)
    ax.legend(fontsize=11)
    ax.tick_params(labelsize=10)
    
    path = FIGURES_DIR / 'bar_comparison.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  → {path}')
    return str(path)


def plot_evaluation_savings(results: dict):
    """Bar chart showing number of true function evaluations."""
    benchmarks = list(results.keys())
    strategies = ['vanilla_ga', 'euclidean_kriging', 'riemannian_kriging']
    labels = ['Vanilla GA', 'Euclidean Kriging', 'Riemannian Kriging']
    colors = [COLORS[s] for s in strategies]
    
    n = len(benchmarks)
    x = np.arange(n)
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(max(10, n * 1.2), 6))
    
    for i, (strategy, label, color) in enumerate(zip(strategies, labels, colors)):
        means = []
        for b in benchmarks:
            arr = np.array(results[b][strategy]['n_evaluations'])
            means.append(arr.mean())
        
        offset = (i - 1) * width
        ax.bar(x + offset, means, width, label=label, color=color, alpha=0.85)
    
    ax.set_xlabel('Benchmark', fontsize=12)
    ax.set_ylabel('Number of True Evaluations', fontsize=12)
    ax.set_title('Function Evaluation Cost Comparison', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, rotation=30, ha='right', fontsize=9)
    ax.legend(fontsize=11)
    ax.tick_params(labelsize=10)
    
    path = FIGURES_DIR / 'eval_savings.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  → {path}')
    return str(path)


def run_statistical_tests(results: dict) -> str:
    """Run paired statistical tests between strategies."""
    lines = ['# Statistical Analysis Results\n', '---\n']
    
    for bench_name in results:
        data = results[bench_name]
        vanilla = np.array(data['vanilla_ga']['best_fitness'])
        euclid = np.array(data['euclidean_kriging']['best_fitness'])
        riemann = np.array(data['riemannian_kriging']['best_fitness'])
        
        lines.append(f'\n## {bench_name}\n')
        lines.append(f'| Comparison | p-value | Significant (p<0.05)? | Effect Size |\n')
        lines.append(f'|-----------|---------|----------------------|-------------|\n')
        
        # Riemannian vs Euclidean
        if len(riemann) >= 3:
            # Shapiro-Wilk normality test
            _, p_normal_riemann = stats.shapiro(riemann)
            _, p_normal_euclid = stats.shapiro(euclid)
            
            if p_normal_riemann > 0.05 and p_normal_euclid > 0.05:
                # Use paired t-test
                t_stat, p_val = stats.ttest_rel(riemann, euclid)
                test_name = 'Paired t-test'
            else:
                # Use Wilcoxon signed-rank
                t_stat, p_val = stats.wilcoxon(riemann, euclid)
                test_name = 'Wilcoxon'
            
            # Cohen's d effect size
            diff = riemann - euclid
            d = diff.mean() / (diff.std() + 1e-10)
            
            sig = 'Yes' if p_val < 0.05 else 'No'
            lines.append(f'| Riemannian vs Euclidean ({test_name}) | {p_val:.4f} | {sig} | d={d:.3f} |\n')
        
        # Riemannian vs Vanilla
        if len(riemann) >= 3 and len(vanilla) >= 3:
            _, p_normal_vanilla = stats.shapiro(vanilla)
            
            if p_normal_riemann > 0.05 and p_normal_vanilla > 0.05:
                t_stat, p_val = stats.ttest_rel(riemann, vanilla)
                test_name = 'Paired t-test'
            else:
                t_stat, p_val = stats.wilcoxon(riemann, vanilla)
                test_name = 'Wilcoxon'
            
            diff = riemann - vanilla
            d = diff.mean() / (diff.std() + 1e-10)
            
            sig = 'Yes' if p_val < 0.05 else 'No'
            lines.append(f'| Riemannian vs Vanilla ({test_name}) | {p_val:.4f} | {sig} | d={d:.3f} |\n')
    
    report = '\n'.join(lines)
    
    # Save report
    path = FIGURES_DIR.parent / 'statistical_analysis.md'
    with open(path, 'w') as f:
        f.write(report)
    print(f'  → {path}')
    return path


def generate_all_plots():
    """Generate all analysis plots."""
    results = load_results()
    if not results:
        print("No results found! Run experiments first.")
        return
    
    print(f"Loaded {len(results)} benchmarks")
    
    for bench_name in results:
        print(f"\nPlotting: {bench_name}")
        plot_convergence(results, bench_name)
    
    print("\n\nGenerating comparison plots...")
    plot_bar_comparison(results)
    plot_evaluation_savings(results)
    
    print("\n\nRunning statistical tests...")
    run_statistical_tests(results)
    
    print("\nDone! All figures in:", FIGURES_DIR)


if __name__ == '__main__':
    generate_all_plots()