"""
Advanced analysis: generate paper-quality figures and tables.

- Convergence curves (with shaded std)
- Bar chart: final fitness comparison (full budget vs same budget)
- Evaluation savings chart
- LaTeX table
"""

import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

RESULTS_DIR = Path(__file__).parent.parent / 'data' / 'processed'
FIGURES_DIR = Path(__file__).parent / 'figures'

sns.set_style('darkgrid')
sns.set_context('paper', font_scale=1.2)
COLORS = {
    'vanilla_ga': '#E74C3C',
    'euclidean_kriging': '#3498DB',
    'riemannian_kriging': '#2ECC71',
}
LABELS = {
    'vanilla_ga': 'Vanilla GA (full)',
    'euclidean_kriging': 'Euclidean Kriging GA',
    'riemannian_kriging': 'Riemannian Kriging GA',
}
MANIFOLD_NAMES = {
    'sphere_ackley': 'Sphere S²',
    'sphere_rastrigin': 'Sphere S²',
    'euclidean_ackley': 'Euclidean ℝ³',
    'euclidean_rastrigin': 'Euclidean ℝ³',
}

os.makedirs(FIGURES_DIR, exist_ok=True)


def load_latest_results():
    """Load results, preferring individual files."""
    files = sorted(RESULTS_DIR.glob('[!all]*_results.json'))  # skip 'all_results.json'
    results = {}
    for f in files:
        name = f.stem.replace('_results', '')
        with open(f) as fh:
            results[name] = json.load(fh)
    return results


def fig_convergence(results, bench_name):
    """Publication-quality convergence plot."""
    data = results[bench_name]
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for strat, label, color in [
        ('vanilla_ga', 'Vanilla GA (full budget)', COLORS['vanilla_ga']),
        ('euclidean_kriging', 'Euclidean Kriging GA', COLORS['euclidean_kriging']),
        ('riemannian_kriging', 'Riemannian Kriging GA', COLORS['riemannian_kriging']),
    ]:
        convs = np.array(data[strat]['convergence'])
        # Standardize to same x-axis length
        if convs.ndim == 2:
            mean = np.nanmean(convs, axis=0)
            std = np.nanstd(convs, axis=0)
            gen = np.arange(len(mean))
            ax.plot(gen, mean, color=color, label=label, linewidth=2)
            ax.fill_between(gen, mean - std, mean + std, color=color, alpha=0.12)

    # Mark final solution quality
    ax.set_xlabel('Generation', fontsize=13)
    ax.set_ylabel('Best Fitness (lower is better)', fontsize=13)
    manifold_name = MANIFOLD_NAMES.get(bench_name, bench_name)
    fn_name = bench_name.split('_', 1)[1] if '_' in bench_name else bench_name
    ax.set_title(f'{manifold_name} — {fn_name.capitalize()}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='upper right', framealpha=0.9)
    ax.tick_params(labelsize=11)
    ax.set_yscale('symlog' if 'ackley' in bench_name else 'linear')

    # Add annotation showing evaluation counts
    note = ''
    for strat in ['vanilla_ga', 'euclidean_kriging', 'riemannian_kriging']:
        evals = np.array(data[strat]['n_evaluations'])
        note += f'{strat.split("_")[0]}: {evals.mean():.0f} evals  '
    ax.text(0.98, 0.02, note, transform=ax.transAxes, fontsize=8,
            va='bottom', ha='right', style='italic', alpha=0.7)

    path = FIGURES_DIR / f'convergence_{bench_name}.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return str(path)


def fig_bar_comparison(results):
    """Side-by-side bar chart: all benchmarks, all strategies."""
    benchmarks = sorted(results.keys())
    strategies = ['vanilla_ga', 'euclidean_kriging', 'riemannian_kriging']
    labels = [LABELS[s] for s in strategies]
    colors = [COLORS[s] for s in strategies]

    n = len(benchmarks)
    x = np.arange(n)
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(10, n * 1.5), 5.5))

    for i, (strat, label, color) in enumerate(zip(strategies, labels, colors)):
        means, stds = [], []
        for b in benchmarks:
            arr = np.array(results[b][strat]['best_fitness'])
            means.append(np.mean(arr))
            stds.append(np.std(arr, ddof=1))
        offset = (i - 1) * width
        bars = ax.bar(x + offset, means, width, yerr=stds, label=label,
                      color=color, alpha=0.85, capsize=3,
                      error_kw={'linewidth': 1.5, 'capsize': 4})

    ax.set_xlabel('Benchmark', fontsize=13)
    ax.set_ylabel('Final Best Fitness', fontsize=13)
    ax.set_title('GA Optimization Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f'{MANIFOLD_NAMES.get(b, b)}\n{b.split("_",1)[1].capitalize()}' for b in benchmarks],
        rotation=25, ha='right', fontsize=10)
    ax.legend(fontsize=11, framealpha=0.9)
    ax.tick_params(labelsize=11)

    path = FIGURES_DIR / 'bar_comparison.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return str(path)


def fig_eval_savings(results):
    """Horizontal bar chart showing evaluation counts."""
    benchmarks = sorted(results.keys())
    strategies = ['vanilla_ga', 'euclidean_kriging', 'riemannian_kriging']
    colors = [COLORS[s] for s in strategies]
    labels = [LABELS[s] for s in strategies]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    n = len(benchmarks)
    x = np.arange(n)
    width = 0.25

    for i, (strat, color, label) in enumerate(zip(strategies, colors, labels)):
        means = [np.mean(results[b][strat]['n_evaluations']) for b in benchmarks]
        offset = (i - 1) * width
        ax.bar(x + offset, means, width, label=label, color=color, alpha=0.85)

    ax.set_xlabel('Benchmark', fontsize=13)
    ax.set_ylabel('True Function Evaluations', fontsize=13)
    ax.set_title('Computational Cost Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f'{MANIFOLD_NAMES.get(b, b)}\n{b.split("_",1)[1].capitalize()}' for b in benchmarks],
        rotation=25, ha='right', fontsize=10)
    ax.legend(fontsize=11, framealpha=0.9)
    ax.tick_params(labelsize=11)

    # Add reduction annotation
    for i, b in enumerate(benchmarks):
        vanilla = np.mean(results[b]['vanilla_ga']['n_evaluations'])
        riemann = np.mean(results[b]['riemannian_kriging']['n_evaluations'])
        reduction = (1 - riemann / vanilla) * 100
        ax.annotate(f'-{reduction:.0f}%', (i + 0.5, riemann + 5),
                    fontsize=9, color=COLORS['riemannian_kriging'], fontweight='bold',
                    ha='center')

    path = FIGURES_DIR / 'eval_savings.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return str(path)


def latex_table(results):
    """Generate LaTeX table with results."""
    lines = [
        '\\begin{table}[t]',
        '\\centering',
        '\\caption{GA optimization results. Values are mean $\\pm$ std over trials. '
        'Best per row in \\textbf{bold}.}',
        '\\label{tab:results}',
        '\\begin{tabular}{lccc}',
        '\\toprule',
        '\\textbf{Benchmark} & \\textbf{Vanilla GA} & \\textbf{Euclidean Kriging} & '
        '\\textbf{Riemannian Kriging} \\\\',
        '\\midrule',
    ]

    for bench_name in sorted(results.keys()):
        data = results[bench_name]
        manifold = MANIFOLD_NAMES.get(bench_name, '')
        fn_name = bench_name.split('_', 1)[1].capitalize()
        row_label = f'{manifold} — {fn_name}'

        vals = {}
        for strat in ['vanilla_ga', 'euclidean_kriging', 'riemannian_kriging']:
            arr = np.array(data[strat]['best_fitness'])
            vals[strat] = (np.mean(arr), np.std(arr, ddof=1))

        # Find best
        means = {s: vals[s][0] for s in vals}
        best_strat = min(means, key=means.get)

        cells = [row_label]
        for strat in ['vanilla_ga', 'euclidean_kriging', 'riemannian_kriging']:
            m, s = vals[strat]
            if strat == best_strat:
                cells.append(f'\\textbf{{{m:.3f}$\\pm${s:.3f}}}')
            else:
                cells.append(f'{m:.3f}$\\pm${s:.3f}')

        lines.append(' & '.join(cells) + ' \\\\')

    lines.append('\\bottomrule')
    lines.append('\\end{tabular}')
    lines.append('\\end{table}')

    return '\n'.join(lines)


def run_statistical_tests(results):
    """Run and save statistical analysis."""
    lines = ['# Statistical Analysis\n', '---\n']

    for bench_name in sorted(results.keys()):
        data = results[bench_name]
        lines.append(f'\n## {bench_name}\n\n')

        vanilla = np.array(data['vanilla_ga']['best_fitness'])
        euclid = np.array(data['euclidean_kriging']['best_fitness'])
        riemann = np.array(data['riemannian_kriging']['best_fitness'])

        lines.append('| Comparison | p-value | Significant (p<0.05) | Effect (Cohen\'s d) |\n')
        lines.append('|---|---|---|---|\n')

        comparisons = [
            ('Riemannian vs Euclidean', riemann, euclid),
            ('Riemannian vs Vanilla', riemann, vanilla),
        ]

        for name, a, b in comparisons:
            if len(a) < 3 or len(b) < 3:
                lines.append(f'| {name} | N/A (too few trials) | — | — |\n')
                continue

            # Normality check
            _, p_a = stats.shapiro(a)
            _, p_b = stats.shapiro(b)

            if p_a > 0.05 and p_b > 0.05:
                t_stat, p_val = stats.ttest_rel(a, b)
                test_name = 'paired t-test'
            else:
                t_stat, p_val = stats.wilcoxon(a, b)
                test_name = 'Wilcoxon'

            # Cohen's d
            diff = a - b
            d = diff.mean() / (diff.std(ddof=1) + 1e-10)
            sig = '✅ Yes' if p_val < 0.05 else '❌ No'
            lines.append(f'| {name} ({test_name}) | {p_val:.4f} | {sig} | d={d:.3f} |\n')

    report = '\n'.join(lines)
    path = FIGURES_DIR.parent / 'statistical_analysis.md'
    with open(path, 'w') as f:
        f.write(report)
    print(f'  → {path}')
    return path


def generate_paper_figures():
    """Generate all paper figures and tables."""
    results = load_latest_results()
    if not results:
        print("No results found!")
        return

    print(f"Loaded {len(results)} benchmarks: {list(results.keys())}")

    # Figures
    for bench_name in results:
        print(f'\nConvergence: {bench_name}')
        fig_convergence(results, bench_name)

    print('\nBar comparison...')
    fig_bar_comparison(results)

    print('Evaluation savings...')
    fig_eval_savings(results)

    # Statistical tests
    print('Statistical analysis...')
    run_statistical_tests(results)

    # LaTeX table
    print('LaTeX table...')
    table = latex_table(results)
    table_path = FIGURES_DIR.parent / 'results_table.tex'
    with open(table_path, 'w') as f:
        f.write(table)
    print(f'  → {table_path}')

    print('\n✅ All figures and tables generated in:', FIGURES_DIR)


if __name__ == '__main__':
    generate_paper_figures()