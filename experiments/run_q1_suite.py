"""
Master Parallel Experiment Runner for Q1 SCI Evaluation of RK-EA.

Runs 4 comprehensive experiment suites with multiprocessing across CPU cores
and incremental checkpointing to data/q1_results/:

  1. Main Benchmark Comparison:
       18 benchmarks x 6 algorithms (P-GA, R-GA, RBF-SAEA, EK-GA, RBO, RK-EA) x 20 trials
       under identical FE budgets and strict manifold feasibility.
  2. Kernel Positive-Definiteness & Surrogate Accuracy Audit:
       4 curved manifolds (S^2, S^5, S^10, SO(3)) x 5 kernels x 10 length scales
       (measuring lambda_min, PD violation %, condition number, and held-out R^2 / RMSE).
  3. Component & Infill Ablation Study:
       6 diverse benchmarks x 8 variants x 15 trials
       (2x2 kernel x operator factorial + naive geodesic kernel + infill criteria).
  4. Sensitivity & Computational Overhead Analysis:
       Batch size q in {1, 2, 4, 8} and spectral truncation L in {8, 15, 25, 35}.
"""

from __future__ import annotations
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.q1.manifolds import Hypersphere, SO3Manifold, SPDManifold
from src.q1.kernels import ManifoldKernel, RiemannianGP
from src.q1.benchmarks import get_q1_benchmarks
from src.q1.algorithms import ALGORITHMS, run_kriging_ea

OUT_DIR = ROOT / "data" / "q1_results"


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    raise TypeError(type(obj))


# ═══════════════════════════════════════════════════════════════════════
#  Worker Functions (Top-level for Windows multiprocessing pickling)
# ═══════════════════════════════════════════════════════════════════════

def _worker_main(args: Tuple[str, str, int]) -> Dict[str, Any]:
    bench_name, algo_name, trial_idx = args
    bs = get_q1_benchmarks()
    problem = bs[bench_name]
    seed = 1000 + trial_idx * 97
    res = ALGORITHMS[algo_name](problem, seed=seed)
    return {
        "benchmark": bench_name,
        "algorithm": algo_name,
        "trial": trial_idx,
        "seed": seed,
        "best_y": float(res.best_y),
        "history": res.history.tolist(),
        "n_evals": int(res.n_evals),
        "wall_time": float(res.wall_time),
        "extra": res.extra,
    }


def _worker_ablation(args: Tuple[str, str, dict, int]) -> Dict[str, Any]:
    bench_name, variant_name, kwargs, trial_idx = args
    bs = get_q1_benchmarks()
    problem = bs[bench_name]
    seed = 5000 + trial_idx * 101
    res = run_kriging_ea(problem, seed=seed, algo_name=variant_name, **kwargs)
    return {
        "benchmark": bench_name,
        "variant": variant_name,
        "trial": trial_idx,
        "best_y": float(res.best_y),
        "history": res.history.tolist(),
        "wall_time": float(res.wall_time),
        "extra": res.extra,
    }


# ═══════════════════════════════════════════════════════════════════════
#  Experiment 2: Kernel PD Violation & Surrogate Predictive Quality Audit
# ═══════════════════════════════════════════════════════════════════════

def run_kernel_pd_audit() -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Kernel Positive-Definiteness & Predictive Quality Audit")
    print("=" * 70, flush=True)

    rng = np.random.default_rng(2026)
    manifolds = [
        ("S^2", Hypersphere(2)),
        ("S^5", Hypersphere(5)),
        ("S^10", Hypersphere(10)),
        ("SO(3)", SO3Manifold()),
    ]
    kernels = [
        ("Naive Geo. RBF", "naive_geodesic", np.inf),
        ("Naive Geo. Mat3/2", "naive_geodesic", 1.5),
        ("Geo. Exp (Mat1/2)", "naive_geodesic", 0.5),
        ("Euclidean Mat3/2", "euclidean", 1.5),
        ("Spectral Riem. Mat3/2 (Ours)", "riemannian_spectral", 1.5),
        ("Spectral Riem. Heat (Ours)", "riemannian_spectral", np.inf),
    ]
    kappas = [0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    n_samples = 60
    n_reps = 10

    pd_records = []
    for m_label, m in manifolds:
        X_sets = [m.random_uniform(n_samples, rng) for _ in range(n_reps)]
        for k_label, mode, nu in kernels:
            kern = ManifoldKernel(m, mode=mode, nu=nu, spectral_L=25)
            violations = 0
            total = 0
            min_eigs_all = []
            per_kappa = {}
            for kp in kappas:
                keigs = []
                kviol = 0
                for X in X_sets:
                    K = kern(X, None, np.array([kp]), sigma_f=1.0)
                    eigs = np.linalg.eigvalsh(K)
                    me = float(eigs[0])
                    keigs.append(me)
                    min_eigs_all.append(me)
                    if me < -1e-7:
                        violations += 1
                        kviol += 1
                    total += 1
                per_kappa[str(kp)] = {
                    "mean_min_eig": float(np.mean(keigs)),
                    "worst_min_eig": float(np.min(keigs)),
                    "violation_rate": float(kviol / n_reps),
                }
            rec = {
                "manifold": m_label,
                "kernel": k_label,
                "violation_rate_pct": float(100.0 * violations / total),
                "worst_min_eig": float(np.min(min_eigs_all)),
                "per_kappa": per_kappa,
            }
            pd_records.append(rec)
            print(
                f"  {m_label:6s} | {k_label:30s} | PD viol={rec['violation_rate_pct']:5.1f}% | "
                f"worst_lambda_min={rec['worst_min_eig']:+.3e}",
                flush=True,
            )

    # Surrogate predictive quality (held-out R^2 and RMSE) across 6 native benchmarks
    bs = get_q1_benchmarks()
    pred_benches = [
        "S2_vMF_Mixture", "S5_GeoAckley", "S10_GeoAckley",
        "SPD3_FrechetMean", "SO3_WahbaMultiModal", "Prod_S2xSPD3_Coupled",
    ]
    pred_records = []
    for bname in pred_benches:
        p = bs[bname]
        m = p.manifold
        n_tr = min(80, p.n_init * 3)
        n_te = 200
        for mode_label, kmode in [
            ("Euclidean Mat3/2", "euclidean"),
            ("Naive Geo. Mat3/2", "naive_geodesic"),
            ("Spectral Riem. Mat3/2 (Ours)", "riemannian_spectral"),
        ]:
            r2s, rmses, jits = [], [], []
            for rep in range(10):
                rrng = np.random.default_rng(700 + rep)
                X_tr = m.maximin_sample(n_tr, rrng)
                y_tr = p.evaluate(X_tr)
                X_te = m.random_uniform(n_te, rrng)
                y_te = p.evaluate(X_te)

                gp = RiemannianGP(m, kernel_mode=kmode, nu=1.5, n_restarts=2, random_state=rep)
                gp.fit(X_tr, y_tr)
                pred_y = gp.predict(X_te, return_std=False)
                ss_res = float(np.sum((y_te - pred_y) ** 2))
                ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2))
                r2s.append(1.0 - ss_res / max(ss_tot, 1e-12))
                rmses.append(float(np.sqrt(np.mean((y_te - pred_y) ** 2))))
                jits.append(gp.jitter_used_)
            rec = {
                "benchmark": bname,
                "kernel": mode_label,
                "r2_mean": float(np.mean(r2s)),
                "r2_std": float(np.std(r2s)),
                "rmse_mean": float(np.mean(rmses)),
                "max_jitter": float(np.max(jits)),
            }
            pred_records.append(rec)
            print(
                f"  [Surrogate R2] {bname:22s} | {mode_label:30s} | "
                f"R2={rec['r2_mean']:+.4f}±{rec['r2_std']:.4f} | max_jit={rec['max_jitter']:.1e}",
                flush=True,
            )

    out = {"pd_audit": pd_records, "surrogate_accuracy": pred_records}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "exp2_kernel_audit.json", "w") as f:
        json.dump(out, f, indent=2, default=_json_default)
    return out


# ═══════════════════════════════════════════════════════════════════════
#  Experiment 1: Main 18-Benchmark x 6-Algorithm Suite
# ═══════════════════════════════════════════════════════════════════════

def run_main_suite(n_trials: int = 20, max_workers: int = 6) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print(f"EXPERIMENT 1: Main Benchmark Suite (18 benchmarks x 6 algos x {n_trials} trials)")
    print("=" * 70, flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bs = get_q1_benchmarks()
    algo_names = list(ALGORITHMS.keys())
    all_data: Dict[str, Any] = {}

    for idx, (bname, problem) in enumerate(bs.items(), 1):
        ckpt = OUT_DIR / f"bench_{bname}.json"
        if ckpt.exists():
            with open(ckpt) as f:
                existing = json.load(f)
            if all(a in existing["algorithms"] and len(existing["algorithms"][a]["best_y"]) >= n_trials
                   for a in algo_names):
                print(f"[{idx:2d}/18] {bname:24s} — loaded from checkpoint", flush=True)
                all_data[bname] = existing
                continue

        t0 = time.perf_counter()
        tasks = [(bname, a, t) for a in algo_names for t in range(n_trials)]
        grouped: Dict[str, Dict[str, list]] = {
            a: {"best_y": [None] * n_trials, "history": [None] * n_trials,
                "wall_time": [None] * n_trials, "extra": [None] * n_trials}
            for a in algo_names
        }

        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_worker_main, tk) for tk in tasks]
            for fut in as_completed(futs):
                r = fut.result()
                a = r["algorithm"]
                tr = r["trial"]
                grouped[a]["best_y"][tr] = r["best_y"]
                grouped[a]["history"][tr] = r["history"]
                grouped[a]["wall_time"][tr] = r["wall_time"]
                grouped[a]["extra"][tr] = r["extra"]

        bench_out = {
            "benchmark": bname,
            "short_label": problem.short_label,
            "group": problem.group,
            "manifold": problem.manifold.name,
            "intrinsic_dim": problem.manifold.intrinsic_dim,
            "ambient_dim": problem.manifold.ambient_dim,
            "budget": problem.budget,
            "n_init": problem.n_init,
            "n_trials": n_trials,
            "algorithms": grouped,
        }
        with open(ckpt, "w") as f:
            json.dump(bench_out, f, default=_json_default)
        all_data[bname] = bench_out

        dt = time.perf_counter() - t0
        summary_str = " | ".join(
            f"{a}:{np.mean(grouped[a]['best_y']):.3f}" for a in algo_names
        )
        print(f"[{idx:2d}/18] {bname:24s} ({dt:5.1f}s) -> {summary_str}", flush=True)

    with open(OUT_DIR / "exp1_main_summary.json", "w") as f:
        # Lightweight summary without huge full histories for fast inspection
        slim = {}
        for bname, d in all_data.items():
            slim[bname] = {k: v for k, v in d.items() if k != "algorithms"}
            slim[bname]["algorithms"] = {
                a: {
                    "mean": float(np.mean(ad["best_y"])),
                    "std": float(np.std(ad["best_y"], ddof=1)),
                    "median": float(np.median(ad["best_y"])),
                    "iqr": float(np.percentile(ad["best_y"], 75) - np.percentile(ad["best_y"], 25)),
                    "mean_time": float(np.mean(ad["wall_time"])),
                }
                for a, ad in d["algorithms"].items()
            }
        json.dump(slim, f, indent=2)
    return all_data


# ═══════════════════════════════════════════════════════════════════════
#  Experiment 3: Component & Infill Ablation Study
# ═══════════════════════════════════════════════════════════════════════

def run_ablation_suite(n_trials: int = 15, max_workers: int = 6) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print(f"EXPERIMENT 3: Ablation Study (6 benchmarks x 8 variants x {n_trials} trials)")
    print("=" * 70, flush=True)

    ckpt = OUT_DIR / "exp3_ablation.json"
    if ckpt.exists():
        print("  Loaded ablation study from checkpoint.", flush=True)
        with open(ckpt) as f:
            return json.load(f)

    benches = [
        "S2_vMF_Mixture",
        "S5_GeoAckley",
        "S10_GeoAckley",
        "SPD3_LogAckley",
        "SO3_WahbaMultiModal",
        "Eng_RoboticImpedance",
    ]
    variants = {
        "V1_EucK_AmbOp": dict(kernel_mode="euclidean", operator_mode="ambient", infill_mode="adaptive_batch", batch_size=4),
        "V2_EucK_RiemOp": dict(kernel_mode="euclidean", operator_mode="riemannian", infill_mode="adaptive_batch", batch_size=4),
        "V3_RiemK_AmbOp": dict(kernel_mode="riemannian_spectral", operator_mode="ambient", infill_mode="adaptive_batch", batch_size=4),
        "V4_NaiveGeoK_RiemOp": dict(kernel_mode="naive_geodesic", operator_mode="riemannian", infill_mode="adaptive_batch", batch_size=4),
        "V5_SpecTrunc_RiemOp": dict(kernel_mode="spectral_truncated", operator_mode="riemannian", infill_mode="adaptive_batch", batch_size=4),
        "V6_RKEA_Mean": dict(kernel_mode="riemannian_spectral", operator_mode="riemannian", infill_mode="mean", batch_size=4),
        "V7_RKEA_EI": dict(kernel_mode="riemannian_spectral", operator_mode="riemannian", infill_mode="ei", batch_size=4),
        "V8_RKEA_LCB": dict(kernel_mode="riemannian_spectral", operator_mode="riemannian", infill_mode="lcb", batch_size=4),
        "V9_RKEA_Full": dict(kernel_mode="riemannian_spectral", operator_mode="riemannian", infill_mode="adaptive_batch", batch_size=4),
    }

    tasks = [(b, vname, kw, t) for b in benches for vname, kw in variants.items() for t in range(n_trials)]
    out: Dict[str, Dict[str, dict]] = {
        b: {v: {"best_y": [None] * n_trials, "wall_time": [None] * n_trials, "max_jitter": [None] * n_trials}
            for v in variants}
        for b in benches
    }

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_worker_ablation, tk) for tk in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            b, v, tr = r["benchmark"], r["variant"], r["trial"]
            out[b][v]["best_y"][tr] = r["best_y"]
            out[b][v]["wall_time"][tr] = r["wall_time"]
            out[b][v]["max_jitter"][tr] = r["extra"].get("max_jitter", 0.0)

    with open(ckpt, "w") as f:
        json.dump(out, f, indent=2, default=_json_default)
    print(f"  Ablation finished in {time.perf_counter() - t0:.1f}s.", flush=True)
    return out


# ═══════════════════════════════════════════════════════════════════════
#  Experiment 4: Sensitivity to Batch Size q and Spectral Truncation L
# ═══════════════════════════════════════════════════════════════════════

def run_sensitivity_suite(n_trials: int = 12, max_workers: int = 6) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print(f"EXPERIMENT 4: Sensitivity Analysis (batch q & spectral order L)")
    print("=" * 70, flush=True)

    ckpt = OUT_DIR / "exp4_sensitivity.json"
    if ckpt.exists():
        print("  Loaded sensitivity study from checkpoint.", flush=True)
        with open(ckpt) as f:
            return json.load(f)

    benches_q = ["S5_GeoAckley", "SPD3_LogAckley", "Eng_RoboticImpedance"]
    qs = [1, 2, 4, 8]
    benches_L = ["S2_vMF_Mixture", "S5_GeoAckley", "SO3_WahbaMultiModal"]
    Ls = [5, 10, 20, 30]

    tasks = []
    for b in benches_q:
        for q in qs:
            tasks.append((b, f"q={q}", dict(kernel_mode="riemannian_spectral", operator_mode="riemannian",
                                            infill_mode="adaptive_batch", batch_size=q, spectral_L=25)))
    for b in benches_L:
        for L in Ls:
            tasks.append((b, f"L={L}", dict(kernel_mode="riemannian_spectral", operator_mode="riemannian",
                                            infill_mode="adaptive_batch", batch_size=4, spectral_L=L)))

    expanded = [(b, lbl, kw, t) for b, lbl, kw in tasks for t in range(n_trials)]
    res_map: Dict[str, Dict[str, dict]] = {}
    for b, lbl, _ in tasks:
        res_map.setdefault(b, {})[lbl] = {"best_y": [None] * n_trials, "wall_time": [None] * n_trials}

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_worker_ablation, tk) for tk in expanded]
        for fut in as_completed(futs):
            r = fut.result()
            res_map[r["benchmark"]][r["variant"]]["best_y"][r["trial"]] = r["best_y"]
            res_map[r["benchmark"]][r["variant"]]["wall_time"][r["trial"]] = r["wall_time"]

    with open(ckpt, "w") as f:
        json.dump(res_map, f, indent=2, default=_json_default)
    print(f"  Sensitivity finished in {time.perf_counter() - t0:.1f}s.", flush=True)
    return res_map


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else max(1, min(6, (os.cpu_count() or 4) - 1))
    print(f"Running Q1 suite mode={mode} with {workers} workers...", flush=True)

    if mode in ("all", "audit"):
        run_kernel_pd_audit()
    if mode in ("all", "main"):
        run_main_suite(n_trials=20, max_workers=workers)
    if mode in ("all", "ablation"):
        run_ablation_suite(n_trials=15, max_workers=workers)
    if mode in ("all", "sensitivity"):
        run_sensitivity_suite(n_trials=12, max_workers=workers)
    print("\nALL REQUESTED Q1 EXPERIMENTS COMPLETE!", flush=True)
