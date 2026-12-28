"""
Surrogate-Assisted Genetic Algorithm on Riemannian Manifolds

Wraps a RiemannianKriging surrogate inside a standard (μ, λ) GA loop.

Key idea: instead of evaluating every offspring on the expensive true
objective, we train a Kriging model on evaluated points and use it to
predict all offspring. Only the top-k (or highest-uncertainty) candidates
are actually evaluated on the true function.

Three surrogate strategies:
  - 'none': No surrogate (vanilla GA, all offspring evaluated)
  - 'topk': Predict all, re-evaluate top-k by predicted mean
  - 'ei': Expected Improvement infill criterion
"""

import numpy as np
from typing import Optional, Tuple
from src.riemannian_kriging import RiemannianKriging


class SurrogateAssistedGA:
    """Genetic Algorithm with surrogate-assisted evaluation.

    Parameters
    ----------
    objective_fn : callable
        True objective function f(X) -> np.ndarray. Takes (n, d) and returns (n,).
    bounds : np.ndarray of shape (d, 2)
        Lower and upper bounds for each dimension.
    manifold_name : str
    kernel : str
    surrogate_strategy : str
        'none' = vanilla GA
        'topk' = predict all offspring, re-evaluate top k%
        'ei' = expected improvement infill
    pop_size : int
    n_generations : int
    mutation_rate : float
    crossover_rate : float
    elite_ratio : float
    top_k_frac : float, default 0.05
        Fraction of offspring to re-evaluate in 'topk' mode.
    n_initial : int
        Number of initial LHS / random samples for building the first surrogate.
    manifold_kwargs : dict
    random_state : int
    verbose : bool
    """

    def __init__(
        self,
        objective_fn,
        bounds: np.ndarray,
        manifold_name: str = 'sphere',
        kernel: str = 'matern32',
        surrogate_strategy: str = 'topk',
        pop_size: int = 50,
        n_generations: int = 50,
        mutation_rate: float = 0.1,
        crossover_rate: float = 0.8,
        elite_ratio: float = 0.1,
        top_k_frac: float = 0.05,
        n_initial: int = 20,
        manifold_kwargs: Optional[dict] = None,
        random_state: int = 42,
        verbose: bool = True,
    ):
        self.objective_fn = objective_fn
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.manifold_name = manifold_name
        self.kernel = kernel
        self.surrogate_strategy = surrogate_strategy
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elite_ratio = elite_ratio
        self.top_k_frac = top_k_frac
        self.n_initial = n_initial
        self.manifold_kwargs = manifold_kwargs or {}
        self.rng = np.random.default_rng(random_state)
        self.verbose = verbose

        # Logging
        self.history = {
            'gen': [],
            'best_fitness': [],
            'mean_fitness': [],
            'n_evaluations': [],
            'n_surrogate_calls': [],
        }

        # Internal tracking
        self.db_X = []  # All truly-evaluated points
        self.db_y = []  # Their true fitness values
        self.n_total_evaluations = 0
        self.surrogate = None

    def _enforce_bounds(self, X: np.ndarray) -> np.ndarray:
        """Clip population to bounds."""
        return np.clip(X, self.bounds[:, 0], self.bounds[:, 1])

    def _project_to_manifold(self, X: np.ndarray) -> np.ndarray:
        """Project points onto the manifold surface.

        For 'sphere': normalize each point to unit length (S² surface).
        For other manifolds: pass through (Euclidean, SPD handled in _reshape_X).
        """
        if self.manifold_name == 'sphere':
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-15)  # avoid division by zero
            X = X / norms
        return X

    def _initialize_population(self) -> np.ndarray:
        """Latin Hypercube-like initialization on the manifold."""
        d = self.bounds.shape[0]
        pop = self.rng.uniform(0, 1, size=(self.pop_size, d))
        for i in range(d):
            pop[:, i] = self.bounds[i, 0] + pop[:, i] * (
                self.bounds[i, 1] - self.bounds[i, 0]
            )
        return self._project_to_manifold(pop)

    def _evaluate(self, X: np.ndarray) -> np.ndarray:
        """Evaluate objective, log to database, return fitness (minimization)."""
        X = np.asarray(X)
        y = np.asarray(self.objective_fn(X))
        self.db_X.append(X)
        self.db_y.append(y)
        self.n_total_evaluations += len(X)
        return y

    def _select_tournament(self, fitness: np.ndarray, k: int = 2) -> int:
        """Tournament selection: pick k random, return winner index."""
        idx = self.rng.choice(len(fitness), size=k, replace=False)
        return idx[np.argmin(fitness[idx])]

    def _crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Simulated binary crossover (SBX)."""
        d = len(parent1)
        if self.rng.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()

        eta = 20  # distribution index
        child1, child2 = parent1.copy(), parent2.copy()
        for i in range(d):
            if self.rng.random() < 0.5:
                if abs(parent1[i] - parent2[i]) < 1e-12:
                    continue
                u = self.rng.random()
                beta = (2 * u) ** (1 / (eta + 1)) if u <= 0.5 else \
                       (1 / (2 * (1 - u))) ** (1 / (eta + 1))
                child1[i] = 0.5 * ((1 + beta) * parent1[i] + (1 - beta) * parent2[i])
                child2[i] = 0.5 * ((1 - beta) * parent1[i] + (1 + beta) * parent2[i])
        return child1, child2

    def _mutate(self, child: np.ndarray) -> np.ndarray:
        """Polynomial mutation. Returns a point on the manifold."""
        d = len(child)
        mutant = child.copy()
        for i in range(d):
            if self.rng.random() < self.mutation_rate:
                eta = 20
                u = self.rng.random()
                delta = (2 * u) ** (1 / (eta + 1)) - 1 if u < 0.5 else \
                        1 - (2 * (1 - u)) ** (1 / (eta + 1))
                range_i = self.bounds[i, 1] - self.bounds[i, 0]
                mutant[i] += delta * range_i
        return self._enforce_bounds(mutant)

    def run(self) -> Tuple[np.ndarray, float]:
        """Run the surrogate-assisted GA.

        Returns
        -------
        best_X : np.ndarray of shape (d,)
        best_y : float
        """
        d = self.bounds.shape[0]

        # ── Initialization ──
        pop = self._initialize_population()
        fitness = self._evaluate(pop)
        n_elite = max(1, int(self.elite_ratio * self.pop_size))

        for gen in range(self.n_generations):
            # ── Build / update surrogate ──
            if self.surrogate_strategy != 'none' and len(self._X_db()) >= self.n_initial:
                combined_X = np.vstack(self.db_X)
                combined_y = np.concatenate(self.db_y)

                self.surrogate = RiemannianKriging(
                    manifold_name=self.manifold_name,
                    kernel=self.kernel,
                    optimizer='l-bfgs-b',
                    manifold_kwargs=self.manifold_kwargs,
                    random_state=self.rng.integers(0, 2**31),
                )
                self.surrogate.fit(combined_X, combined_y)

            # ── Elitism ──
            elite_idx = np.argsort(fitness)[:n_elite]
            elites = pop[elite_idx].copy()

            # ── Offspring generation ──
            offspring = []
            while len(offspring) < self.pop_size - n_elite:
                p1_idx = self._select_tournament(fitness)
                p2_idx = self._select_tournament(fitness)
                c1, c2 = self._crossover(pop[p1_idx], pop[p2_idx])
                c1 = self._mutate(c1)
                c2 = self._mutate(c2)
                offspring.append(c1)
                if len(offspring) < self.pop_size - n_elite:
                    offspring.append(c2)

            offspring = np.array(offspring[:self.pop_size - n_elite])

            # ── Project all offspring to manifold ──
            offspring = self._project_to_manifold(offspring)

            # ── Surrogate-assisted evaluation ──
            if self.surrogate is not None and self.surrogate_strategy != 'none':
                # Predict all offspring
                pred_mean = self.surrogate.predict(offspring)

                if self.surrogate_strategy == 'topk':
                    # Re-evaluate top k% by predicted mean
                    n_top = max(1, int(self.top_k_frac * len(offspring)))
                    top_idx = np.argsort(pred_mean)[:n_top]
                    true_fitness = np.full(len(offspring), np.nan)
                    true_fitness[top_idx] = self._evaluate(offspring[top_idx])

                    # For un-evaluated offspring, use surrogate prediction
                    mask = np.isnan(true_fitness)
                    if np.any(mask):
                        # Decay surrogate trust over generations
                        pred_mean[mask] += self.surrogate.predict(offspring[mask],
                                                                  return_std=True)[1]
                    true_fitness[mask] = pred_mean[mask]

                    offspring_fitness = true_fitness
                    n_surr = np.sum(mask)

                elif self.surrogate_strategy == 'ei':
                    raise NotImplementedError("EI strategy not yet implemented")
                else:
                    offspring_fitness = pred_mean
                    n_surr = len(offspring)
            else:
                # No surrogate — evaluate all
                offspring_fitness = self._evaluate(offspring)
                n_surr = 0

            # ── Merge elite + offspring ──
            pop = np.vstack([elites, offspring])
            fitness = np.concatenate([fitness[elite_idx], offspring_fitness])

            # ── Logging ──
            best_idx = np.argmin(fitness)
            self.history['gen'].append(gen)
            self.history['best_fitness'].append(fitness[best_idx])
            self.history['mean_fitness'].append(np.mean(fitness))
            self.history['n_evaluations'].append(self.n_total_evaluations)
            self.history['n_surrogate_calls'].append(n_surr)

            if self.verbose and (gen % 10 == 0 or gen == self.n_generations - 1):
                print(
                    f"Gen {gen:3d} | Best={fitness[best_idx]:.6f} | "
                    f"Mean={np.mean(fitness):.6f} | "
                    f"Evals={self.n_total_evaluations:4d} | "
                    f"Surrogate={n_surr:4d}"
                )

        best_idx = np.argmin(fitness)
        return pop[best_idx], fitness[best_idx]

    def _X_db(self):
        return np.vstack(self.db_X) if self.db_X else np.array([])


# ─── Benchmarking utility ───────────────────────────────────────────────
def run_ga_comparison(
    objective_fn,
    bounds: np.ndarray,
    manifold_name: str = 'sphere',
    manifold_kwargs: Optional[dict] = None,
    strategies: list = None,
    n_trials: int = 10,
    pop_size: int = 50,
    n_generations: int = 50,
    n_initial: int = 20,
    random_state: int = 42,
) -> dict:
    """Run multiple GA strategies and compare.

    Returns dict with keys per strategy, each containing:
      - best_fitness: array of shape (n_trials,)
      - n_evaluations: array of shape (n_trials,)
      - convergence: list of arrays (history per trial)
    """
    if strategies is None:
        strategies = ['none', 'topk']

    results = {s: {'best_fitness': [], 'n_evaluations': [], 'convergence': []}
               for s in strategies}

    for strategy in strategies:
        print(f"\n{'='*50}")
        print(f"Strategy: {strategy}")
        print(f"{'='*50}")

        for trial in range(n_trials):
            seed = random_state + trial * 100
            ga = SurrogateAssistedGA(
                objective_fn=objective_fn,
                bounds=bounds,
                manifold_name=manifold_name,
                manifold_kwargs=manifold_kwargs,
                surrogate_strategy=strategy,
                pop_size=pop_size,
                n_generations=n_generations,
                n_initial=n_initial,
                random_state=seed,
                verbose=(trial == 0),  # only verbose for first trial
            )
            best_X, best_y = ga.run()
            results[strategy]['best_fitness'].append(best_y)
            results[strategy]['n_evaluations'].append(ga.n_total_evaluations)
            results[strategy]['convergence'].append(ga.history['best_fitness'])

    for s in strategies:
        results[s]['best_fitness'] = np.array(results[s]['best_fitness'])
        results[s]['n_evaluations'] = np.array(results[s]['n_evaluations'])

    return results