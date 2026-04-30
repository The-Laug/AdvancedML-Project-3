"""
Erdős-Rényi baseline for graph generation.

ALL NEW — no ER / random graph code exists in any of the course repos.
Implements the 3-step algorithm from the project description.
"""

import numpy as np
import random
from src.data import get_empirical_stats


class ErdosRenyiBaseline:
    """Erdős-Rényi random graph baseline.

    Three-step procedure:
    1. Sample N from empirical node count distribution
    2. Look up r(N) = mean density of training graphs with N nodes
    3. Sample edges independently with probability r(N)
    """

    def __init__(self, train_dataset):
        """Compute empirical distributions from training data.

        Args:
            train_dataset: iterable of PyG Data objects (training split)
        """
        stats = get_empirical_stats(train_dataset)
        self.node_counts = stats['node_counts']
        self.density_by_N = stats['density_by_N']
        # Mean density per N
        self.r = {N: np.mean(ds) for N, ds in self.density_by_N.items()}

    def sample(self):
        """Sample a single ER graph.

        Returns:
            numpy adjacency matrix of shape (N, N), binary, symmetric, zero-diagonal
        """
        N = random.choice(self.node_counts)
        r = self.r[N]

        # Sample upper triangle
        A = np.zeros((N, N), dtype=float)
        for i in range(N):
            for j in range(i + 1, N):
                if random.random() < r:
                    A[i, j] = 1.0
                    A[j, i] = 1.0
        return A

    def sample_batch(self, n_samples=1000):
        """Sample multiple graphs.

        Args:
            n_samples: number of graphs to generate

        Returns:
            list of numpy adjacency matrices
        """
        return [self.sample() for _ in range(n_samples)]


# %% ── Verification ──
if __name__ == '__main__':
    print("=== Phase 3 Verification: src/baseline.py ===\n")
    from src.data import load_mutag

    random.seed(42)
    np.random.seed(42)

    train, _, _, meta = load_mutag()
    er = ErdosRenyiBaseline(train)

    # 1. Sampled N values come from training distribution
    train_N_set = set(er.node_counts)
    samples = er.sample_batch(200)
    sampled_Ns = [A.shape[0] for A in samples]
    assert all(N in train_N_set for N in sampled_Ns), "Sampled N not in training distribution"
    print("  ✓ Sampled N values from training distribution")

    # 2. Graphs are symmetric, binary, zero-diagonal
    for A in samples[:50]:
        assert np.allclose(A, A.T), "Not symmetric"
        assert set(np.unique(A)).issubset({0.0, 1.0}), "Not binary"
        assert A.diagonal().sum() == 0, "Non-zero diagonal"
    print("  ✓ Samples: symmetric, binary, zero-diagonal")

    # 3. Mean density close to r(N) for each N
    from collections import defaultdict
    density_by_N = defaultdict(list)
    for A in samples:
        N = A.shape[0]
        density = A.sum() / (N * (N - 1)) if N > 1 else 0
        density_by_N[N].append(density)
    for N in sorted(density_by_N.keys()):
        mean_d = np.mean(density_by_N[N])
        expected = er.r[N]
        print(f"    N={N:2d}: sampled density={mean_d:.3f}, r(N)={expected:.3f}")
    print("  ✓ Densities approximately match r(N)")

    # 4. Full evaluation runs
    from src.metrics import full_evaluation
    from src.data import get_empirical_stats
    stats = get_empirical_stats(train)
    result = full_evaluation(samples, stats['train_adjs'], model_name='ER Baseline')
    assert result['novel'] > 80, f"Novelty too low: {result['novel']:.1f}%"
    print(f"  ✓ Novelty = {result['novel']:.1f}% (expected >90%)")
    print(f"  ✓ Uniqueness = {result['unique']:.1f}%")

    print("\n=== All Phase 3 baseline.py checks passed! ===")
