"""
Evaluation metrics for graph generation.

ALL NEW — no existing evaluation code in the course repos.
Uses NetworkX for WL hashing and graph statistics.
"""

import numpy as np
import networkx as nx
from collections import Counter


def compute_wl_hash(A):
    """WL hash for a single adjacency matrix (numpy array)."""
    G = nx.from_numpy_array(A)
    return nx.weisfeiler_lehman_graph_hash(G)


def compute_novelty_uniqueness(generated_adjs, train_adjs):
    """Compute novelty and uniqueness of generated graphs.

    Args:
        generated_adjs: list of numpy adjacency matrices (generated)
        train_adjs: list of numpy adjacency matrices (training set)

    Returns:
        dict with 'novel', 'unique', 'novel_and_unique' percentages
    """
    gen_hashes = [compute_wl_hash(A) for A in generated_adjs]
    train_hashes = set(compute_wl_hash(A) for A in train_adjs)

    # Novelty: not isomorphic to any training graph
    novel = [h not in train_hashes for h in gen_hashes]

    # Uniqueness: appears only once among generated graphs
    hash_counts = Counter(gen_hashes)
    unique = [hash_counts[h] == 1 for h in gen_hashes]

    # Both novel and unique
    novel_and_unique = [n and u for n, u in zip(novel, unique)]

    S = len(generated_adjs)
    return {
        'novel': 100.0 * sum(novel) / S,
        'unique': 100.0 * sum(unique) / S,
        'novel_and_unique': 100.0 * sum(novel_and_unique) / S,
    }


def compute_graph_statistics(adjacency_matrices):
    """Compute pooled node-level statistics across all graphs.

    For each graph, computes degree, clustering coefficient, and
    eigenvector centrality for every node. Pools all values into
    single lists for histogram comparison.

    Args:
        adjacency_matrices: list of numpy adjacency matrices

    Returns:
        dict with 'degree', 'clustering', 'centrality' lists
    """
    degrees = []
    clusterings = []
    centralities = []

    for A in adjacency_matrices:
        G = nx.from_numpy_array(A)

        # Skip empty/isolated graphs
        if G.number_of_nodes() == 0:
            continue

        # Degree
        degrees.extend([d for _, d in G.degree()])

        # Clustering coefficient
        clusterings.extend(nx.clustering(G).values())

        # Eigenvector centrality — needs connected graph
        # For disconnected graphs, compute per-component and normalize
        if G.number_of_edges() == 0:
            centralities.extend([0.0] * G.number_of_nodes())
        elif nx.is_connected(G):
            try:
                c = nx.eigenvector_centrality(G, max_iter=1000)
                centralities.extend(c.values())
            except nx.PowerIterationFailedConvergence:
                centralities.extend([1.0 / G.number_of_nodes()] * G.number_of_nodes())
        else:
            # Per-component eigenvector centrality
            node_centrality = {}
            for comp in nx.connected_components(G):
                subG = G.subgraph(comp)
                if subG.number_of_edges() == 0:
                    for n in comp:
                        node_centrality[n] = 0.0
                else:
                    try:
                        c = nx.eigenvector_centrality(subG, max_iter=1000)
                        node_centrality.update(c)
                    except nx.PowerIterationFailedConvergence:
                        for n in comp:
                            node_centrality[n] = 1.0 / len(comp)
            centralities.extend(node_centrality[n] for n in range(G.number_of_nodes()))

    return {
        'degree': degrees,
        'clustering': clusterings,
        'centrality': centralities,
    }


def full_evaluation(generated_adjs, train_adjs, model_name='Model'):
    """Run all metrics and return a complete results dict.

    Args:
        generated_adjs: list of numpy adjacency matrices (generated)
        train_adjs: list of numpy adjacency matrices (training set)
        model_name: string label for printing

    Returns:
        dict with novelty/uniqueness metrics and graph statistics
    """
    nov_uniq = compute_novelty_uniqueness(generated_adjs, train_adjs)
    stats = compute_graph_statistics(generated_adjs)

    results = {
        'model_name': model_name,
        **nov_uniq,
        'stats': stats,
        'mean_degree': np.mean(stats['degree']) if stats['degree'] else 0,
        'std_degree': np.std(stats['degree']) if stats['degree'] else 0,
        'max_degree': max(stats['degree']) if stats['degree'] else 0,
        'mean_clustering': np.mean(stats['clustering']) if stats['clustering'] else 0,
        'mean_centrality': np.mean(stats['centrality']) if stats['centrality'] else 0,
        'std_centrality': np.std(stats['centrality']) if stats['centrality'] else 0,
    }

    print(f"\n{'='*50}")
    print(f"  {model_name} Evaluation")
    print(f"{'='*50}")
    print(f"  Novel:          {results['novel']:.1f}%")
    print(f"  Unique:         {results['unique']:.1f}%")
    print(f"  Novel+Unique:   {results['novel_and_unique']:.1f}%")
    print(f"  Mean degree:    {results['mean_degree']:.2f}")
    print(f"  Max degree:     {results['max_degree']}")
    print(f"  Mean clustering:{results['mean_clustering']:.4f}")
    print(f"  Mean centrality:{results['mean_centrality']:.4f}")
    print(f"{'='*50}\n")

    return results


# %% ── Verification ──
if __name__ == '__main__':
    print("=== Phase 2 Verification: src/metrics.py ===\n")

    # 1. WL hash: identical graphs match
    A1 = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)  # triangle
    A1_copy = A1.copy()
    assert compute_wl_hash(A1) == compute_wl_hash(A1_copy), "Identical graphs should hash equal"
    print("  ✓ WL hash: identical graphs match")

    # 2. WL hash: different graphs differ
    A2 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)  # path
    assert compute_wl_hash(A1) != compute_wl_hash(A2), "Different graphs should hash differently"
    print("  ✓ WL hash: different graphs differ")

    # 3. Self-evaluation: novelty = 0%
    train = [A1, A2]
    result = compute_novelty_uniqueness(train, train)
    assert result['novel'] == 0.0, f"Self-novelty should be 0%, got {result['novel']}"
    print("  ✓ Self-evaluation: novelty = 0%")

    # 4. Duplicates: uniqueness
    dups = [A1.copy() for _ in range(10)]
    result = compute_novelty_uniqueness(dups, [A2])
    assert result['unique'] == 0.0, f"All-duplicate uniqueness should be 0%, got {result['unique']}"
    print("  ✓ Duplicate detection: uniqueness = 0%")

    # 5. All distinct: uniqueness = 100%
    distinct = [
        np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float),  # triangle
        np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float),  # path
        np.zeros((3, 3)),  # empty
    ]
    result = compute_novelty_uniqueness(distinct, [])  # empty train set
    assert result['unique'] == 100.0, f"All-distinct uniqueness should be 100%, got {result['unique']}"
    print("  ✓ All-distinct: uniqueness = 100%")

    # 6. Graph stats on triangle: degree=2, clustering=1, centrality≈0.577
    stats = compute_graph_statistics([A1])
    assert stats['degree'] == [2, 2, 2], f"Triangle degrees should be [2,2,2], got {stats['degree']}"
    assert all(c == 1.0 for c in stats['clustering']), f"Triangle clustering should be [1,1,1]"
    assert all(abs(c - 0.5773) < 0.01 for c in stats['centrality']), \
        f"Triangle centrality ≈ 0.577, got {stats['centrality']}"
    print("  ✓ Graph stats on triangle: degree=2, clustering=1, centrality≈0.577")

    # 7. Disconnected graph handling
    A_disconn = np.array([
        [0, 1, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
    ], dtype=float)
    stats = compute_graph_statistics([A_disconn])
    assert len(stats['degree']) == 4
    assert len(stats['centrality']) == 4
    print("  ✓ Disconnected graph: no crash, correct lengths")

    # 8. full_evaluation runs end-to-end
    result = full_evaluation([A1, A2], [A1], model_name='Test')
    assert 'novel' in result and 'stats' in result
    print("  ✓ full_evaluation runs end-to-end")

    print("\n=== All Phase 2 metrics.py checks passed! ===")
