"""
Data loading and preprocessing utilities for MUTAG graph generation.

Provenance:
- load_mutag():          REUSED from gnn_graph_classification.py (lines 18–30)
- prepare_batch_dense(): REUSED from graph_convolution.py (lines 36–46)
- get_dense_adjacency(): NEW
- get_empirical_stats(): NEW
"""

import torch
import numpy as np
from torch_geometric.datasets import TUDataset
from torch_geometric.utils import to_dense_adj, to_dense_batch
from torch.utils.data import random_split
from torch_geometric.loader import DataLoader


# ─── REUSED from gnn_graph_classification.py (lines 18–30) ───
# Wraps the existing loading pattern into a reusable function.
def load_mutag(root='./MUTAG/', split_seed=0):
    """Load MUTAG and return train/val/test datasets + metadata.

    Returns:
        train_dataset, val_dataset, test_dataset, metadata dict
    """
    dataset = TUDataset(root=root, name='MUTAG')
    node_feature_dim = dataset[0].x.shape[1]  # 7

    rng = torch.Generator().manual_seed(split_seed)
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, (100, 44, 44), generator=rng
    )

    # Compute max_nodes across the full dataset
    max_nodes = max(dataset[i].num_nodes for i in range(len(dataset)))

    metadata = {
        'node_feature_dim': node_feature_dim,
        'max_nodes': max_nodes,
        'num_train': len(train_dataset),
        'num_val': len(val_dataset),
        'num_test': len(test_dataset),
    }
    return train_dataset, val_dataset, test_dataset, metadata


# ─── NEW ───
def get_dense_adjacency(data):
    """Convert a single PyG Data object to a dense adjacency matrix (numpy).

    Args:
        data: PyG Data object with edge_index and num_nodes.

    Returns:
        A: numpy array of shape (num_nodes, num_nodes), binary symmetric adjacency.
        num_nodes: int, number of nodes in the graph.
    """
    A = to_dense_adj(data.edge_index, max_num_nodes=data.num_nodes)
    A = A.squeeze(0)  # (num_nodes, num_nodes)
    return A.numpy(), data.num_nodes


# ─── NEW ───
def get_empirical_stats(dataset):
    """Compute empirical distributions from a dataset.

    Args:
        dataset: iterable of PyG Data objects (e.g. a Subset from random_split).

    Returns:
        dict with keys:
            'node_counts': list of ints (one per graph)
            'density_by_N': dict mapping N -> list of densities
            'max_nodes': int
            'train_adjs': list of numpy adjacency matrices (trimmed to actual size)
    """
    node_counts = []
    density_by_N = {}
    train_adjs = []
    max_nodes = 0

    for data in dataset:
        N = data.num_nodes
        node_counts.append(N)
        max_nodes = max(max_nodes, N)

        A_np, _ = get_dense_adjacency(data)
        train_adjs.append(A_np)

        # Density: 2*E / (N*(N-1)) for undirected graphs
        num_edges = A_np.sum() / 2  # each edge counted twice in adjacency
        density = (2 * num_edges) / (N * (N - 1)) if N > 1 else 0.0

        if N not in density_by_N:
            density_by_N[N] = []
        density_by_N[N].append(density)

    return {
        'node_counts': node_counts,
        'density_by_N': density_by_N,
        'max_nodes': max_nodes,
        'train_adjs': train_adjs,
    }


# ─── REUSED from graph_convolution.py (lines 36–46) ───
# Wraps the existing to_dense_adj / to_dense_batch pattern.
def prepare_batch_dense(data_batch):
    """Convert a PyG batch to dense adjacency matrices + node features + masks.

    Args:
        data_batch: a PyG Batch object (from DataLoader).

    Returns:
        A: tensor (B, N_max, N_max) dense adjacency matrices
        X: tensor (B, N_max, F) dense node features
        num_nodes: tensor (B,) number of real nodes per graph
        mask: tensor (B, N_max) boolean mask (True for real nodes)
    """
    A = to_dense_adj(data_batch.edge_index, data_batch.batch)  # (B, N_max, N_max)
    X, mask = to_dense_batch(data_batch.x, data_batch.batch)   # (B, N_max, F), (B, N_max)

    # Compute per-graph node counts from the mask
    num_nodes = mask.sum(dim=1)  # (B,)

    return A, X, num_nodes, mask


def get_data_loaders(train_dataset, val_dataset, test_dataset, batch_size=100):
    """Create DataLoaders for train/val/test splits.

    Args:
        train_dataset, val_dataset, test_dataset: PyG dataset splits.
        batch_size: int, batch size (default 100 = full training set).

    Returns:
        train_loader, val_loader, test_loader
    """
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=len(val_dataset))
    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset))
    return train_loader, val_loader, test_loader


# %% ── Verification (run interactively, not on import) ──
if __name__ == '__main__':
    print("=== Phase 1 Verification: src/data.py ===\n")

    # 1. Load dataset
    train, val, test, meta = load_mutag()
    print(f"Split sizes: train={len(train)}, val={len(val)}, test={len(test)}")
    assert len(train) == 100, f"Expected 100 train, got {len(train)}"
    assert len(val) == 44, f"Expected 44 val, got {len(val)}"
    assert len(test) == 44, f"Expected 44 test, got {len(test)}"
    print(f"  ✓ Split sizes correct")

    print(f"Max nodes: {meta['max_nodes']}")
    assert meta['max_nodes'] == 28, f"Expected max_nodes=28, got {meta['max_nodes']}"
    print(f"  ✓ max_nodes correct")

    # 2. Test get_dense_adjacency on a few graphs
    for i in range(5):
        data = train[i]
        A, N = get_dense_adjacency(data)
        assert A.shape == (N, N), f"Shape mismatch: {A.shape} vs ({N}, {N})"
        assert np.allclose(A, A.T), "Adjacency not symmetric!"
        assert A.diagonal().sum() == 0, "Non-zero diagonal!"
        expected_edges = data.edge_index.shape[1] // 2
        actual_edges = int(A.sum() / 2)
        assert actual_edges == expected_edges, \
            f"Edge count mismatch: {actual_edges} vs {expected_edges}"
    print(f"  ✓ get_dense_adjacency: symmetric, binary, zero-diagonal, correct edge count")

    # 3. Test get_empirical_stats
    stats = get_empirical_stats(train)
    print(f"Node count range: {min(stats['node_counts'])} - {max(stats['node_counts'])}")
    print(f"Unique N values: {sorted(stats['density_by_N'].keys())}")
    print(f"Number of train adjacency matrices: {len(stats['train_adjs'])}")
    mean_density = np.mean([d for ds in stats['density_by_N'].values() for d in ds])
    print(f"Mean density: {mean_density:.4f}")
    assert len(stats['train_adjs']) == 100
    print(f"  ✓ get_empirical_stats correct")

    # 4. Test prepare_batch_dense
    loader = DataLoader(train, batch_size=10)
    batch = next(iter(loader))
    A, X, num_nodes, mask = prepare_batch_dense(batch)
    B = 10
    N_max = A.shape[1]
    print(f"Batch shapes: A={A.shape}, X={X.shape}, num_nodes={num_nodes.shape}, mask={mask.shape}")
    assert A.shape[0] == B
    assert A.shape[1] == A.shape[2]  # square
    assert X.shape[0] == B
    assert X.shape[1] == N_max
    assert num_nodes.shape == (B,)
    assert mask.shape == (B, N_max)
    # Check symmetry and zero diagonal for each graph in batch
    for b in range(B):
        assert torch.allclose(A[b], A[b].T), f"Batch graph {b} not symmetric"
        assert A[b].diagonal().sum() == 0, f"Batch graph {b} has non-zero diagonal"
    print(f"  ✓ prepare_batch_dense: correct shapes, symmetric, zero-diagonal")

    # 5. Spot-check num_nodes matches
    for b in range(B):
        N_actual = num_nodes[b].item()
        # The non-zero region of A should be within [:N, :N]
        assert A[b, N_actual:, :].sum() == 0, "Edges outside valid region"
        assert A[b, :, N_actual:].sum() == 0, "Edges outside valid region"
    print(f"  ✓ num_nodes correctly tracks valid region")

    print("\n=== All Phase 1 data.py checks passed! ===")
