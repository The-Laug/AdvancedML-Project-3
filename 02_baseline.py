"""
Phase 3: Erdős-Rényi Baseline — generate samples, evaluate, visualize.

ALL NEW (top-level script). Assembles NEW components (baseline, metrics, plotting)
with REUSED data loading.
"""

# %% Imports
import torch
import random
import numpy as np

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from src.data import load_mutag, get_empirical_stats
from src.baseline import ErdosRenyiBaseline
from src.metrics import full_evaluation, compute_graph_statistics
from src.plotting import plot_histogram_grid, draw_sample_graphs

# %% Reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# %% Load data
train_data, val_data, test_data, meta = load_mutag()
stats = get_empirical_stats(train_data)
print(f"Training set: {len(train_data)} graphs, max_nodes={meta['max_nodes']}")

# %% Build and sample from baseline
er = ErdosRenyiBaseline(train_data)
er_samples = er.sample_batch(1000)
print(f"Generated {len(er_samples)} ER samples")
print(f"Sample sizes: {[A.shape[0] for A in er_samples[:10]]}...")

# %% Evaluate
er_results = full_evaluation(er_samples, stats['train_adjs'], model_name='ER Baseline')

# %% Compute empirical stats for comparison
emp_stats = compute_graph_statistics(stats['train_adjs'])
er_stats = compute_graph_statistics(er_samples)

# %% Visualize — 3×3 histogram grid (ER vs Empirical)
plot_histogram_grid(
    {'Baseline (ER)': er_stats, 'Empirical': emp_stats},
    save_path='figures/er_vs_empirical_histograms.pdf'
)

# %% Draw sample graphs
draw_sample_graphs(er_samples[:9], title='ER Baseline Samples',
                   save_path='figures/er_samples.pdf')

# %% Connectivity check
import networkx as nx
connected = sum(1 for A in er_samples if nx.is_connected(nx.from_numpy_array(A)))
print(f"\nER connectivity: {connected}/{len(er_samples)} = {100*connected/len(er_samples):.1f}%")

# %% Save stats for later comparison
torch.save({
    'er_results': er_results,
    'er_stats': er_stats,
    'emp_stats': emp_stats,
}, 'models/er_stats.pt')
print("Saved ER stats to models/er_stats.pt")

# %% Summary
print(f"\n{'='*50}")
print(f"  ER Baseline Summary")
print(f"{'='*50}")
print(f"  Novel:        {er_results['novel']:.1f}%")
print(f"  Unique:       {er_results['unique']:.1f}%")
print(f"  Novel+Unique: {er_results['novel_and_unique']:.1f}%")
print(f"  Mean degree:  {er_results['mean_degree']:.2f}  (empirical: 2.21)")
print(f"  Max degree:   {er_results['max_degree']}  (empirical: 4)")
print(f"  Mean cluster: {er_results['mean_clustering']:.4f}  (empirical: 0.0)")
print(f"  Mean central: {er_results['mean_centrality']:.4f}  (empirical: 0.24)")
print(f"  Connected:    {100*connected/len(er_samples):.1f}%  (empirical: 100%)")
print(f"{'='*50}")
