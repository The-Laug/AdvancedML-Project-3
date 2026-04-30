"""
Final Evaluation Pipeline.

Loads the Flow VAE checkpoint, generates fresh samples from ER baseline
and Flow VAE, runs the full evaluation suite, and produces the definitive
comparison figures and tables for the report.
"""

# %% Imports
import torch
import numpy as np
import random
import networkx as nx

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from src.data import load_mutag, prepare_batch_dense, get_empirical_stats, get_data_loaders
from src.encoder import GNNEncoder
from src.decoder import MLPDecoder
from src.prior import FlowPrior
from src.vae import GraphVAE
from src.baseline import ErdosRenyiBaseline
from src.metrics import full_evaluation, compute_graph_statistics
from src.plotting import plot_histogram_grid, draw_sample_graphs

# %% Reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# %% Load data
train_data, val_data, test_data, meta = load_mutag()
train_stats = get_empirical_stats(train_data)
N_max = meta['max_nodes']

print(f"Dataset: {len(train_data)} train, {len(val_data)} val, {len(test_data)} test")
print(f"N_max = {N_max}, node_feature_dim = {meta['node_feature_dim']}")

# %% ── Helper: rebuild Flow VAE from checkpoint ──
def load_flow_vae(checkpoint_path):
    saved = torch.load(checkpoint_path, weights_only=False)
    config = saved['config']

    encoder = GNNEncoder(
        meta['node_feature_dim'], config['state_dim'], config['num_rounds'],
        config['latent_dim'], dropout_rate=config.get('dropout', 0.1),
        readout=config.get('readout', 'sum')
    )
    decoder = MLPDecoder(config['latent_dim'], config['hidden_dim'], N_max)
    prior = FlowPrior(
        config['latent_dim'],
        num_transformations=config.get('flow_transformations', 4),
        hidden_dim=config.get('flow_hidden_dim', 64)
    )

    model = GraphVAE(encoder, decoder, prior, N_max)
    model.load_state_dict(saved['model_state'])
    model.eval()
    return model, config

# %% ── 1. Load models ──
print("\n" + "="*60)
print("  Loading models...")
print("="*60)

er = ErdosRenyiBaseline(train_data)
print("  ✓ ER Baseline built from training data")

vae_flow, config_f = load_flow_vae('models/vae_flow_16d.pt')
print(f"  ✓ VAE (Flow) loaded — latent_dim={config_f['latent_dim']}, "
      f"flow_transforms={config_f.get('flow_transformations', 4)}")

# %% ── 2. Generate fresh samples (1000 per model) ──
N_SAMPLES = 1000
print(f"\nGenerating {N_SAMPLES} samples per model...")

er_samples = er.sample_batch(N_SAMPLES)
print(f"  ER Baseline: {len(er_samples)} samples")

flow_samples = vae_flow.sample(N_SAMPLES, node_counts=train_stats['node_counts'])
print(f"  VAE (Flow): {len(flow_samples)} samples")

# %% ── 3. Full evaluation ──
print("\n" + "="*60)
print("  Running full evaluation...")
print("="*60)

all_results = {}
for name, samples in [('Baseline (ER)', er_samples),
                       ('VAE (Flow)', flow_samples)]:
    all_results[name] = full_evaluation(samples, train_stats['train_adjs'], model_name=name)

# %% ── 4. Connectivity analysis ──
print("\n" + "="*60)
print("  Connectivity Analysis")
print("="*60)

for name, samples in [('Baseline (ER)', er_samples),
                       ('VAE (Flow)', flow_samples)]:
    connected = sum(1 for A in samples if A.sum() > 0 and nx.is_connected(nx.from_numpy_array(A)))
    pct = 100 * connected / len(samples)
    all_results[name]['connected_pct'] = pct
    print(f"  {name:20s}: {connected}/{len(samples)} connected ({pct:.1f}%)")

emp_connected = sum(1 for A in train_stats['train_adjs']
                    if nx.is_connected(nx.from_numpy_array(A)))
print(f"  {'Empirical':20s}: {emp_connected}/{len(train_stats['train_adjs'])} "
      f"connected ({100*emp_connected/len(train_stats['train_adjs']):.1f}%)")

# %% ── 5. Print comparison table ──
print("\n" + "="*60)
print("  FINAL COMPARISON TABLE")
print("="*60)

emp_stats = compute_graph_statistics(train_stats['train_adjs'])
emp_mean_deg = np.mean(emp_stats['degree'])
emp_std_deg = np.std(emp_stats['degree'])
emp_max_deg = max(emp_stats['degree'])
emp_mean_clust = np.mean(emp_stats['clustering'])
emp_mean_cent = np.mean(emp_stats['centrality'])

print(f"\n{'Metric':<25s} {'Empirical':>10s} {'ER':>10s} {'Flow':>10s}")
print("-" * 55)

rows = [
    ('Novel %',      '',
     f"{all_results['Baseline (ER)']['novel']:.1f}",
     f"{all_results['VAE (Flow)']['novel']:.1f}"),
    ('Unique %',     '',
     f"{all_results['Baseline (ER)']['unique']:.1f}",
     f"{all_results['VAE (Flow)']['unique']:.1f}"),
    ('Novel+Unique %', '',
     f"{all_results['Baseline (ER)']['novel_and_unique']:.1f}",
     f"{all_results['VAE (Flow)']['novel_and_unique']:.1f}"),
    ('Mean degree',  f"{emp_mean_deg:.2f}",
     f"{all_results['Baseline (ER)']['mean_degree']:.2f}",
     f"{all_results['VAE (Flow)']['mean_degree']:.2f}"),
    ('Std degree',   f"{emp_std_deg:.2f}",
     f"{all_results['Baseline (ER)']['std_degree']:.2f}",
     f"{all_results['VAE (Flow)']['std_degree']:.2f}"),
    ('Max degree',   f"{emp_max_deg}",
     f"{all_results['Baseline (ER)']['max_degree']}",
     f"{all_results['VAE (Flow)']['max_degree']}"),
    ('Mean clustering', f"{emp_mean_clust:.4f}",
     f"{all_results['Baseline (ER)']['mean_clustering']:.4f}",
     f"{all_results['VAE (Flow)']['mean_clustering']:.4f}"),
    ('Mean centrality', f"{emp_mean_cent:.4f}",
     f"{all_results['Baseline (ER)']['mean_centrality']:.4f}",
     f"{all_results['VAE (Flow)']['mean_centrality']:.4f}"),
    ('Connected %',  f"{100*emp_connected/len(train_stats['train_adjs']):.1f}",
     f"{all_results['Baseline (ER)']['connected_pct']:.1f}",
     f"{all_results['VAE (Flow)']['connected_pct']:.1f}"),
]

for label, emp, er_v, flow in rows:
    print(f"  {label:<25s} {emp:>10s} {er_v:>10s} {flow:>10s}")

print("="*60)

# %% ── 6. Compute graph statistics for histogram grid ──
er_graph_stats = compute_graph_statistics(er_samples)
flow_graph_stats = compute_graph_statistics(flow_samples)

# %% ── 7. 3×3 histogram grid (Empirical, ER, Flow) ──
stats_dict = {
    'Empirical': emp_stats,
    'Baseline (ER)': er_graph_stats,
    'VAE (Flow)': flow_graph_stats,
}

plot_histogram_grid(stats_dict, save_path='figures/histogram_grid.pdf')
print("\n  ✓ Saved figures/histogram_grid.pdf")

# %% ── 8. Draw sample graphs ──
draw_sample_graphs(train_stats['train_adjs'][:9], title='Real MUTAG Graphs',
                   save_path='figures/real_samples.pdf')
print("  ✓ Saved figures/real_samples.pdf")

draw_sample_graphs(er_samples[:9], title='Baseline (ER) Samples',
                   save_path='figures/er_samples.pdf')
print("  ✓ Saved figures/er_samples.pdf")

draw_sample_graphs(flow_samples[:9], title='VAE (Flow) Samples',
                   save_path='figures/vae_flow_samples.pdf')
print("  ✓ Saved figures/vae_flow_samples.pdf")

# %% ── 9. Degree distribution overlay ──
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 5))

max_deg = max(max(emp_stats['degree']), max(er_graph_stats['degree']),
              max(flow_graph_stats['degree']))
bins = np.arange(-0.5, max_deg + 1.5, 1)

ax.hist(emp_stats['degree'], bins=bins, alpha=0.4, label='Empirical',
        color='black', edgecolor='black', linewidth=0.8, density=True)
ax.hist(er_graph_stats['degree'], bins=bins, alpha=0.3, label='ER Baseline',
        color='#E07B54', edgecolor='#E07B54', linewidth=0.8, density=True)
ax.hist(flow_graph_stats['degree'], bins=bins, alpha=0.3, label='VAE (Flow)',
        color='#7CB87C', edgecolor='#7CB87C', linewidth=0.8, density=True)

ax.set_xlabel('Node Degree', fontsize=12)
ax.set_ylabel('Density', fontsize=12)
ax.set_title('Degree Distribution Comparison', fontsize=13)
ax.legend(fontsize=10)
ax.set_xlim(-0.5, max_deg + 0.5)

fig.tight_layout()
fig.savefig('figures/degree_comparison.pdf', bbox_inches='tight')
fig.savefig('figures/degree_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✓ Saved figures/degree_comparison.pdf")

# %% ── 10. Save results ──
final_results = {
    'all_results': all_results,
    'emp_stats': emp_stats,
    'er_stats': er_graph_stats,
    'flow_stats': flow_graph_stats,
    'config_flow': config_f,
}
torch.save(final_results, 'models/final_evaluation.pt')
print("  ✓ Saved models/final_evaluation.pt")

# %% ── 11. Summary ──
print("\n" + "="*60)
print("  EVALUATION COMPLETE")
print("="*60)
print(f"""
  Models: ER Baseline, Flow VAE
  Samples per model: {N_SAMPLES}

  Best degree match:     VAE (Flow) — mean {all_results['VAE (Flow)']['mean_degree']:.2f} vs empirical {emp_mean_deg:.2f}
  Best clustering match: VAE (Flow) — mean {all_results['VAE (Flow)']['mean_clustering']:.4f} vs empirical {emp_mean_clust:.4f}
  Best centrality match: VAE (Flow) — mean {all_results['VAE (Flow)']['mean_centrality']:.4f} vs empirical {emp_mean_cent:.4f}

  Figures saved:
    figures/histogram_grid.pdf       — 3×3 histogram grid
    figures/real_samples.pdf         — real MUTAG graphs
    figures/er_samples.pdf           — ER baseline samples
    figures/vae_flow_samples.pdf     — Flow prior samples
    figures/degree_comparison.pdf    — degree distribution overlay
""")
print("="*60)
