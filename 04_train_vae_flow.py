"""
Phase 5: Train Graph VAE with Flow Prior.

Same architecture as 03_train_vae.py, but replaces GaussianPrior with FlowPrior.
This is the one-line swap enabled by the modular design.
"""

# %% Imports
import torch
import numpy as np
import random

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from src.data import load_mutag, prepare_batch_dense, get_empirical_stats, get_data_loaders
from src.encoder import GNNEncoder
from src.decoder import MLPDecoder
from src.prior import FlowPrior
from src.vae import GraphVAE
from src.metrics import full_evaluation, compute_graph_statistics
from src.plotting import plot_training_curves, plot_histogram_grid, draw_sample_graphs

# %% Configuration — same as Gaussian, plus flow params
config = {
    'latent_dim': 16,
    'state_dim': 64,
    'num_rounds': 4,
    'hidden_dim': 256,
    'lr': 1e-3,
    'epochs': 300,
    'beta_warmup': 100,
    'beta_target': 0.5,
    'dropout': 0.1,
    'readout': 'sum',
    'pos_weight': 1.0,
    'seed': 42,
    # Flow-specific
    'flow_transformations': 4,
    'flow_hidden_dim': 64,
}

# %% Reproducibility
torch.manual_seed(config['seed'])
np.random.seed(config['seed'])
random.seed(config['seed'])

# %% Load data
train_data, val_data, test_data, meta = load_mutag()
train_stats = get_empirical_stats(train_data)
N_max = meta['max_nodes']

train_loader, val_loader, test_loader = get_data_loaders(
    train_data, val_data, test_data, batch_size=100
)

print(f"N_max = {N_max}, node_feature_dim = {meta['node_feature_dim']}")
print(f"Config: {config}")

# %% Build model — THE ONE-LINE SWAP
encoder = GNNEncoder(
    meta['node_feature_dim'], config['state_dim'], config['num_rounds'],
    config['latent_dim'], dropout_rate=config['dropout'], readout=config['readout']
)
decoder = MLPDecoder(config['latent_dim'], config['hidden_dim'], N_max)

# Flow prior instead of GaussianPrior
prior = FlowPrior(
    config['latent_dim'],
    num_transformations=config['flow_transformations'],
    hidden_dim=config['flow_hidden_dim']
)

model = GraphVAE(encoder, decoder, prior, N_max)

n_params = sum(p.numel() for p in model.parameters())
flow_params = sum(p.numel() for p in prior.parameters() if p.requires_grad)
print(f"Total parameters: {n_params:,} (flow prior: {flow_params:,})")

optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])

# %% Training loop
train_elbos, val_elbos = [], []
train_recons, train_kls = [], []

print(f"\nTraining for {config['epochs']} epochs...")
for epoch in range(config['epochs']):
    beta = min(1.0, epoch / config['beta_warmup']) * config['beta_target']

    # ── Train ──
    model.train()
    epoch_elbo, epoch_recon, epoch_kl, n_batches = 0, 0, 0, 0
    for batch in train_loader:
        A, X, num_nodes, mask = prepare_batch_dense(batch)
        optimizer.zero_grad()
        elbo, recon, kl = model.elbo(
            batch.x, batch.edge_index, batch.batch,
            A, num_nodes, beta=beta, pos_weight=config['pos_weight']
        )
        loss = -elbo
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        epoch_elbo += elbo.item()
        epoch_recon += recon.item()
        epoch_kl += kl.item()
        n_batches += 1

    train_elbos.append(epoch_elbo / n_batches)
    train_recons.append(epoch_recon / n_batches)
    train_kls.append(epoch_kl / n_batches)

    # ── Validate ──
    model.eval()
    with torch.no_grad():
        val_elbo_sum, val_n = 0, 0
        for batch in val_loader:
            A, X, num_nodes, mask = prepare_batch_dense(batch)
            elbo, _, _ = model.elbo(
                batch.x, batch.edge_index, batch.batch,
                A, num_nodes, beta=beta, pos_weight=config['pos_weight']
            )
            val_elbo_sum += elbo.item()
            val_n += 1
        val_elbos.append(val_elbo_sum / val_n)

    if (epoch + 1) % 25 == 0 or epoch == 0:
        print(f"  Epoch {epoch+1:3d}/{config['epochs']}: "
              f"train_elbo={train_elbos[-1]:.2f}, val_elbo={val_elbos[-1]:.2f}, "
              f"recon={train_recons[-1]:.2f}, kl={train_kls[-1]:.2f}, beta={beta:.3f}")

print("Training complete.")

# %% Plot training curves
plot_training_curves(
    train_elbos, val_elbos,
    recon_losses=[-r for r in train_recons],
    kl_values=train_kls,
    title='Graph VAE (Flow Prior) Training',
    save_path='figures/vae_flow_training.pdf',
    skip_epochs=20,  # first ~20 epochs have extreme values from flow init instability
)

# %% Generate samples
model.eval()
vae_samples = model.sample(1000, node_counts=train_stats['node_counts'])
print(f"Generated {len(vae_samples)} samples")

# %% Evaluate
vae_results = full_evaluation(vae_samples, train_stats['train_adjs'],
                               model_name='Graph VAE (Flow)')

# %% Histogram comparison — all three models
emp_stats = compute_graph_statistics(train_stats['train_adjs'])
flow_stats = compute_graph_statistics(vae_samples)

er_stats_path = 'models/er_stats.pt'
gaussian_stats_path = 'models/vae_gaussian_16d.pt'

stats_dict = {'Empirical': emp_stats}
if os.path.exists(er_stats_path):
    saved = torch.load(er_stats_path, weights_only=False)
    stats_dict['Baseline (ER)'] = saved['er_stats']
if os.path.exists(gaussian_stats_path):
    saved = torch.load(gaussian_stats_path, weights_only=False)
    stats_dict['VAE (Gaussian)'] = saved['vae_stats']
stats_dict['VAE (Flow)'] = flow_stats

plot_histogram_grid(
    stats_dict,
    save_path='figures/histogram_grid_flow.pdf'
)

# %% Draw sample graphs
draw_sample_graphs(vae_samples[:9], title='Graph VAE (Flow) Samples',
                   save_path='figures/vae_flow_samples.pdf')

# %% Connectivity
import networkx as nx
connected = sum(1 for A in vae_samples if nx.is_connected(nx.from_numpy_array(A)))
print(f"Connectivity: {connected}/{len(vae_samples)} = {100*connected/len(vae_samples):.1f}%")

# %% Save
torch.save({
    'model_state': model.state_dict(),
    'config': config,
    'train_elbos': train_elbos,
    'val_elbos': val_elbos,
    'train_recons': train_recons,
    'train_kls': train_kls,
    'vae_results': vae_results,
    'vae_stats': flow_stats,
}, f'models/vae_flow_{config["latent_dim"]}d.pt')
print(f"Saved model to models/vae_flow_{config['latent_dim']}d.pt")

# %% Summary
print(f"\n{'='*50}")
print(f"  Graph VAE (Flow Prior) Summary")
print(f"{'='*50}")
print(f"  Final train ELBO: {train_elbos[-1]:.2f}")
print(f"  Final val ELBO:   {val_elbos[-1]:.2f}")
print(f"  Final recon:      {train_recons[-1]:.2f}")
print(f"  Final KL:         {train_kls[-1]:.2f}")
print(f"  Novel:            {vae_results['novel']:.1f}%")
print(f"  Unique:           {vae_results['unique']:.1f}%")
print(f"  Novel+Unique:     {vae_results['novel_and_unique']:.1f}%")
print(f"  Mean degree:      {vae_results['mean_degree']:.2f}  (empirical: 2.21)")
print(f"  Max degree:       {vae_results['max_degree']}  (empirical: 4)")
print(f"  Mean clustering:  {vae_results['mean_clustering']:.4f}  (empirical: 0.0)")
print(f"  Mean centrality:  {vae_results['mean_centrality']:.4f}  (empirical: 0.24)")
print(f"  Connected:        {100*connected/len(vae_samples):.1f}%  (empirical: 100%)")
print(f"{'='*50}")
