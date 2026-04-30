"""
Visualization utilities for graph generation evaluation.

ALL NEW — no existing plotting code matches these requirements.
"""

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx


def plot_histogram_grid(stats_dict, save_path=None):
    """Plot the 3×N histogram grid (3 statistics × N models/sources).

    Args:
        stats_dict: dict mapping model name → {'degree': [...], 'clustering': [...], 'centrality': [...]}
            Must include 'Empirical' as one of the keys.
        save_path: if provided, save figure to this path (and .png variant)
    """
    stat_names = ['degree', 'clustering', 'centrality']
    stat_labels = ['Node Degree', 'Clustering Coefficient', 'Eigenvector Centrality']
    model_names = list(stats_dict.keys())
    n_models = len(model_names)

    fig, axes = plt.subplots(3, n_models, figsize=(4.5 * n_models, 10))
    if n_models == 1:
        axes = axes.reshape(3, 1)

    colors = ['#E07B54', '#5B8DB8', '#7CB87C', '#C490D1', '#D4A843']

    for row, (stat, label) in enumerate(zip(stat_names, stat_labels)):
        # Compute shared bins across all models for this statistic
        all_vals = []
        for name in model_names:
            vals = stats_dict[name].get(stat, [])
            all_vals.extend(vals)

        if not all_vals:
            continue

        if stat == 'degree':
            # Integer bins for degree
            lo, hi = int(min(all_vals)), int(max(all_vals))
            bins = np.arange(lo - 0.5, hi + 1.5, 1)
        else:
            bins = np.linspace(min(all_vals), max(all_vals) + 1e-9, 25)

        for col, name in enumerate(model_names):
            ax = axes[row, col]
            vals = stats_dict[name].get(stat, [])
            color = colors[col % len(colors)]

            if vals:
                weights = np.ones(len(vals)) / len(vals)
                ax.hist(vals, bins=bins, weights=weights, edgecolor='black',
                        alpha=0.7, color=color, linewidth=0.5)

            if row == 0:
                ax.set_title(name, fontsize=12, fontweight='bold')
            if col == 0:
                ax.set_ylabel(label, fontsize=11)
            if row == 2:
                ax.set_xlabel(label.split()[-1].lower())

        # Share y-axis scale across all columns in this row
        y_max = max(axes[row, col].get_ylim()[1] for col in range(n_models))
        for col in range(n_models):
            axes[row, col].set_ylim(0, y_max)

    fig.suptitle('Graph Statistics: Generated vs. Empirical', fontsize=14, y=1.01)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
        if save_path.endswith('.pdf'):
            fig.savefig(save_path.replace('.pdf', '.png'), dpi=150, bbox_inches='tight')
    plt.show()
    return fig


def plot_training_curves(train_elbos, val_elbos, recon_losses=None, kl_values=None,
                         title='VAE Training Curves', save_path=None, skip_epochs=0):
    """Plot training and validation loss curves.

    Args:
        train_elbos: list of per-epoch training ELBO values
        val_elbos: list of per-epoch validation ELBO values
        recon_losses: optional list of reconstruction losses
        kl_values: optional list of KL divergence values
        title: figure title
        save_path: if provided, save figure
        skip_epochs: number of initial epochs to skip (useful when early
            epochs have extreme values from numerical instability)
    """
    n_plots = 1 + (recon_losses is not None) + (kl_values is not None)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    s = skip_epochs
    epochs = range(s + 1, len(train_elbos) + 1)

    # ELBO
    axes[0].plot(epochs, train_elbos[s:], label='Train ELBO')
    axes[0].plot(epochs, val_elbos[s:], label='Val ELBO')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('ELBO')
    axes[0].set_title('ELBO')
    axes[0].legend()

    idx = 1
    if recon_losses is not None:
        axes[idx].plot(epochs, recon_losses[s:], label='Reconstruction', color='green')
        axes[idx].set_xlabel('Epoch')
        axes[idx].set_ylabel('Loss')
        axes[idx].set_title('Reconstruction Loss')
        axes[idx].legend()
        idx += 1

    if kl_values is not None:
        axes[idx].plot(epochs, kl_values[s:], label='KL Divergence', color='red')
        axes[idx].set_xlabel('Epoch')
        axes[idx].set_ylabel('KL')
        axes[idx].set_title('KL Divergence')
        axes[idx].legend()

    fig.suptitle(title, fontsize=13, y=1.02)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
        if save_path.endswith('.pdf'):
            fig.savefig(save_path.replace('.pdf', '.png'), dpi=150, bbox_inches='tight')
    plt.show()
    return fig


def draw_sample_graphs(adjacency_matrices, title='', save_path=None, max_graphs=9):
    """Draw a grid of generated graphs for visual inspection.

    Args:
        adjacency_matrices: list of numpy adjacency matrices
        title: figure title
        save_path: if provided, save figure
        max_graphs: max number of graphs to draw (default 9 = 3×3 grid)
    """
    n = min(len(adjacency_matrices), max_graphs)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes).flatten()

    for i in range(n):
        A = adjacency_matrices[i]
        G = nx.from_numpy_array(A)
        ax = axes[i]

        N = G.number_of_nodes()
        E = G.number_of_edges()

        if N > 0 and E > 0:
            pos = nx.spring_layout(G, seed=42 + i)
            nx.draw(G, pos, ax=ax, with_labels=False,
                    node_color='steelblue', node_size=200,
                    edge_color='gray', width=1.2)
        elif N > 0:
            pos = nx.spring_layout(G, seed=42 + i)
            nx.draw_networkx_nodes(G, pos, ax=ax, node_color='steelblue', node_size=200)

        ax.set_title(f'N={N}, E={E}', fontsize=9)

    # Hide unused axes
    for i in range(n, len(axes)):
        axes[i].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=13, y=1.02)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
        if save_path.endswith('.pdf'):
            fig.savefig(save_path.replace('.pdf', '.png'), dpi=150, bbox_inches='tight')
    plt.show()
    return fig


# %% ── Verification ──
if __name__ == '__main__':
    print("=== Phase 2 Verification: src/plotting.py ===\n")

    # Create some dummy data
    triangle = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    path = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
    star = np.array([
        [0, 1, 1, 1],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
    ], dtype=float)

    from metrics import compute_graph_statistics

    stats = {
        'Model A': compute_graph_statistics([triangle, path]),
        'Model B': compute_graph_statistics([star, star]),
        'Empirical': compute_graph_statistics([triangle, star, path]),
    }

    # Test histogram grid
    fig = plot_histogram_grid(stats, save_path='../figures/test_histogram_grid.pdf')
    print("  ✓ plot_histogram_grid: no crash")

    # Test training curves
    fig = plot_training_curves(
        train_elbos=list(range(10)),
        val_elbos=list(range(0, 20, 2)),
        recon_losses=list(range(10, 0, -1)),
        kl_values=list(range(10)),
        save_path='../figures/test_training_curves.pdf',
    )
    print("  ✓ plot_training_curves: no crash")

    # Test draw_sample_graphs
    fig = draw_sample_graphs([triangle, path, star], title='Test Samples',
                             save_path='../figures/test_samples.pdf')
    print("  ✓ draw_sample_graphs: no crash")

    print("\n=== All Phase 2 plotting.py checks passed! ===")
