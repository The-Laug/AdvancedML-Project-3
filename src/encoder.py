"""
GNN Encoder for Graph VAE.

ADAPTED from ImprovedGNN in gnn_graph_classification.py (lines 351–454).
- REUSED: input_net, message_net, update_net, index_add aggregation, graph readout
- CHANGED: output_net: Linear(state_dim, 1) → Linear(state_dim, 2*latent_dim)
- REMOVED: classification-specific options (GRU, batch norm, edge features, output MLP)
"""

import torch
import torch.nn as nn


class GNNEncoder(nn.Module):
    """GNN encoder that maps a graph to latent distribution parameters (mu, log_sigma)."""

    def __init__(self, node_feature_dim, state_dim, num_message_passing_rounds,
                 latent_dim, dropout_rate=0.0, readout='sum'):
        super().__init__()
        self.state_dim = state_dim
        self.num_message_passing_rounds = num_message_passing_rounds
        self.readout = readout

        self.dropout = nn.Dropout(dropout_rate)

        # REUSED: input_net — Linear(node_feature_dim, state_dim) + ReLU
        self.input_net = nn.Sequential(
            nn.Linear(node_feature_dim, state_dim),
            nn.ReLU()
        )

        # REUSED: message_net — ModuleList of T × [Linear(D,D) + ReLU]
        self.message_net = nn.ModuleList([
            nn.Sequential(nn.Linear(state_dim, state_dim), nn.ReLU())
            for _ in range(num_message_passing_rounds)
        ])

        # REUSED: update_net — ModuleList of T × [Linear(D,D) + ReLU] (residual)
        self.update_net = nn.ModuleList([
            nn.Sequential(nn.Linear(state_dim, state_dim), nn.ReLU())
            for _ in range(num_message_passing_rounds)
        ])

        # CHANGED: output_net — was Linear(state_dim, 1), now Linear(state_dim, 2*latent_dim)
        self.output_net = nn.Linear(state_dim, 2 * latent_dim)

    def forward(self, x, edge_index, batch):
        """Encode graph batch → (B, 2*latent_dim) concatenated [mu, log_sigma].

        Args:
            x: node features (num_nodes_total, node_feature_dim)
            edge_index: edge list (2, num_edges_total)
            batch: batch assignment (num_nodes_total,)

        Returns:
            (batch_size, 2 * latent_dim)
        """
        num_graphs = batch.max().item() + 1
        num_nodes = batch.shape[0]

        # REUSED: initialize node state
        state = self.dropout(self.input_net(x))

        # REUSED: message passing loop (identical to ImprovedGNN.forward)
        for r in range(self.num_message_passing_rounds):
            message = self.message_net[r](state)
            msg_on_edges = message[edge_index[0]]

            # Aggregate
            aggregated = x.new_zeros((num_nodes, self.state_dim))
            aggregated = aggregated.index_add(0, edge_index[1], msg_on_edges)

            # Residual update
            state = state + self.update_net[r](aggregated)
            state = self.dropout(state)

        # REUSED: graph readout via index_add
        graph_state = x.new_zeros((num_graphs, self.state_dim))
        graph_state = torch.index_add(graph_state, 0, batch, state)
        if self.readout == 'mean':
            counts = torch.bincount(batch).unsqueeze(1).float()
            graph_state = graph_state / counts

        # CHANGED: output (B, 2*latent_dim) instead of (B, 1)
        return self.output_net(graph_state)


# %% ── Verification ──
if __name__ == '__main__':
    print("=== Verification: src/encoder.py ===\n")
    torch.manual_seed(42)

    B, N, F, D, M, T = 5, 15, 7, 64, 16, 4
    # Create dummy batch
    x = torch.randn(B * N, F)
    batch = torch.arange(B).repeat_interleave(N)
    # Random edges within each graph
    edges = []
    for b in range(B):
        offset = b * N
        for _ in range(20):
            i, j = torch.randint(0, N, (2,))
            if i != j:
                edges.append([offset + i, offset + j])
                edges.append([offset + j, offset + i])
    edge_index = torch.tensor(edges, dtype=torch.long).T

    enc = GNNEncoder(F, D, T, M)
    out = enc(x, edge_index, batch)
    assert out.shape == (B, 2 * M), f"Expected ({B}, {2*M}), got {out.shape}"
    print(f"  ✓ Output shape: {out.shape}")
    assert torch.isfinite(out).all(), "Output has NaN/Inf"
    print(f"  ✓ Output is finite")

    # Gradient flows
    out.sum().backward()
    assert enc.input_net[0].weight.grad is not None, "No gradient to input_net"
    print(f"  ✓ Gradients flow to input_net")

    print("\n=== All encoder checks passed! ===")
