"""
MLP Decoder for Graph VAE — maps latent z to adjacency matrix logits.

ALL NEW — no existing code decodes to adjacency matrices.
"""

import torch
import torch.nn as nn


class MLPDecoder(nn.Module):
    """MLP that maps latent z to upper-triangle adjacency logits."""

    def __init__(self, latent_dim, hidden_dim, max_nodes):
        super().__init__()
        self.max_nodes = max_nodes
        self.output_dim = max_nodes * (max_nodes - 1) // 2  # upper triangle size

        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.output_dim),
        )

        # Precompute upper triangle indices
        self.register_buffer('triu_row', torch.triu_indices(max_nodes, max_nodes, offset=1)[0])
        self.register_buffer('triu_col', torch.triu_indices(max_nodes, max_nodes, offset=1)[1])

    def forward(self, z):
        """Map latent z to upper-triangle logits.

        Args:
            z: (batch_size, latent_dim)
        Returns:
            (batch_size, output_dim) logits for upper triangle
        """
        return self.net(z)

    def logits_to_adjacency(self, logits, threshold=0.5):
        """Convert logits to full symmetric binary adjacency matrix via thresholding.

        Args:
            logits: (B, output_dim)
            threshold: probability threshold for edge

        Returns:
            (B, max_nodes, max_nodes) binary adjacency matrices
        """
        B = logits.shape[0]
        probs = torch.sigmoid(logits)
        A = logits.new_zeros((B, self.max_nodes, self.max_nodes))
        edges = (probs > threshold).float()
        A[:, self.triu_row, self.triu_col] = edges
        A = A + A.transpose(-1, -2)  # symmetrize
        return A

    def sample_adjacency(self, logits):
        """Stochastic Bernoulli sampling from logits.

        Args:
            logits: (B, output_dim)

        Returns:
            (B, max_nodes, max_nodes) binary adjacency matrices
        """
        B = logits.shape[0]
        probs = torch.sigmoid(logits)
        edges = torch.bernoulli(probs)
        A = logits.new_zeros((B, self.max_nodes, self.max_nodes))
        A[:, self.triu_row, self.triu_col] = edges
        A = A + A.transpose(-1, -2)  # symmetrize
        return A


# %% ── Verification ──
if __name__ == '__main__':
    print("=== Verification: src/decoder.py ===\n")
    torch.manual_seed(42)

    M, H, N_max = 16, 128, 28
    dec = MLPDecoder(M, H, N_max)

    z = torch.randn(5, M)
    logits = dec(z)
    expected_dim = N_max * (N_max - 1) // 2
    assert logits.shape == (5, expected_dim), f"Expected (5, {expected_dim}), got {logits.shape}"
    print(f"  ✓ Output shape: {logits.shape} (expect (5, {expected_dim}))")

    A = dec.logits_to_adjacency(logits)
    assert A.shape == (5, N_max, N_max), f"Expected (5, {N_max}, {N_max}), got {A.shape}"
    assert (A == A.transpose(-1, -2)).all(), "Not symmetric!"
    assert A.diagonal(dim1=-2, dim2=-1).sum() == 0, "Non-zero diagonal!"
    print(f"  ✓ logits_to_adjacency: symmetric, zero-diagonal, shape {A.shape}")

    A_sampled = dec.sample_adjacency(logits)
    assert (A_sampled == A_sampled.transpose(-1, -2)).all(), "Sampled not symmetric!"
    assert A_sampled.diagonal(dim1=-2, dim2=-1).sum() == 0, "Sampled non-zero diagonal!"
    assert set(A_sampled.unique().tolist()).issubset({0.0, 1.0}), "Not binary!"
    print(f"  ✓ sample_adjacency: symmetric, zero-diagonal, binary")

    # Upper-triangle count matches output dim
    assert dec.triu_row.shape[0] == expected_dim
    print(f"  ✓ Upper-triangle index count matches output_dim")

    print("\n=== All decoder checks passed! ===")
