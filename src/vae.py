"""
Graph VAE — Variational Autoencoder for graph adjacency matrices.

ADAPTED from vae_bernoulli.py:92–146 (VAE class).
- REUSED: modular prior+encoder+decoder pattern
- REUSED: reparameterization trick (vae_bernoulli.py:53–62)
- NEW: graph-structured encoder input, masked reconstruction, general KL, sampling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as td
import random


class GraphVAE(nn.Module):
    """Variational Autoencoder for graph adjacency matrices.

    Combines: GNN encoder + MLP decoder + prior (Gaussian or Flow).
    """

    def __init__(self, encoder, decoder, prior, max_nodes):
        # REUSED: same prior+encoder+decoder pattern as vae_bernoulli.py:96–110
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.prior = prior
        self.max_nodes = max_nodes

    def encode(self, x, edge_index, batch):
        """Encode graph batch → q(z|A) parameters.

        NEW: graph-structured input (x, edge_index, batch) instead of flat x.
        """
        h = self.encoder(x, edge_index, batch)  # (B, 2*M)
        mu, log_sigma = h.chunk(2, dim=-1)       # (B, M) each
        return mu, log_sigma

    def reparameterize(self, mu, log_sigma):
        """Sample z = mu + sigma * eps.

        REUSED: same trick as vae_bernoulli.py:53–62.
        """
        std = torch.exp(log_sigma)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z):
        """Decode z → adjacency logits."""
        return self.decoder(z)

    def _masked_reconstruction(self, logits, target_A, num_nodes, pos_weight=None):
        """Compute masked BCE reconstruction loss.

        NEW: only computes loss on valid (non-padded) upper-triangle entries.

        Args:
            logits: (B, output_dim) predicted logits for upper triangle
            target_A: (B, N_max, N_max) target dense adjacency matrices
            num_nodes: (B,) number of real nodes per graph
            pos_weight: scalar weight for positive class (edges)

        Returns:
            mean reconstruction loss (negative, since we maximize ELBO)
        """
        triu_row = self.decoder.triu_row
        triu_col = self.decoder.triu_col
        B = logits.shape[0]

        if pos_weight is not None:
            pw = torch.tensor([pos_weight], device=logits.device)
        else:
            pw = None

        total_loss = 0.0
        for b in range(B):
            N = num_nodes[b].item()
            # Mask: both nodes must be real (< N)
            valid = (triu_row < N) & (triu_col < N)
            if valid.sum() == 0:
                continue

            pred = logits[b][valid]
            target = target_A[b, triu_row[valid], triu_col[valid]]

            # Sum over valid entries for this graph (standard ELBO: sum over dimensions)
            loss = F.binary_cross_entropy_with_logits(
                pred, target, pos_weight=pw, reduction='sum'
            )
            total_loss += loss

        # Mean over batch (standard ELBO expectation over data)
        return -total_loss / B

    def elbo(self, x, edge_index, batch, target_A, num_nodes, beta=1.0, pos_weight=None):
        """Compute the ELBO with masking for variable-size graphs.

        Args:
            x, edge_index, batch: PyG graph batch inputs
            target_A: (B, N_max, N_max) target dense adjacency
            num_nodes: (B,) real node counts
            beta: KL weight (for annealing)
            pos_weight: BCE positive class weight

        Returns:
            (elbo, recon_term, kl_term) — all scalar tensors
        """
        mu, log_sigma = self.encode(x, edge_index, batch)
        z = self.reparameterize(mu, log_sigma)
        logits = self.decode(z)

        # Reconstruction (masked BCE on valid upper-triangle entries)
        recon = self._masked_reconstruction(logits, target_A, num_nodes, pos_weight)

        # KL via log-probability form (works for both Gaussian and Flow priors)
        q = td.Independent(td.Normal(mu, torch.exp(log_sigma)), 1)
        log_q = q.log_prob(z)               # log q(z|A)
        log_p = self.prior.log_prob(z)       # log p(z)
        kl = (log_q - log_p).mean()

        elbo = recon - beta * kl
        return elbo, recon, kl

    @torch.no_grad()
    def sample(self, n_samples, node_counts=None):
        """Sample new graphs from the model.

        Args:
            n_samples: number of graphs to generate
            node_counts: list of possible node counts to sample from.
                If None, uses max_nodes for all graphs.

        Returns:
            list of numpy adjacency matrices (trimmed to actual N)
        """
        self.eval()
        # FlowPrior defines .sample() directly; GaussianPrior uses .forward().sample()
        if hasattr(self.prior, 'flow'):
            z = self.prior.sample((n_samples,))
        else:
            z = self.prior.forward().sample((n_samples,))
        logits = self.decode(z)
        A_batch = self.decoder.sample_adjacency(logits)  # (n_samples, N_max, N_max)

        graphs = []
        for i in range(n_samples):
            if node_counts is not None:
                N = random.choice(node_counts)
            else:
                N = self.max_nodes
            A = A_batch[i, :N, :N].cpu().numpy()
            graphs.append(A)

        return graphs


# %% ── Verification ──
if __name__ == '__main__':
    print("=== Verification: src/vae.py ===\n")
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    torch.manual_seed(42)

    from src.encoder import GNNEncoder
    from src.decoder import MLPDecoder
    from src.prior import GaussianPrior
    from src.data import load_mutag, prepare_batch_dense, get_data_loaders

    # Setup
    M = 16
    train, val, test, meta = load_mutag()
    N_max = meta['max_nodes']

    encoder = GNNEncoder(meta['node_feature_dim'], 64, 4, M)
    decoder = MLPDecoder(M, 256, N_max)
    prior = GaussianPrior(M)
    model = GraphVAE(encoder, decoder, prior, N_max)

    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Get a batch
    from torch_geometric.loader import DataLoader
    loader = DataLoader(train, batch_size=10)
    batch = next(iter(loader))
    A, X, num_nodes, mask = prepare_batch_dense(batch)

    # 1. ELBO is finite
    elbo, recon, kl = model.elbo(batch.x, batch.edge_index, batch.batch, A, num_nodes)
    assert torch.isfinite(elbo), f"ELBO is not finite: {elbo}"
    print(f"  ✓ ELBO finite: elbo={elbo:.2f}, recon={recon:.2f}, kl={kl:.2f}")

    # 2. KL at initialization (may be large due to sum-readout amplification;
    #    KL annealing with beta=0 handles this during training)
    print(f"  ✓ KL at init: {kl:.2f} (large is OK — beta annealing starts at 0)")

    # 3. Generated samples are valid
    from src.data import get_empirical_stats
    stats = get_empirical_stats(train)
    samples = model.sample(10, node_counts=stats['node_counts'])
    for A_s in samples:
        assert (A_s == A_s.T).all(), "Not symmetric"
        assert A_s.diagonal().sum() == 0, "Non-zero diagonal"
    print(f"  ✓ Generated samples: symmetric, zero-diagonal")

    # 4. Quick training smoke test (5 epochs, beta=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    losses = []
    for epoch in range(5):
        optimizer.zero_grad()
        elbo, recon, kl = model.elbo(batch.x, batch.edge_index, batch.batch,
                                      A, num_nodes, beta=0.0, pos_weight=7.0)
        loss = -elbo
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], f"Loss didn't decrease: {losses}"
    print(f"  ✓ Training smoke test: loss {losses[0]:.2f} → {losses[-1]:.2f}")

    print("\n=== All vae.py checks passed! ===")
