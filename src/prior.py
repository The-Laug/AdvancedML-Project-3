"""
Prior distributions for Graph VAE.

- GaussianPrior: REUSED from vae_bernoulli.py (lines 15–36), added log_prob method.
- FlowPrior: ADAPTED from flow.py. Reuses GaussianBase, Flow, MaskedCouplingLayer structure.
  NEW: MaskedCouplingLayer.forward/inverse (actual affine coupling), FlowPrior wrapper.
"""

import torch
import torch.nn as nn
import torch.distributions as td


class GaussianPrior(nn.Module):
    """Standard Gaussian prior N(0, I)."""

    def __init__(self, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.mean = nn.Parameter(torch.zeros(latent_dim), requires_grad=False)
        self.std = nn.Parameter(torch.ones(latent_dim), requires_grad=False)

    def forward(self):
        return td.Independent(td.Normal(loc=self.mean, scale=self.std), 1)

    def log_prob(self, z):
        return self.forward().log_prob(z)


class GaussianBase(nn.Module):
    """Gaussian base distribution for normalizing flow."""

    def __init__(self, D):
        super().__init__()
        self.D = D
        self.mean = nn.Parameter(torch.zeros(D), requires_grad=False)
        self.std = nn.Parameter(torch.ones(D), requires_grad=False)

    def forward(self):
        return td.Independent(td.Normal(loc=self.mean, scale=self.std), 1)


class MaskedCouplingLayer(nn.Module):
    """Affine coupling layer for normalizing flow."""

    def __init__(self, scale_net, translation_net, mask):
        super().__init__()
        self.scale_net = scale_net
        self.translation_net = translation_net
        self.mask = nn.Parameter(mask, requires_grad=False)

    def forward(self, z):
        """Forward: base → data. NEW implementation (was placeholder)."""
        s = self.scale_net(z * self.mask).clamp(-5, 5)
        t = self.translation_net(z * self.mask)
        x = z * self.mask + (1 - self.mask) * (z * torch.exp(s) + t)
        log_det_J = ((1 - self.mask) * s).sum(dim=-1)
        return x, log_det_J

    def inverse(self, x):
        """Inverse: data → base. NEW implementation (was placeholder)."""
        s = self.scale_net(x * self.mask).clamp(-5, 5)
        t = self.translation_net(x * self.mask)
        z = x * self.mask + (1 - self.mask) * (x - t) * torch.exp(-s)
        log_det_J = -((1 - self.mask) * s).sum(dim=-1)
        return z, log_det_J


class Flow(nn.Module):
    """Normalizing flow: composes base distribution with transformations."""

    def __init__(self, base, transformations):
        super().__init__()
        self.base = base
        self.transformations = nn.ModuleList(transformations)

    def forward(self, z):
        sum_log_det_J = 0
        for T in self.transformations:
            x, log_det_J = T(z)
            sum_log_det_J += log_det_J
            z = x
        return x, sum_log_det_J

    def inverse(self, x):
        sum_log_det_J = 0
        for T in reversed(self.transformations):
            z, log_det_J = T.inverse(x)
            sum_log_det_J += log_det_J
            x = z
        return z, sum_log_det_J

    def log_prob(self, x):
        z, log_det_J = self.inverse(x)
        return self.base().log_prob(z) + log_det_J

    def sample(self, sample_shape=(1,)):
        z = self.base().sample(sample_shape)
        return self.forward(z)[0]



class FlowPrior(nn.Module):
    """Normalizing flow prior for the VAE latent space.

    Bundles GaussianBase + MaskedCouplingLayers + Flow into a prior
    with the same interface as GaussianPrior (.log_prob, .forward, .sample).
    """

    def __init__(self, latent_dim, num_transformations=4, hidden_dim=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.base = GaussianBase(latent_dim)

        # REUSED: mask construction + alternation from flow.py:265–272
        transformations = []
        mask = torch.zeros(latent_dim)
        mask[:latent_dim // 2] = 1
        for _ in range(num_transformations):
            mask = 1 - mask
            scale_net = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, latent_dim))
            translation_net = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, latent_dim))
            # Initialize last layers to near-zero so flow starts as identity
            nn.init.zeros_(scale_net[-1].weight)
            nn.init.zeros_(scale_net[-1].bias)
            nn.init.zeros_(translation_net[-1].weight)
            nn.init.zeros_(translation_net[-1].bias)
            transformations.append(MaskedCouplingLayer(scale_net, translation_net, mask))

        self.flow = Flow(self.base, transformations)

    def forward(self):
        """Return a dummy distribution (for compatibility with GaussianPrior.forward().sample())."""
        return self.base()

    def log_prob(self, z):
        """Log probability under the flow prior."""
        return self.flow.log_prob(z)

    def sample(self, sample_shape=(1,)):
        """Sample from the flow prior."""
        return self.flow.sample(sample_shape)


