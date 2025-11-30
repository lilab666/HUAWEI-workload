# context.py
from collections import namedtuple
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.data
import math

"""
For RNN Training:
- Stateful and Stateless are two different cases
- we choose stateless cases here.
https://intellipaat.com/community/14887/shuffling-training-data-with-lstm-rnn
"""

class VRNNCell_V0(nn.Module):
    def __init__(self, x_dim: int, z_dim: int, h_dim: int):
        super(VRNNCell_V0, self).__init__()
        # init params
        self.x_dim, self.z_dim, self.h_dim = x_dim, z_dim, h_dim

        # Feature Extractors
        self.phi_x = nn.Sequential(
            nn.Linear(x_dim, h_dim),
            nn.ReLU()
        )
        self.phi_z = nn.Sequential(
            nn.Linear(z_dim, h_dim),
            nn.ReLU()
        )

        # Encoder q(z_t | x_t, h_{t-1})
        self.encoder = nn.Sequential(
            nn.Linear(2 * h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim),
            nn.ReLU()
        )
        self.enc_mean = nn.Linear(h_dim, z_dim)
        self.enc_std = nn.Sequential(
            nn.Linear(h_dim, z_dim),
            nn.Softplus()
        )

        # Prior p(z_t | h_{t-1})
        self.prior = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.ReLU()
        )
        self.prior_mean = nn.Linear(h_dim, z_dim)
        self.prior_std = nn.Sequential(
            nn.Linear(h_dim, z_dim),
            nn.Softplus()
        )

        # Decoder p(x_t | z_t, h_{t-1})
        self.decoder = nn.Sequential(
            nn.Linear(2 * h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim),
            nn.ReLU()
        )
        self.dec_mean = nn.Linear(h_dim, x_dim)

        self.rnn = nn.GRUCell(input_size=2 * h_dim, hidden_size=h_dim)

        self._recon_loss = nn.MSELoss()

    def _reparameterized_sample(self, mean, std):
        epsilon = torch.rand_like(mean, device=mean.device)
        return mean + epsilon * std

    def _kld_gauss(self, mean_1, std_1, mean_2, std_2):
        """Using std to compute KLD"""
        kld_element = (
                2 * torch.log(std_2) - 2 * torch.log(std_1) +
                (std_1.pow(2) + (mean_1 - mean_2).pow(2)) / std_2.pow(2) - 1
        )
        return 0.5 * torch.mean(kld_element)

    def forward(self, x):
        """
        :param x(list of namedtuples): shape of [time, batch, features]
        """
        if torch.is_tensor(x):
            # x: [T, B, x_dim]
            time_steps = x.size(0)
            get_step = lambda t: x[t]
        else:
            # list of [B, x_dim]
            time_steps = len(x)
            get_step = lambda t: x[t]

        kld_loss, recon_loss = 0.0, 0.0

        # stateless between different sequences, thus initialize h for each sequence
        first_step = get_step(0)
        batch_size = first_step.size(0)
        h = torch.zeros([batch_size, self.h_dim], device=first_step.device)

        for t in range(time_steps):
            temp_x = get_step(t)                 # [B, x_dim]
            x_t = self.phi_x(temp_x)            # [B, h_dim]

            # Encoder: q(z_t | x_t, h_{t-1})
            enc_t = self.encoder(torch.cat([x_t, h], dim=1))
            enc_mean_t = self.enc_mean(enc_t)
            enc_std_t = self.enc_std(enc_t)
            z_t = self._reparameterized_sample(enc_mean_t, enc_std_t)
            z_t = self.phi_z(z_t)
            # Recurence
            h = self.rnn(torch.cat([x_t, z_t], dim=1), h)

            if self.training:
                # Reconsruct \hat{x}
                dec_t = self.decoder(torch.cat([x_t, z_t], dim=1))
                dec_mean_t = self.dec_mean(dec_t)

                # Prior: p(z_t | h_{t-1})
                # Estimate Prior distribution of z
                prior_t = self.prior(h)
                prior_mean_t = self.prior_mean(prior_t)
                prior_std_t = self.prior_std(prior_t)

                kld_loss = kld_loss + self._kld_gauss(
                    enc_mean_t, enc_std_t, prior_mean_t, prior_std_t
                )
                recon_loss = recon_loss + self._recon_loss(temp_x, dec_mean_t)

        # model.eval() will set this flag to false
        if self.training:
            return recon_loss, kld_loss
        else:
            # return the h of the last time step as belief state
            return h


if __name__ == "__main__":
    model = VRNNCell_V0(x_dim=5, z_dim=10, h_dim=15)
    model.train()
    sample_x = torch.rand((10, 15, 5))  # [T, B, x_dim]
    recon_loss, kld_loss = model(sample_x)
    print("recon:", recon_loss.item(), "kld:", kld_loss.item())

    model.eval()
    sample_x = torch.ones((10, 15, 5))
    h = model(sample_x)
    print("h shape:", h.size())
