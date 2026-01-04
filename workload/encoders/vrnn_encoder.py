from typing import Tuple

import torch
from torch import nn

from workload.encoders.base import VectorEncoder


class VRNNCell_V0(nn.Module):
    """
    Variational RNN cell used as a sequence encoder.

    Training mode:
        forward(x, return_h=False) -> recon_loss, kld_loss
        forward(x, return_h=True)  -> recon_loss, kld_loss, h_last

    Eval mode (model.eval()):
        forward(x) -> h_last

    Input x can be:
        - Tensor of shape [T, B, x_dim]
        - list with length T, each element [B, x_dim]
    """

    def __init__(self, x_dim: int, z_dim: int, h_dim: int):
        super().__init__()
        self.x_dim, self.z_dim, self.h_dim = x_dim, z_dim, h_dim

        self.phi_x = nn.Sequential(nn.Linear(x_dim, h_dim), nn.ReLU())
        self.phi_z = nn.Sequential(nn.Linear(z_dim, h_dim), nn.ReLU())

        self.encoder = nn.Sequential(
            nn.Linear(2 * h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim),
            nn.ReLU(),
        )
        self.enc_mean = nn.Linear(h_dim, z_dim)
        self.enc_std = nn.Sequential(nn.Linear(h_dim, z_dim), nn.Softplus())

        self.prior = nn.Sequential(nn.Linear(h_dim, h_dim), nn.ReLU())
        self.prior_mean = nn.Linear(h_dim, z_dim)
        self.prior_std = nn.Sequential(nn.Linear(h_dim, z_dim), nn.Softplus())

        self.decoder = nn.Sequential(
            nn.Linear(2 * h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim),
            nn.ReLU(),
        )
        self.dec_mean = nn.Linear(h_dim, x_dim)

        self.rnn = nn.GRUCell(input_size=2 * h_dim, hidden_size=h_dim)
        self._recon_loss = nn.MSELoss()

    def _reparameterized_sample(self, mean, std):
        epsilon = torch.randn_like(mean, device=mean.device)
        return mean + epsilon * std

    def _kld_gauss(self, mean_1, std_1, mean_2, std_2):
        kld_element = (
            2 * torch.log(std_2)
            - 2 * torch.log(std_1)
            + (std_1.pow(2) + (mean_1 - mean_2).pow(2)) / std_2.pow(2)
            - 1
        )
        return 0.5 * torch.mean(kld_element)

    def forward(self, x, return_h: bool = False):
        # x: [T, B, x_dim] tensor or list of [B, x_dim]
        if torch.is_tensor(x):
            time_steps = x.size(0)
            get_step = lambda t: x[t]
        else:
            time_steps = len(x)
            get_step = lambda t: x[t]

        kld_loss, recon_loss = 0.0, 0.0
        first_step = get_step(0)
        batch_size = first_step.size(0)
        device = first_step.device
        h = torch.zeros([batch_size, self.h_dim], device=device)

        for t in range(time_steps):
            temp_x = get_step(t)  # [B, x_dim]
            x_t = self.phi_x(temp_x)

            enc_t = self.encoder(torch.cat([x_t, h], dim=1))
            enc_mean_t = self.enc_mean(enc_t)
            enc_std_t = self.enc_std(enc_t)
            z_t = self._reparameterized_sample(enc_mean_t, enc_std_t)
            z_t = self.phi_z(z_t)

            h = self.rnn(torch.cat([x_t, z_t], dim=1), h)

            if self.training:
                dec_t = self.decoder(torch.cat([x_t, z_t], dim=1))
                dec_mean_t = self.dec_mean(dec_t)

                prior_t = self.prior(h)
                prior_mean_t = self.prior_mean(prior_t)
                prior_std_t = self.prior_std(prior_t)

                kld_loss = kld_loss + self._kld_gauss(
                    enc_mean_t, enc_std_t, prior_mean_t, prior_std_t
                )
                recon_loss = recon_loss + self._recon_loss(temp_x, dec_mean_t)

        if self.training:
            if return_h:
                return recon_loss, kld_loss, h
            return recon_loss, kld_loss
        return h


class VRNNEncoder(VectorEncoder):
    """Wrapper around VRNNCell_V0 that exposes embeddings and VRNN losses."""

    def __init__(self, x_dim: int, z_dim: int = 256, h_dim: int = 256):
        super().__init__()
        self.cell = VRNNCell_V0(x_dim=x_dim, z_dim=z_dim, h_dim=h_dim)
        self._embedding_dim = h_dim

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def forward(self, windows: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        windows: [B, T, F]
        returns:
            embeddings: [B, h_dim]
            recon_loss: scalar tensor
            kld_loss: scalar tensor
        """
        # VRNNCell expects [T, B, F]
        seq = windows.transpose(0, 1).contiguous()
        if self.training:
            recon_loss, kld_loss, h_last = self.cell(seq, return_h=True)
            time_steps = windows.size(1)
            recon_loss = recon_loss / time_steps
            kld_loss = kld_loss / time_steps
        else:
            with torch.no_grad():
                h_last = self.cell(seq)
            recon_loss = torch.tensor(0.0, device=windows.device)
            kld_loss = torch.tensor(0.0, device=windows.device)
        return h_last, recon_loss, kld_loss
