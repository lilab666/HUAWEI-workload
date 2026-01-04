from typing import Tuple

import torch
from torch import nn

from workload.encoders.base import VectorEncoder


class LSTMEncoder(VectorEncoder):
    """Sequence encoder based on stacked/bidirectional LSTM with pooling + projection."""

    def __init__(
        self,
        x_dim: int,
        h_dim: int = 256,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = h_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_size=x_dim,
            hidden_size=h_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = h_dim * (2 if bidirectional else 1)
        self.proj = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.ReLU(),
            nn.LayerNorm(out_dim),
        )
        self._embedding_dim = out_dim

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def forward(self, windows: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        windows: [B, T, F]
        returns:
            embeddings: [B, embedding_dim]
            recon_loss: 0
            kld_loss: 0
        """
        # LSTM expects [T, B, F]
        seq = windows.transpose(0, 1).contiguous()
        outputs, (h_n, _) = self.lstm(seq)  # outputs: [T,B,H*dir], h_n: [L*dir,B,H]

        # last-layer hidden states
        if self.bidirectional:
            last_fw = h_n[-2]  # [B,H]
            last_bw = h_n[-1]  # [B,H]
            last_hidden = torch.cat([last_fw, last_bw], dim=-1)  # [B,2H]
        else:
            last_hidden = h_n[-1]  # [B,H]

        # mean pooling over time
        mean_pool = outputs.mean(dim=0)  # [B,H*dir]

        fused = torch.cat([last_hidden, mean_pool], dim=-1)  # [B, 2*H*dir]
        emb = self.proj(fused)  # [B, embedding_dim]

        recon_loss = torch.tensor(0.0, device=windows.device)
        kld_loss = torch.tensor(0.0, device=windows.device)
        return emb, recon_loss, kld_loss
