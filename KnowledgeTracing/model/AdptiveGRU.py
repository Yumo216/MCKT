"""Adaptive GRU, dissertation §4.1.7. The historical filename is retained."""

import torch
from torch import nn


class AdaptiveGRU(nn.Module):
    """The candidate and update gate of (4.28)–(4.30), without a reset gate."""

    def __init__(self, emb_dim, output_dim):
        super().__init__()
        self.candidate_x = nn.Linear(emb_dim, output_dim, bias=False)
        self.candidate_h = nn.Linear(output_dim, output_dim, bias=False)
        self.gate_x = nn.Linear(emb_dim, output_dim)
        self.gate_h = nn.Linear(output_dim, output_dim, bias=False)
        self.gate_mean = nn.Linear(emb_dim, output_dim, bias=False)

    def forward(self, x, valid):
        # In a shifted batch, the observed T in (4.27) ends at the current t.
        # Reusing the mean of the entire padded batch row would expose later answers.
        mask = valid.unsqueeze(-1)
        count = mask.cumsum(dim=1).clamp_min(1)
        mean = x.masked_fill(~mask, 0).cumsum(dim=1) / count
        candidate_x = self.candidate_x(x)
        gate_x = self.gate_x(x) + self.gate_mean(mean)
        state = x.new_zeros(x.size(0), self.candidate_h.out_features)
        states = []
        for t in range(x.size(1)):
            candidate = torch.tanh(candidate_x[:, t] + self.candidate_h(state))
            gamma = torch.sigmoid(gate_x[:, t] + self.gate_h(state))
            state = torch.where(mask[:, t], torch.lerp(state, candidate, gamma), state)
            states.append(state)
        return torch.stack(states, dim=1).masked_fill(~mask, 0)


AdptiveGRU = AdaptiveGRU
