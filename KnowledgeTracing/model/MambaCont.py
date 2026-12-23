"""Causal MCKT and the shared sequence model used by MKT (chapter 4)."""

import torch
from torch import nn

from .AdptiveGRU import AdaptiveGRU
from .Mamba.EXBimamba import ExBimamba


class FeatureGate(nn.Module):
    """Use an independent, input-dependent gate for each feature at each step."""

    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(2 * dim, dim)

    def forward(self, first, second):
        gate = torch.sigmoid(self.proj(torch.cat((first, second), dim=-1)))
        return gate * first + (1 - gate) * second


class PrefixAttention(nn.Module):
    """Softmax-weighted summary of valid positions 1..t for each prediction."""

    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)
        self.gate = nn.Linear(dim, dim)
        self.last_attn = None

    def forward(self, h, valid):
        scores = self.score(h).squeeze(-1)
        if scores.dtype in (torch.float16, torch.bfloat16):
            scores = scores.float()
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        log_z = torch.logcumsumexp(scores, dim=1)
        # The previous prefix retains 1 - exp(a_t)/Z_t of the new mass.
        # Running this recurrence avoids a quadratic time-by-time attention matrix.
        mass = (scores - log_z).exp().masked_fill(~valid, 0).to(h.dtype)
        summary = torch.zeros_like(h[:, 0])
        summaries = []
        for t in range(h.size(1)):
            summary = torch.lerp(summary, h[:, t], mass[:, t, None])
            summaries.append(summary)
        # For visualization only. These weights describe the last valid prefix.
        self.last_attn = (scores.detach() - log_z[:, -1:].detach()).exp().masked_fill(~valid, 0)
        return h + torch.sigmoid(self.gate(h)) * torch.stack(summaries, dim=1)


class ParallelKT(nn.Module):
    """Both variants share the entire sequence, fusion and prediction pipeline."""

    def __init__(self, emb_dim, input_size, num_layers, dropout_prob, d_state,
                 *, difficulty, ques_cont=None, d_conv=4, expand=2, backend="cuda"):
        super().__init__()
        if emb_dim != input_size or num_layers < 1:
            raise ValueError("Use a common feature dimension and at least one Mamba layer")
        beta = torch.as_tensor(difficulty, dtype=torch.float32).detach()
        if beta.ndim != 1 or beta.numel() < 2 or not ((beta >= 0) & (beta <= 1)).all():
            raise ValueError("Expected training-only difficulty scores in [0, 1] at IDs 0..Q")
        num_questions = beta.numel() - 1
        self.register_buffer("question_difficulty", beta.clone())
        self.qa_emb = nn.Embedding(2 * num_questions + 1, emb_dim, padding_idx=0)
        self.input_norm = nn.Sequential(nn.Dropout(dropout_prob), nn.LayerNorm(emb_dim))
        if ques_cont is not None:
            content = torch.as_tensor(ques_cont, dtype=torch.float32).detach()
            if content.ndim != 2 or content.size(0) != num_questions + 1:
                raise ValueError("Content and difficulty must use the same question IDs 0..Q")
            self.fusion_fc = nn.Linear(emb_dim + content.size(1), emb_dim)
            self.diff_emb = nn.Linear(1, emb_dim)
        else:
            content = None
            self.q_emb = nn.Embedding(num_questions + 1, emb_dim, padding_idx=0)
        self.register_buffer("ques_cont", content, persistent=False)
        self.mamba_layers = nn.ModuleList(
            ExBimamba(emb_dim, d_state, d_conv, expand, backend) for _ in range(num_layers)
        )
        self.gru = AdaptiveGRU(emb_dim, emb_dim)
        self.interaction_gate = FeatureGate(emb_dim)
        self.mix = FeatureGate(emb_dim)
        self.ffn = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * 4), nn.ReLU(), nn.Dropout(dropout_prob),
            nn.Linear(emb_dim * 4, emb_dim),
        )
        self.output_norm = nn.LayerNorm(emb_dim)
        self.summary = PrefixAttention(emb_dim)
        self.fc = nn.Linear(emb_dim, num_questions)
        self.last_q_diff = None

    @property
    def last_attn(self):
        return self.summary.last_attn

    def forward(self, qa, q):
        # Internal question IDs are 1..Q. Right padding is zero in both tensors.
        valid = q.ne(0)
        padding = ~valid.unsqueeze(-1)
        x = self.qa_emb(qa)
        beta = self.question_difficulty[q]
        self.last_q_diff = beta.detach()
        if self.ques_cont is not None:
            x = self.fusion_fc(torch.cat((x, self.ques_cont[q]), dim=-1))
            difficulty = self.diff_emb(beta.unsqueeze(-1))
        else:
            difficulty = (1 - beta.unsqueeze(-1)) * self.q_emb(q)
        response = self.input_norm(x).masked_fill(padding, 0)
        difficulty = difficulty.masked_fill(padding, 0)

        local = self.gru(response, valid)
        for layer in self.mamba_layers:
            response, difficulty = layer(response, difficulty)
            response = response.masked_fill(padding, 0)
            difficulty = difficulty.masked_fill(padding, 0)

        fused = self.interaction_gate(response, difficulty)
        mixed = self.mix(fused, local)
        h = self.output_norm(mixed + self.ffn(mixed)).masked_fill(padding, 0)
        # The shifted objective selects q[t+1] and applies BCEWithLogitsLoss.
        return self.fc(self.summary(h, valid)).masked_fill(padding, 0)


class MambaCont(ParallelKT):
    """MCKT with frozen, precomputed exercise text vectors."""

    def __init__(self, emb_dim, input_size, num_layers, dropout_prob, d_state,
                 ques_cont, *, difficulty, d_conv=4, expand=2, backend="cuda"):
        if ques_cont is None:
            raise ValueError("MCKT requires exercise text vectors. Use BiMamba4KT for MKT.")
        super().__init__(emb_dim, input_size, num_layers, dropout_prob, d_state,
                         difficulty=difficulty, ques_cont=ques_cont, d_conv=d_conv,
                         expand=expand, backend=backend)
