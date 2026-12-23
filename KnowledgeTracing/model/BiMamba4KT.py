"""MKT uses ID-based inputs and shares the entire MCKT sequence model."""

from .MambaCont import ParallelKT


class BiMamba4KT(ParallelKT):
    def __init__(self, emb_dim, input_size, num_layers, dropout_prob, d_state,
                 *, difficulty, d_conv=4, expand=2, backend="cuda"):
        super().__init__(emb_dim, input_size, num_layers, dropout_prob, d_state,
                         difficulty=difficulty, d_conv=d_conv, expand=expand,
                         backend=backend)
