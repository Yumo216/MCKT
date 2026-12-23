"""Two independent, forward-only Mamba streams (§4.1.5)."""

from torch import nn


def make_mamba(d_model, d_state, d_conv, expand, backend):
    if backend == "cuda":
        from mamba_ssm.modules.mamba_simple import Mamba

        return Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
    if backend == "torch":
        # Standalone Mamba-1 mixer, no language model or pretrained weights.
        from transformers.models.mamba.modeling_mamba import MambaConfig, MambaMixer

        config = MambaConfig(
            hidden_size=d_model, state_size=d_state, conv_kernel=d_conv,
            expand=expand, use_cache=False,
        )
        return MambaMixer(config, layer_idx=0)
    raise ValueError(f"Unknown Mamba backend: {backend}")


class ExBimamba(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, backend="cuda"):
        super().__init__()
        self.hidd_mamba = make_mamba(d_model, d_state, d_conv, expand, backend)
        self.diff_mamba = make_mamba(d_model, d_state, d_conv, expand, backend)

    def forward(self, hidden, diff):
        return self.hidd_mamba(hidden), self.diff_mamba(diff)
