"""Check the chapter 4 equations against independent per-prefix calculations."""

import pytest
import torch

from KnowledgeTracing.model.AdptiveGRU import AdaptiveGRU
from KnowledgeTracing.model.BiMamba4KT import BiMamba4KT
from KnowledgeTracing.model.MambaCont import MambaCont, FeatureGate, PrefixAttention


def test_adaptive_update_uses_mean_of_observed_interactions():
    torch.manual_seed(99)
    gru = AdaptiveGRU(3, 3)
    x = torch.randn(2, 5, 3)
    valid = torch.tensor([[True] * 5, [True, True, False, False, False]])
    actual = gru(x, valid)
    for b, n in enumerate((5, 2)):
        h = torch.zeros(3)
        for t in range(n):
            avg = x[b, :t+1].mean(0)
            candidate = (gru.candidate_x(x[b, t]) + gru.candidate_h(h)).tanh()
            gamma = (gru.gate_x(x[b, t]) + gru.gate_h(h) + gru.gate_mean(avg)).sigmoid()
            h = (1 - gamma) * h + gamma * candidate
            torch.testing.assert_close(actual[b, t], h)
        assert actual[b, n:].count_nonzero() == 0


def test_gates_are_pointwise_and_feature_dependent():
    torch.manual_seed(19)
    gate = FeatureGate(4)
    a, b = torch.randn(2, 3, 4), torch.randn(2, 3, 4)
    out = gate(a, b)
    for t in range(3):
        g = gate.proj(torch.cat([a[:, t], b[:, t]], -1)).sigmoid()
        torch.testing.assert_close(out[:, t], g * a[:, t] + (1 - g) * b[:, t])


def test_prefix_summary_matches_masked_softmax_including_padding():
    torch.manual_seed(1)
    attn = PrefixAttention(4).double()
    x = torch.randn(3, 6, 4, dtype=torch.float64, requires_grad=True)
    valid = torch.arange(6)[None] < torch.tensor([6, 3, 0])[:, None]
    output = attn(x, valid)
    scores = attn.score(x).squeeze(-1)
    for t in range(6):
        for b in range(3):
            observed = valid[b, :t+1]
            weights = scores[b, :t+1][observed].softmax(0)
            summary = weights @ x[b, :t+1][observed]
            expected = x[b, t] + attn.gate(x[b, t]).sigmoid() * summary
            torch.testing.assert_close(output[b, t], expected)
    torch.testing.assert_close(attn.last_attn.sum(-1), x.new_tensor([1., 1., 0.]))
    output[valid].sum().backward()
    assert x.grad.isfinite().all() and x.grad[~valid].count_nonzero() == 0


def build_model(content):
    torch.manual_seed(41)
    options = dict(emb_dim=8, input_size=8, num_layers=2, dropout_prob=0.1, d_state=4,
                   difficulty=torch.tensor([0.5, 0.1, 0.6, 0.4, 0.8]), backend="torch")
    if content:
        return MambaCont(**options, ques_cont=torch.randn(5, 768))
    return BiMamba4KT(**options)


@pytest.mark.parametrize("content", [True, False])
@torch.no_grad()
def test_future_responses_questions_and_padding_cannot_affect_prediction(content):
    model = build_model(content).eval()
    q = torch.tensor([[1, 2, 3, 4, 1, 3]])
    qa = torch.tensor([[1, 6, 3, 8, 1, 7]])
    logits = model(qa, q)
    for end in range(1, q.size(1)):
        # Keep the next exercise fixed, but flip its response and all later ones.
        flipped = qa.clone()
        flipped[:, end:] = ((flipped[:, end:] - 1 + 4) % 8) + 1
        torch.testing.assert_close(model(flipped, q)[:, :end], logits[:, :end])
        # Truncating all later inputs must give the same history representation.
        torch.testing.assert_close(model(qa[:, :end], q[:, :end]), logits[:, :end])
    altered_q, altered_qa = q.clone(), qa.clone()
    altered_q[:, 4:], altered_qa[:, 4:] = 2, 6
    torch.testing.assert_close(model(altered_qa, altered_q)[:, :4], logits[:, :4])
    padded = model(torch.nn.functional.pad(qa, (0, 5)), torch.nn.functional.pad(q, (0, 5)))
    torch.testing.assert_close(padded[:, :6], logits)
    assert padded[:, 6:].count_nonzero() == model.last_attn[:, 6:].count_nonzero() == 0
    assert not torch.allclose(model(qa.flip(1), q.flip(1))[:, 0], logits[:, 0])


@pytest.mark.parametrize("content", [True, False])
def test_all_layers_receive_gradients_and_frozen_features_stay_fixed(content):
    model = build_model(content).train()
    q = torch.tensor([[1, 2, 4, 0], [3, 1, 2, 3]])
    qa = torch.tensor([[1, 6, 8, 0], [7, 5, 2, 3]])
    output = model(qa, q)
    assert output.shape == (2, 4, 4)
    output[:, :-1].square().mean().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all(), name
    for layer in model.mamba_layers:
        for stream in (layer.hidd_mamba, layer.diff_mamba):
            assert stream.in_proj.weight.grad.abs().sum() > 0
    for module in (model.gru.gate_mean, model.interaction_gate.proj, model.mix.proj,
                   model.ffn[0], model.summary.score):
        assert module.weight.grad.abs().sum() > 0
    assert not model.question_difficulty.requires_grad
    if content:
        assert not model.ques_cont.requires_grad
