import math

import pytest
import torch
import torch.nn.functional as F

from KnowledgeTracing.evaluation.eval import evaluate, fit, train_epoch


class ItemScores(torch.nn.Module):
    """One logit per question and a trace of train/eval mode switches."""

    def __init__(self, values):
        super().__init__()
        self.scores = torch.nn.Parameter(torch.tensor(values, dtype=torch.float))
        self.calls = []

    def forward(self, qa, q):
        self.calls.append((self.training, torch.is_grad_enabled()))
        return self.scores.expand(*q.shape, -1)


def test_select_next_question_and_mask_both_positions():
    class TimedScores(torch.nn.Module):
        def forward(self, qa, q):
            # Valid predictions are question 2 at t=1 and question 1 at t=2.
            return torch.tensor([[[9, 9], [9, -2], [3, -9], [-9, -9], [-9, -9]]])

    batch = torch.tensor([[[0, 0, 0], [1, 1, 2], [2, 4, 1], [1, 1, 2], [0, 0, 0]]])
    metrics = evaluate(TimedScores(), [batch], "cpu")
    expected = F.binary_cross_entropy_with_logits(torch.tensor([-2., 3.]), torch.tensor([0., 1.]))
    assert metrics["loss"] == pytest.approx(expected.item())
    assert metrics["count"] == 2
    assert metrics["acc"] == metrics["auc"] == 1.0


def test_metrics_weight_targets_across_batches_and_ignore_singletons():
    model = ItemScores([2., -1.])
    batches = [
        torch.tensor([[[1, 1, 2], [2, 4, 1], [1, 1, 2]]]),
        torch.tensor([[[2, 2, 2], [1, 3, 1], [0, 0, 0]]]),
        torch.tensor([[[2, 2, 2]]]),
    ]
    metrics = evaluate(model, batches, "cpu")
    expected = F.binary_cross_entropy_with_logits(torch.tensor([-1., 2., 2.]), torch.tensor([0., 1., 0.]))
    assert metrics["loss"] == pytest.approx(expected.item())
    assert metrics["count"] == 3
    assert metrics["acc"] == pytest.approx(2 / 3)
    assert metrics["auc"] == pytest.approx(0.75)
    assert model.calls == [(False, False)] * 2


def test_fit_restores_best_weights_after_early_stop():
    model = ItemScores([0.])
    optimizer = torch.optim.SGD(model.parameters(), lr=1.)
    train = [torch.tensor([[[1, 1, 2], [1, 1, 2]]])]
    val = [torch.tensor([[[1, 1, 2], [1, 2, 1]]])]
    # Training pushes the only logit up. Validation loss rises at every epoch.
    best_epoch = fit(model, train, val, optimizer, "cpu", epochs=8, patience=2)
    assert best_epoch == 1
    assert model.scores.item() == pytest.approx(0.5)
    assert model.calls == [(True, True), (False, False)] * 3
    assert not model.training
    assert math.isnan(evaluate(model, val, "cpu")["auc"])


def test_loss_improvement_counts_when_auc_is_constant():
    model = ItemScores([0., 0.])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    data = [torch.tensor([[[1, 1, 2], [2, 4, 1], [1, 1, 2]]])]
    assert fit(model, data, data, optimizer, "cpu", epochs=4, patience=1) == 4


def test_no_valid_targets_reports_both_training_and_eval_splits():
    model = ItemScores([0.])
    optimizer = torch.optim.SGD(model.parameters(), lr=1.)
    singletons = [torch.tensor([[[1, 1, 2], [0, 0, 0]]])]
    with pytest.raises(ValueError, match="no valid"):
        evaluate(model, singletons, "cpu")
    with pytest.raises(ValueError, match="no valid"):
        train_epoch(model, singletons, optimizer, "cpu")
