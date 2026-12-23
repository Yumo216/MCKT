"""Next-response training and evaluation for MKT and MCKT."""

import math

import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def _next_responses(model, loader, device):
    """Pair each logit at t with the question and answer at t + 1."""
    for batch in loader:
        q, qa, answer = batch.to(device).unbind(dim=-1)
        valid = (q > 0) & (qa > 0) & (answer > 0)
        row, t = torch.where(valid[:, :-1] & valid[:, 1:])
        if row.numel() == 0:
            continue

        # Questions and answers are one-based in the loader; zero is padding.
        # Avoid retaining a full [batch, length, vocabulary] tensor across yields.
        scores = model(qa, q)[row, t, q[row, t + 1] - 1].float()
        targets = (answer[row, t + 1] - 1).float()
        yield scores, targets


def train_epoch(model, loader, optimizer, device):
    model.train()
    total, count = 0.0, 0
    for scores, targets in _next_responses(model, loader, device):
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(scores, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        total += loss.item() * targets.numel()
        count += targets.numel()
    if not count:
        raise ValueError("Training set contains no valid next-response targets")
    return total / count


@torch.no_grad()
def evaluate(model, loader, device):
    """Compute metrics over all valid transitions, even with uneven batches."""
    model.eval()
    scores, labels = [], []
    for logits, targets in _next_responses(model, loader, device):
        scores.append(logits.cpu())
        labels.append(targets.cpu())
    if not scores:
        raise ValueError("Evaluation set contains no valid next-response targets")

    scores, labels = torch.cat(scores), torch.cat(labels)
    loss = F.binary_cross_entropy_with_logits(scores, labels).item()
    if not math.isfinite(loss):
        raise FloatingPointError("Non-finite evaluation loss")

    # Sigmoid preserves ranking. A logit of zero corresponds to probability 0.5.
    auc = float("nan")
    if labels.min() != labels.max():
        auc = float(roc_auc_score(labels.numpy(), scores.numpy()))
    acc = ((scores >= 0) == labels.bool()).float().mean().item()
    return {"loss": loss, "auc": auc, "acc": acc, "count": labels.numel()}


def fit(model, train_loader, val_loader, optimizer, device, epochs, patience):
    """Restore the lowest validation BCE and return its one-based epoch."""
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must both be positive")

    best_loss, best_epoch = math.inf, 0
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val = evaluate(model, val_loader, device)
        print(
            f"Epoch {epoch}/{epochs} train_loss={train_loss:.6f} "
            f"val_loss={val['loss']:.6f} val_auc={val['auc']:.4f} val_acc={val['acc']:.4f}"
        )
        if val["loss"] < best_loss:
            best_loss, best_epoch = val["loss"], epoch
            # Copy even on CPU, where .cpu() alone would share parameter storage.
            best_state = {
                name: tensor.detach().to("cpu", copy=True)
                for name, tensor in model.state_dict().items()
            }
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    return best_epoch
