"""Small reusable loops. Training and validation reject the wrong split."""

import math
import torch
from torch import nn


def _batch(batch, device, allowed_splits=None):
    if allowed_splits is not None and not set(batch["split"]).issubset(allowed_splits):
        raise ValueError(f"Only {sorted(allowed_splits)} allowed in this loop")
    x, y = batch["x"].to(device), batch["y"].to(device)
    if x.dtype != torch.float32 or x.ndim != 4 or tuple(x.shape[1:]) != (1, 116, 116):
        raise ValueError("Data boundary requires float32 [B,1,116,116]")
    if y.dtype != torch.long or y.shape != (len(x),) or not torch.all((y == 0) | (y == 1)):
        raise ValueError("Targets must be torch.long [B] with 0=TD, 1=ASD")
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite connectivity")
    return x, y


def _check_logits(logits, n):
    if logits.shape != (n, 2) or not torch.isfinite(logits).all():
        raise ValueError("Model must return finite [B,2] raw logits")


def _statistics(total_loss, denominator, confusion):
    if denominator == 0 or confusion.sum() == 0:
        raise ValueError("Empty loader")
    counts = confusion.sum(1)
    if torch.any(counts == 0):
        raise ValueError("Train/validation metrics require both canonical classes")
    return {"loss": total_loss / denominator,
            "accuracy": float(confusion.diag().sum() / confusion.sum()),
            "balanced_accuracy": float((confusion.diag() / counts).mean()),
            "n_samples": int(confusion.sum())}


def train_one_epoch(model, loader, optimizer, device, class_weights=None):
    """Optimize only train rows; log global weighted CE (unweighted by default)."""
    model.train()
    weights = None if class_weights is None else torch.as_tensor(
        class_weights, dtype=torch.float32, device=device)
    if weights is not None and (weights.shape != (2,) or not torch.isfinite(weights).all()
                                or not (weights > 0).all()):
        raise ValueError("class_weights must be two finite positive weights [TD, ASD]")
    criterion = nn.CrossEntropyLoss(weight=weights, reduction="none")
    total, denominator = 0., 0.
    confusion = torch.zeros((2, 2), dtype=torch.float64)
    for batch in loader:
        x, y = _batch(batch, device, {"train"})
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        _check_logits(logits, len(y))
        losses = criterion(logits, y)
        denom = float(len(y)) if weights is None else float(weights[y].sum().item())
        loss = losses.sum() / denom
        if not math.isfinite(loss.item()):
            raise ValueError("Non-finite training loss")
        loss.backward()
        if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
               for parameter in model.parameters()):
            optimizer.zero_grad(set_to_none=True)
            raise ValueError("Non-finite training gradients; optimizer update refused")
        optimizer.step()
        total += float(losses.detach().sum().item())
        denominator += denom
        confusion += torch.bincount((y * 2 + logits.argmax(1)).detach().cpu(), minlength=4).reshape(2, 2)
    return _statistics(total, denominator, confusion)


@torch.no_grad()
def validate(model, loader, device):
    """Unweighted sample-mean CE on validation only, including a short last batch."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total, n = 0., 0
    confusion = torch.zeros((2, 2), dtype=torch.float64)
    for batch in loader:
        x, y = _batch(batch, device, {"validation"})
        logits = model(x)
        _check_logits(logits, len(y))
        total += float(criterion(logits, y).item())
        n += len(y)
        confusion += torch.bincount((y * 2 + logits.argmax(1)).cpu(), minlength=4).reshape(2, 2)
    return _statistics(total, n, confusion)


@torch.no_grad()
def predict_logits(model, loader, device):
    """Return metadata and logits together; never infer IDs from loader order."""
    model.eval()
    rows = []
    for batch in loader:
        x, y = _batch(batch, device)
        logits = model(x)
        _check_logits(logits, len(y))
        for i, (target, values) in enumerate(zip(y.cpu().tolist(), logits.cpu().tolist())):
            row = {"subject_id": str(batch["subject_id"][i]), "split": str(batch["split"][i]),
                   "y_true": target, "logit_td": values[0], "logit_asd": values[1]}
            for field in ("site_id", "age"):
                if field in batch:
                    value = batch[field][i]
                    row[field] = value.item() if isinstance(value, torch.Tensor) else value
            rows.append(row)
    if not rows:
        raise ValueError("Cannot export an empty loader")
    return rows
