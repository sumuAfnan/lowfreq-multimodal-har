"""Shared helpers for the ABC 2027 revision ablations (MM-Fit and NCAR/CARECOM).

The TCN here is architecturally identical to the TCN + attention models in
mmfit_loso_lowfreq.py and ncar_loso_lowfreq.py, but the number of input
branches follows the modalities that are switched on, so the same model can be
used for modality ablations.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 123


class TcnBranch(nn.Module):
    def __init__(self, input_channels: int, hidden: int = 32):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(input_channels, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=4, dilation=4), nn.ReLU(),
        )

    def forward(self, sequence):
        return self.network(sequence.transpose(1, 2)).transpose(1, 2)


class BranchTcnAttention(nn.Module):
    """One dilated TCN branch per channel group, 4-head self-attention, mean pooling."""

    def __init__(self, splits: list[int], n_classes: int, hidden: int = 32):
        super().__init__()
        self.splits = [int(s) for s in splits]
        self.branches = nn.ModuleList([TcnBranch(count, hidden) for count in self.splits])
        width = hidden * len(self.splits)
        self.attention = nn.MultiheadAttention(width, num_heads=4, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.classifier = nn.Linear(width, n_classes)

    def forward(self, sequence):
        parts, start = [], 0
        for branch, count in zip(self.branches, self.splits):
            parts.append(branch(sequence[:, :, start:start + count]))
            start += count
        encoded = torch.cat(parts, dim=-1)
        attended, _ = self.attention(encoded, encoded, encoded, need_weights=False)
        return self.classifier(self.norm(encoded + attended).mean(dim=1))


def fit_predict_tcn(x_train, y_train, x_test, splits, n_classes, epochs, batch_size, learning_rate):
    """Train with sqrt-balanced class weights (as in the paper) and predict.

    x_train / x_test: (windows, timesteps, channels), already standardised and
    free of NaN. Returns predictions, inference ms per window, loss history and
    the number of trainable parameters.
    """
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_x = torch.from_numpy(np.ascontiguousarray(x_train)).float()
    test_x = torch.from_numpy(np.ascontiguousarray(x_test)).float()
    train_y = torch.from_numpy(np.asarray(y_train)).long()
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    model = BranchTcnAttention(splits, n_classes).to(device)
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    weights = np.sqrt(len(y_train) / (n_classes * np.maximum(counts, 1)))
    weights /= weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    history = []
    for _ in range(epochs):
        model.train(); running = 0.0
        for sequence, target in loader:
            sequence, target = sequence.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(sequence), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.item() * len(target)
        history.append(running / max(len(train_y), 1))
    model.eval(); chunks = []
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(test_x), batch_size):
            chunks.append(model(test_x[start:start + batch_size].to(device)).argmax(1).cpu())
    elapsed = time.perf_counter() - started
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    prediction = torch.cat(chunks).numpy() if chunks else np.zeros(0, int)
    return prediction, 1000 * elapsed / max(len(test_x), 1), history, int(parameters)


def timed_predict(model, x):
    started = time.perf_counter()
    prediction = model.predict(x)
    return np.asarray(prediction).astype(int), 1000 * (time.perf_counter() - started) / max(len(x), 1)


def summarise_folds(folds, metric_names):
    return ({m: float(folds[m].mean()) for m in metric_names},
            {m: float(folds[m].std(ddof=1)) if len(folds) > 1 else 0.0 for m in metric_names})
