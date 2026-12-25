"""The PyTorch model: a small network that turns one payment into one risk score."""
import copy

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn


class FraudNet(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray, hidden: list[int], dropout: float):
        super().__init__()
        # Saved inside the model, so new payments are always scaled like the training data.
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        layers, size = [], len(mean)
        for width in hidden:
            layers += [nn.Linear(size, width), nn.ReLU(), nn.Dropout(dropout)]
            size = width
        self.layers = nn.Sequential(*layers, nn.Linear(size, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns a raw number (logit). Use predict() to get a score from 0 to 1."""
        return self.layers((x - self.mean) / self.std).squeeze(1)


@torch.no_grad()
def predict(model: FraudNet, x: np.ndarray) -> np.ndarray:
    model.eval()  # switches dropout off
    parts = [torch.sigmoid(model(batch)) for batch in torch.tensor(x).split(65536)]
    return torch.cat(parts).numpy()


def train(x, y, x_val, y_val, hidden, dropout, learning_rate, fraud_weight,
          batch_size=4096, max_epochs=30, patience=5, seed=0, log=print):
    """Train until validation PR-AUC has not improved for `patience` epochs."""
    torch.manual_seed(seed)
    std = x.std(axis=0)
    model = FraudNet(x.mean(axis=0), np.where(std > 0, std, 1), hidden, dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    # Fraud is rare, so one missed fraud costs more than one false alarm.
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(fraud_weight)))
    x, y = torch.tensor(x), torch.tensor(y, dtype=torch.float32)

    best_score, best_epoch, best_weights = -1.0, 0, None
    for epoch in range(1, max_epochs + 1):
        model.train()
        total = 0.0
        for rows in torch.randperm(len(x)).split(batch_size):
            loss = loss_function(model(x[rows]), y[rows])  # 1. how wrong are we?
            optimizer.zero_grad()
            loss.backward()                                # 2. which way should each weight move?
            optimizer.step()                               # 3. move the weights a little
            total += loss.item() * len(rows)
        score = average_precision_score(y_val, predict(model, x_val))
        log(epoch, total / len(x), score)
        if score > best_score:
            best_score, best_epoch, best_weights = score, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_weights)
    return model, best_epoch
