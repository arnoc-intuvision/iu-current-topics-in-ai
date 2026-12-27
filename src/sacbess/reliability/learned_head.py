"""S3: MLP that predicts the corruption probability of each channel. Trained offline, then frozen."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .features import FEAT_DIM, N_SENSOR


def build_head(hidden: int = 512, emb_dim: int = 4):
    """MLP over the features of one channel plus a channel embedding."""
    import torch
    from torch import nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(N_SENSOR, emb_dim)
            self.net = nn.Sequential(
                nn.Linear(FEAT_DIM + emb_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, max(hidden // 2, 16)),
                nn.ReLU(),
                nn.Linear(max(hidden // 2, 16), 1),
            )

        def forward(self, feats, channel_ids):
            x = torch.cat([feats, self.embed(channel_ids)], dim=-1)
            return self.net(x).squeeze(-1)

    return Head()


def train_head(
    feats: np.ndarray,
    mask: np.ndarray,
    out_path: str | Path,
    epochs: int = 12,
    batch_size: int = 4096,
    lr: float = 1e-3,
    seed: int = 0,
    val_frac: float = 0.1,
    hidden: int = 512,
) -> dict:
    """Train on features (N, 8, 6) and ground-truth masks (N, 8); saves the best epoch."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(feats)
    order_all = rng.permutation(n)
    n_val = max(int(n * val_frac), 1)
    val_idx, train_idx = order_all[:n_val], order_all[n_val:]

    head = build_head(hidden=hidden)

    def to_tensors(rows):
        x = torch.tensor(feats[rows].reshape(-1, FEAT_DIM), dtype=torch.float32)
        y = torch.tensor(mask[rows].reshape(-1), dtype=torch.float32)
        channel_ids = torch.tensor(np.tile(np.arange(N_SENSOR), len(y) // N_SENSOR), dtype=torch.long)
        return x, y, channel_ids

    x_train, y_train, channels_train = to_tensors(train_idx)
    x_val, y_val, channels_val = to_tensors(val_idx)
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    ratio = float(n_neg / n_pos) if n_pos > 0 else 1.0
    pos_weight = torch.tensor([min(ratio, 4.0)])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)

    best_val = float("inf")
    best_state = None
    for epoch in range(epochs):
        head.train()
        order = torch.randperm(len(x_train))
        losses = []
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            optimizer.zero_grad()
            logits = head(x_train[rows], channels_train[rows])
            loss = loss_fn(logits, y_train[rows])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        head.eval()
        with torch.no_grad():
            val_loss = float(nn.functional.binary_cross_entropy_with_logits(head(x_val, channels_val), y_val))
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": head.state_dict(), "hidden": hidden}, out_path)
    return {"val_bce": best_val, "n_train": len(x_train), "path": str(out_path), "hidden": hidden}


class FrozenHead:
    """Loads a trained head for inference."""

    def __init__(self, path: str | Path):
        import torch

        self.torch = torch
        checkpoint = torch.load(path, map_location="cpu")
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            hidden = int(checkpoint.get("hidden", 512))
            state = checkpoint["state_dict"]
        else:  # older checkpoint format
            hidden = 32
            state = checkpoint
        self.head = build_head(hidden=hidden)
        self.head.load_state_dict(state)
        self.head.eval()

    def predict_reliability(self, feats: np.ndarray) -> np.ndarray:
        """Return 1 - p(corrupted) for features of shape (8, 6) or (T, 8, 6)."""
        single = feats.ndim == 2
        batch = feats[None] if single else feats
        inputs = self.torch.tensor(batch.reshape(-1, FEAT_DIM), dtype=self.torch.float32)
        channel_ids = self.torch.tile(self.torch.arange(N_SENSOR), (batch.shape[0],))
        with self.torch.no_grad():
            corruption_prob = self.torch.sigmoid(self.head(inputs, channel_ids)).numpy()
        reliability = 1.0 - corruption_prob
        reliability = reliability.reshape(batch.shape[0], batch.shape[1])
        return reliability[0] if single else reliability
