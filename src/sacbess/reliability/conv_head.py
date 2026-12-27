"""Alternative S3 head: causal 1-D CNN over the last 24 hours of features. Not used in the main study."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .features import FEAT_DIM, N_SENSOR

WINDOW = 96  # 24 h


def build_conv_head(width: int = 64, emb_dim: int = 4, kernel: int = 5, layers: int = 3):
    """Causal CNN shared across channels, plus a channel embedding."""
    import torch
    from torch import nn

    class CausalConv(nn.Conv1d):
        def __init__(self, c_in, c_out):
            super().__init__(c_in, c_out, kernel, padding=0)
            self.left_pad = kernel - 1

        def forward(self, x):
            x = nn.functional.pad(x, (self.left_pad, 0))
            return super().forward(x)

    class ConvHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(N_SENSOR, emb_dim)
            widths = [FEAT_DIM + emb_dim] + [width] * layers
            self.trunk = nn.Sequential(
                *[CausalConv(width_in, width_out) for width_in, width_out in zip(widths[:-1], widths[1:])]
            )
            self.out = nn.Linear(width, 1)

        def forward(self, feats, channel_ids):
            """feats (batch, channel, time, feature) -> logits (batch, channel, time)."""
            n_batch, n_channels, n_steps, _ = feats.shape
            channel_emb = self.embed(channel_ids)[None, :, None, :].expand(n_batch, n_channels, n_steps, emb_dim)
            x = torch.cat([feats, channel_emb], dim=-1).permute(0, 1, 3, 2)
            x = x.reshape(n_batch * n_channels, x.shape[2], n_steps)
            hidden = self.trunk(x)
            hidden = hidden.permute(0, 2, 1).reshape(n_batch, n_channels, n_steps, -1)
            return self.out(hidden).squeeze(-1)

    return ConvHead()


def train_conv_head(
    feats: np.ndarray,
    mask: np.ndarray,
    out_path: str | Path,
    epochs: int = 12,
    batch_eps: int = 8,
    lr: float = 1e-3,
    seed: int = 0,
    width: int = 64,
    val_frac: float = 0.1,
    device: str = "auto",
) -> dict:
    """Train on features (N, T, 8, 6) and masks (N, T, 8); saves the best epoch."""
    import torch
    from torch import nn

    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch_device = torch.device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    n = len(feats)
    order_all = rng.permutation(n)
    n_val = max(int(n * val_frac), 1)
    val_idx, train_idx = order_all[:n_val], order_all[n_val:]

    head = build_conv_head(width=width).to(torch_device)
    train_mask = mask[train_idx].astype(np.float32)
    pos_weight = torch.tensor(
        [min((1 - train_mask).mean() / max(train_mask.mean(), 1e-6), 4.0)], dtype=torch.float32, device=torch_device
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    channel_ids = torch.arange(N_SENSOR, device=torch_device)

    def make_batch(episodes):
        x = torch.tensor(feats[episodes], dtype=torch.float32, device=torch_device).permute(0, 2, 1, 3)
        y = torch.tensor(mask[episodes], dtype=torch.float32, device=torch_device).permute(0, 2, 1)
        return x, y

    x_val, y_val = make_batch(val_idx)
    best_val, best_state = float("inf"), None
    for epoch in range(epochs):
        head.train()
        order = rng.permutation(len(train_idx))
        losses = []
        for start in range(0, len(order), batch_eps):
            episodes = train_idx[order[start : start + batch_eps]]
            x, y = make_batch(episodes)
            optimizer.zero_grad()
            logits = head(x, channel_ids)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        head.eval()
        with torch.no_grad():
            val_loss = float(nn.functional.binary_cross_entropy_with_logits(head(x_val, channel_ids), y_val))
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        print(f"  conv epoch {epoch + 1}: train {np.mean(losses):.4f} val {val_loss:.4f}")
    head.load_state_dict(best_state)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"kind": "conv", "state_dict": head.state_dict(), "width": width, "window": WINDOW, "val_bce": best_val},
        out_path,
    )
    return {
        "val_bce": best_val,
        "n_train": int(len(train_idx) * feats.shape[1] * N_SENSOR),
        "path": str(out_path),
        "width": width,
        "device": str(torch_device),
    }


class FrozenConvHead:
    """Loads a trained CNN head; keeps a rolling window of features per episode."""

    def __init__(self, path: str | Path):
        import torch

        self.torch = torch
        checkpoint = torch.load(path, map_location="cpu")
        assert checkpoint.get("kind", "conv") == "conv", f"not a conv head checkpoint: {checkpoint.get('kind')}"
        self.window = int(checkpoint.get("window", WINDOW))
        self.head = build_conv_head(width=int(checkpoint.get("width", 64)))
        self.head.load_state_dict(checkpoint["state_dict"])
        self.head.eval()
        self._buf: list[np.ndarray] = []
        self._ch = torch.arange(N_SENSOR)

    def reset(self) -> None:
        self._buf = []

    def _forward(self, feats: np.ndarray) -> np.ndarray:
        """Features (T, 8, 6) -> corruption probability (T, 8)."""
        with self.torch.no_grad():
            batch = self.torch.tensor(feats[None], dtype=self.torch.float32).permute(0, 2, 1, 3)
            corruption_prob = self.torch.sigmoid(self.head(batch, self._ch))[0].numpy().T
        return corruption_prob

    def predict_reliability(self, feats: np.ndarray) -> np.ndarray:
        """Append new features to the window and return 1 - p(corrupted)."""
        single = feats.ndim == 2
        batch = feats[None] if single else feats
        n_new = batch.shape[0]
        self._buf.extend(list(batch))
        if len(self._buf) > self.window:
            self._buf = self._buf[-self.window :]
        corruption_prob = self._forward(np.stack(self._buf))
        reliability = 1.0 - corruption_prob
        return reliability[-1] if single else reliability[-n_new:]

    def predict_corruption_prob(self, feats: np.ndarray) -> np.ndarray:
        """Score a whole feature sequence (T, 8, 6) at once."""
        return self._forward(feats)
