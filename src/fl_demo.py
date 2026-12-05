"""Lightweight Federated Learning demo with Secure FedAvg (pure NumPy).

* Synthetic 8-class, non-IID client data (nothing from the real dataset is needed).
* Each client trains a tiny softmax-regression model locally.
* Secure aggregation: every client pair (i < j) shares a pseudo-random mask m_ij.
  Client i adds +m_ij, client j adds -m_ij to its (FedAvg-weighted) update, so the
  server only sees masked vectors, yet the masks cancel exactly in the sum.
* Memory: ~264 parameters per client. No torch, no pandas.

Educational simplification: real protocols (e.g. Bonawitz et al.) derive masks via
key agreement and handle client dropouts; here seeds come from a shared RNG.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

N_CLASSES = 8
CANCEL_TOL = 1e-9


@dataclass
class FLConfig:
    n_clients: int = 4
    rounds: int = 5
    local_epochs: int = 2
    lr: float = 0.05
    n_features: int = 32
    mask_scale: float = 1.0
    seed: int = 7


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _unpack(w: np.ndarray, f: int) -> Tuple[np.ndarray, np.ndarray]:
    return w[: f * N_CLASSES].reshape(f, N_CLASSES), w[f * N_CLASSES:]


def _loss_acc(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    W, b = _unpack(w, X.shape[1])
    p = _softmax(X @ W + b)
    loss = float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())
    return loss, float((p.argmax(1) == y).mean())


def make_federated_data(cfg: FLConfig):
    rng = np.random.default_rng(cfg.seed)
    protos = rng.normal(0, 1.0, size=(N_CLASSES, cfg.n_features))

    def sample(n: int, probs: np.ndarray):
        y = rng.choice(N_CLASSES, size=n, p=probs)
        X = protos[y] + rng.normal(0, 2.4, size=(n, cfg.n_features))
        return X, y

    clients = []
    for _ in range(cfg.n_clients):  # non-IID: Dirichlet class skew per client
        probs = rng.dirichlet(np.full(N_CLASSES, 0.6))
        probs = 0.9 * probs + 0.1 / N_CLASSES
        clients.append(sample(int(rng.integers(120, 260)), probs))
    test = sample(800, np.full(N_CLASSES, 1.0 / N_CLASSES))
    return clients, test


def local_train(w: np.ndarray, X: np.ndarray, y: np.ndarray, epochs: int, lr: float, seed: int) -> np.ndarray:
    f = X.shape[1]
    W, b = (a.copy() for a in _unpack(w, f))
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for s in range(0, len(y), 32):
            idx = order[s: s + 32]
            xb, yb = X[idx], y[idx]
            p = _softmax(xb @ W + b)
            p[np.arange(len(yb)), yb] -= 1.0
            p /= len(yb)
            W -= lr * (xb.T @ p)
            b -= lr * p.sum(axis=0)
    return np.concatenate([W.ravel(), b])


def pairwise_masks(n: int, dim: int, scale: float, seed: int, rnd: int) -> List[np.ndarray]:
    """Zero-sum masks: client i gets +m_ij (i<j) and -m_ji (j<i) summed over peers."""
    masks = [np.zeros(dim) for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            m = np.random.default_rng([seed, rnd, i, j]).normal(0.0, scale, size=dim)
            masks[i] += m
            masks[j] -= m
    return masks


def run_federated_simulation(
    cfg: FLConfig, progress: Optional[Callable[[int, int], None]] = None
) -> Dict:
    clients, (Xt, yt) = make_federated_data(cfg)
    f = cfg.n_features
    dim = f * N_CLASSES + N_CLASSES
    sizes = np.array([len(c[1]) for c in clients], dtype=np.float64)
    coef = sizes / sizes.sum()  # FedAvg weights n_k / N
    w_global = np.zeros(dim)
    loss0, acc0 = _loss_acc(w_global, Xt, yt)
    rows: List[Dict] = []

    for r in range(1, cfg.rounds + 1):
        local_w, local_losses = [], []
        for k, (X, y) in enumerate(clients):
            wk = local_train(w_global, X, y, cfg.local_epochs, cfg.lr, seed=cfg.seed * 1000 + r * 10 + k)
            local_w.append(wk)
            local_losses.append(_loss_acc(wk, X, y)[0])

        weighted = [coef[k] * local_w[k] for k in range(cfg.n_clients)]
        masks = pairwise_masks(cfg.n_clients, dim, cfg.mask_scale, cfg.seed, r)
        masked = [weighted[k] + masks[k] for k in range(cfg.n_clients)]  # what the server sees

        w_plain = np.sum(weighted, axis=0)  # reference plain FedAvg
        w_secure = np.sum(masked, axis=0)  # Secure FedAvg aggregate
        mask_residual = float(np.abs(np.sum(masks, axis=0)).max())
        agg_diff = float(np.abs(w_secure - w_plain).max())
        hidden = float(np.mean([np.abs(masked[k] - weighted[k]).mean() for k in range(cfg.n_clients)]))

        w_global = w_secure
        loss, acc = _loss_acc(w_global, Xt, yt)
        rows.append(
            {
                "round": r,
                "client_loss": float(np.mean(local_losses)),
                "global_loss": loss,
                "global_acc": acc,
                "mask_residual": mask_residual,
                "agg_vs_plain": agg_diff,
                "mask_magnitude": hidden,
                "masks_cancelled": bool(mask_residual < CANCEL_TOL and agg_diff < CANCEL_TOL),
            }
        )
        if progress:
            progress(r, cfg.rounds)

    return {
        "config": cfg,
        "client_sizes": [int(s) for s in sizes],
        "initial": {"loss": loss0, "acc": acc0},
        "rounds": rows,
        "all_cancelled": all(x["masks_cancelled"] for x in rows),
        "num_params": dim,
    }