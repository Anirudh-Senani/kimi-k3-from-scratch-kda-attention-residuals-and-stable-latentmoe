"""
Kimi K3 from Scratch: KDA, Attention Residuals, and Stable LatentMoE scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Mini Kimi K3 in PyTorch: KDA + Gated MLA + AttnRes + Stable LatentMoE."""

import numpy as np
import torch


def main():
    def T(a):
        return torch.from_numpy(np.asarray(a, dtype=np.float64))

    rng = np.random.default_rng(0)

    # --- KDA: chunkwise form must equal the recurrence ---
    Tn, dk, dv = 12, 4, 3
    q = T(rng.normal(size=(Tn, dk)))
    k_np = rng.normal(size=(Tn, dk))
    k = T(k_np / np.sqrt((k_np * k_np).sum(-1, keepdims=True) + 1e-6))
    v = T(rng.normal(size=(Tn, dv)))
    alpha = lower_bounded_decay(T(rng.normal(size=(Tn, dk))), 0.0)
    beta = torch.sigmoid(T(rng.normal(size=Tn)))
    O_rec, S_rec = kda_recurrence(q, k, v, alpha, beta)
    O_ch, S_ch = kda_chunkwise(q, k, v, alpha, beta, chunk_size=4)
    print("chunkwise == recurrence:", bool(torch.allclose(O_ch, O_rec, atol=1e-9)))
    print("alpha bounds ok:", bool((alpha >= np.exp(-5.0) - 1e-12).all() and (alpha < 1.0).all()))

    # --- SiTU-GLU boundedness ---
    big = T(rng.normal(size=(10, 6)) * 1000)
    out = situ_glu(big, T(rng.normal(size=(6, 5))), T(rng.normal(size=(6, 5))))
    print("SiTU-GLU max |out| (bound 100):", round(float(out.abs().max()), 2))

    # --- Quantile Balancing on the demo batch ---
    s = T(1.0 / (1.0 + np.exp(-np.random.default_rng(12).normal(size=(16, 4)) * 2)))
    before = np.bincount(np.argsort(-s.numpy(), axis=1)[:, :1].ravel(), minlength=4)
    b1 = quantile_balance_update(s, T(np.zeros(4)), 1)
    after = np.bincount(np.argsort(-(s.numpy() + b1.numpy()), axis=1)[:, :1].ravel(), minlength=4)
    print("QB loads before:", before.tolist(), "after:", after.tolist())

    # --- Per-head Muon ---
    G = rng.normal(size=(16, 8))
    M_np = G.copy(); M_np[:, :4] *= 100.0
    M = T(M_np)
    ph = per_head_muon(M, 2, n_iters=3)
    fu = newton_schulz(M, n_iters=3)
    print("per-head norm ratio:",
          round(float(torch.linalg.norm(ph[:, 4:]) / torch.linalg.norm(ph[:, :4])), 3),
          "| full-matrix:",
          round(float(torch.linalg.norm(fu[:, 4:]) / torch.linalg.norm(fu[:, :4])), 3))

    # --- The mini model, end to end ---
    print("schedule:", hybrid_schedule(1))
    logits = mini_k3_forward([1, 5, 3, 7, 2, 0], seed=0)
    print("logits shape:", tuple(logits.shape), "finite:", bool(torch.isfinite(logits).all()))
    edited = mini_k3_forward([1, 5, 3, 7, 2, 9], seed=0)
    print("causal end-to-end:", bool(torch.allclose(logits[:5], edited[:5])))
    print("next-token argmax per position:", logits.argmax(dim=1).tolist())


if __name__ == "__main__":
    main()

