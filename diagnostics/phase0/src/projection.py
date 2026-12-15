"""Linear-subspace projection applied to every token:  x_i <- (I - P) x_i,  P = orthogonal projector
onto the row space of W (computed with QR for stability, equivalent to W^T (W W^T)^+ W).

Works on torch tensors of shape [..., D] (cached-feature path and online rollout path alike)."""
import numpy as np
import torch


def _basis(W, tol=1e-6):
    """Orthonormal basis Q [D, r] of the row space of W [k, D], via SVD (rank-revealing; robust for
    k > D and near-dependent rows; un-pivoted QR mis-estimated the rank in testing).
    Equivalent to the projector W^T (W W^T)^+ W of the instructions."""
    W = torch.as_tensor(W, dtype=torch.float64)
    U, S, _ = torch.linalg.svd(W.T, full_matrices=False)       # W^T = U S V^T
    r = int((S > tol * S.max()).sum()) if S.numel() else 0
    return U[:, :r]


def projector(W):
    Q = _basis(W)
    return Q @ Q.T                                    # [D, D] float64


def project_out(tokens, W):
    """tokens [..., D]; W [k, D] (e.g. a probe's linear weight in raw token space)."""
    Q = _basis(W).to(tokens.device, torch.float32)
    x = tokens.float()
    return (x - (x @ Q) @ Q.T).to(tokens.dtype)


def random_basis(dim, rank, seed):
    g = torch.Generator().manual_seed(int(seed))
    A = torch.randn(dim, rank, generator=g, dtype=torch.float64)
    Q, _ = torch.linalg.qr(A)
    return Q.T                                        # [rank, D] orthonormal rows


def project_out_random(tokens, rank, seed):
    """Control: project out a random subspace of the same rank."""
    return project_out(tokens, random_basis(tokens.shape[-1], rank, seed))


def rank_of(W, tol=1e-6):
    return _basis(W, tol).shape[1]


class TokenIntervention:
    """Callable hook tokens[...,D] -> tokens with a fixed subspace projected out.
    Use TokenIntervention.from_probe(W) or TokenIntervention.random(dim, rank, seed)."""

    def __init__(self, basis_rows, desc):
        self.B = torch.as_tensor(basis_rows, dtype=torch.float64)   # [r, D] (any spanning rows)
        self.rank = rank_of(self.B)
        self.desc = desc

    @classmethod
    def from_probe(cls, W, desc="probe"):
        return cls(W, desc)

    @classmethod
    def random(cls, dim, rank, seed):
        return cls(random_basis(dim, rank, seed), f"random(rank={rank},seed={seed})")

    def __call__(self, tokens):
        return project_out(tokens, self.B)
