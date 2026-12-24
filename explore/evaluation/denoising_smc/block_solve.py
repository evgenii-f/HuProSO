"""Solvers for the symmetric positive definite block-tridiagonal systems of the Gauss-Newton step of anneal_denoise.py
(diag [..., N, d, d], upper [..., N - 1, d, d] the block (f, f + 1), block (f + 1, f) its transpose, rhs [..., N, d]),
as alternatives to its sequential float64 `thomas`, for speed (the cost task, 2026-12-24):

  thomas32  block Thomas by Cholesky, factors in float32, then `refine` steps of iterative refinement: the residual
            in float64, the correction with the same float32 factors. Sequential over the N blocks, as `thomas`.
  cr64      block cyclic reduction (N padded to a power of 2 with identity blocks): log2 N levels, each batched over
            the blocks it eliminates, instead of N sequential steps; float64, no refinement.
  cr32      the same with the factors in float32 and `refine` steps of refinement.

solve(diag, upper, rhs, method, refine) returns x [..., N, d] in float64 and the number of the systems where a
float32 Cholesky failed and the float64 factors were used instead (0 when none failed).

Check against `thomas` (Mac, from the root):
    PYTHONPATH=src python explore/evaluation/denoising_smc/block_solve.py
"""
import torch


def matvec(diag, upper, x):
    """The block-tridiagonal matrix times x [..., N, d]."""
    y = (diag @ x[..., None])[..., 0]
    y[..., :-1, :] += (upper @ x[..., 1:, :, None])[..., 0]
    y[..., 1:, :] += (upper.transpose(-1, -2) @ x[..., :-1, :, None])[..., 0]
    return y


def chol(a):
    """Cholesky factors and a mask [...] of the matrices where it failed."""
    factor, info = torch.linalg.cholesky_ex(a)
    return factor, info != 0


class Thomas:
    """Block LDL^T-like elimination: S_f = D_f - U_{f-1}^T C_{f-1}, C_f = S_f^-1 U_f, S_f by Cholesky."""

    def __init__(self, diag, upper):
        self.upper, self.factors, self.c = upper, [], []
        self.failed = torch.zeros(diag.shape[:-3], dtype=torch.bool, device=diag.device)
        steps = diag.shape[-3]
        for f in range(steps):
            a = diag[..., f, :, :]
            if f:
                a = a - upper[..., f - 1, :, :].transpose(-1, -2) @ self.c[-1]
            factor, bad = chol(a)
            self.failed |= bad
            self.factors.append(factor)
            if f < steps - 1:
                self.c.append(torch.cholesky_solve(upper[..., f, :, :], factor))

    def __call__(self, rhs):
        r = []
        for f, factor in enumerate(self.factors):
            b = rhs[..., f, :]
            if f:
                b = b - (self.upper[..., f - 1, :, :].transpose(-1, -2) @ r[-1][..., None])[..., 0]
            r.append(torch.cholesky_solve(b[..., None], factor)[..., 0])
        out = [r[-1]]
        for f in range(len(self.factors) - 2, -1, -1):
            out.append(r[f] - (self.c[f] @ out[-1][..., None])[..., 0])
        return torch.stack(out[::-1], -2)


class CyclicReduction:
    """Block cyclic reduction. At a level with N (even) blocks, the odd blocks j are eliminated:
    x_j = D_j^-1 (b_j - U_{j-1}^T x_{j-1} - U_j x_{j+1}), which leaves for the even blocks i = 2k
        D'_k = D_i - U_{i-1}^T D_{i-1}^-1 U_{i-1} - U_i D_{i+1}^-1 U_i^T,   U'_k = -U_i D_{i+1}^-1 U_{i+1},
        b'_k = b_i - U_{i-1}^T D_{i-1}^-1 b_{i-1} - U_i D_{i+1}^-1 b_{i+1}
    (terms with an index outside 0 ... N - 1 left out; U_{N-1} = 0 by padding), again symmetric block-tridiagonal."""

    def __init__(self, diag, upper):
        n, d = diag.shape[-3], diag.shape[-1]
        size = 1 << max(0, (n - 1).bit_length())
        batch = diag.shape[:-3]
        self.n, self.size = n, size
        if size > n:  # pad with identity blocks, no coupling
            eye = torch.eye(d, dtype=diag.dtype, device=diag.device).expand(*batch, size - n, d, d)
            diag = torch.cat([diag, eye], -3)
        upper = torch.cat([upper, upper.new_zeros(*batch, size - n + 1, d, d)], -3)  # size blocks, U_{size-1} = 0
        self.failed = torch.zeros(batch, dtype=torch.bool, device=diag.device)
        self.levels = []
        while diag.shape[-3] > 1:
            m = diag.shape[-3]
            odd_d, odd_u = diag[..., 1::2, :, :], upper[..., 1::2, :, :]  # D_j, U_j (U_j couples j to j + 1)
            left_u = upper[..., 1::2, :, :][..., :-1, :, :]  # U_{2k+1} for k < m/2 - 1: couples 2k+1 to 2k+2
            factor, bad = chol(odd_d)
            self.failed |= bad.any(-1)
            even_u = upper[..., 0::2, :, :]  # U_{2k}: couples 2k to 2k+1
            # B_j = D_j^-1 U_j (to the right even block), A_j = D_j^-1 U_{j-1}^T (to the left even block)
            a = torch.cholesky_solve(even_u.transpose(-1, -2), factor)  # D_{2k+1}^-1 U_{2k}^T
            b = torch.cholesky_solve(odd_u, factor)  # D_{2k+1}^-1 U_{2k+1}
            new_d = diag[..., 0::2, :, :] - even_u @ a  # - U_i D_{i+1}^-1 U_i^T
            new_d[..., 1:, :, :] -= left_u.transpose(-1, -2) @ b[..., :-1, :, :]  # - U_{i-1}^T D_{i-1}^-1 U_{i-1}
            new_u = -(even_u[..., :-1, :, :] @ b[..., :-1, :, :])  # U'_k = -U_{2k} D_{2k+1}^-1 U_{2k+1}
            new_u = torch.cat([new_u, new_u.new_zeros(*batch, 1, *new_u.shape[-2:])], -3)
            self.levels.append((factor, a, b, even_u, left_u))
            diag, upper = new_d, new_u
        top, bad = chol(diag[..., 0, :, :])
        self.failed |= bad
        self.top = top

    def __call__(self, rhs):
        batch, d = rhs.shape[:-2], rhs.shape[-1]
        if self.size > self.n:
            rhs = torch.cat([rhs, rhs.new_zeros(*batch, self.size - self.n, d)], -2)
        stack = []
        for factor, a, b, even_u, left_u in self.levels:
            c = torch.cholesky_solve(rhs[..., 1::2, :, None], factor)[..., 0]  # D_j^-1 b_j
            new = rhs[..., 0::2, :] - (even_u @ c[..., None])[..., 0]
            new[..., 1:, :] -= (left_u.transpose(-1, -2) @ c[..., :-1, :, None])[..., 0]
            stack.append(c)
            rhs = new
        x = torch.cholesky_solve(rhs[..., 0, :, None], self.top)[..., 0][..., None, :]
        for (factor, a, b, even_u, left_u), c in zip(reversed(self.levels), reversed(stack)):
            # x_j = D_j^-1 b_j - D_j^-1 U_{j-1}^T x_{j-1} - D_j^-1 U_j x_{j+1}, j = 2k + 1, x_{j-1} = x_even[k]
            odd = c - (a @ x[..., None])[..., 0]
            right = torch.cat([x[..., 1:, :], torch.zeros_like(x[..., :1, :])], -2)
            odd = odd - (b @ right[..., None])[..., 0]
            full = torch.stack([x, odd], -2).flatten(-3, -2)
            x = full
        return x[..., :self.n, :]


def solve(diag, upper, rhs, method: str, refine: int = 1):
    """x [..., N, d] float64 and the count of systems that fell back to float64 factors."""
    kind = {"thomas32": Thomas, "cr32": CyclicReduction, "cr64": CyclicReduction}[method]
    low = method.endswith("32")
    dtype = torch.float32 if low else torch.float64
    solver = kind(diag.to(dtype), upper.to(dtype))
    fallback = 0
    if low and bool(solver.failed.any()):
        fallback = int(solver.failed.sum())
        solver, low = kind(diag, upper), False
        dtype = torch.float64
    x = solver(rhs.to(dtype)).double()
    if low:
        for _ in range(refine):
            x = x + solver((rhs - matvec(diag, upper, x)).to(dtype)).double()
    return x, fallback


def _check() -> None:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from anneal_denoise import thomas
    torch.manual_seed(0)
    for n, d, scale in ((30, 114, 1.0), (7, 5, 1.0), (30, 114, 1e-4), (1, 3, 1.0), (16, 4, 1.0)):
        # A = M^T M + scale I with M block upper-bidiagonal (blocks P_f on the diagonal, Q_f above): SPD
        p_ = torch.randn(2, n, d, d, dtype=torch.float64) / d ** 0.5
        q_ = torch.randn(2, n, d, d, dtype=torch.float64) / d ** 0.5
        diag = p_.transpose(-1, -2) @ p_ + scale * torch.eye(d, dtype=torch.float64)
        diag[:, 1:] += q_[:, :-1].transpose(-1, -2) @ q_[:, :-1]
        upper = p_[:, :-1].transpose(-1, -2) @ q_[:, :-1]
        rhs = torch.randn(2, n, d, dtype=torch.float64)
        ref = thomas(diag, upper, rhs)
        res = (matvec(diag, upper, ref) - rhs).norm() / rhs.norm()
        line = f"N {n:2d} d {d:3d} scale {scale:g}: thomas residual {res:.1e}"
        for method in ("cr64", "thomas32", "cr32"):
            x, fb = solve(diag, upper, rhs, method)
            line += f"  {method} {(x - ref).norm() / ref.norm():.1e}" + (f" (fallback {fb})" if fb else "")
        print(line)


if __name__ == "__main__":
    _check()
