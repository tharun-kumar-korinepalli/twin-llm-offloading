from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

METHODS = ("highs", "highs-ds", "highs-ipm")


@dataclass
class Problem:
    rate: np.ndarray
    p_edge: np.ndarray
    p_cloud: np.ndarray
    k_cloud: np.ndarray
    mu: np.ndarray
    type_class: np.ndarray
    lam: np.ndarray
    target: float

    @property
    def levels(self):
        return self.rate.shape[0] - 1

    @property
    def n_types(self):
        return self.rate.shape[1]


@dataclass
class Solution:
    y: np.ndarray
    u: np.ndarray
    attainment: np.ndarray
    cost_rate: float
    status: str

    def admission(self, eps=1e-12):
        levels, types = self.u.shape
        a = np.zeros((levels, types))
        live = self.y[:levels] > eps
        a[live] = np.clip(self.u[live] / self.y[:levels][live, None], 0.0, 1.0)
        return a, live


def _layout(pr):
    M, J, K = pr.levels, pr.n_types, len(pr.lam)
    ny, nu = M + 1, M * J
    iy = np.arange(ny)
    iu = ny + np.arange(nu).reshape(M, J) if M > 0 else np.zeros((0, J), dtype=int)
    is_ = ny + nu + np.arange(K)
    return ny + nu + K, iy, iu, is_


def _rows(pr, iy, iu, is_, nvar):
    M, J = pr.levels, pr.n_types
    eq_r, eq_c, eq_v = [], [], []
    for m in range(M):
        eq_r += [m] * J + [m]
        eq_c += list(iu[m]) + [iy[m + 1]]
        eq_v += list(pr.rate[m]) + [-pr.mu[m + 1]]
    eq_r += [M] * (M + 1)
    eq_c += list(iy)
    eq_v += [1.0] * (M + 1)
    a_eq = sparse.csr_matrix((eq_v, (eq_r, eq_c)), shape=(M + 1, nvar))
    b_eq = np.zeros(M + 1)
    b_eq[M] = 1.0
    ub_r, ub_c, ub_v = [], [], []
    row = 0
    for m in range(M):
        for j in range(J):
            ub_r += [row, row]
            ub_c += [iu[m, j], iy[m]]
            ub_v += [1.0, -1.0]
            row += 1
    active = []
    for k, lam_k in enumerate(pr.lam):
        if lam_k <= 0:
            continue
        cols, vals = [is_[k]], [1.0]
        for j in np.flatnonzero(pr.type_class == k):
            for m in range(M):
                cols += [iu[m, j], iy[m]]
                vals += [-pr.rate[m, j] * (pr.p_edge[m, j] - pr.p_cloud[m, j]) / lam_k,
                         -pr.rate[m, j] * pr.p_cloud[m, j] / lam_k]
            cols.append(iy[M])
            vals.append(-pr.rate[M, j] * pr.p_cloud[M, j] / lam_k)
        ub_r += [row] * len(cols)
        ub_c += cols
        ub_v += vals
        active.append(k)
        row += 1
    a_ub = sparse.csr_matrix((ub_v, (ub_r, ub_c)), shape=(row, nvar))
    return a_eq, b_eq, a_ub, np.zeros(row), active


def _cost_vector(pr, iy, iu, nvar):
    M = pr.levels
    c = np.zeros(nvar)
    for m in range(M):
        c[iy[m]] += float(np.dot(pr.rate[m], pr.k_cloud[m]))
        c[iu[m]] -= pr.rate[m] * pr.k_cloud[m]
    c[iy[M]] += float(np.dot(pr.rate[M], pr.k_cloud[M]))
    return c


def solve(pr, tol=1e-9):
    nvar, iy, iu, is_ = _layout(pr)
    a_eq, b_eq, a_ub, b_ub, active = _rows(pr, iy, iu, is_, nvar)
    bounds = [(0.0, None)] * nvar
    for k in range(len(pr.lam)):
        bounds[is_[k]] = (0.0, pr.target if k in active else 0.0)
    first = np.zeros(nvar)
    first[is_] = -pr.lam / max(float(pr.lam.sum()), 1e-300)
    for method in METHODS:
        r1 = linprog(first, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method=method)
        if r1.status == 0:
            break
    if r1.status != 0:
        raise RuntimeError(f"stage 1 failed: {r1.message}")
    s_star = r1.x[is_]
    for k in active:
        bounds[is_[k]] = (max(0.0, s_star[k] - tol), pr.target)
    cost = _cost_vector(pr, iy, iu, nvar)
    for method in METHODS:
        r2 = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method=method)
        if r2.status == 0:
            break
    x = r2.x if r2.status == 0 else r1.x
    y = np.clip(x[iy], 0.0, None)
    u = np.clip(x[iu], 0.0, None) if pr.levels > 0 else np.zeros((0, pr.n_types))
    return Solution(y=y, u=u, attainment=attainment(pr, y, u), cost_rate=float(cost @ x),
                    status="optimal" if r2.status == 0 else f"stage1 only: {r2.message}")


def attainment(pr, y, u):
    out = np.full(len(pr.lam), np.nan)
    for k, lam_k in enumerate(pr.lam):
        if lam_k <= 0:
            continue
        total = 0.0
        for j in np.flatnonzero(pr.type_class == k):
            if pr.levels > 0:
                total += float(np.sum(pr.rate[:-1, j] * (u[:, j] * (pr.p_edge[:, j] - pr.p_cloud[:-1, j])
                                                         + y[:-1] * pr.p_cloud[:-1, j])))
            total += pr.rate[-1, j] * y[-1] * pr.p_cloud[-1, j]
        out[k] = total / lam_k
    return out


def stationary(rate_admit, mu):
    M = len(rate_admit)
    w = np.ones(M + 1)
    for m in range(M):
        w[m + 1] = w[m] * rate_admit[m] / mu[m + 1] if mu[m + 1] > 0 else 0.0
    return w / w.sum()
