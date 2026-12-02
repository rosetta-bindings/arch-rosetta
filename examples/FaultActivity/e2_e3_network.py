"""Experiments 2 and 3 -- recovery of a known active set, and its degradation with
noise and with the number of observation points (HDR ch. 11, Validation).

Configuration C2: five faults; the true active set is {0, 1, 2} with coefficients
beta* = (0.7, 0.4, 0.9).  Fault 3 is inactive and parallel to fault 0 at 1.5 km,
the neighbour whose presence in the full network contaminates the uncorrected basis;
fault 4 is inactive and far.  Data: perturbation stress tensors at a grid of points
at 5 km depth, computed from a model containing the true active set only, with its
slip scaled by beta* -- the forward model of eq. activity-forward at the truth.

Three procedures (prescribed loading):
  uncorrected  -- one basis from the full network, one bounded fit, threshold tau
  fixed point  -- alg:activity (re-solve on the retained set until stationary)
  enumeration  -- every subset solved and fitted; the subset with the lowest AICc
"""
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Basis, fit, fixed_point, misfit, obs_grid  # noqa: E402

FAULTS = [dict(center=(0.0, 0.0), strike=0.0, dip=90.0, length=12000.0),
          dict(center=(5000.0, 2000.0), strike=40.0, dip=90.0, length=10000.0),
          dict(center=(-5000.0, -3000.0), strike=150.0, dip=60.0, length=10000.0),
          dict(center=(-1500.0, 1000.0), strike=0.0, dip=90.0, length=8000.0),
          dict(center=(-2000.0, 6000.0), strike=70.0, dip=90.0, length=6000.0)]
TRUE_A = (0, 1, 2)
TRUE_B = {0: 0.7, 1: 0.4, 2: 0.9}
TAU = 0.05
HERE = os.path.dirname(os.path.abspath(__file__))


def aicc(rss, N, k):
    return N * np.log(rss / N) + 2 * k + 2 * k * (k + 1) / max(N - k - 1, 1)


def uncorrected(basis, d, n):
    A = tuple(range(n))
    R = basis.responses(A)
    beta, _, _ = fit(R, A, d)
    kept = tuple(k for k in A if beta[k] > TAU)
    # the uncorrected procedure keeps the full-network responses for the kept faults
    beta2, _, _ = fit(R, kept, d) if kept else ({}, None, None)
    return kept, beta2, misfit(R, beta2, d)


def enumerate_subsets(basis, d, n):
    best = None
    for k in range(1, n + 1):
        for A in itertools.combinations(range(n), k):
            R = basis.responses(A)
            beta, _, _ = fit(R, A, d)
            rss = float(np.sum((sum(beta[f] * R[f] for f in A) - d) ** 2))
            c = aicc(rss, d.size, len(A))
            if best is None or c < best[0]:
                best = (c, A, beta)
    return best[1], best[2]


def err(beta):
    return max(abs(beta.get(k, 0.0) - TRUE_B.get(k, 0.0)) for k in range(len(FAULTS)))


def cov_interval(R, A, beta, d):
    """95 % half-widths from eq. activity-cov on the final active set."""
    K = np.column_stack([R[k] for k in A])
    r = K @ np.array([beta[k] for k in A]) - d
    s2 = float(r @ r) / (d.size - len(A))
    C = s2 * np.linalg.inv(K.T @ K)
    return {k: 1.96 * np.sqrt(C[i, i]) for i, k in enumerate(A)}


def collinearity(R, A):
    K = np.column_stack([R[k] for k in A])
    Kn = K / np.linalg.norm(K, axis=0)
    G = np.abs(Kn.T @ Kn)
    ang = {f"{A[i]}-{A[j]}": float(np.degrees(np.arccos(min(1.0, G[i, j]))))
           for i in range(len(A)) for j in range(i + 1, len(A))}
    return float(np.linalg.cond(K)), ang


def experiment2(X):
    basis = Basis(FAULTS, X)
    n = len(FAULTS)
    Rt = basis.responses(TRUE_A)
    d = sum(TRUE_B[k] * Rt[k] for k in TRUE_A)

    out = {}
    t = time.time(); s0 = basis.nsolves
    A, beta, m = uncorrected(basis, d, n)
    out["uncorrected"] = dict(A=list(A), beta={int(k): float(v) for k, v in beta.items()},
                              misfit=m, err=err(beta), solves=basis.nsolves - s0, time=time.time() - t)
    t = time.time(); s0 = basis.nsolves
    A, beta, hist, m = fixed_point(basis, d, n, tau=TAU)
    out["fixed_point"] = dict(A=list(A), beta={int(k): float(v) for k, v in beta.items()}, misfit=m,
                              err=err(beta), passes=len(hist), history=hist,
                              solves=len(hist) + 1, time=time.time() - t)  # one per pass + verification
    t = time.time(); s0 = len(basis.cache)
    A, beta = enumerate_subsets(basis, d, n)
    out["enumeration"] = dict(A=list(A), beta={int(k): float(v) for k, v in beta.items()},
                              err=err(beta), solves=2 ** n - 1, time=time.time() - t)
    cond, ang = collinearity(basis.responses(tuple(range(n))), tuple(range(n)))
    out["full_basis_cond"], out["full_basis_angles"] = cond, ang
    for k, v in out.items():
        if isinstance(v, dict) and "A" in v:
            print(f"{k:12s} A={v['A']}  beta={ {a: round(b, 3) for a, b in v['beta'].items()} }"
                  f"  |beta-beta*|inf={v['err']:.3e}  solves={v['solves']}", flush=True)
    print(f"cond(K_full)={cond:.1f}  angles={ {k: round(a, 1) for k, a in ang.items()} }")
    return basis, d, out


def experiment3(basis, d, X, noise=(0.0, 0.01, 0.02, 0.05, 0.1, 0.2), nreal=50, nboot=200, seed=1):
    rng = np.random.default_rng(seed)
    n = len(FAULTS)
    scale = float(np.sqrt(np.mean(d ** 2)))
    rows = []
    for eta in noise:
        rec_fp = rec_un = 0
        bias, cover, errs, wrong = [], [], [], {}
        for _ in range(nreal):
            dn = d + eta * scale * rng.standard_normal(d.size)
            A, beta, _, _ = fixed_point(basis, dn, n, tau=TAU)
            Au, _, _ = uncorrected(basis, dn, n)
            rec_fp += A == TRUE_A
            rec_un += Au == TRUE_A
            errs.append(err(beta))
            if A != TRUE_A:
                key = str(list(A))
                wrong[key] = wrong.get(key, 0) + 1
            if A == TRUE_A:
                bias.append([beta[k] - TRUE_B[k] for k in TRUE_A])
                if eta > 0:
                    hw = cov_interval(basis.responses(A), A, beta, dn)
                    cover.append([abs(beta[k] - TRUE_B[k]) <= hw[k] for k in TRUE_A])
        row = dict(noise=eta, recovery_fixed_point=rec_fp / nreal, recovery_uncorrected=rec_un / nreal,
                   median_err=float(np.median(errs)),
                   bias=np.mean(bias, axis=0).tolist() if bias else None,
                   coverage=np.mean(cover, axis=0).tolist() if cover else None, wrong_sets=wrong)
        rows.append(row)
        print(f"noise {eta:4.2f}: recovery fixed-point {row['recovery_fixed_point']:.2f}"
              f" uncorrected {row['recovery_uncorrected']:.2f}  median err {row['median_err']:.3f}"
              f"  coverage {row['coverage']}  wrong {wrong}", flush=True)

    # bootstrap against eq. activity-cov at one noise level, on the true set
    eta = 0.05
    dn = d + eta * scale * rng.standard_normal(d.size)
    R = basis.responses(TRUE_A)
    beta, _, _ = fit(R, TRUE_A, dn)
    hw = cov_interval(R, TRUE_A, beta, dn)
    npt = d.size // 6
    boot = []
    for _ in range(nboot):
        idx = rng.integers(0, npt, npt)
        rows6 = (idx[:, None] * 6 + np.arange(6)).ravel()
        Rb = {k: R[k][rows6] for k in TRUE_A}
        bb, _, _ = fit(Rb, TRUE_A, dn[rows6])
        boot.append([bb[k] for k in TRUE_A])
    boot = np.array(boot)
    bootstrap = dict(noise=eta, cov_halfwidth=[float(hw[k]) for k in TRUE_A],
                     boot_halfwidth=(1.96 * boot.std(axis=0)).tolist())
    print(f"95% half-widths at noise {eta}: covariance {bootstrap['cov_halfwidth']}"
          f"  bootstrap {bootstrap['boot_halfwidth']}")

    # fewer observation points (noise 5 %)
    sparse = []
    for m in (159, 80, 40, 20, 10):
        if m > len(X):
            continue
        rec, wrong = 0, {}
        for _ in range(nreal):
            sel = np.sort(rng.choice(len(X), m, replace=False))
            rows6 = (sel[:, None] * 6 + np.arange(6)).ravel()
            sub = _SubBasis(basis, rows6)
            dn = d[rows6] + eta * scale * rng.standard_normal(rows6.size)
            A, _, _, _ = fixed_point(sub, dn, n, tau=TAU)
            rec += A == TRUE_A
            if A != TRUE_A:
                wrong[str(list(A))] = wrong.get(str(list(A)), 0) + 1
        sparse.append(dict(n_points=m, recovery=rec / nreal, wrong_sets=wrong))
        print(f"{m:4d} points, noise {eta}: recovery {rec / nreal:.2f}  wrong {wrong}", flush=True)
    return dict(noise=rows, bootstrap=bootstrap, sparse=sparse)


class _SubBasis:
    """The cached basis restricted to a subset of the data rows."""

    def __init__(self, basis, rows):
        self.b, self.rows = basis, rows

    def responses(self, A):
        return {k: v[self.rows] for k, v in self.b.responses(A).items()}


def main():
    X = obs_grid(FAULTS)
    print(f"{len(X)} observation points, {6 * len(X)} data")
    basis, d, e2 = experiment2(X)
    e3 = experiment3(basis, d, X)
    json.dump(dict(faults=FAULTS, true_A=TRUE_A, true_beta=TRUE_B, tau=TAU, n_obs=len(X),
                   e2=e2, e3=e3), open(os.path.join(HERE, "e2_e3_network.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
