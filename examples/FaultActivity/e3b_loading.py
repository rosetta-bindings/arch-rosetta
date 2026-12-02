"""Experiment 3, unknown loading -- what separates the activity from the loading
(HDR ch. 11, section 'Recovering the loading as well').

The chapter argues that the only confusing transformation is (alpha, beta) ->
(s alpha, beta / s), which leaves the perturbation unchanged but not the direct term
sigma^R(alpha).  Prediction: beta is well separated from the loading by observations
far from the faults, where the direct term dominates, and poorly by observations in
the near field.  Test on the true active set of e2_e3_network (faults 0, 1, 2):

  * six unit loadings (1 MPa), one coupled solve each, per-fault responses;
  * total stress data sigma = alpha* + sum_i alpha*_i sum_f beta*_f sigma^(i,f);
  * linearised covariance of (alpha, beta) at the truth for near / far point sets
    -> correlation between the loading scale and beta, and beta standard errors;
  * alternating minimisation (bounded LSQ in alpha, bounded LSQ in beta) from a
    perturbed start, with 5 % noise, 20 realisations per set.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import lsq_linear

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import STRESS, Net, flat6, mesh, obs_grid, tensor  # noqa: E402
from e2_e3_network import FAULTS, TRUE_A, TRUE_B  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MPA = 1e6


def distance_to_faults(X, faults):
    dmin = np.full(len(X), np.inf)
    for f in faults:
        _, _, c, _ = mesh(f, h=250.0)
        for i in range(0, len(X), 200):
            D = np.linalg.norm(X[i:i + 200, None, :] - c[None, :, :], axis=2).min(axis=1)
            dmin[i:i + 200] = np.minimum(dmin[i:i + 200], D)
    return dmin


def basis6(faults, X):
    """sigma^(i,f) for the six unit loadings (1 MPa), flat 6 per point."""
    out = []
    for i in range(6):
        u = np.zeros(6)
        u[i] = MPA
        net = Net(faults, remote6=u).solve(cores=1)
        out.append([net.stress_from(k, X) / MPA for k in range(len(faults))])
    return np.array(out)          # (6, nf, 6 N)


def forward(B, alpha, beta, npt):
    direct = np.tile(alpha, npt)
    return direct + np.einsum("i,f,ifn->n", alpha, beta, B)


def jacobian(B, alpha, beta, npt):
    Ja = np.stack([np.tile(np.eye(6)[i], npt) + np.einsum("f,fn->n", beta, B[i]) for i in range(6)], axis=1)
    Jb = np.einsum("i,ifn->nf", alpha, B)
    return np.hstack([Ja, Jb])


def alternate(B, d, npt, alpha0, beta0, iters=200):
    a, b = alpha0.copy(), beta0.copy()
    for _ in range(iters):
        Ja = np.stack([np.tile(np.eye(6)[i], npt) + np.einsum("f,fn->n", b, B[i]) for i in range(6)], axis=1)
        a = np.linalg.lstsq(Ja, d, rcond=None)[0]
        Jb = np.einsum("i,ifn->nf", a, B)
        b = lsq_linear(Jb, d - np.tile(a, npt), bounds=(0, 1), method="bvls").x
    return a, b


def main():
    faults = [FAULTS[k] for k in TRUE_A]
    beta_t = np.array([TRUE_B[k] for k in TRUE_A])
    alpha_t = np.array(flat6(tensor(**STRESS))) / MPA
    X = np.vstack([obs_grid(FAULTS, n=25, z=z) for z in (-3000.0, -5000.0, -7000.0)])
    dist = distance_to_faults(X, faults)
    B_all = basis6(faults, X)
    rng = np.random.default_rng(3)
    res = []
    for name, sel in (("near (< 1.5 km)", dist < 1500), ("mid (1.5-4 km)", (dist >= 1500) & (dist < 4000)),
                      ("far (> 4 km)", dist >= 4000)):
        idx = np.where(sel)[0]
        if len(idx) > 120:
            idx = np.sort(rng.choice(idx, 120, replace=False))
        rows = (idx[:, None] * 6 + np.arange(6)).ravel()
        B = B_all[:, :, rows]
        npt = len(idx)
        d0 = forward(B, alpha_t, beta_t, npt)
        J = jacobian(B, alpha_t, beta_t, npt)
        Jn = J / np.linalg.norm(J, axis=0)
        C = np.linalg.inv(Jn.T @ Jn)
        corr = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
        # correlation of each beta with the overall loading scale direction alpha*/|alpha*|
        cosang = np.abs(np.linalg.svd(Jn, compute_uv=False))
        errs_b, errs_a = [], []
        for _ in range(20):
            dn = d0 + 0.05 * np.sqrt(np.mean((d0 - np.tile(alpha_t, npt)) ** 2)) * rng.standard_normal(d0.size)
            a0 = alpha_t * rng.uniform(0.6, 1.4, 6)
            a, b = alternate(B, dn, npt, a0, np.full(3, 0.5))
            errs_b.append(np.abs(b - beta_t).max())
            errs_a.append(np.linalg.norm(a - alpha_t) / np.linalg.norm(alpha_t))
        row = dict(set=name, n_points=int(npt), median_distance_km=float(np.median(dist[idx]) / 1e3),
                   max_corr_alpha_beta=float(np.abs(corr[:6, 6:]).max()),
                   cond=float(cosang[0] / cosang[-1]),
                   median_beta_err=float(np.median(errs_b)), median_alpha_err=float(np.median(errs_a)),
                   perturbation_to_direct=float(np.linalg.norm(d0 - np.tile(alpha_t, npt))
                                                / np.linalg.norm(np.tile(alpha_t, npt))))
        res.append(row)
        print(f"{name:16s} N={npt:3d}  |pert|/|direct|={row['perturbation_to_direct']:.2f}"
              f"  max|corr(alpha,beta)|={row['max_corr_alpha_beta']:.2f}  cond={row['cond']:.1f}"
              f"  median |beta-beta*|={row['median_beta_err']:.3f}  |alpha-alpha*|={row['median_alpha_err']:.3f}",
              flush=True)
    json.dump(res, open(os.path.join(HERE, "e3b_loading.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
