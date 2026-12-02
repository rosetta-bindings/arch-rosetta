"""Corrected friction reading (HDR ch. 11, eq. activity-residual), tested on
Experiment 4b (two parallel faults, contrasting frictions) and on C3 (the two
intersecting faults of s1.ts).

The simple reading keeps one term of eq. activity-residual,
    mu_f = (1 - beta_f) <tau_d / sigma_n>_f ,
i.e. it assumes the traction left on fault f by the beta-scaled slip is the fraction
(1 - beta_f) of the remote traction.  The corrected reading computes that traction in
full, with the interaction terms:
    t_f = t^R_f + sum_g beta_g t_{g->f}            (all g, self included)
where t_{g->f} is the traction that the frictionless slip of fault g induces on the
elements of f.  Rearranged with the frictionless condition this is exactly eq.
activity-residual.  The friction is then read element by element as
|tau(t_f)| / |sigma_n(t_f)| and averaged over the fault like the simple reading.

t_{g->f} is evaluated with Postprocess.stressFromSurface at points 5 m on either side
of each triangle centre of f, averaged (traction is continuous across the surface,
the kernels are singular on it).  Check: with beta = 1 the residual shear must vanish.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Net, fit, mesh, obs_grid, read_tsurf, tensor, tsurf_fault  # noqa: E402
import common  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DELTA = 5.0


def induced(net, F):
    """t[g][f]: (n_f, 3) global traction on the elements of f due to the current slip of g."""
    geo = [mesh(f) for f in F]
    out = {}
    for g in range(len(F)):
        out[g] = {}
        for f in range(len(F)):
            _, _, c, n = geo[f]
            S = 0.5 * (net.stress_from(g, c + DELTA * n) + net.stress_from(g, c - DELTA * n))
            S = S.reshape(-1, 6)
            T = np.stack([S[:, [0, 1, 2]], S[:, [1, 3, 4]], S[:, [2, 4, 5]]], axis=1)   # (n,3,3)
            out[g][f] = np.einsum("nij,nj->ni", T, n)
    return out, geo


def readings(F, stress, beta, tg, geo):
    S = tensor(**stress)
    res = []
    for f in range(len(F)):
        _, _, _, n = geo[f]
        tR = n @ S
        sR = np.einsum("ij,ij->i", tR, n)
        tauR = np.linalg.norm(tR - sR[:, None] * n, axis=1)
        mu_inf = float(np.mean(tauR / np.abs(sR)))
        t = tR + sum(beta[g] * tg[g][f] for g in range(len(F)))
        sn = np.einsum("ij,ij->i", t, n)
        tau = np.linalg.norm(t - sn[:, None] * n, axis=1)
        res.append(dict(simple=float((1 - beta[f]) * mu_inf), corrected=float(np.mean(tau / np.abs(sn))),
                        mu_inf=mu_inf))
    return res


def check(F, stress, tg, geo):
    """Residual shear with beta = 1 (the frictionless solution), relative to the remote shear."""
    S = tensor(**stress)
    out = []
    for f in range(len(F)):
        _, _, _, n = geo[f]
        tR = n @ S
        t = tR + sum(tg[g][f] for g in range(len(F)))
        sn = np.einsum("ij,ij->i", t, n)
        sR = np.einsum("ij,ij->i", tR, n)
        out.append(float(np.linalg.norm(t - sn[:, None] * n) / np.linalg.norm(tR - sR[:, None] * n)))
    return out


def run(F, stress, cases, X, label):
    fl = Net(F, stress=stress, frictions=[0.0] * len(F), normal="free").solve()
    R = {k: fl.stress_from(k, X) for k in range(len(F))}
    tg, geo = induced(fl, F)
    chk = check(F, stress, tg, geo)
    print(f"{label}: residual shear of the frictionless solution / remote shear = {[round(c, 4) for c in chk]}",
          flush=True)
    rows = []
    for mus in cases:
        fr = Net(F, stress=stress, frictions=list(mus), normal="free").solve()
        d = sum(fr.stress_from(k, X) for k in range(len(F)))
        b, _, _ = fit(R, tuple(range(len(F))), d)
        beta = [b[k] for k in range(len(F))]
        rd = readings(F, stress, beta, tg, geo)
        # diagnostic: the same readings with beta replaced by the true slip ratios
        ratio = [float(np.linalg.norm(fr.slip(k)[:, 1:]) / np.linalg.norm(fl.slip(k)[:, 1:])) for k in range(len(F))]
        rr = readings(F, stress, ratio, tg, geo)
        # and the traction of the actual frictional slip (the reading if the slip were known)
        tf, _ = induced(fr, F)
        S = tensor(**stress)
        exact = []
        for f in range(len(F)):
            _, _, _, n = geo[f]
            t = n @ S + sum(tf[g][f] for g in range(len(F)))
            sn = np.einsum("ij,ij->i", t, n)
            tau = np.linalg.norm(t - sn[:, None] * n, axis=1)
            slipping = np.linalg.norm(fr.slip(f)[:, 1:], axis=1) > 1e-3 * np.linalg.norm(fr.slip(f)[:, 1:], axis=1).max()
            exact.append(float(np.mean((tau / np.abs(sn))[slipping])) if slipping.any() else None)
        rows.append(dict(mu_true=list(mus), beta=beta, slip_ratio=ratio, read=rd, read_with_ratio=rr,
                         traction_of_true_slip=exact))
        print(f"  mu*={mus}: " + "   ".join(
            f"f{k} beta {beta[k]:.3f} ratio {ratio[k]:.3f} | simple {r['simple']:.3f} corrected {r['corrected']:.3f}"
            f" | with ratio: simple {q['simple']:.3f} corrected {q['corrected']:.3f} | true-slip {e if e is None else round(e, 3)}"
            for k, (r, q, e) in enumerate(zip(rd, rr, exact))), flush=True)
    return dict(check=chk, rows=rows)


def main():
    from e4_friction import planar
    out = {}
    L = 10000.0
    stress4 = common.STRESS
    for dl in (0.2, 1.0):
        F = [planar(), planar(dl * L)]
        out[f"4b_d{dl}"] = run(F, stress4, [(0.2, m) for m in (0.0, 0.1, 0.2, 0.3, 0.4)], obs_grid(F),
                               f"Experiment 4b, d/L = {dl}")
    from e5_natural import STRESS as S3, TS
    F3 = [tsurf_fault(s) for s in read_tsurf(TS)]
    X3 = obs_grid(F3, n=17, L=5000.0, z=-3500.0, clear=300.0)
    out["C3"] = run(F3, S3, [(0.1, 0.1), (0.2, 0.2), (0.3, 0.3), (0.1, 0.3), (0.3, 0.1)], X3, "C3")
    json.dump(out, open(os.path.join(HERE, "e6_corrected.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
