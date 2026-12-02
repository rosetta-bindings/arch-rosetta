"""Experiment 4 -- validity of the friction reading (HDR ch. 11, Validation).

Forward models carry Coulomb friction imposed as a traction inequality (arch Coulomb
TIC, normal axis free so that the TIC is active) at a known mu* per fault.  The
inversion uses the frictionless basis of the same geometry (Coulomb with mu = 0,
same boundary conditions), fits beta on the perturbation stress at observation
points, and reads mu_f = (1 - beta_f) <tau_d / sigma_n>_f (eq. activity-to-friction).

  (a) one planar fault, mu* swept            -- the exact regime of the chapter
  (b) two parallel faults, mu_1* = 0.2 fixed,
      mu_2* swept, at two spacings            -- the contrast term of eq. activity-residual
  (c) one kinked fault, mu* = 0.2, kink angle
      swept                                   -- heterogeneous tau_d/sigma_n on one fault
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import STRESS, Net, fit, mesh, obs_grid, tensor  # noqa: E402

L = 10000.0
HERE = os.path.dirname(os.path.abspath(__file__))


def ratios(f, stress=STRESS):
    """Per-triangle tau_d/|sigma_n| of the remote resolved on fault f."""
    _, _, _, n = mesh(f)
    t = n @ tensor(**stress)
    sn = np.einsum("ij,ij->i", t, n)
    return np.linalg.norm(t - sn[:, None] * n, axis=1) / np.abs(sn)


def reading(faults, mus, X):
    fr = Net(faults, frictions=mus, normal="free").solve()
    fl = Net(faults, frictions=[0.0] * len(faults), normal="free").solve()
    R = {k: fl.stress_from(k, X) for k in range(len(faults))}
    d = sum(fr.stress_from(k, X) for k in range(len(faults)))
    beta, _, _ = fit(R, tuple(range(len(faults))), d)
    out = []
    for k, f in enumerate(faults):
        r = ratios(f)
        bf, b0 = fr.slip(k)[:, 1:], fl.slip(k)[:, 1:]          # shear components
        smax = np.linalg.norm(b0, axis=1).max()
        out.append(dict(mu_true=float(mus[k]), mu_inf=float(r.mean()), beta=float(beta[k]),
                        mu_read=float((1 - beta[k]) * r.mean()),
                        slip_ratio=float(np.linalg.norm(bf) / np.linalg.norm(b0)),
                        locked_fraction=float(np.mean(np.linalg.norm(bf, axis=1) < 1e-3 * smax)),
                        opening_max=float(np.abs(fr.slip(k)[:, 0]).max())))
    return out


def planar(x=0.0):
    return dict(center=(x, 0.0), strike=0.0, dip=90.0, length=L)


def kinked(angle):
    """Two 5 km segments meeting at the origin, the northern one rotated by `angle`."""
    a = np.radians(angle)
    s1 = dict(center=(0.0, -2500.0), strike=0.0, dip=90.0, length=5000.0)
    s2 = dict(center=(2500.0 * np.sin(a), 2500.0 * np.cos(a)), strike=float(angle), dip=90.0, length=5000.0)
    return dict(segments=[s1, s2])


def main():
    res = {}
    print("(a) one planar fault")
    X = obs_grid([planar()])
    res["a"] = []
    for mu in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        o = reading([planar()], [mu], X)[0]
        res["a"].append(o)
        print(f"  mu*={mu:.2f}  mu_inf={o['mu_inf']:.3f}  beta={o['beta']:.4f}  slip ratio={o['slip_ratio']:.4f}"
              f"  mu_read={o['mu_read']:.4f}  locked={o['locked_fraction']:.2f}", flush=True)

    print("(b) two faults, mu_1* = 0.2")
    res["b"] = []
    for dl in (0.2, 1.0):
        F = [planar(), planar(dl * L)]
        X = obs_grid(F)
        for mu2 in (0.0, 0.1, 0.2, 0.3, 0.4):
            o = reading(F, [0.2, mu2], X)
            res["b"].append(dict(d_over_L=dl, faults=o))
            print(f"  d/L={dl:.1f} mu2*={mu2:.1f}:  fault1 beta={o[0]['beta']:.3f} mu_read={o[0]['mu_read']:.3f}"
                  f"   fault2 beta={o[1]['beta']:.3f} mu_read={o[1]['mu_read']:.3f}"
                  f"   locked {o[0]['locked_fraction']:.2f}/{o[1]['locked_fraction']:.2f}", flush=True)

    print("(c) kinked fault, mu* = 0.2")
    res["c"] = []
    for ang in (0.0, 10.0, 20.0, 30.0, 40.0):
        f = kinked(ang)
        r = ratios(f)
        o = reading([f], [0.2], obs_grid([f]))[0]
        o.update(kink=ang, ratio_min=float(r.min()), ratio_max=float(r.max()))
        res["c"].append(o)
        print(f"  kink={ang:4.0f}  tau/sn in [{r.min():.3f}, {r.max():.3f}]  beta={o['beta']:.3f}"
              f"  mu_read={o['mu_read']:.3f}  locked={o['locked_fraction']:.2f}", flush=True)

    json.dump(res, open(os.path.join(HERE, "e4_friction.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
