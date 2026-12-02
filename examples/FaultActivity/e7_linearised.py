"""Linearised friction for superposition (HDR ch. 9 / ch. 11): how well does a
solve-free approximation of the frictional response reproduce the true Coulomb solve,
for mu <= 0.5, over random remote stresses on the natural faults of s1.ts (C3)?

For each candidate remote stress the frictionless response is what superposition
gives exactly.  Three approximations of the frictional one, none needing a solve:

  frictionless   -- ignore friction (b = b0)
  beta per fault -- b_f = beta_f b0_f,   beta_f = max(0, 1 - mu / <tau_d/sigma_n>_f)
                    (eq. beta-activity with the mean ratio of the candidate remote)
  beta per elt   -- b_e = max(0, 1 - mu sigma_n,e / tau_d,e) b0_e, element by element

compared with the Coulomb TIC solve (normal free, as in Experiment 4), in slip and in
perturbation stress at the observation points.  Loadings: Andersonian, sigma_v
vertical, random azimuth and stress ratio, normal / strike-slip / reverse regimes.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Net, mesh, obs_grid, read_tsurf, tensor, tsurf_fault  # noqa: E402
from e5_natural import TS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MUS = (0.1, 0.2, 0.3, 0.4, 0.5)


def loading(rng):
    """Random Andersonian effective stress, sigma_v = -60 MPa, |sigma| <= 120 MPa."""
    v = -60e6
    regime = rng.choice(["normal", "strike-slip", "reverse"])
    R = rng.uniform(0.2, 0.8)
    if regime == "normal":            # s1 = v
        s3 = rng.uniform(-30e6, -15e6); s2 = s3 + R * (v - s3); H, h = s2, s3
    elif regime == "strike-slip":     # s2 = v
        s1 = rng.uniform(-120e6, -80e6); s3 = (v - R * s1) / (1 - R) if R < 1 else -30e6
        s3 = min(max(s3, -59e6), -10e6); H, h = s1, s3
    else:                             # s3 = v
        s1 = rng.uniform(-150e6, -100e6); s2 = v + R * (s1 - v); H, h = s1, s2
    return dict(H=float(H), h=float(h), v=v, theta=float(rng.uniform(0, 180))), str(regime)


def ratios(f, stress):
    _, _, _, n = mesh(f)
    t = n @ tensor(**stress)
    sn = np.einsum("ij,ij->i", t, n)
    return np.linalg.norm(t - sn[:, None] * n, axis=1), np.abs(sn)


def stress_of(F, stress, slips, X):
    net = Net(F, stress=stress)
    for k, b in enumerate(slips):
        net.set_slip(k, b)
    return sum(net.stress_from(k, X) for k in range(len(F)))


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def main(n_load=16, seed=11):
    F = [tsurf_fault(s) for s in read_tsurf(TS)]
    X = obs_grid(F, n=17, L=5000.0, z=-3500.0, clear=300.0)
    rng = np.random.default_rng(seed)
    rows = []
    for il in range(n_load):
        st, regime = loading(rng)
        fl = Net(F, stress=st, frictions=[0.0, 0.0], normal="free").solve()
        b0 = [fl.slip(k) for k in range(2)]
        s0 = sum(fl.stress_from(k, X) for k in range(2))
        tr = [ratios(f, st) for f in F]
        for mu in MUS:
            fr = Net(F, stress=st, frictions=[mu, mu], normal="free").solve()
            bt = [fr.slip(k) for k in range(2)]
            st_true = sum(fr.stress_from(k, X) for k in range(2))
            sh_true = np.concatenate([b[:, 1:] for b in bt])
            if np.linalg.norm(sh_true) < 1e-9 * np.linalg.norm(np.concatenate([b[:, 1:] for b in b0])):
                continue                         # network locked: nothing to approximate
            bf = [max(0.0, 1 - mu / float(np.mean(t / s))) * b for (t, s), b in zip(tr, b0)]
            be = [np.clip(1 - mu * s / t, 0, None)[:, None] * b for (t, s), b in zip(tr, b0)]
            n0 = float(np.linalg.norm(s0))
            out = dict(load=il, regime=regime, stress=st, mu=mu, norm_true=float(np.linalg.norm(st_true)),
                       norm_frictionless=n0,
                       locked_fraction=float(np.mean(np.linalg.norm(sh_true, axis=1)
                                                     < 1e-3 * np.linalg.norm(sh_true, axis=1).max())))
            for name, bb, ss in (("frictionless", b0, s0),
                                 ("beta_fault", bf, stress_of(F, st, bf, X)),
                                 ("beta_element", be, stress_of(F, st, be, X))):
                sh = np.concatenate([b[:, 1:] for b in bb])
                out[name] = dict(slip=rel(sh, sh_true), stress=rel(ss, st_true),
                                 stress_f=float(np.linalg.norm(ss - st_true) / n0))
            rows.append(out)
            print(f"load {il:2d} {regime:11s} mu={mu:.1f} locked {out['locked_fraction']:.2f} | stress error: "
                  f"frictionless {out['frictionless']['stress']:.3f}  beta/fault {out['beta_fault']['stress']:.3f}"
                  f"  beta/elt {out['beta_element']['stress']:.3f}", flush=True)
    summ = {}
    for mu in MUS:
        sel = [r for r in rows if r["mu"] == mu]
        summ[str(mu)] = {m: dict(stress_median_f=float(np.median([r[m]["stress_f"] for r in sel])),
                                 stress_p90_f=float(np.percentile([r[m]["stress_f"] for r in sel], 90)),
                                 stress_median=float(np.median([r[m]["stress"] for r in sel])),
                                 stress_p90=float(np.percentile([r[m]["stress"] for r in sel], 90)),
                                 slip_median=float(np.median([r[m]["slip"] for r in sel])))
                         for m in ("frictionless", "beta_fault", "beta_element")}
        summ[str(mu)]["n"] = len(sel)
    print("\nmedian (90th percentile) relative stress error at the observation points")
    for mu in MUS:
        s = summ[str(mu)]
        print(f"  mu={mu:.1f} (n={s['n']}): " + "  ".join(
            f"{m} {s[m]['stress_median']:.3f} ({s[m]['stress_p90']:.3f})" for m in ("frictionless", "beta_fault", "beta_element")))
    print("\nmedian relative stress error normalised by the frictionless response")
    for mu in MUS:
        s = summ[str(mu)]
        print(f"  mu={mu:.1f}: " + "  ".join(f"{m} {s[m]['stress_median_f']:.3f}"
                                          for m in ("frictionless", "beta_fault", "beta_element")))
    json.dump(dict(rows=rows, summary=summ), open(os.path.join(HERE, "e7_linearised.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
