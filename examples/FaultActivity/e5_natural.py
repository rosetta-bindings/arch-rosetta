"""Configuration C3 -- a natural geometry: the two intersecting faults of s1.ts
(FaultS1, FaultS2), read from Gocad TSurf with the vertex attribute U dropped on load.
(HDR ch. 11, Validation.)

Normal-faulting effective loading sigma_v = -60, sigma_H = -40, sigma_h = -20 MPa,
sigma_H at N10E.  Three tests, as Experiments 1, 2-3 and 4 on the synthetic cases:

  coupling  -- each fault removed by Boolean / pairwise switching vs solved alone
  recovery  -- known activity patterns: uncorrected / fixed point / enumeration,
               then 50 noisy realisations at 5 % and 10 %
  friction  -- Coulomb forward models at known mu* (equal and contrasting), read
               through eq. activity-to-friction; S2 is loaded below mu = 0.2 on part
               of its surface, so mu* = 0.2 locks it partially

Usage: python3 e5_natural.py [/path/to/s1.ts]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Basis, Net, fit, fixed_point, mesh, misfit, obs_grid, read_tsurf, tensor, tsurf_fault  # noqa: E402

TS = sys.argv[1] if len(sys.argv) > 1 else "/Users/fmaerten/devs/data/s1.ts"
STRESS = dict(H=-40e6, h=-20e6, v=-60e6, theta=10.0)
TAU = 0.05
HERE = os.path.dirname(os.path.abspath(__file__))


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def ratios(f):
    _, _, _, n = mesh(f)
    t = n @ tensor(**STRESS)
    sn = np.einsum("ij,ij->i", t, n)
    return np.linalg.norm(t - sn[:, None] * n, axis=1) / np.abs(sn)


def coupling(F, X):
    full = Net(F, stress=STRESS).solve()
    out = []
    for k in (0, 1):
        alone = Net([F[k]], stress=STRESS).solve()
        pair = Net(F, stress=STRESS, load_on=[k]).solve(cores=1)
        tmp = Net([F[k]], stress=STRESS)
        tmp.set_slip(0, pair.slip(k))
        sa = alone.stress_from(0, X)
        o = dict(kept=k, slip_boolean=rel(full.slip(k), alone.slip(0)), slip_pairwise=rel(pair.slip(k), alone.slip(0)),
                 stress_boolean=rel(full.stress_from(k, X), sa), stress_pairwise=rel(tmp.stress_from(0, X), sa))
        out.append(o)
        print(f"  keep {NAMES[k]}: slip Boolean {o['slip_boolean']:.3f} pairwise {o['slip_pairwise']:.3f}"
              f"   stress Boolean {o['stress_boolean']:.3f} pairwise {o['stress_pairwise']:.3f}", flush=True)
    return out


def recovery(F, X, rng):
    basis = Basis(F, X, stress=STRESS)
    cases = [("both active", {0: 0.8, 1: 0.3}), ("S1 only", {0: 0.6}), ("S2 only", {1: 0.5})]
    out = []
    for name, tb in cases:
        A_t = tuple(sorted(tb))
        R = basis.responses(A_t)
        d = sum(tb[k] * R[k] for k in A_t)
        # uncorrected: full-network basis, threshold, refit on kept faults with the same basis
        Rf = basis.responses((0, 1))
        b0, _, _ = fit(Rf, (0, 1), d)
        kept = tuple(k for k in (0, 1) if b0[k] > TAU)
        bu, _, _ = fit(Rf, kept, d)
        A, bf, hist, m = fixed_point(basis, d, 2, tau=TAU)
        # enumeration with AICc
        best = None
        for S in ((0,), (1,), (0, 1)):
            Rs = basis.responses(S)
            bs, _, _ = fit(Rs, S, d)
            rss = float(np.sum((sum(bs[k] * Rs[k] for k in S) - d) ** 2)) + 1e-300
            c = d.size * np.log(rss / d.size) + 2 * len(S)
            best = (c, S, bs) if best is None or c < best[0] else best
        noisy = {}
        scale = float(np.sqrt(np.mean(d ** 2)))
        for eta in (0.05, 0.10):
            ok_fp = ok_un = 0
            for _ in range(50):
                dn = d + eta * scale * rng.standard_normal(d.size)
                Afp, _, _, _ = fixed_point(basis, dn, 2, tau=TAU)
                c0, _, _ = fit(Rf, (0, 1), dn)
                ok_fp += Afp == A_t
                ok_un += tuple(k for k in (0, 1) if c0[k] > TAU) == A_t
            noisy[str(eta)] = dict(fixed_point=ok_fp / 50, uncorrected=ok_un / 50)
        o = dict(case=name, truth={int(k): v for k, v in tb.items()},
                 uncorrected=dict(A=list(kept), beta={int(k): float(v) for k, v in bu.items()},
                                  first_pass={int(k): float(v) for k, v in b0.items()}),
                 fixed_point=dict(A=list(A), beta={int(k): float(v) for k, v in bf.items()}, passes=len(hist)),
                 enumeration=dict(A=list(best[1]), beta={int(k): float(v) for k, v in best[2].items()}),
                 noisy=noisy)
        out.append(o)
        print(f"  {name:12s} truth {tb}\n     uncorrected A={list(kept)} beta={ {k: round(v, 3) for k, v in bu.items()} }"
              f" (first pass { {k: round(v, 3) for k, v in b0.items()} })"
              f"\n     fixed point A={list(A)} beta={ {k: round(v, 3) for k, v in bf.items()} } passes={len(hist)}"
              f"\n     enumeration A={list(best[1])}\n     recovery at 5/10 % noise: {noisy}", flush=True)
    return out


def friction(F, X):
    out = []
    r = [ratios(f) for f in F]
    fl = Net(F, stress=STRESS, frictions=[0.0, 0.0], normal="free").solve()
    R = {k: fl.stress_from(k, X) for k in (0, 1)}
    b_free = [fl.slip(k)[:, 1:] for k in (0, 1)]
    for mus in ((0.1, 0.1), (0.2, 0.2), (0.3, 0.3), (0.1, 0.3), (0.3, 0.1)):
        fr = Net(F, stress=STRESS, frictions=list(mus), normal="free").solve()
        d = sum(fr.stress_from(k, X) for k in (0, 1))
        beta, _, _ = fit(R, (0, 1), d)
        row = dict(mu_true=list(mus), faults=[])
        for k in (0, 1):
            bf = fr.slip(k)[:, 1:]
            smax = np.linalg.norm(b_free[k], axis=1).max()
            row["faults"].append(dict(beta=float(beta[k]), mu_inf=float(r[k].mean()),
                                      mu_read=float((1 - beta[k]) * r[k].mean()),
                                      slip_ratio=float(np.linalg.norm(bf) / np.linalg.norm(b_free[k])),
                                      locked_fraction=float(np.mean(np.linalg.norm(bf, axis=1) < 0.02 * smax)),
                                      below_mu=float(np.mean(r[k] < mus[k]))))
        row["misfit"] = misfit(R, beta, d)
        out.append(row)
        f0, f1 = row["faults"]
        print(f"  mu*={mus}:  S1 beta={f0['beta']:.3f} read {f0['mu_read']:.3f} locked {f0['locked_fraction']:.2f}"
              f"   S2 beta={f1['beta']:.3f} read {f1['mu_read']:.3f} locked {f1['locked_fraction']:.2f}"
              f" (tau/sn < mu* on {f1['below_mu']:.2f})   misfit {row['misfit']:.3f}", flush=True)
    return out, [dict(mean=float(x.mean()), min=float(x.min()), max=float(x.max())) for x in r]


NAMES = []


def main():
    surfs = read_tsurf(TS)
    print("read", TS, [(s["name"], len(s["P"]), len(s["T"]), "dropped " + ",".join(s["dropped"])) for s in surfs])
    NAMES.extend(s["name"] for s in surfs)
    F = [tsurf_fault(s) for s in surfs]
    X = obs_grid(F, n=17, L=5000.0, z=-3500.0, clear=300.0)
    print(f"{len(X)} observation points at 3.5 km depth")
    rng = np.random.default_rng(5)
    res = dict(stress=STRESS, n_obs=len(X), names=NAMES)
    print("coupling");  res["coupling"] = coupling(F, X)
    print("recovery");  res["recovery"] = recovery(F, X, rng)
    print("friction");  res["friction"], res["ratios"] = friction(F, X)
    json.dump(res, open(os.path.join(HERE, "e5_natural.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
