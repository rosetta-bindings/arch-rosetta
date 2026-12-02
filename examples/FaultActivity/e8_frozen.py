"""Frozen-direction linearised friction (HDR ch. 9, sec. superposition-friction).

Coulomb friction is nonlinear for two reasons only: elements change state
(slip / stick), and the friction traction is aligned with the current shear, a
normalisation.  Freeze the direction and assume every element slides, and the
law becomes linear in the traction:

    sigma_n >= 0 :  (sigma_n, t_s, t_d)  ->  (0, t_s - mu sigma_n s_s, t_d - mu sigma_n s_d)
    sigma_n <  0 :  unchanged (open, no friction)

with s = s_ref a fixed unit vector per element.  This is the Coulomb TIC of arch
(Inequality.cxx, lambda = 0) with t/|t| replaced by s_ref.  The frictional
operator is then linear in the remote stress, so a basis of unit loadings
computed once with this law superposes exactly.  The only approximation is the
frozen rake (and no stick).

Implementation: arch FunctionalTic(center, traction) -> traction, per surface,
with s_ref looked up by triangle centre.

Tests on C3 (s1.ts), same random loadings as e7_linearised.py:
  linearity   -- FD(a1) + FD(a2) == FD(a1 + a2) with one s_ref
  accuracy    -- FD at the target loading, s_ref taken from the Coulomb solution at a
                 reference loading whose sigma_H azimuth is rotated by dtheta
                 (0 = directions known exactly, 10, 30 deg = a basis reused farther
                 from where it was built), against the true Coulomb solve.
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Net, arch, flat6, mesh, obs_grid, read_tsurf, tensor, tsurf_fault  # noqa: E402
from e5_natural import TS  # noqa: E402
from e7_linearised import MUS, loading  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


OPEN, SLIDE, STICK = 0, 1, 2


class FrozenNet(Net):
    """Net whose faults carry the frozen friction law of eq. coulombsup-frozen (normal free):
    every element has a frozen state -- open, sliding (frozen direction) or stuck -- and the
    law applied to it depends on that state only, never on the current traction, so the
    operator is linear in the loading (Proposition coulombsup-linear) to the letter.
    `state` is a list of int arrays per fault; `sliding` (bool) is accepted for backward
    compatibility, with open decided as sliding."""

    def __init__(self, faults, s_ref, mu, stress=None, remote6=None, sliding=None, state=None):
        super().__init__(faults, stress=stress if stress is not None else dict(H=0, h=0, v=0, theta=0),
                         normal="free", remote6=remote6)
        for k, (s, f) in enumerate(zip(self.surfs, faults)):
            _, _, c, _ = mesh(f)
            tree, S = cKDTree(c), np.asarray(s_ref[k])
            if state is not None:
                Q = np.asarray(state[k])
            elif sliding is not None:
                Q = np.where(np.asarray(sliding[k]), SLIDE, STICK)
            else:
                Q = np.full(len(c), SLIDE)

            def law(center, t, tree=tree, S=S, Q=Q):
                i = tree.query(center)[1]              # nearest triangle centre
                q = Q[i]
                if q == OPEN:
                    return list(t)
                if q == STICK:
                    return [0.0, 0.0, 0.0]
                sn, sr = t[0], S[i]
                return [0.0, t[1] - mu * sn * sr[0], t[2] - mu * sn * sr[1]]
            tic = arch.FunctionalTic(law)
            s.addTic(tic)
            self.keep += [tic, law]


class RecordingCoulomb(Net):
    """arch's Coulomb law (Inequality.cxx, lambda = 0, stick allowed) re-implemented as a
    FunctionalTic that records, per triangle, the state (open / sliding / stuck) and the
    direction of the traction it acts on.  At convergence the direction is the one the
    friction traction is aligned with."""

    def __init__(self, faults, mu, stress=None, remote6=None):
        super().__init__(faults, stress=stress if stress is not None else dict(H=0, h=0, v=0, theta=0),
                         normal="free", remote6=remote6)
        self.dirs, self.state = [], []
        for k, (s, f) in enumerate(zip(self.surfs, faults)):
            _, _, c, _ = mesh(f)
            tree, D, Q = cKDTree(c), np.zeros((len(c), 2)), np.full(len(c), SLIDE)
            self.dirs.append(D)
            self.state.append(Q)

            def law(center, t, tree=tree, D=D, Q=Q):
                sn = t[0]
                i = tree.query(center)[1]
                if sn < 0:
                    Q[i] = OPEN
                    return list(t)
                sh = float(np.hypot(t[1], t[2]))
                if sh > 0:
                    D[i] = (t[1] / sh, t[2] / sh)
                ext = mu * sn
                if sh >= ext:
                    Q[i] = SLIDE
                    sc = 1.0 - ext / sh
                    return [0.0, t[1] * sc, t[2] * sc]
                Q[i] = STICK
                return [0.0, 0.0, 0.0]
            tic = arch.FunctionalTic(law)
            s.addTic(tic)
            self.keep += [tic, law]

    @property
    def sliding(self):
        return [q != STICK for q in self.state]


def directions(net, k):
    b = net.slip(k)[:, 1:]
    return b / np.maximum(np.linalg.norm(b, axis=1), 1e-30)[:, None]


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def rotated(st, d):
    return dict(st, theta=(st["theta"] + d) % 180.0)


def main(n_load=8, seed=11, dthetas=(0.0, 10.0, 30.0)):
    F = [tsurf_fault(s) for s in read_tsurf(TS)]
    X = obs_grid(F, n=17, L=5000.0, z=-3500.0, clear=300.0)
    rng = np.random.default_rng(seed)
    loads = [loading(rng) for _ in range(n_load)]

    # check: the re-implemented Coulomb reproduces arch's Coulomb TIC
    st0 = loads[0][0]
    tr = Net(F, stress=st0, frictions=[0.3, 0.3], normal="free").solve()
    rc = RecordingCoulomb(F, 0.3, stress=st0).solve(cores=1)
    emul = rel(np.concatenate([rc.slip(k) for k in range(2)]), np.concatenate([tr.slip(k) for k in range(2)]))
    fd0 = FrozenNet(F, rc.dirs, 0.3, stress=st0, state=rc.state).solve(cores=1)
    self_err = rel(np.concatenate([fd0.slip(k) for k in range(2)]), np.concatenate([tr.slip(k) for k in range(2)]))
    Qa = np.concatenate(rc.state)
    print(f"state at the reference: stuck {np.mean(Qa == STICK):.2f}, open {np.mean(Qa == OPEN):.2f}", flush=True)
    print(f"re-implemented Coulomb vs arch Coulomb: {emul:.2e};  frozen law with its own directions: {self_err:.2e}",
          flush=True)
    SGN, errs, sref = 1.0, {}, rc.dirs

    # linearity: FD(a1) + FD(a2) vs FD(a1 + a2), one frozen direction field
    a1, a2 = flat6(tensor(**loads[1][0])), flat6(tensor(**loads[2][0]))
    sl = [SGN * s for s in sref]
    f1 = FrozenNet(F, sl, 0.3, remote6=a1, state=rc.state).solve(cores=1)
    f2 = FrozenNet(F, sl, 0.3, remote6=a2, state=rc.state).solve(cores=1)
    f12 = FrozenNet(F, sl, 0.3, remote6=list(np.add(a1, a2)), state=rc.state).solve(cores=1)
    lin = rel(np.concatenate([f1.slip(k) + f2.slip(k) for k in range(2)]), np.concatenate([f12.slip(k) for k in range(2)]))
    tr1 = Net(F, frictions=[0.3, 0.3], normal="free", remote6=a1).solve(cores=1)
    tr2 = Net(F, frictions=[0.3, 0.3], normal="free", remote6=a2).solve(cores=1)
    tr12 = Net(F, frictions=[0.3, 0.3], normal="free", remote6=list(np.add(a1, a2))).solve(cores=1)
    lin_c = rel(np.concatenate([tr1.slip(k) + tr2.slip(k) for k in range(2)]), np.concatenate([tr12.slip(k) for k in range(2)]))
    print(f"additivity error: frozen-direction law {lin:.2e}   Coulomb TIC {lin_c:.2e}", flush=True)

    rows = []
    for il, (st, regime) in enumerate(loads):
        for mu in MUS:
            tr = Net(F, stress=st, frictions=[mu, mu], normal="free").solve()
            bt = np.concatenate([tr.slip(k) for k in range(2)])
            if np.linalg.norm(bt[:, 1:]) < 1e-6:
                continue
            s_true = sum(tr.stress_from(k, X) for k in range(2))
            fl = Net(F, stress=st, frictions=[0.0, 0.0], normal="free").solve()
            n0 = float(np.linalg.norm(sum(fl.stress_from(k, X) for k in range(2))))
            row = dict(load=il, regime=regime, mu=mu, stress=st, norm_true=float(np.linalg.norm(s_true)),
                       norm_frictionless=n0)
            for d in dthetas:
                ref = RecordingCoulomb(F, mu, stress=rotated(st, d)).solve(cores=1)
                fd = FrozenNet(F, ref.dirs, mu, stress=st, state=ref.state).solve(cores=1)
                bf = np.concatenate([fd.slip(k) for k in range(2)])
                sf = sum(fd.stress_from(k, X) for k in range(2))
                row[f"dtheta_{d:g}"] = dict(slip=rel(bf, bt), stress=rel(sf, s_true),
                                            stress_f=float(np.linalg.norm(sf - s_true) / n0))
            rows.append(row)
            print(f"load {il} {regime:11s} mu={mu:.1f}: stress error " + "  ".join(
                f"dθ={d:g}° {row[f'dtheta_{d:g}']['stress']:.3f}" for d in dthetas), flush=True)

    summ = {str(mu): {f"dtheta_{d:g}": dict(
        median=float(np.median([r[f"dtheta_{d:g}"]["stress"] for r in rows if r["mu"] == mu])),
        p90=float(np.percentile([r[f"dtheta_{d:g}"]["stress"] for r in rows if r["mu"] == mu], 90)),
        median_f=float(np.median([r[f"dtheta_{d:g}"]["stress_f"] for r in rows if r["mu"] == mu])),
        p90_f=float(np.percentile([r[f"dtheta_{d:g}"]["stress_f"] for r in rows if r["mu"] == mu], 90)))
        for d in dthetas} for mu in MUS}
    print("\nmedian stress error of the frozen law / true response  [/ frictionless response]")
    for mu in MUS:
        print(f"  mu={mu:.1f}: " + "  ".join(f"dθ={d:g}° {summ[str(mu)][f'dtheta_{d:g}']['median']:.3f}"
                                          f" [{summ[str(mu)][f'dtheta_{d:g}']['median_f']:.3f}]" for d in dthetas))
    print("\nmedian (90th pct) stress error of the frozen-direction law")
    for mu in MUS:
        print(f"  mu={mu:.1f}: " + "  ".join(f"dθ={d:g}° {summ[str(mu)][f'dtheta_{d:g}']['median']:.3f}"
                                          f" ({summ[str(mu)][f'dtheta_{d:g}']['p90']:.3f})" for d in dthetas))
    json.dump(dict(emulation=emul, frozen_self=self_err, additivity=dict(frozen=lin, coulomb=lin_c),
                   rows=rows, summary=summ), open(os.path.join(HERE, "e8_frozen.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
