"""Iterated frozen basis for stress inversion with frictional faults (HDR ch. 12,
Algorithm alg:coulombsup), tested on C3 (s1.ts).

Data: surface displacements on a 21 x 21 grid (+-8 km), from the true Coulomb solve
(arch Coulomb TIC) at a known friction.  Displacement has no direct remote term, so
the data see the loading only through the frictional slip.  Unknowns: the four
Andersonian components alpha = (sxx, sxy, syy, szz) of a remote stress with a vertical
principal axis.

Each pass:
  1. Coulomb solve at the current estimate (re-implemented, recording the state --
     open / sliding / stuck -- and the traction directions, e8_frozen.RecordingCoulomb)
  2. four frozen solves under unit loadings (e8_frozen.FrozenNet, state frozen in full)
     -> displacement basis G, exactly linear in alpha
  3. alpha <- argmin |G alpha - d|  within a trust region |alpha - alpha_hat| <= rho |alpha_hat|
     (Levenberg damping, bisection on the multiplier); no trust region if rho is None
Stop when the state is unchanged and the directions of the sliding elements move by
less than 0.5 deg; a state seen before without convergence is reported as cycling.

Start: the true loading with sigma_H rotated by 30 deg.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Net, arch, flat6, read_tsurf, tensor, tsurf_fault  # noqa: E402
from e5_natural import TS  # noqa: E402
from e7_linearised import loading  # noqa: E402
from e8_frozen import FrozenNet, RecordingCoulomb, STICK, OPEN  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MPA = 1e6
COMP = (0, 1, 3, 5)                       # sxx, sxy, syy, szz in the flat-6 layout


def grid(n=21, L=8000.0):
    g = np.linspace(-L, L, n)
    X, Y = np.meshgrid(g, g)
    return np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])


def displ(net, X):
    post = arch.Postprocess(net.m)
    net.keep.append(post)
    return np.array(post.displ(np.asarray(X, float).ravel().tolist()))


def full6(a4):
    a = np.zeros(6)
    a[list(COMP)] = a4
    return a


def azimuth(a4):
    """Azimuth (deg from N, mod 180) of the most compressive horizontal principal stress."""
    S = np.array([[a4[0], a4[1]], [a4[1], a4[2]]])
    w, V = np.linalg.eigh(S)
    v = V[:, np.argmin(w)]
    return float(np.degrees(np.arctan2(v[0], v[1])) % 180.0)


def dangle(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def trust_step(G, d, a0, rho):
    """argmin |G a - d|^2 subject to |a - a0| <= rho |a0| (Levenberg on the step)."""
    full = np.linalg.lstsq(G, d, rcond=None)[0]
    if rho is None or np.linalg.norm(full - a0) <= rho * np.linalg.norm(a0):
        return full, False
    r = d - G @ a0
    GtG, Gtr, R = G.T @ G, G.T @ r, rho * np.linalg.norm(a0)
    lo, hi = 0.0, 1.0
    step = lambda lam: np.linalg.solve(GtG + lam * np.eye(len(a0)), Gtr)
    while np.linalg.norm(step(hi)) > R:
        hi *= 10.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if np.linalg.norm(step(mid)) > R else (lo, mid)
    return a0 + step(hi), True


def invert(F, X, d, a_true, a_start, mu, rho, max_pass=30):
    a = a_start.copy()
    hist, seen, prev = [], {}, None
    for it in range(max_pass):
        rc = RecordingCoulomb(F, mu, remote6=full6(a) * MPA).solve(cores=1)
        Q = np.concatenate(rc.state)
        D = np.concatenate(rc.dirs)
        u = displ(rc, X)
        mis = float(np.linalg.norm(u - d) / np.linalg.norm(d))
        key = Q.tobytes()
        moved = None
        if prev is not None:
            Qp, Dp = prev
            sl = (Q != STICK) & (Q != OPEN) & (Qp != STICK) & (Qp != OPEN)
            moved = float(np.degrees(np.arccos(np.clip(np.sum(D[sl] * Dp[sl], axis=1), -1, 1))).max()) if sl.any() else 0.0
        rec = dict(passno=it, alpha=a.tolist(), az_err=dangle(azimuth(a), azimuth(a_true)),
                   tensor_err=float(np.linalg.norm(a - a_true) / np.linalg.norm(a_true)), misfit=mis,
                   stuck=float(np.mean(Q == STICK)), open=float(np.mean(Q == OPEN)),
                   state_changes=None if prev is None else int(np.sum(Q != prev[0])), dir_change_deg=moved)
        hist.append(rec)
        if prev is not None and rec["state_changes"] == 0 and moved < 0.5:
            return dict(status="converged", passes=it, history=hist)
        # cycling: the state AND the direction field recur from a pass before the previous one
        for j, (Qj, Dj) in seen.get(key, []):
            sl = (Q != STICK) & (Q != OPEN)
            ang = float(np.degrees(np.arccos(np.clip(np.sum(D[sl] * Dj[sl], axis=1), -1, 1))).max()) if sl.any() else 0.0
            if j < it - 1 and ang < 0.5:
                return dict(status="cycling", passes=it, history=hist, cycle_from=j)
        seen.setdefault(key, []).append((it, (Q.copy(), D.copy())))
        prev = (Q.copy(), D.copy())
        G = np.column_stack([displ(FrozenNet(F, rc.dirs, mu, remote6=full6(np.eye(4)[j]) * MPA,
                                             state=rc.state).solve(cores=1), X) for j in range(4)])
        a, clipped = trust_step(G, d, a, rho)
        rec["trust_active"] = clipped
    return dict(status="max passes", passes=max_pass, history=hist)


def run_case(il, mu, rho, seed=11, rot=30.0):
    """One (loading, friction, trust region) case; run in its own process by main()."""
    F = [tsurf_fault(s) for s in read_tsurf(TS)]
    X = grid()
    rng = np.random.default_rng(seed)
    st, regime = [loading(rng) for _ in range(il + 1)][il]
    a_true = np.array(flat6(tensor(**st)))[list(COMP)] / MPA
    a_start = np.array(flat6(tensor(**dict(st, theta=(st["theta"] + rot) % 180.0))))[list(COMP)] / MPA
    tr = Net(F, stress=st, frictions=[mu, mu], normal="free").solve()
    d = displ(tr, X)
    if np.linalg.norm(d) < 1e-6:
        return dict(load=il, regime=regime, mu=mu, rho=rho, status="locked")
    r = invert(F, X, d, a_true, a_start, mu, rho)
    last = r["history"][-1]
    return dict(load=il, regime=regime, mu=mu, rho=rho, status=r["status"], passes=r["passes"],
                az_err_start=dangle(azimuth(a_start), azimuth(a_true)), az_err=last["az_err"],
                tensor_err=last["tensor_err"], misfit=last["misfit"], stuck=last["stuck"], history=r["history"])


def main(n_load=3, mus=(0.1, 0.2, 0.3, 0.4), rhos=(None, 0.3, 0.1), jobs=3):
    """Each case in a fresh process (hundreds of models per case otherwise accumulate)."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    cases = [(il, mu, rho) for il in range(n_load) for mu in mus for rho in rhos]

    def one(c):
        il, mu, rho = c
        code = (f"import json,sys; sys.path.insert(0,{HERE!r}); from e9_iterated import run_case; "
                f"print('JSON'+json.dumps(run_case({il}, {mu}, {rho!r})))")
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("JSON")]
        if not line:
            return dict(load=il, mu=mu, rho=rho, status=f"process failed ({p.returncode})")
        return json.loads(line[-1][4:])
    out = []
    with ThreadPoolExecutor(jobs) as ex:
        for row in ex.map(one, cases):
            out.append(row)
            if row["status"] in ("locked",) or row["status"].startswith("process"):
                print(f"load {row['load']} mu={row['mu']:.1f} rho={str(row['rho']):4s}: {row['status']}", flush=True)
            else:
                print(f"load {row['load']} {row['regime']:11s} mu={row['mu']:.1f} rho={str(row['rho']):4s}: "
                      f"{row['status']:10s} passes={row['passes']:2d}  azimuth error {row['az_err_start']:.0f}° -> "
                      f"{row['az_err']:.2f}°  tensor error {row['tensor_err']:.1e}  misfit {row['misfit']:.1e}"
                      f"  stuck {row['stuck']:.2f}", flush=True)
            json.dump(out, open(os.path.join(HERE, "e9_iterated.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
