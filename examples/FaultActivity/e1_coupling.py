"""Experiment 1 -- the size of the coupling error (HDR ch. 11, Validation).

Configuration C1: two parallel vertical faults of length L, side by side at a
spacing d.  For each d/L, the response of fault 1 is taken three ways and compared
with fault 1 solved alone (the exact removal of fault 2, eq. schur-removal):

  Boolean   -- slip of fault 1 from the two-fault solve           b_1 = b_11 + b_12
  pairwise  -- part of it due to the load on fault 1 only          b_11 = G_11 t_1
  exact     -- fault 1 alone                                       T_11^{-1} t_1

The chapter predicts that the Boolean error is first order in the coupling and the
pairwise error second order, so log(pairwise) against log(Boolean) has slope 2.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Net, obs_grid  # noqa: E402

L = 10000.0
RATIOS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
F1 = dict(center=(0.0, 0.0), strike=0.0, dip=90.0, length=L)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    alone = Net([F1]).solve()
    b_alone = alone.slip(0)
    out = []
    for r in RATIOS:
        F2 = dict(center=(r * L, 0.0), strike=0.0, dip=90.0, length=L)
        F = [F1, F2]
        X = obs_grid(F)
        full = Net(F).solve()
        pair = Net(F, load_on=[0]).solve(cores=1)
        s_alone = alone.stress_from(0, X)
        # stress radiated by fault 1 with the pairwise slip: put b_11 on fault 1 of a
        # one-fault model and post-process (the kernel depends on geometry only)
        tmp = Net([F1])
        tmp.set_slip(0, pair.slip(0))
        row = dict(
            d_over_L=r,
            slip_boolean=rel(full.slip(0), b_alone),
            slip_pairwise=rel(pair.slip(0), b_alone),
            stress_boolean=rel(full.stress_from(0, X), s_alone),
            stress_pairwise=rel(tmp.stress_from(0, X), s_alone),
            n_obs=len(X),
        )
        out.append(row)
        print(f"d/L={r:5.2f}  slip: bool {row['slip_boolean']:.3e} pair {row['slip_pairwise']:.3e}"
              f"   stress: bool {row['stress_boolean']:.3e} pair {row['stress_pairwise']:.3e}", flush=True)

    b = np.log([o["slip_boolean"] for o in out])
    p = np.log([o["slip_pairwise"] for o in out])
    far = np.array([o["d_over_L"] for o in out]) >= 0.5
    slope = float(np.polyfit(b[far], p[far], 1)[0])
    print(f"order of the pairwise error relative to the Boolean one (d/L >= 0.5): {slope:.2f}")
    json.dump(dict(L=L, rows=out, pairwise_order=slope),
              open(os.path.join(os.path.dirname(__file__), "e1_coupling.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
