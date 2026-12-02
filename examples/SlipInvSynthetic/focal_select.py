#!/usr/bin/env python3
# ============================================================================
# Nodal-plane ambiguity handled by selection instead of by writing both planes.
#
# Writing the Wallace-Bott row on both nodal planes (bothPlanes=True) imposes a
# condition that the true stress does not satisfy on the auxiliary plane, and
# biases the slip. Here each event keeps ONE plane, chosen as the one whose
# predicted resolved-shear direction best matches its slip vector:
#
#   0. start from the InSAR+GPS solution
#   1. for each event, compare the two nodal planes (n, s) and (s, n)
#   2. invert InSAR+GPS+focal mechanisms with the selected planes
#   3. repeat 1-2 (NITER passes)
#
# Usage: ./focal_select.py N_FOCAL eps [NITER]  -> focal_select_<N>_<eps>.json
# ============================================================================
import copy
import json
import os
import sys

import numpy as np

import synthetic as S
from controls import band_errors


def select_planes(model, d):
    """Per event, the nodal plane (normal, slip) best explained by the current stress."""
    T = S.stress_tensors(model, d["pos"])
    n1, s1 = d["normal"], d["obs"]
    n2, s2 = s1, n1  # auxiliary plane: normal = slip, slip = normal
    p1, _ = S.shear_dir(T, n1)
    p2, _ = S.shear_dir(T, n2)
    a1 = S.angle_between_dirs(p1, s1)
    a2 = S.angle_between_dirs(p2, s2)
    first = a1 <= a2
    n = np.where(first[:, None], n1, n2)
    s = np.where(first[:, None], s1, s2)
    return n, s, first


def main():
    n_focal, eps = int(sys.argv[1]), float(sys.argv[2])
    niter = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    S.N_FOCAL, S.BOTH_PLANES = n_focal, False
    pos, idx = S.fault_mesh()
    model, fault, _ = S.make_model(pos, idx)
    sv = S.arch.SeidelSolver(model)
    sv.setEps(1e-10)
    sv.setMaxIter(5000)
    sv.run(True)
    true = S.local_slip(fault)
    data = S.make_data(model, pos)
    # in the synthetic data, plane 1 (data["aftershocks"]["normal"]) is the true fault plane

    out = {}
    for case, extra in (("+focal", ()), ("All", ("joints", "slickenlines"))):
        m, f, _ = S.invert(pos, idx, data, ("insar", "gps") + extra, eps)  # start: no focal data
        hist = []
        for it in range(niter):
            n, s, first = select_planes(m, data["aftershocks"])
            sel = copy.deepcopy(data)
            sel["aftershocks"]["normal"], sel["aftershocks"]["obs"] = n, s
            m, f, _ = S.invert(pos, idx, sel, ("insar", "gps", "aftershocks") + extra, eps)
            est = S.local_slip(f)
            r = dict(
                pass_=it + 1,
                correct_planes=float(np.mean(first)),
                slip_error=S.slip_error(true, est),
                bands=band_errors(pos, idx, true, est),
                **S.misfits(data, S.predict(m, data)),
            )
            hist.append(r)
            print(
                f"N={n_focal} eps={eps:<4} {case:7s} pass {it + 1}: true plane chosen {100 * np.mean(first):5.1f}%  "
                f"err={100 * r['slip_error']:5.1f}%  "
                + " ".join(f"[{k}]={100 * v:5.1f}%" for k, v in r["bands"].items()),
                flush=True,
            )
        out[case] = hist
    json.dump(out, open(os.path.join(S.HERE, f"focal_select_{n_focal}_{eps:g}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
