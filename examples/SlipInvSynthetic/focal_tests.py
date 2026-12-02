#!/usr/bin/env python3
# ============================================================================
# Focal-mechanism tests of the synthetic case: nodal-plane ambiguity and
# catalogue size. Each configuration inverts InSAR+GPS+focal mechanisms, and
# all data, at the given eps.
#
# Usage: ./focal_tests.py N_FOCAL BOTH_PLANES(0|1) eps [eps ...]
#        -> focal_<N>_<both>.json
# ============================================================================
import json
import os
import sys

import synthetic as S
from controls import band_errors


def main():
    n, both = int(sys.argv[1]), bool(int(sys.argv[2]))
    eps_list = [float(e) for e in sys.argv[3:]] or [0.3, 1.0]
    S.N_FOCAL, S.BOTH_PLANES = n, both
    pos, idx = S.fault_mesh()
    model, fault, _ = S.make_model(pos, idx)
    sv = S.arch.SeidelSolver(model)
    sv.setEps(1e-10)
    sv.setMaxIter(5000)
    sv.run(True)
    true = S.local_slip(fault)
    data = S.make_data(model, pos)
    out = {}
    for e in eps_list:
        for name, kinds in (("+focal", ("insar", "gps", "aftershocks")), ("All", S.ALL)):
            m, f, _ = S.invert(pos, idx, data, kinds, e)
            est = S.local_slip(f)
            r = dict(slip_error=S.slip_error(true, est), bands=band_errors(pos, idx, true, est), **S.misfits(data, S.predict(m, data)))
            out[f"{name}|{e:g}"] = r
            print(f"N={n} both={int(both)} eps={e:<4} {name:7s} err={100 * r['slip_error']:5.1f}%  "
                  + " ".join(f"[{k}]={100 * v:5.1f}%" for k, v in r["bands"].items())
                  + f"  focal={r['aftershocks']:.3g}", flush=True)
    json.dump(out, open(os.path.join(S.HERE, f"focal_{n}_{int(both)}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
