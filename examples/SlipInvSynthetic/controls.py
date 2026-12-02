#!/usr/bin/env python3
# ============================================================================
# Control cases of the synthetic test: what do the stress-derived data add to
# the geodesy? Same forward model and data as synthetic.py (same seed).
#
#   Geodesy       : InSAR + GPS
#   +joints / +slickenlines / +aftershocks : Geodesy + one orientation type
#   All           : Geodesy + the three orientation types
#
# Slip error is also split by depth band (0-5, 5-10, 10-15 km).
#
# Usage: ./controls.py eps [eps ...]   -> controls_<eps>.json
# ============================================================================
import json
import os
import sys

import numpy as np

import synthetic as S

GEO = ("insar", "gps")
CASES = {
    "Geodesy": GEO,
    "+joints": GEO + ("joints",),
    "+slickenlines": GEO + ("slickenlines",),
    "+aftershocks": GEO + ("aftershocks",),
    "All": S.ALL,
}
BANDS = ((0, 5), (5, 10), (10, 15))


def band_errors(pos, idx, true, est):
    c = pos[idx.reshape(-1, 3)].mean(axis=1)
    depth = -c[:, 2]
    out = {}
    for lo, hi in BANDS:
        m = (depth >= lo) & (depth < hi)
        out[f"{lo}-{hi} km"] = S.slip_error(true[m], est[m])
    return out


def main():
    eps_list = [float(e) for e in sys.argv[1:]] or [1.0]
    pos, idx = S.fault_mesh()
    model, fault, _ = S.make_model(pos, idx)
    sv = S.arch.SeidelSolver(model)
    sv.setEps(1e-10)
    sv.setMaxIter(5000)
    sv.run(True)
    true = S.local_slip(fault)
    data = S.make_data(model, pos)
    for e in eps_list:
        out = {}
        for name, kinds in CASES.items():
            m, f, _ = S.invert(pos, idx, data, kinds, e)
            est = S.local_slip(f)
            out[name] = dict(
                slip_error=S.slip_error(true, est), bands=band_errors(pos, idx, true, est), **S.misfits(data, S.predict(m, data))
            )
            b = out[name]["bands"]
            print(
                f"eps={e:<4} {name:14s} err={100 * out[name]['slip_error']:5.1f}%  "
                + " ".join(f"[{k}]={100 * v:5.1f}%" for k, v in b.items())
                + "  "
                + " ".join(f"{k}={out[name][k]:.3g}" for k in ("insar", "gps", "joints", "slickenlines", "aftershocks")),
                flush=True,
            )
        json.dump(out, open(os.path.join(S.HERE, f"controls_{e:g}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
