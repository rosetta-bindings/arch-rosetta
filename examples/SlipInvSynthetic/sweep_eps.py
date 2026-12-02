#!/usr/bin/env python3
# eps sweep of the synthetic test: slip error and data misfits per case
import json, os, sys, numpy as np
import synthetic as S
eps_list = [float(e) for e in sys.argv[1:]] or [0.1, 0.3, 1.0, 3.0, 10.0]
pos, idx = S.fault_mesh()
model, fault, _ = S.make_model(pos, idx)
sv = S.arch.SeidelSolver(model); sv.setEps(1e-10); sv.setMaxIter(5000); sv.run(True)
true = S.local_slip(fault)
data = S.make_data(model, pos)
out = {}
for name, kinds in S.CASES.items():
    for e in eps_list:
        m, f, _ = S.invert(pos, idx, data, kinds, e)
        est = S.local_slip(f)
        mis = S.misfits(data, S.predict(m, data))
        out[f"{name}|{e}"] = dict(slip_error=S.slip_error(true, est), **mis)
        print(f"{name:15s} eps={e:<5} err={100*S.slip_error(true, est):6.1f}%  " + "  ".join(f"{k}={v:.3g}" for k, v in mis.items()), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sweep_eps.json"), "w"), indent=1)
