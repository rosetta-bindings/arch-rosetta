#!/usr/bin/env python3
# eps sweep of one case of synthetic.CASES, merged into sweep_eps.json
# Usage: ./sweep_case.py CASE eps [eps ...]
import json, os, sys
import synthetic as S

name, eps_list = sys.argv[1], [float(e) for e in sys.argv[2:]]
pos, idx = S.fault_mesh()
model, fault, _ = S.make_model(pos, idx)
sv = S.arch.SeidelSolver(model); sv.setEps(1e-10); sv.setMaxIter(5000); sv.run(True)
true = S.local_slip(fault)
data = S.make_data(model, pos)
path = os.path.join(S.HERE, "sweep_eps.json")
out = {}
for e in eps_list:
    m, f, _ = S.invert(pos, idx, data, S.CASES[name], e)
    out[f"{name}|{e}"] = dict(slip_error=S.slip_error(true, S.local_slip(f)), **S.misfits(data, S.predict(m, data)))
    print(name, e, out[f"{name}|{e}"], flush=True)
sweep = json.load(open(path)); sweep.update(out); json.dump(sweep, open(path, "w"), indent=1)
