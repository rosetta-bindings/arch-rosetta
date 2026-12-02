"""Multi-parametric omega sweep (HDR ch. 5, after Lejri et al. 2015): for each configuration,
the mean misfit omega_bar over an Andersonian domain of 7 x 12 stress states (alpha uniform,
theta every 15 deg).  One job = one domain, run in its own process; results in results/.

    python3 omega_sweep.py            # all jobs, 8 in parallel
    python3 omega_sweep.py --job K    # one job (used internally)
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
ALPHAS = (np.arange(7) + 0.5) / 7 * np.pi - np.pi / 2
THETAS = np.arange(0.0, 180.0, 15.0)
MUS = (0.0, 0.3, 0.6, 0.9)


def jobs():
    J = []
    for g in ["planar"] + [f"delta{d}" for d in (30, 60, 90, 120, 150)] + [f"Am{a}" for a in (0.1, 0.2, 0.3, 0.4, 0.5)]:
        for mu in MUS:
            J.append(dict(family="geometry", geom=g, mu=mu, nu=0.25, half=False, s3=0.0, P=0.0))
    for half in (False, True):
        for mu in MUS:
            J.append(dict(family="surface", geom="semi", mu=mu, nu=0.25, half=half, s3=0.0, P=0.0))
    for nu in (0.01, 0.49):
        for mu in (0.0, 0.3):
            J.append(dict(family="poisson", geom="delta30", mu=mu, nu=nu, half=False, s3=0.0, P=0.0))
    for s3 in (0.0, 0.3, 0.6):
        for P in (0.3, 0.6, 0.9):
            J.append(dict(family="pressure", geom="delta30", mu=0.0, nu=0.25, half=False, s3=s3, P=P))
    return J


def run_job(k):
    sys.path.insert(0, HERE)
    from omega_common import GEOMETRIES, SCALE, anderson, omega_state, rbar
    j = jobs()[k]
    meshes = GEOMETRIES[j["geom"]]()
    dom = np.full((len(ALPHAS), len(THETAS)), np.nan)
    dmax = np.full_like(dom, np.nan)
    for ia, a in enumerate(ALPHAS):
        for it, t in enumerate(THETAS):
            r = omega_state(meshes, anderson(a, t, j["s3"]), j["mu"], j["nu"], j["half"], j["P"] * SCALE)
            if r is not None:
                dom[ia, it], dmax[ia, it] = r["mean"], r["max"]
    v = dom[np.isfinite(dom)]
    res = dict(job=k, **j, alphas=ALPHAS.tolist(), rbar=[rbar(a) for a in ALPHAS], thetas=THETAS.tolist(),
               domain=np.where(np.isfinite(dom), dom, -1).tolist(),
               domain_max=np.where(np.isfinite(dmax), dmax, -1).tolist(),
               white=float(np.mean(~np.isfinite(dom))),
               mean=float(v.mean()) if v.size else None, median=float(np.median(v)) if v.size else None,
               p90=float(np.percentile(v, 90)) if v.size else None, max=float(v.max()) if v.size else None,
               frac_above5=float(np.mean(v > 5.0)) if v.size else None)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"job{k:03d}.json"), "w"))
    return res


def main(workers=8):
    J = jobs()
    os.makedirs(OUT, exist_ok=True)
    todo = [k for k in range(len(J)) if not os.path.exists(os.path.join(OUT, f"job{k:03d}.json"))]
    print(f"{len(todo)} of {len(J)} jobs to run", flush=True)

    def one(k):
        p = subprocess.run([sys.executable, __file__, "--job", str(k)], capture_output=True, text=True)
        f = os.path.join(OUT, f"job{k:03d}.json")
        if not os.path.exists(f):
            return f"job {k} FAILED ({p.returncode}): {p.stderr[-300:]}"
        r = json.load(open(f))
        return (f"job {k:2d} {r['family']:8s} {r['geom']:8s} mu={r['mu']:.1f} nu={r['nu']:.2f} half={r['half']!s:5s}"
                f" s3={r['s3']:.1f} P={r['P']:.1f}: mean {r['mean'] if r['mean'] is None else round(r['mean'], 2)}"
                f"  p90 {r['p90'] if r['p90'] is None else round(r['p90'], 2)}  max {r['max'] if r['max'] is None else round(r['max'], 2)}"
                f"  white {r['white']:.2f}")
    with ThreadPoolExecutor(workers) as ex:
        for line in ex.map(one, todo):
            print(line, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--job":
        run_job(int(sys.argv[2]))
    else:
        main()
