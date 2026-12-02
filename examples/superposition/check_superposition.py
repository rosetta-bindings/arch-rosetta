#!/usr/bin/env python3
# =============================================================================
#  Exactness check: superposed project vs. a direct arch re-solve
#
#  Rebuilds the model of a project, applies ONE combined loading (Andersonian
#  gradient remote + uniform remote + fault pressures + thermal field) directly,
#  solves it, and compares fault Burgers vectors and grid stress/displacement
#  with the weighted sum of the stored basis simulations.
#
#  Run:  python3 check_superposition.py project.npz
# =============================================================================

import os
import sys

import numpy as np

import core


def main(path):
    arch = core.load_arch()
    prj = core.Project(path)
    spec = prj.spec
    kinds = prj.kinds()

    # A non-trivial parameter set touching every loading present in the project.
    p = core.default_params(prj)
    p.update(theta=63.0, Rbar=1.3, dsg=12.0, uni_v=5.0, uni_d=3.0)
    p["pressure"] = {f["name"]: dict(p0=2.0 + i, pg=4.0) for i, f in enumerate(prj.faults)}
    p["thermal"] = dict(alpha=1.2e-5, t_surf=20.0, t_ref=10.0, grad=25.0)
    alpha = core.alpha_from_params(prj.bases, prj.faults, p)
    fb_sup, grids_sup = prj.superpose(alpha)

    # --- direct solve ---------------------------------------------------------
    mat = spec["material"]
    model = arch.Model()
    model.setHalfSpace(spec["half_space"])
    model.setMaterial(mat["poisson"], mat["young"], mat["density"])
    for i, f in enumerate(prj.faults):
        s = model.addSurface(f["V"].ravel().tolist(), f["T"].ravel().tolist())
        for ax in core.AXES:
            s.setBcType(ax, f["bc"][ax])
        P = p["pressure"][f["name"]]
        if any(b.get("fault") == i for b in prj.bases):
            zc = core.triangle_centers(f["V"], f["T"])[:, 2]
            p0 = P["p0"] * 1e6 if "pressure_uni" in kinds else 0.0
            pg = P["pg"] * 1e3 if "pressure_grad" in kinds else 0.0
            s.setBcValues("normal", (p0 - pg * zc).tolist())

    g = dict(zip(core.ANDERSON_COMPS, core.anderson_tensor(
        p["theta"], *core.anderson_magnitudes(p["Rbar"], p["rho"] * core.G_ACC, p["dsg"] * 1e3))))
    u = dict(zip(core.ANDERSON_COMPS, core.anderson_tensor(
        p["theta"], *core.anderson_magnitudes(p["Rbar"], p["uni_v"] * 1e6, p["uni_d"] * 1e6))))
    use_g, use_u = "remote_grad" in kinds, "remote_uni" in kinds

    def remote(x, y, z):
        out = [0.0] * 6
        for c in core.ANDERSON_COMPS:
            k = core.STRESS_INDEX[c]
            out[k] = (g[c] * z if use_g else 0.0) - (u[c] if use_u else 0.0)
        return out

    r = arch.UserRemote(remote, True)
    model.addRemote(r)
    tf = None
    if "thermal_uni" in kinds:
        th = p["thermal"]
        tf = arch.TemperatureField()
        tf.setFunction(lambda x, y, z: th["t_surf"] + th["grad"] * 1e-3 * (-z))
        tf.setReferenceTemperature(th["t_ref"])
        model.setThermalExpansion(th["alpha"])
        model.setTemperatureField(tf)

    sol = spec["solver"]
    solver = arch.Solver(model)
    solver.select(sol["name"])
    solver.setArgs(f"eps={sol['eps']} maxIter={sol['maxIter']}")
    solver.run(True)

    fb = np.array(arch.Postprocess(model).burgers(True, True)).reshape(-1, 3)
    print(f"\n{'quantity':28s} {'max |direct|':>14s} {'max |diff|':>12s} {'relative':>10s}")
    worst = 0.0

    def report(label, a, b):
        nonlocal worst
        ok = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        ref, err = np.abs(a[ok]).max(), np.abs(a[ok] - b[ok]).max()
        worst = max(worst, err / ref)
        print(f"{label:28s} {ref:14.4e} {err:12.3e} {err / ref:10.2e}")

    report("fault Burgers", fb, fb_sup)
    rng = np.random.default_rng(0)
    for gr, (d_sup, s_sup) in zip(prj.grids, grids_sup):
        ok = np.where(np.isfinite(s_sup).all(axis=1))[0]
        idx = rng.choice(ok, size=min(300, len(ok)), replace=False)
        pts = gr["points"][idx].ravel().tolist()
        pp = arch.ParallelPostprocess(model)
        pp.setNbCores(os.cpu_count() or 1)
        report(f"grid '{gr['name']}' displ", np.array(pp.displ(pts)).reshape(-1, 3), d_sup[idx])
        report(f"grid '{gr['name']}' stress", np.array(pp.stress(pts)).reshape(-1, 6), s_sup[idx])

    print(f"\nworst relative mismatch: {worst:.2e}  "
          f"({'OK' if worst < 1e-4 else 'CHECK'}: grid data are stored in float32, "
          f"the solver converges to eps = {sol['eps']})")
    sys.stdout.flush()
    os._exit(0 if worst < 1e-4 else 1)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: check_superposition.py project.npz")
    main(sys.argv[1])
