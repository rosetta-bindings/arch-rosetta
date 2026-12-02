#!/usr/bin/env python3
# ============================================================================
# Synthetic test of the slip inversion with mixed data: geodetic (InSAR, GPS)
# and stress-derived (joint orientations, slickenlines, aftershock focal
# mechanisms).
#
#   1. Forward model: a 40 km long, 15 km deep strike-slip fault with a 15 deg
#      bend, in an elastic half-space, loaded by a remote stress (lithostatic +
#      uniform horizontal deviatoric part) and solved by the BEM (opening
#      locked, shear traction free). Its slip is the "true" slip.
#   2. Synthetic observations, with noise:
#        - InSAR line-of-sight displacement on a regular grid,
#        - 3-component GPS displacements at scattered stations,
#        - joint normals (sigma_3 direction of the total stress) at outcrops,
#        - slickenlines on small outcrop faults (Wallace-Bott direction of the
#          total stress),
#        - aftershock focal mechanisms at depth (fault-plane normal + slip).
#   3. Inversion of each data type alone and of all of them together, on a
#      fresh model with the same mesh and the known remote stress, each dataset
#      weighted by 1/sigma^2 of its noise.
#
# Units: km for lengths, MPa for stresses (so the slip comes out in km).
#
# Usage: ./synthetic.py [--eps 1] [--out results.npz]
# ============================================================================

import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_BINDING_DIR = os.path.join(HERE, "..", "..", "bindings", "nanobind")
_candidates = sorted(glob.glob(os.path.join(_BINDING_DIR, "arch*.so")))
if not _candidates:
    sys.exit(f"No built `arch` extension found in {_BINDING_DIR} — build it first.")
_spec = importlib.util.spec_from_file_location("arch", _candidates[0])
arch = importlib.util.module_from_spec(_spec)
sys.modules["arch"] = arch
_spec.loader.exec_module(arch)

# ---------------------------------------------------------------- constants --
POISSON, YOUNG = 0.25, 30000.0  # -, MPa
RHO_G = 0.025  # MPa/km (2500 kg/m3)
S_H, S_h, AZ_H = -4.0, 2.0, 30.0  # deviatoric horizontal stresses (MPa), az of S_H (deg from N)
LOS = np.array([-0.38, 0.07, -0.92]) / np.linalg.norm([-0.38, 0.07, -0.92])
NOISE = {  # 1-sigma noise of the synthetic observations
    "insar": 3e-6,  # km (3 mm)
    "gps_h": 1.5e-6,  # km
    "gps_v": 4e-6,  # km
    "angle": np.radians(5.0),  # orientation data
}
INSAR_GAP = 4.0  # km: no InSAR data closer than this to the surface trace
N_FOCAL = 40  # number of aftershock focal mechanisms
BOTH_PLANES = False  # False: fault plane known; True: nodal-plane ambiguity
RNG = np.random.default_rng(1999)


# ------------------------------------------------------------------- remote --
def remote_stress(x, y, z):
    """Lithostatic + uniform horizontal deviatoric stress; traction-free at z=0."""
    lith = -RHO_G * abs(z)
    a = np.radians(AZ_H)
    # unit vector of S_H in (x=E, y=N)
    c, s = np.sin(a), np.cos(a)
    sxx = lith + S_H * c * c + S_h * s * s
    syy = lith + S_H * s * s + S_h * c * c
    sxy = (S_H - S_h) * c * s
    return [sxx, sxy, 0.0, syy, 0.0, lith]


# --------------------------------------------------------------------- mesh --
def fault_mesh(n_strike=24, n_dip=9, length=40.0, depth=15.0, bend=15.0, dip=85.0):
    """Vertical-ish strike-slip fault along y, with a change of strike at y=0."""
    t = np.tan(np.radians(bend))
    s = np.linspace(-length / 2, length / 2, n_strike + 1)
    d = np.linspace(0.0, depth, n_dip + 1)
    pos = []
    for dd in d:
        for ss in s:
            x = (ss * t if ss > 0 else 0.0) + dd / np.tan(np.radians(dip))
            pos.append((x, ss, -dd))
    idx = []
    for j in range(n_dip):
        for i in range(n_strike):
            v0 = j * (n_strike + 1) + i
            v1, v2 = v0 + 1, v0 + n_strike + 1
            v3 = v2 + 1
            idx += [v0, v2, v1, v1, v2, v3]
    return np.array(pos), np.array(idx)


def make_model(pos, idx):
    model = arch.Model()
    model.setHalfSpace(True)
    model.setMaterial(POISSON, YOUNG, 0.0)
    fault = model.addSurface(list(pos.ravel()), list(idx))
    fault.setBcType("normal", "fixed")
    fault.setBcType("strike", "free")
    fault.setBcType("dip", "free")
    remote = arch.UserRemote(remote_stress, True)
    model.addRemote(remote)
    return model, fault, remote


def local_slip(fault):
    """Per-triangle slip in the arch local frame (normal, strike, dip), km."""
    return np.array(fault.displ(True, True)).reshape(-1, 3)


# --------------------------------------------------------------- stress ops --
def stress_tensors(model, pts):
    s = np.array(arch.Postprocess(model).stress(list(np.asarray(pts).ravel()))).reshape(-1, 6)
    T = np.empty((len(s), 3, 3))
    T[:, 0, 0], T[:, 0, 1], T[:, 0, 2] = s[:, 0], s[:, 1], s[:, 2]
    T[:, 1, 1], T[:, 1, 2], T[:, 2, 2] = s[:, 3], s[:, 4], s[:, 5]
    T[:, 1, 0], T[:, 2, 0], T[:, 2, 1] = s[:, 1], s[:, 2], s[:, 4]
    return T


def sigma3_dir(T):
    """Direction of the least compressive principal stress (tension > 0)."""
    w, v = np.linalg.eigh(T)
    return v[:, :, 2]  # largest eigenvalue


def shear_dir(T, n):
    t = np.einsum("kij,kj->ki", T, n)
    ts = t - np.sum(t * n, axis=1)[:, None] * n
    return ts / np.linalg.norm(ts, axis=1)[:, None], np.linalg.norm(ts, axis=1)


def perturb(v, angle, rng):
    """Rotate unit vectors by a random angle ~ N(0, angle) about a random axis."""
    out = []
    for u in v:
        a = rng.normal() * angle
        r = rng.normal(size=3)
        r -= r.dot(u) * u
        r /= np.linalg.norm(r)
        out.append(u * np.cos(a) + np.cross(r, u) * np.sin(a))
    return np.array(out)


def perturb_in_plane(d, n, angle, rng):
    """Rotate in-plane directions d about the plane normals n."""
    a = rng.normal(size=len(d)) * angle
    return d * np.cos(a)[:, None] + np.cross(n, d) * np.sin(a)[:, None]


def angle_between_axes(a, b):
    """Angle (deg) between undirected axes."""
    c = np.abs(np.sum(a * b, axis=1)).clip(0, 1)
    return np.degrees(np.arccos(c))


def angle_between_dirs(a, b):
    c = np.sum(a * b, axis=1).clip(-1, 1)
    return np.degrees(np.arccos(c))


def random_unit(n, rng):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1)[:, None]


# ----------------------------------------------------------------- data set --
def far_from_trace(xy, pos, dmin):
    trace = pos[np.abs(pos[:, 2]) < 1e-9][:, :2]
    d = np.min(np.linalg.norm(xy[:, None, :] - trace[None, :, :], axis=2), axis=1)
    # also distance to the trace segments (dense sampling)
    ts = np.linspace(0, 1, 20)
    seg = np.concatenate([trace[i] + (trace[i + 1] - trace[i]) * ts[:, None] for i in range(len(trace) - 1)])
    d = np.min(np.linalg.norm(xy[:, None, :] - seg[None, :, :], axis=2), axis=1)
    return d > dmin


def make_data(model, pos):
    post = arch.Postprocess(model)
    data = {}

    # InSAR: 2 km grid over 60 x 60 km, decorrelated within INSAR_GAP km of
    # the surface rupture (as real interferograms are)
    g = np.arange(-30.0, 30.01, 2.0)
    X, Y = np.meshgrid(g, g)
    xy = np.c_[X.ravel(), Y.ravel()]
    xy = xy[far_from_trace(xy, pos, INSAR_GAP)]
    p = np.c_[xy, np.zeros(len(xy))]
    u = np.array(post.displ(list(p.ravel()))).reshape(-1, 3)
    data["insar"] = dict(pos=p, true=u @ LOS, obs=u @ LOS + RNG.normal(size=len(p)) * NOISE["insar"])

    # GPS: 30 stations
    xy = RNG.uniform(-28, 28, size=(60, 2))
    xy = xy[far_from_trace(xy, pos, 2.0)][:30]
    p = np.c_[xy, np.zeros(len(xy))]
    u = np.array(post.displ(list(p.ravel()))).reshape(-1, 3)
    sig = np.array([NOISE["gps_h"], NOISE["gps_h"], NOISE["gps_v"]])
    data["gps"] = dict(pos=p, true=u, obs=u + RNG.normal(size=u.shape) * sig, sigma=sig)

    # Joints: 60 outcrops within 1-5 km of the fault (inside the InSAR gap),
    # at 100 m depth
    xy = RNG.uniform(-22, 22, size=(400, 2))
    keep = far_from_trace(xy, pos, 1.0) & ~far_from_trace(xy, pos, 5.0)
    xy = xy[keep][:60]
    p = np.c_[xy, -0.1 * np.ones(len(xy))]
    n_true = sigma3_dir(stress_tensors(model, p))
    data["joints"] = dict(pos=p, true=n_true, obs=perturb(n_true, NOISE["angle"], RNG))

    # Slickenlines: 40 small faults with random orientations, 1-5 km from the
    # fault, at 100 m depth
    xy = RNG.uniform(-22, 22, size=(400, 2))
    keep = far_from_trace(xy, pos, 1.0) & ~far_from_trace(xy, pos, 5.0)
    xy = xy[keep][:40]
    p = np.c_[xy, -0.1 * np.ones(len(xy))]
    n = random_unit(len(p), RNG)
    d_true, _ = shear_dir(stress_tensors(model, p), n)
    n_obs = perturb(n, NOISE["angle"], RNG)
    d_obs = d_true - np.sum(d_true * n_obs, axis=1)[:, None] * n_obs
    d_obs /= np.linalg.norm(d_obs, axis=1)[:, None]
    d_obs = perturb_in_plane(d_obs, n_obs, NOISE["angle"], RNG)
    data["slickenlines"] = dict(pos=p, normal=n_obs, true=d_true, obs=d_obs)

    # Aftershock focal mechanisms: N_FOCAL events 1.5-6 km off the fault,
    # 2-13 km deep, on planes
    # sub-parallel to the main fault (+-30 deg strike), slip = Wallace-Bott
    # (400 candidates for the default 40 events keeps the original draw)
    xy = RNG.uniform(-20, 20, size=(max(400, 10 * N_FOCAL), 2))
    keep = far_from_trace(xy, pos, 1.5) & ~far_from_trace(xy, pos, 6.0)
    xy = xy[keep][:N_FOCAL]
    z = -RNG.uniform(2, 13, size=len(xy))
    p = np.c_[xy, z]
    st = np.radians(RNG.uniform(-30, 30, size=len(p)))
    dp = np.radians(RNG.uniform(60, 90, size=len(p)))
    n = np.c_[np.cos(st) * np.sin(dp), -np.sin(st) * np.sin(dp), np.cos(dp)]
    d_true, _ = shear_dir(stress_tensors(model, p), n)
    n_obs = perturb(n, NOISE["angle"], RNG)
    d_obs = d_true - np.sum(d_true * n_obs, axis=1)[:, None] * n_obs
    d_obs /= np.linalg.norm(d_obs, axis=1)[:, None]
    d_obs = perturb_in_plane(d_obs, n_obs, NOISE["angle"], RNG)
    data["aftershocks"] = dict(pos=p, normal=n_obs, true=d_true, obs=d_obs)

    return data


# ---------------------------------------------------------------- weighting --
def orientation_sigma(model, data):
    """1-sigma of an orientation row d.sigma.n (MPa): the angle noise times the
    typical deviatoric stress at the sites (estimated from the remote stress,
    which is known)."""
    dev = abs(S_H - S_h)
    return NOISE["angle"] * dev


def add_data(inv, data, kinds, model):
    """Feed the selected datasets, each weighted by 1/sigma^2."""
    keep = []
    if "insar" in kinds:
        d = data["insar"]
        x = arch.SlipInsarData(list(d["pos"].ravel()), list(d["obs"]), arch.Vector3(*LOS))
        inv.addData(x, 1.0 / NOISE["insar"] ** 2)
        keep.append(x)
    if "gps" in kinds:
        # Each GPS component is the projection of the displacement on a unit
        # axis: three InSAR-type datasets with LOS (1,0,0), (0,1,0), (0,0,1).
        d = data["gps"]
        for c, axis in enumerate(np.eye(3)):
            x = arch.SlipInsarData(list(d["pos"].ravel()), list(d["obs"][:, c]), arch.Vector3(*axis))
            inv.addData(x, 1.0 / d["sigma"][c] ** 2)
            keep.append(x)
    so = orientation_sigma(model, data)
    if "joints" in kinds:
        d = data["joints"]
        x = arch.SlipJointData(list(d["pos"].ravel()), list(d["obs"].ravel()))
        inv.addData(x, 1.0 / so**2)
        keep.append(x)
    if "slickenlines" in kinds:
        d = data["slickenlines"]
        x = arch.SlipShearPlaneData(list(d["pos"].ravel()), list(d["normal"].ravel()), list(d["obs"].ravel()))
        inv.addData(x, 1.0 / so**2)
        keep.append(x)
    if "aftershocks" in kinds:
        d = data["aftershocks"]
        # BOTH_PLANES=False: fault plane known; True: the Wallace-Bott row is
        # also written on the auxiliary nodal plane (no magnitudes)
        x = arch.SlipFocalMechanismData(
            list(d["pos"].ravel()), list(d["normal"].ravel()), list(d["obs"].ravel()), [], BOTH_PLANES
        )
        inv.addData(x, 1.0 / so**2)
        keep.append(x)
    return keep


def predict(model, data):
    """Predicted observations from the slip currently held by the model."""
    post = arch.Postprocess(model)
    out = {}
    u = np.array(post.displ(list(data["insar"]["pos"].ravel()))).reshape(-1, 3)
    out["insar"] = u @ LOS
    out["gps"] = np.array(post.displ(list(data["gps"]["pos"].ravel()))).reshape(-1, 3)
    out["joints"] = sigma3_dir(stress_tensors(model, data["joints"]["pos"]))
    for k in ("slickenlines", "aftershocks"):
        out[k], _ = shear_dir(stress_tensors(model, data[k]["pos"]), data[k]["normal"])
    return out


def misfits(data, pred):
    """Per dataset: rms (mm) for geodesy, mean angle (deg) for orientations."""
    m = {}
    m["insar"] = 1e6 * np.sqrt(np.mean((pred["insar"] - data["insar"]["obs"]) ** 2))
    m["gps"] = 1e6 * np.sqrt(np.mean((pred["gps"] - data["gps"]["obs"]) ** 2))
    m["joints"] = float(np.mean(angle_between_axes(pred["joints"], data["joints"]["obs"])))
    for k in ("slickenlines", "aftershocks"):
        m[k] = float(np.mean(angle_between_dirs(pred[k], data[k]["obs"])))
    return m


def invert(pos, idx, data, kinds, eps):
    model, fault, remote = make_model(pos, idx)
    inv = arch.SlipInversion(model)
    keep = add_data(inv, data, kinds, model)
    inv.setRegularization(eps)
    inv.setMaxIter(20000)
    inv.setEps(1e-10)
    inv.solve()
    assert keep
    return model, fault, remote


def slip_error(true, est):
    """rms of the slip-vector error over the elements, relative to the rms slip."""
    return float(np.sqrt(np.mean(np.sum((est - true) ** 2, axis=1)) / np.mean(np.sum(true**2, axis=1))))


# --------------------------------------------------------------------- main --
ALL = ("insar", "gps", "joints", "slickenlines", "aftershocks")
CASES = {
    "InSAR": ("insar",),
    "GPS": ("gps",),
    "InSAR+GPS": ("insar", "gps"),
    "Stress-derived": ("joints", "slickenlines", "aftershocks"),
    "All": ALL,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eps", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join(HERE, "results.npz"))
    a = ap.parse_args()

    pos, idx = fault_mesh()
    print(f"fault: {len(idx) // 3} triangles")

    # 1. forward
    model, fault, remote = make_model(pos, idx)
    solver = arch.SeidelSolver(model)
    solver.setEps(1e-10)
    solver.setMaxIter(5000)
    solver.run(True)
    true = local_slip(fault)
    gtrue = np.array(fault.displ(False, True)).reshape(-1, 3)
    print(f"true slip: max |b| = {1000 * np.max(np.linalg.norm(true, axis=1)):.2f} m")

    data = make_data(model, pos)
    for k, d in data.items():
        print(f"  {k:13s}: {len(d['pos'])} observations")
    pred_true = predict(model, data)
    m_true = misfits(data, pred_true)
    print("  noise level :", {k: round(v, 3) for k, v in m_true.items()})

    # 2. inversions
    res = {"pos": pos, "idx": idx, "true": true, "gslip_true": gtrue}
    for k, v in pred_true.items():
        res[f"predtrue_{k}"] = v
    table = {"noise": m_true}
    for name, kinds in CASES.items():
        model_i, fault_i, remote_i = invert(pos, idx, data, kinds, a.eps)
        est = local_slip(fault_i)
        pred = predict(model_i, data)
        m = misfits(data, pred)
        e = slip_error(true, est)
        table[name] = dict(slip_error=e, **m)
        res[f"slip_{name}"] = est
        res[f"gslip_{name}"] = np.array(fault_i.displ(False, True)).reshape(-1, 3)
        if name == "All":
            for k, v in pred.items():
                res[f"pred_{k}"] = v
        print(f"{name:15s} slip error {100 * e:5.1f}%  " + "  ".join(f"{k}={v:.3g}" for k, v in m.items()))

    for k, d in data.items():
        for f, v in d.items():
            res[f"data_{k}_{f}"] = v
    np.savez(a.out, **res)
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump({"eps": a.eps, "table": table}, f, indent=2)
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
