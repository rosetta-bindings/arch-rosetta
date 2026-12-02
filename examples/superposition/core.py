#!/usr/bin/env python3
# =============================================================================
#  Superposition core — shared by builder.py (phase 1) and viewer.py (phase 2)
#
#  No Qt and no VTK in here: this module also runs headless.
#
#    python3 core.py demo-spec  demo.json            # write a demo model definition
#    python3 core.py compute    demo.json demo.npz   # run the n basis simulations
#    python3 core.py info       demo.npz             # describe a project
#
#  Principle
#  ---------
#  With LINEAR boundary conditions (each fault axis either traction-free or
#  displacement-fixed, no friction/inequality), the BEM response is linear in
#  the loading. Any combination of
#      * an Andersonian remote stress whose magnitudes grow linearly with depth,
#      * an (optional) uniform Andersonian remote,
#      * a fluid pressure inside each fault (uniform and/or depth gradient),
#      * a thermal field  T(z) = T0 + G.depth  (uniform + gradient parts),
#  is therefore an exact weighted sum of a few unit "basis" simulations:
#
#      field(params) = sum_k  alpha_k(params) * field_k
#
#  Phase 1 computes and stores field_k (fault Burgers vectors, grid stress and
#  displacement). Phase 2 only evaluates alpha(params) and the weighted sum,
#  which takes milliseconds, so the model can be explored in real time.
#
#  Conventions: SI units, COMPRESSION NEGATIVE, stress flat as
#  [xx, xy, xz, yy, yz, zz], z up (z < 0 below the free surface),
#  fault local frame (normal, strike, dip).
# =============================================================================

import datetime
import glob
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

PROJECT_VERSION = 1
G_ACC = 9.81

_HERE = os.path.dirname(os.path.abspath(__file__))
_BINDING_DIR = os.path.join(_HERE, "..", "..", "bindings", "nanobind")

AXES = ("normal", "strike", "dip")
STRESS_INDEX = {"xx": 0, "xy": 1, "xz": 2, "yy": 3, "yz": 4, "zz": 5}
ANDERSON_COMPS = ("xx", "xy", "yy", "zz")  # one principal axis is vertical


def load_arch():
    """Load the freshly built rosetta binding by file path (bypasses any stale
    site-packages install). Only phase 1 needs it."""
    if "arch" in sys.modules:
        return sys.modules["arch"]
    cand = sorted(glob.glob(os.path.join(_BINDING_DIR, "arch*.so")))
    if not cand:
        raise RuntimeError(f"No built `arch` extension found in {_BINDING_DIR} -- build it first.")
    spec = importlib.util.spec_from_file_location("arch", cand[0])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["arch"] = mod
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# Fault geometry
# =============================================================================
def read_tsurf(path):
    """Minimal Gocad TSurf reader -> [(name, vertices (n,3), triangles (m,3)), ...]."""
    surfaces, name, vmap, pos, idx = [], None, {}, [], []

    def flush():
        if pos and idx:
            surfaces.append((name or f"surface{len(surfaces)}",
                             np.array(pos, float).reshape(-1, 3), np.array(idx, int).reshape(-1, 3)))

    with open(path) as fh:
        for line in fh:
            f = line.split()
            if not f:
                continue
            key = f[0]
            if key == "GOCAD":
                flush()
                name, vmap, pos, idx = None, {}, [], []
            elif key == "name:" and len(f) > 1:
                name = f[1]
            elif key.startswith("name:"):
                name = key[5:] or (f[1] if len(f) > 1 else None)
            elif key in ("VRTX", "PVRTX"):
                vmap[int(f[1])] = len(pos) // 3
                pos.extend((float(f[2]), float(f[3]), float(f[4])))
            elif key == "ATOM":  # shared vertex: alias onto the referenced one
                vmap[int(f[1])] = vmap[int(f[2])]
            elif key == "TRGL":
                idx.extend(vmap[int(f[i])] for i in (1, 2, 3))
            elif key == "END":
                flush()
                name, vmap, pos, idx = None, {}, [], []
    flush()
    return surfaces


def rect_fault(center, strike, dip, length, top, bottom, h=500.0):
    """Planar rectangular fault (strike from North, clockwise; dip to the right
    of the strike). Returns vertices (n,3), triangles (m,3)."""
    s, d = math.radians(strike), math.radians(dip)
    us = np.array([math.sin(s), math.cos(s), 0.0])
    ud = np.array([math.cos(s) * math.cos(d), -math.sin(s) * math.cos(d), -math.sin(d)])
    width = (top - bottom) / math.sin(d)
    n1, n2 = max(2, int(round(length / h))), max(2, int(round(width / h)))
    p0 = np.array([center[0], center[1], top]) - 0.5 * length * us
    P = np.array([p0 + length * i / n1 * us + width * j / n2 * ud
                  for j in range(n2 + 1) for i in range(n1 + 1)])
    T = []
    for j in range(n2):
        for i in range(n1):
            v0 = j * (n1 + 1) + i
            v1, v2 = v0 + 1, v0 + n1 + 1
            T += [(v0, v1, v2), (v1, v2 + 1, v2)]
    return P, np.array(T, int)


def _ellipse_perimeter(a, b):
    """Ramanujan's approximation."""
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def ellipse_mesh(a, b, h):
    """Unstructured triangulation of the ellipse (u/a)^2 + (v/b)^2 <= 1 by
    concentric rings of roughly constant edge length h, stitched ring to ring.
    Returns uv (n,2), triangles (m,3), counter-clockwise."""
    nr = max(2, int(math.ceil(0.5 * (a + b) / h)))
    uv, rings, m_prev = [(0.0, 0.0)], [[0]], 1
    for k in range(1, nr + 1):
        r = k / nr
        m = max(6, m_prev, int(round(_ellipse_perimeter(r * a, r * b) / h)))
        t0 = math.pi / m * (k % 2)  # stagger the rings: better triangles
        th = t0 + 2.0 * math.pi * np.arange(m) / m
        rings.append(list(range(len(uv), len(uv) + m)))
        uv += [(r * a * math.cos(t), r * b * math.sin(t)) for t in th]
        m_prev = m
    uv = np.array(uv)
    ang = np.arctan2(uv[:, 1] / b, uv[:, 0] / a) % (2.0 * math.pi)  # parametric angle

    T = []
    for inner, outer in zip(rings[:-1], rings[1:]):
        if len(inner) == 1:  # central fan
            T += [(inner[0], outer[j], outer[(j + 1) % len(outer)]) for j in range(len(outer))]
            continue
        mi, mo = len(inner), len(outer)

        def a_in(i):
            return ang[inner[i % mi]] + 2.0 * math.pi * (i // mi)

        def a_out(j):
            return ang[outer[j % mo]] + 2.0 * math.pi * (j // mo)
        # start both walks on the same side of the angular origin
        i0 = int(np.argmin([ang[p] for p in inner]))
        j0 = int(np.argmin([ang[p] for p in outer]))
        inner, outer = inner[i0:] + inner[:i0], outer[j0:] + outer[:j0]
        i = j = 0
        while i < mi or j < mo:
            if j < mo and (i >= mi or a_out(j + 1) <= a_in(i + 1)):
                T.append((inner[i % mi], outer[j % mo], outer[(j + 1) % mo]))
                j += 1
            else:
                T.append((inner[i % mi], outer[j % mo], inner[(i + 1) % mi]))
                i += 1
    return uv, np.array(T, int)


def rectangle_mesh(a, b, h):
    """Structured triangulation of [-a,a] x [-b,b] -> uv (n,2), triangles (m,3)."""
    n1, n2 = max(2, int(round(2 * a / h))), max(2, int(round(2 * b / h)))
    U, V = np.meshgrid(np.linspace(-a, a, n1 + 1), np.linspace(-b, b, n2 + 1))
    T = []
    for j in range(n2):
        for i in range(n1):
            v0 = j * (n1 + 1) + i
            v1, v2 = v0 + 1, v0 + n1 + 1
            T += [(v0, v1, v2), (v1, v2 + 1, v2)]
    return np.column_stack([U.ravel(), V.ravel()]), np.array(T, int)


def parametric_fault(center, strike, dip, length, top, bottom, h=500.0, tipline="ellipse",
                     bend_strike=0.0, bend_dip=0.0):
    """Fault with an elliptical (or rectangular) tipline and an optional curvature.

    The reference plane is set by strike (from North, clockwise), dip (to the right
    of the strike), its centre (x, y) and its depth range [bottom, top]; `length` is
    the extent along strike. The surface is then bent along its normal by
        w(u, v) = bend_strike (u/a)^2 + bend_dip (v/b)^2      (u along strike, v down dip)
    i.e. bend_strike / bend_dip are the sagittas (m) of the curvature along strike
    (a fault curved in map view) and down dip (listric if > 0: the tips move to the
    footwall side, the dip flattens with depth... or steepens if < 0).
    Returns vertices (n,3), triangles (m,3)."""
    s, d = math.radians(strike), math.radians(dip)
    us = np.array([math.sin(s), math.cos(s), 0.0])                                   # along strike
    ud = np.array([math.cos(s) * math.cos(d), -math.sin(s) * math.cos(d), -math.sin(d)])  # down dip
    un = np.cross(us, ud)                                                            # normal
    a, b = 0.5 * length, 0.5 * (top - bottom) / math.sin(d)
    uv, T = (ellipse_mesh if tipline == "ellipse" else rectangle_mesh)(a, b, h)
    u, v = uv[:, 0], uv[:, 1]
    w = bend_strike * (u / a) ** 2 + bend_dip * (v / b) ** 2
    c = np.array([center[0], center[1], 0.5 * (top + bottom)])
    P = c + u[:, None] * us + v[:, None] * ud + w[:, None] * un
    return P, T


def fault_geometry(f):
    """Resolve the geometry of one fault entry of a spec -> (V (n,3), T (m,3))."""
    if "vertices" in f:
        return (np.asarray(f["vertices"], float).reshape(-1, 3),
                np.asarray(f["triangles"], int).reshape(-1, 3))
    if "surface" in f:
        return parametric_fault(**f["surface"])
    if "rect" in f:
        return rect_fault(**f["rect"])
    raise ValueError(f"fault '{f.get('name')}' has no geometry (need 'vertices'/'triangles', 'surface' or 'rect')")


def triangle_centers(V, T):
    return V[T].mean(axis=1)


# =============================================================================
# Grids (observation points)
# =============================================================================
def grid_points(g):
    """Points of a grid spec, in VTK order (first index fastest).
    Returns (points (n,3), dims (3,))."""
    t = g["type"]
    if t == "hplane":
        x = np.linspace(g["xmin"], g["xmax"], g["nx"])
        y = np.linspace(g["ymin"], g["ymax"], g["ny"])
        X, Y = np.meshgrid(x, y, indexing="xy")  # (ny, nx): x fastest once raveled
        P = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, float(g["z"]))])
        return P, (g["nx"], g["ny"], 1)
    if t == "vplane":
        u = np.linspace(0.0, 1.0, g["nu"])
        z = np.linspace(g["zmin"], g["zmax"], g["nz"])
        U, Z = np.meshgrid(u, z, indexing="xy")
        U, Z = U.ravel(), Z.ravel()
        X = g["x1"] + U * (g["x2"] - g["x1"])
        Y = g["y1"] + U * (g["y2"] - g["y1"])
        return np.column_stack([X, Y, Z]), (g["nu"], g["nz"], 1)
    if t == "volume":
        b, (nx, ny, nz) = g["bounds"], g["dims"]
        x = np.linspace(b[0], b[1], nx)
        y = np.linspace(b[2], b[3], ny)
        z = np.linspace(b[4], b[5], nz)
        Z, Y, X = np.meshgrid(z, y, x, indexing="ij")  # x fastest, then y, then z
        return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]), (nx, ny, nz)
    raise ValueError(f"unknown grid type '{t}'")


def grid_npoints(g):
    if g["type"] == "hplane":
        return g["nx"] * g["ny"]
    if g["type"] == "vplane":
        return g["nu"] * g["nz"]
    return int(np.prod(g["dims"]))


# =============================================================================
# Basis simulations
# =============================================================================
def pressurizable(f):
    """A fluid pressure is a normal TRACTION: it needs a traction-free normal axis."""
    return bool(f.get("pressure")) and f["bc"]["normal"] == "free"


def basis_list(spec):
    """The ordered list of unit simulations implied by a spec."""
    L = spec["loads"]
    out = []
    if L.get("remote_gradient", True):
        out += [dict(name=f"grad_{c}", kind="remote_grad", comp=c) for c in ANDERSON_COMPS]
    if L.get("remote_uniform", False):
        out += [dict(name=f"uni_{c}", kind="remote_uni", comp=c) for c in ANDERSON_COMPS]
    for i, f in enumerate(spec["faults"]):
        if not pressurizable(f):
            continue
        if L.get("pressure_uniform", True):
            out.append(dict(name=f"p0:{f['name']}", kind="pressure_uni", fault=i))
        if L.get("pressure_gradient", False):
            out.append(dict(name=f"pg:{f['name']}", kind="pressure_grad", fault=i))
    if L.get("thermal", False):
        out += [dict(name="th_uni", kind="thermal_uni"), dict(name="th_grad", kind="thermal_grad")]
    return out


def _unit_remote(comp, gradient):
    k = STRESS_INDEX[comp]

    def fn(x, y, z):
        s = [0.0] * 6
        s[k] = z if gradient else 1.0
        return s
    return fn


def validate_spec(spec):
    errs = []
    if not spec.get("faults"):
        errs.append("no fault")
    if not basis_list(spec):
        errs.append("no loading selected (0 simulation)")
    hs = spec.get("half_space", True)
    for g in spec.get("grids", []):
        if hs:
            P, _ = grid_points(g)
            if (P[:, 2] > 1e-9).any():
                errs.append(f"grid '{g['name']}' has points above the free surface (z > 0); they will be NaN")
    return errs


def _progress(k, n, msg):
    print(f"@@PROGRESS {k} {n} {msg}", flush=True)


def compute(spec, out_path, progress=_progress):
    """Run every basis simulation of `spec` and save the project to `out_path` (.npz)."""
    arch = load_arch()
    t_start = time.time()

    mat = spec["material"]
    hs = bool(spec.get("half_space", True))
    sol = spec.get("solver", {})
    nb_cores = int(sol.get("nbCores", os.cpu_count() or 1))

    model = arch.Model()
    model.setHalfSpace(hs)
    model.setMaterial(mat["poisson"], mat["young"], mat["density"])

    faults, surfaces = [], []
    for f in spec["faults"]:
        V, T = fault_geometry(f)
        s = model.addSurface(V.ravel().tolist(), T.ravel().tolist())
        for ax in AXES:
            s.setBcType(ax, f["bc"][ax])
        faults.append((V, T))
        surfaces.append(s)
    ntri = [len(T) for _, T in faults]
    ntot = sum(ntri)

    grids = []
    for g in spec.get("grids", []):
        P, dims = grid_points(g)
        valid = (P[:, 2] <= 1e-9) if hs else np.ones(len(P), bool)
        grids.append(dict(spec=g, points=P, dims=dims, valid=valid))

    bases = basis_list(spec)
    nb = len(bases)
    nsteps = nb * (1 + len(grids))
    step = 0
    progress(step, nsteps, f"model: {len(faults)} faults, {ntot} triangles, {model.nbDof()} dof, "
                           f"{nb} simulations, {len(grids)} grids")

    fault_burgers = np.zeros((nb, ntot, 3))
    g_displ = [np.full((nb, len(g["points"]), 3), np.nan, np.float32) for g in grids]
    g_stress = [np.full((nb, len(g["points"]), 6), np.nan, np.float32) for g in grids]

    keep = []  # python objects referenced from C++ must outlive the solves
    zeros = [[0.0] * n for n in ntri]

    for k, b in enumerate(bases):
        # --- reset the loading --------------------------------------------------
        model.clearRemotes()  # also drops the thermal remote
        for i, f in enumerate(spec["faults"]):
            if f["bc"]["normal"] == "free":
                surfaces[i].setBcValues("normal", zeros[i])

        kind = b["kind"]
        if kind in ("remote_grad", "remote_uni"):
            r = arch.UserRemote(_unit_remote(b["comp"], kind == "remote_grad"), True)
            model.addRemote(r)
            keep.append(r)
        elif kind in ("pressure_uni", "pressure_grad"):
            # A fluid pressure p inside the fault is a normal traction BC of +p
            # (a value of -1 is equivalent to a 1 Pa isotropic compression).
            i = b["fault"]
            V, T = faults[i]
            vals = np.ones(len(T)) if kind == "pressure_uni" else -triangle_centers(V, T)[:, 2]
            surfaces[i].setBcValues("normal", vals.tolist())
        elif kind in ("thermal_uni", "thermal_grad"):
            # alpha = 1, T_ref = 0 and  dT = 1  or  dT = depth  (1 degree per m)
            tf = arch.TemperatureField()
            tf.setFunction((lambda x, y, z: 1.0) if kind == "thermal_uni" else (lambda x, y, z: -z))
            tf.setReferenceTemperature(0.0)
            model.setThermalExpansion(1.0)
            model.setTemperatureField(tf)
            keep.append(tf)
        else:
            raise ValueError(kind)

        # --- solve -----------------------------------------------------------------
        t0 = time.time()
        solver = arch.Solver(model)
        solver.select(sol.get("name", "seidel"))
        solver.setArgs(f"eps={sol.get('eps', 1e-9)} maxIter={sol.get('maxIter', 1000)}")
        solver.run(True)

        burg = np.array(arch.Postprocess(model).burgers(True, True)).reshape(-1, 3)
        fault_burgers[k] = burg
        step += 1
        progress(step, nsteps, f"[{k + 1}/{nb}] {b['name']}: solved in {time.time() - t0:.2f} s, "
                               f"max |b| = {np.abs(burg).max():.3e}")

        # --- grids: TOTAL fields (remote + perturbation), still linear ----------
        for gi, g in enumerate(grids):
            t0 = time.time()
            pts = g["points"][g["valid"]].ravel().tolist()
            if pts:
                pp = arch.ParallelPostprocess(model)
                pp.setNbCores(nb_cores)
                g_displ[gi][k, g["valid"]] = np.array(pp.displ(pts)).reshape(-1, 3)
                g_stress[gi][k, g["valid"]] = np.array(pp.stress(pts)).reshape(-1, 6)
            step += 1
            progress(step, nsteps, f"[{k + 1}/{nb}] {b['name']}: grid '{g['spec']['name']}' "
                                   f"({len(g['points'])} pts) in {time.time() - t0:.2f} s")

    meta = dict(
        version=PROJECT_VERSION,
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        spec={**spec, "faults": [{k_: v for k_, v in f.items() if k_ not in ("vertices", "triangles")}
                                 for f in spec["faults"]]},
        bases=bases,
        ntri=ntri,
        grids=[dict(spec=g["spec"], dims=list(g["dims"])) for g in grids],
        elapsed=time.time() - t_start,
    )
    arrays = dict(meta=np.array(json.dumps(meta)), fault_burgers=fault_burgers)
    for i, (V, T) in enumerate(faults):
        arrays[f"fault{i}_V"] = V
        arrays[f"fault{i}_T"] = T
    for gi, g in enumerate(grids):
        arrays[f"grid{gi}_points"] = g["points"]
        arrays[f"grid{gi}_displ"] = g_displ[gi]
        arrays[f"grid{gi}_stress"] = g_stress[gi]
    np.savez_compressed(out_path, **arrays)
    progress(nsteps, nsteps, f"saved {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB) "
                             f"in {time.time() - t_start:.1f} s")
    return out_path


# =============================================================================
# Project (phase 2)
# =============================================================================
class Project:
    """A saved superposition project: geometry + the n basis fields."""

    def __init__(self, path):
        self.path = path
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        if self.meta.get("version", 0) > PROJECT_VERSION:
            raise ValueError(f"project version {self.meta['version']} is newer than this code")
        self.spec = self.meta["spec"]
        self.bases = self.meta["bases"]
        self.faults = []
        for i, f in enumerate(self.spec["faults"]):
            self.faults.append(dict(name=f["name"], bc=f["bc"], V=z[f"fault{i}_V"], T=z[f"fault{i}_T"]))
        self.fault_burgers = z["fault_burgers"]  # (nb, ntri, 3) local (n, s, d)
        self.grids = []
        for gi, g in enumerate(self.meta["grids"]):
            self.grids.append(dict(spec=g["spec"], name=g["spec"]["name"], dims=tuple(g["dims"]),
                                   points=z[f"grid{gi}_points"],
                                   displ=z[f"grid{gi}_displ"], stress=z[f"grid{gi}_stress"]))

    @property
    def nbases(self):
        return len(self.bases)

    def kinds(self):
        return {b["kind"] for b in self.bases}

    def pressure_faults(self):
        """[(fault index, name, has_uniform, has_gradient)] of the pressurized faults."""
        out = {}
        for b in self.bases:
            if b["kind"].startswith("pressure"):
                e = out.setdefault(b["fault"], [b["fault"], self.faults[b["fault"]]["name"], False, False])
                e[2 if b["kind"] == "pressure_uni" else 3] = True
        return [tuple(v) for _, v in sorted(out.items())]

    def superpose(self, alpha):
        """-> (fault burgers (ntri,3), [(grid displ (n,3), grid stress (n,6))])"""
        a = np.asarray(alpha, float)
        fb = np.tensordot(a, self.fault_burgers, axes=1)
        gs = [(np.tensordot(a, g["displ"], axes=1), np.tensordot(a, g["stress"], axes=1)) for g in self.grids]
        return fb, gs


# =============================================================================
# Parameters -> superposition weights
# =============================================================================
def default_params(project_or_spec):
    spec = project_or_spec.spec if isinstance(project_or_spec, Project) else project_or_spec
    return dict(
        theta=30.0,          # azimuth of SHmax, degrees clockwise from North (+y)
        Rbar=1.5,            # Anderson stress ratio: [0,1] normal, [1,2] strike-slip, [2,3] reverse
        rho=spec["material"]["density"],  # rock density for Sv = rho g depth (kg/m3)
        dsg=10.0,            # differential stress gradient (sigma1 - sigma3), MPa/km
        uni_v=0.0,           # uniform remote: vertical stress magnitude, MPa (compression > 0)
        uni_d=0.0,           # uniform remote: differential stress, MPa
        pressure={},         # fault name -> {"p0": MPa, "pg": MPa/km}
        thermal=dict(alpha=1e-5, t_surf=15.0, t_ref=15.0, grad=30.0),  # 1/C, C, C, C/km
    )


def regime(Rbar):
    return "normal" if Rbar <= 1.0 else ("strike-slip" if Rbar <= 2.0 else "reverse")


def anderson_magnitudes(Rbar, V, D):
    """Principal stress MAGNITUDES (compression positive) (Sh, SH, Sv) for the
    Anderson regime coded by Rbar, the vertical stress V and the differential
    stress D = S1 - S3.  R = (S2 - S3) / (S1 - S3).
        Rbar in [0,1] normal       R = Rbar     Sv = S1, SH = S2, Sh = S3
        Rbar in [1,2] strike-slip  R = 2 - Rbar SH = S1, Sv = S2, Sh = S3
        Rbar in [2,3] reverse      R = Rbar - 2 SH = S1, Sh = S2, Sv = S3
    Continuous in Rbar at 1 and 2."""
    Rbar = min(max(Rbar, 0.0), 3.0)
    if Rbar <= 1.0:
        S3 = V - D
        return S3, S3 + Rbar * D, V
    if Rbar <= 2.0:
        S3 = V - (2.0 - Rbar) * D
        return S3, S3 + D, V
    return V + (Rbar - 2.0) * D, V + D, V


def anderson_tensor(theta, Sh, SH, Sv):
    """Horizontal/vertical principal magnitudes -> (xx, xy, yy, zz) with SH at
    azimuth theta (clockwise from North = +y)."""
    t = math.radians(theta)
    s, c = math.sin(t), math.cos(t)
    return (Sh * c * c + SH * s * s, (SH - Sh) * s * c, Sh * s * s + SH * c * c, Sv)


def alpha_from_params(bases, faults, p):
    """Superposition weights for the parameter set `p` (see default_params)."""
    a = np.zeros(len(bases))
    # remote, gradient part: sigma = z * S (z < 0 -> compressive), S in Pa/m
    Sh, SH, Sv = anderson_magnitudes(p["Rbar"], p["rho"] * G_ACC, p["dsg"] * 1e3)
    grad = dict(zip(ANDERSON_COMPS, anderson_tensor(p["theta"], Sh, SH, Sv)))
    # remote, uniform part: sigma = -S, S in Pa
    Sh, SH, Sv = anderson_magnitudes(p["Rbar"], p["uni_v"] * 1e6, p["uni_d"] * 1e6)
    uni = dict(zip(ANDERSON_COMPS, anderson_tensor(p["theta"], Sh, SH, Sv)))
    th = p["thermal"]
    for k, b in enumerate(bases):
        kind = b["kind"]
        if kind == "remote_grad":
            a[k] = grad[b["comp"]]
        elif kind == "remote_uni":
            a[k] = -uni[b["comp"]]
        elif kind == "pressure_uni":
            a[k] = p["pressure"].get(faults[b["fault"]]["name"], {}).get("p0", 0.0) * 1e6
        elif kind == "pressure_grad":
            a[k] = p["pressure"].get(faults[b["fault"]]["name"], {}).get("pg", 0.0) * 1e3
        elif kind == "thermal_uni":
            a[k] = th["alpha"] * (th["t_surf"] - th["t_ref"])
        elif kind == "thermal_grad":
            a[k] = th["alpha"] * th["grad"] * 1e-3
    return a


# =============================================================================
# Derived fields
# =============================================================================
GRID_FIELDS = ["sigma1 (most compressive)", "sigma2", "sigma3 (least compressive)",
               "Mean stress", "Von Mises", "Max shear (s1-s3)/2",
               "Sxx", "Sxy", "Sxz", "Syy", "Syz", "Szz",
               "Ux", "Uy", "Uz", "|U|"]
FAULT_FIELDS = ["Opening (normal)", "Strike slip", "Dip slip", "Shear slip |s|", "|Burgers|"]


def field_unit(name):
    return "m" if name.startswith("U") or name.startswith("|U") else "MPa"


def principal_values(S):
    """(n,6) -> (n,3) eigenvalues ascending: col 0 = most compressive (compression negative)."""
    n = len(S)
    M = np.empty((n, 3, 3))
    M[:, 0, 0], M[:, 0, 1], M[:, 0, 2] = S[:, 0], S[:, 1], S[:, 2]
    M[:, 1, 0], M[:, 1, 1], M[:, 1, 2] = S[:, 1], S[:, 3], S[:, 4]
    M[:, 2, 0], M[:, 2, 1], M[:, 2, 2] = S[:, 2], S[:, 4], S[:, 5]
    ok = np.isfinite(M).all(axis=(1, 2))
    out = np.full((n, 3), np.nan)
    out[ok] = np.linalg.eigvalsh(M[ok])
    return out


def grid_field(name, displ, stress):
    """Scalar field (MPa for stresses, m for displacements)."""
    if name in ("Ux", "Uy", "Uz"):
        return displ[:, "xyz".index(name[1])]
    if name == "|U|":
        return np.linalg.norm(displ, axis=1)
    if name[0] == "S" and len(name) == 3:
        return stress[:, STRESS_INDEX[name[1:]]] / 1e6
    if name == "Mean stress":
        return (stress[:, 0] + stress[:, 3] + stress[:, 5]) / 3e6
    if name == "Von Mises":
        s = stress
        return np.sqrt(0.5 * ((s[:, 0] - s[:, 3]) ** 2 + (s[:, 3] - s[:, 5]) ** 2 + (s[:, 5] - s[:, 0]) ** 2)
                       + 3.0 * (s[:, 1] ** 2 + s[:, 2] ** 2 + s[:, 4] ** 2)) / 1e6
    e = principal_values(stress) / 1e6
    if name.startswith("sigma1"):
        return e[:, 0]
    if name.startswith("sigma2"):
        return e[:, 1]
    if name.startswith("sigma3"):
        return e[:, 2]
    if name.startswith("Max shear"):
        return 0.5 * (e[:, 2] - e[:, 0])
    raise KeyError(name)


def fault_field(name, burgers):
    """burgers (ntri,3) local (normal, strike, dip) -> scalar (m)."""
    if name.startswith("Opening"):
        return burgers[:, 0]
    if name == "Strike slip":
        return burgers[:, 1]
    if name == "Dip slip":
        return burgers[:, 2]
    if name.startswith("Shear"):
        return np.hypot(burgers[:, 1], burgers[:, 2])
    return np.linalg.norm(burgers, axis=1)


# =============================================================================
# Demo model
# =============================================================================
def demo_spec():
    faults = []
    # curved faults with elliptical tiplines: F1 curved in map view, F2 listric,
    # F3 curved both ways
    for name, c, strike, dip, L, bs, bd in (("F1", (0.0, 0.0), 0.0, 70.0, 8000.0, 700.0, 0.0),
                                            ("F2", (3500.0, 2500.0), 35.0, 60.0, 6000.0, 0.0, 600.0),
                                            ("F3", (-3000.0, -3000.0), 120.0, 80.0, 5000.0, -500.0, 300.0)):
        faults.append(dict(name=name, bc=dict(normal="free", strike="free", dip="free"), pressure=True,
                           surface=dict(center=list(c), strike=strike, dip=dip, length=L,
                                        top=-500.0, bottom=-5000.0, h=400.0, tipline="ellipse",
                                        bend_strike=bs, bend_dip=bd)))
    return dict(
        name="demo",
        material=dict(young=30e9, poisson=0.25, density=2700.0),
        half_space=True,
        faults=faults,
        loads=dict(remote_gradient=True, remote_uniform=False,
                   pressure_uniform=True, pressure_gradient=False, thermal=True),
        grids=[
            dict(name="z=-2.5km", type="hplane", z=-2500.0, xmin=-9000.0, xmax=9000.0,
                 ymin=-9000.0, ymax=9000.0, nx=61, ny=61),
            dict(name="section", type="vplane", x1=-9000.0, y1=-1000.0, x2=9000.0, y2=-1000.0,
                 zmin=-8000.0, zmax=0.0, nu=61, nz=31),
            dict(name="volume", type="volume", bounds=[-9000.0, 9000.0, -9000.0, 9000.0, -8000.0, -100.0],
                 dims=[31, 31, 16]),
        ],
        solver=dict(name="seidel", eps=1e-9, maxIter=1000, nbCores=os.cpu_count() or 1),
    )


# =============================================================================
# CLI
# =============================================================================
def _main(argv):
    if len(argv) >= 2 and argv[0] == "demo-spec":
        with open(argv[1], "w") as fh:
            json.dump(demo_spec(), fh, indent=2)
        print(f"wrote {argv[1]}")
    elif len(argv) >= 3 and argv[0] == "compute":
        with open(argv[1]) as fh:
            spec = json.load(fh)
        for w in validate_spec(spec):
            print(f"@@WARNING {w}", flush=True)
        try:
            compute(spec, argv[2])
        except Exception as e:  # report to the GUI, then exit non-zero
            print(f"@@ERROR {e}", flush=True)
            sys.stdout.flush()
            os._exit(1)
        sys.stdout.flush()
        os._exit(0)  # skip nanobind's leak report at interpreter shutdown
    elif len(argv) >= 2 and argv[0] == "info":
        p = Project(argv[1])
        print(f"{p.path}: created {p.meta['created']}, {p.nbases} bases, "
              f"{sum(p.meta['ntri'])} triangles, computed in {p.meta['elapsed']:.1f} s")
        for b in p.bases:
            print(f"  basis {b['name']:16s} {b['kind']}")
        for g in p.grids:
            print(f"  grid  {g['name']:16s} {g['spec']['type']:7s} dims {g['dims']}")
    else:
        print("usage: core.py demo-spec OUT.json | compute SPEC.json OUT.npz | info PROJECT.npz")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
