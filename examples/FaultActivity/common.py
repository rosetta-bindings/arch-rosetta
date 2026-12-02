"""Shared helpers for the fault-activity experiments (HDR ch. 11, section Validation).

Notation follows the chapter: a network of faults, an active set A, per-fault
responses sigma^(f)_l at observation points P_l (perturbation only, the remote is
known), activity coefficients beta_f in [0,1].  Compression negative, SI units.
"""
import glob
import importlib.util
import os
import sys

import numpy as np
from scipy.optimize import lsq_linear

_BINDING_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bindings", "nanobind")


def load_arch():
    cand = sorted(glob.glob(os.path.join(_BINDING_DIR, "arch*.so")))
    if not cand:
        sys.exit(f"No built `arch` extension found in {_BINDING_DIR} -- build it first.")
    spec = importlib.util.spec_from_file_location("arch", cand[0])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["arch"] = mod
    spec.loader.exec_module(mod)
    return mod


arch = load_arch()

POISSON, YOUNG, DENSITY = 0.25, 30.0e9, 2700.0
STRESS = dict(H=-120e6, h=-50e6, v=-75e6, theta=30.0)   # strike-slip on N-S faults
TOP, BOTTOM = -1000.0, -9000.0


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------
def rect_fault(center, strike, dip, length, top=TOP, bottom=BOTTOM, h=500.0):
    """Rectangular fault meshed with triangles (strike from N, dip to the right).
    Returns flat positions, flat indices, triangle centres (N,3), unit normals (N,3)."""
    s, d = np.radians(strike), np.radians(dip)
    us = np.array([np.sin(s), np.cos(s), 0.0])
    ud = np.array([np.cos(s) * np.cos(d), -np.sin(s) * np.cos(d), -np.sin(d)])
    width = (top - bottom) / np.sin(d)
    n1, n2 = max(2, int(round(length / h))), max(2, int(round(width / h)))
    p0 = np.array([center[0], center[1], top]) - 0.5 * length * us
    P = np.array([p0 + length * i / n1 * us + width * j / n2 * ud
                  for j in range(n2 + 1) for i in range(n1 + 1)])
    idx = []
    for j in range(n2):
        for i in range(n1):
            v0 = j * (n1 + 1) + i
            v1, v2 = v0 + 1, v0 + n1 + 1
            v3 = v2 + 1
            idx += [v0, v1, v2, v1, v3, v2]
    I = np.array(idx).reshape(-1, 3)
    n = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    return P.ravel().tolist(), idx, P[I].mean(axis=1), n / np.linalg.norm(n, axis=1)[:, None]


def mesh(f, h=500.0):
    """Mesh of a fault: one rectangle, or several (key 'segments') merged into one
    surface, e.g. a kinked fault.  Same returns as rect_fault."""
    if "tsurf" in f:
        P, T = f["tsurf"]["P"], f["tsurf"]["T"]
        n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        return P.ravel().tolist(), T.ravel().tolist(), P[T].mean(axis=1), n / np.linalg.norm(n, axis=1)[:, None]
    if "segments" not in f:
        return rect_fault(**f, h=h)
    P, I, C, N, off = [], [], [], [], 0
    for g in f["segments"]:
        pos, idx, c, n = rect_fault(**g, h=h)
        P += pos
        I += [i + off for i in idx]
        C.append(c)
        N.append(n)
        off += len(pos) // 3
    return P, I, np.concatenate(C), np.concatenate(N)


def tensor(H, h, v, theta):
    th = np.radians(theta)
    eH = np.array([np.sin(th), np.cos(th), 0.0])
    eh = np.array([np.cos(th), -np.sin(th), 0.0])
    ev = np.array([0, 0, 1.0])
    return H * np.outer(eH, eH) + h * np.outer(eh, eh) + v * np.outer(ev, ev)


def flat6(S):
    return [S[0, 0], S[0, 1], S[0, 2], S[1, 1], S[1, 2], S[2, 2]]


def resolved_ratio(f, stress=STRESS):
    """<tau_d / |sigma_n|> of the remote resolved on fault f (uniform on a plane)."""
    _, _, _, n = mesh(f)
    S = tensor(**stress)
    t = n @ S
    sn = np.einsum("ij,ij->i", t, n)
    tau = np.linalg.norm(t - sn[:, None] * n, axis=1)
    return float(np.mean(tau / np.abs(sn)))


# ----------------------------------------------------------------------------
# model, solve, post-process
# ----------------------------------------------------------------------------
class Net:
    """A BEM model of a subset of faults.  `normal` is the BC on the normal axis:
    'fixed' for the frictionless linear runs, 'free' with a Coulomb TIC for friction
    (arch applies Coulomb only with a free normal).  `load_on` restricts the remote
    traction to the triangles of the listed faults (UserRemote returning zero
    elsewhere), which gives the pairwise terms G_jk t_k."""

    def __init__(self, faults, stress=STRESS, frictions=None, normal="fixed", load_on=None, h=500.0,
                 remote6=None):
        self.keep = []
        m = arch.Model()
        m.setHalfSpace(True)
        m.setMaterial(POISSON, YOUNG, DENSITY)
        self.m, self.surfs, self.faults = m, [], faults
        for k, f in enumerate(faults):
            pos, idx, c, _ = mesh(f, h=h)
            s = m.addSurface(pos, idx)
            s.setBcType("dip", "free")
            s.setBcType("strike", "free")
            s.setBcType("normal", normal)
            if frictions is not None:
                co = arch.Coulomb()
                co.setFriction(float(frictions[k]))
                co.setCohesion(0.0)
                s.addTic(co)
                self.keep.append(co)
            self.surfs.append(s)
        S6 = flat6(tensor(**stress)) if remote6 is None else [float(v) for v in remote6]
        if remote6 is not None and load_on is None:
            r = arch.UserRemote(lambda x, y, z: S6, True)        # arbitrary constant tensor
        elif load_on is None:
            r = arch.RemoteStress()
            r.setH(stress["H"]); r.seth(stress["h"]); r.setv(stress["v"]); r.setTheta(stress["theta"])
        else:
            boxes = [self._box(faults[k], h) for k in load_on]

            def fn(x, y, z):
                p = np.array([x, y, z])
                return S6 if any(b(p) for b in boxes) else [0.0] * 6
            r = arch.UserRemote(fn, True)
        m.addRemote(r)
        self.keep += [r]

    @staticmethod
    def _box(f, h):
        """Membership test for points on fault f (distance to its plane < h/10)."""
        if "tsurf" in f:
            P, T = f["tsurf"]["P"], f["tsurf"]["T"]
            A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
            n = np.cross(B - A, C - A)
            n /= np.linalg.norm(n, axis=1)[:, None]

            def on_mesh(p):
                """p lies on one of the triangles (within 1 m of its plane, inside it)."""
                d = np.einsum("ij,ij->i", p - A, n)
                q = p - d[:, None] * n
                v0, v1, v2 = C - A, B - A, q - A
                d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
                d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
                den = d00 * d11 - d01 * d01
                u, v = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
                ok = (np.abs(d) < 1.0) & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
                return bool(ok.any())
            return on_mesh
        _, _, c, n = rect_fault(**f, h=h)
        n0, c0 = n[0], c.mean(axis=0)
        half = 0.5 * f["length"] + h

        def inside(p):
            return abs((p - c0) @ n0) < 0.1 * h and np.linalg.norm((p - c0)[:2]) < half
        return inside

    def solve(self, cores=None):
        sv = arch.GmresSolver(self.m)
        sv.setCgnr()
        sv.setEps(1e-10)
        sv.setMaxIter(5000)
        if cores is not None:
            sv.setNbCores(cores)
        ok = sv.run(False)
        self.keep.append(sv)
        if not ok:
            raise RuntimeError("solver did not converge")
        return self

    def slip(self, k):
        """Per-triangle displacement discontinuity of fault k, local (normal, strike, dip)."""
        return np.array(self.surfs[k].displ(True, True)).reshape(-1, 3)

    def set_slip(self, k, b):
        self.surfs[k].setBurgerVectors(np.asarray(b, float).ravel().tolist())

    def stress_from(self, k, X):
        """Perturbation stress at points X (N,3) due to fault k alone, flat 6 per point."""
        post = arch.Postprocess(self.m)
        post.setIncludeRemote(False)
        self.keep.append(post)
        return np.array(post.stressFromSurface(self.surfs[k], np.asarray(X, float).ravel().tolist()))


def obs_grid(faults, n=13, L=15000.0, z=-5000.0, clear=400.0):
    """Grid of observation points at depth z, keeping only points farther than
    `clear` from every fault plane (the kernels are singular on the surfaces)."""
    g = np.linspace(-L, L, n)
    X, Y = np.meshgrid(g, g)
    P = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)])
    keep = np.ones(len(P), bool)
    for f in faults:
        if "tsurf" in f:                       # natural surface: distance to its triangles
            _, _, c, _ = mesh(f)
            for i in range(0, len(P), 500):
                D = np.linalg.norm(P[i:i + 500, None, :] - c[None], axis=2).min(axis=1)
                keep[i:i + 500] &= D > clear
    flat = [g for f in faults if "tsurf" not in f for g in f.get("segments", [f])]
    for f in flat:
        _, _, c, nrm = rect_fault(**f)
        c0, n0 = c.mean(axis=0), nrm[0]
        s = np.radians(f["strike"])
        us = np.array([np.sin(s), np.cos(s), 0.0])
        dn = np.abs((P - c0) @ n0)
        ds = np.abs((P - c0) @ us)
        keep &= ~((dn < clear) & (ds < 0.5 * f["length"] + clear))
    return P[keep]


# ----------------------------------------------------------------------------
# the inversion of the chapter
# ----------------------------------------------------------------------------
class Basis:
    """Per-fault response basis of one active set, cached by subset: a coupled solve
    on T_AA and sigma^(f)_l for f in A (eq. activity-solve, activity-perfault)."""

    def __init__(self, faults, X, stress=STRESS, h=500.0):
        self.faults, self.X, self.stress, self.h = faults, X, stress, h
        self.cache, self.nsolves = {}, 0

    def responses(self, A):
        A = tuple(sorted(A))
        if A not in self.cache:
            net = Net([self.faults[k] for k in A], stress=self.stress, h=self.h).solve()
            self.nsolves += 1
            self.cache[A] = {k: net.stress_from(i, self.X) for i, k in enumerate(A)}
        return self.cache[A]


def fit(R, A, d, w=None, lam1=0.0, lam2=0.0):
    """Bounded least squares (eq. activity-nnls) on the columns of active set A.
    The l1 term is linear for beta >= 0 and is folded in as a shift of the
    normal equations; the l2 term as extra rows."""
    K = np.column_stack([R[k] for k in A])
    if w is not None:
        K, d = K * w[:, None], d * w
    n = K.shape[1]
    if lam1 > 0 or lam2 > 0:
        # min |K b - d|^2 + lam1 sum b + lam2 |b|^2 == min |[K; sqrt(lam2) I] b - [d - c; 0]|^2
        # with K^T c = lam1/2 * 1 (minimum-norm c)
        c = np.linalg.lstsq(K.T, 0.5 * lam1 * np.ones(n), rcond=None)[0] if lam1 > 0 else 0.0
        K = np.vstack([K, np.sqrt(lam2) * np.eye(n)])
        d = np.concatenate([d - c, np.zeros(n)])
    res = lsq_linear(K, d, bounds=(0.0, 1.0), method="bvls", tol=1e-14)
    return dict(zip(A, res.x)), K, d


def misfit(R, beta, d):
    pred = sum(beta[k] * R[k] for k in beta) if beta else np.zeros_like(d)
    return float(np.linalg.norm(pred - d) / np.linalg.norm(d))


def fixed_point(basis, d, n, tau=0.05, lam1=0.0, refit=True, log=None):
    """Algorithm alg:activity.  Returns final active set, coefficients, history."""
    A = tuple(range(n))
    hist = []
    while True:
        R = basis.responses(A)
        beta, _, _ = fit(R, A, d, lam1=lam1)
        hist.append(dict(A=list(A), beta={int(k): float(v) for k, v in beta.items()}, misfit=misfit(R, beta, d)))
        A2 = tuple(k for k in A if beta[k] > tau)
        if A2 == A or not A2:
            break
        A = A2
    if refit and lam1 > 0:
        R = basis.responses(A)
        beta, _, _ = fit(R, A, d, lam1=0.0)
    R = basis.responses(A)
    return A, beta, hist, misfit(R, beta, d)


# ----------------------------------------------------------------------------
# natural geometry (C3): Gocad TSurf reader
# ----------------------------------------------------------------------------
def read_tsurf(path, drop=("U",)):
    """Gocad TSurf reader, one entry per TSurf object in the file.

    Vertex properties (PROPERTIES / ESIZES) are discarded on load: the columns
    after x, y, z of each PVRTX line are skipped, whatever their size, so the
    attributes listed in `drop` (by default the 3-component U of s1.ts) never
    reach the model.  Returns [dict(name, P (N,3), T (M,3) 0-based, dropped), ...].
    """
    out, cur = [], None

    def start():
        return dict(name=None, vmap={}, P=[], T=[], props=[], sizes=[])

    def flush(c):
        if c and c["P"] and c["T"]:
            out.append(dict(name=c["name"] or f"surface{len(out)}", P=np.array(c["P"]),
                            T=np.array(c["T"], int), dropped=[p for p in c["props"] if p in drop]))

    with open(path) as fh:
        for line in fh:
            f = line.split()
            if not f:
                continue
            k = f[0]
            if k == "GOCAD":
                flush(cur)
                cur = start()
            elif k == "name:":
                cur["name"] = f[1]
            elif k == "PROPERTIES":
                cur["props"] = f[1:]
            elif k == "ESIZES":
                cur["sizes"] = [int(v) for v in f[1:]]
            elif k in ("VRTX", "PVRTX"):
                cur["vmap"][int(f[1])] = len(cur["P"])
                cur["P"].append([float(f[2]), float(f[3]), float(f[4])])   # property columns ignored
            elif k == "ATOM":
                cur["vmap"][int(f[1])] = cur["vmap"][int(f[2])]
            elif k == "TRGL":
                cur["T"].append([cur["vmap"][int(f[i])] for i in (1, 2, 3)])
            elif k == "END":
                flush(cur)
                cur = None
    flush(cur)
    return out


def tsurf_fault(s):
    """A fault dict usable by Net / mesh from a read_tsurf entry."""
    return dict(tsurf=s)
