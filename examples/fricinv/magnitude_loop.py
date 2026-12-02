#!/usr/bin/env python3
"""The magnitude loop of the friction-inversion paper ("The magnitude of the stress").

Fault, remote stress and friction of synthetic_tests.py (test 1: letters, friction at
0.60-0.95 of the local slip tendency).  The frictional forward model gives the slip b
(standing for a perfect slip inversion) and the surface GPS u.  A frictionless mechanical
stress inversion of u (superposition of four unit loads) gives the starting stress.

The loop keeps the orientation and the shape ratio of the stress and the least
compressive principal stress sigma_3, and iterates on the differential stress sigma_d:
    mu_k   = FrictionInversion(b, sigma(sigma_d_k))
    u'_k   = forward GPS with sigma(sigma_d_k) and Coulomb friction mu_k
    a_k    = <u, u'_k> / <u'_k, u'_k>
    sigma_d_{k+1} = a_k sigma_d_k        until |a_k - 1| < EPS.

Variants: (A) orientation and shape ratio from the frictionless inversion; (B) true
orientation and shape ratio, only the magnitude unknown (the loop's own assumption).
Both are followed by a scan of sigma_d: GPS misfit and friction error at fixed magnitudes.

Finding: with the true orientation and shape, every sigma_d above a threshold reproduces
the slip and the GPS exactly.  The resolved shear scales with sigma_d at fixed direction,
the stress drop T b is parallel to it (isotropic friction opposes the driving shear), so
the friction read from the residual traction rebuilds the same slip as long as the
residual shear keeps its sense, i.e. sigma_d above the largest stress drop per unit
resolved shear.  alpha = 1 on the whole admissible range: the loop stops at the first
admissible magnitude, not at the true one.

    python3 examples/fricinv/magnitude_loop.py [--out DIR]    # magnitude_loop.json, fig_magnitude_loop.pdf
"""
import argparse
import json
import os

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

import common as K
import synthetic_tests as T

arch = K.arch
HERE = os.path.dirname(os.path.abspath(__file__))
EPS, KMAX = 1e-4, 25
SCAN = [25, 35, 45, 55, 60, 65, 70, 80, 100, 120, 150, 200]     # sigma_d (MPa)
UNITS = [dict(H=1.0, h=0.0, v=0.0, theta=90.0), dict(H=1.0, h=0.0, v=0.0, theta=0.0),
         dict(H=1.0, h=-1.0, v=0.0, theta=45.0), dict(H=0.0, h=0.0, v=1.0, theta=0.0)]


def model(P, tri, stress, mu=None, keep=None):
    keep = [] if keep is None else keep
    m, s = T.build_model(P, tri, keep)
    if mu is not None:
        co = arch.Coulomb(); co.setFrictions(np.asarray(mu, float).tolist()); co.setCohesion(0.0)
        s.addTic(co); keep.append(co)
    m.addRemote(K.remote(keep, **stress))
    assert K.solve(m, keep)
    return m, s, keep


def gps(P, tri, stress, mu, X):
    m, s, keep = model(P, tri, stress, mu)
    return K.gps(m, keep, X), np.array(s.displ(True, True)).reshape(-1, 3)


def principal(sig):
    """Principal values (most compressive first) and the axes as columns."""
    w, V = np.linalg.eigh(sig)
    return w, V                                      # ascending: w[0] most compressive (negative)


def build(V, R, sd, s3):
    """Tensor with principal axes V (columns: sigma_1, sigma_2, sigma_3), shape ratio R,
    differential stress sd > 0 and least compressive stress s3 (compression negative)."""
    vals = np.array([s3 - sd, s3 - R * sd, s3])
    return V @ np.diag(vals) @ V.T


def evaluate(b, P, tri, X, u, V, R, sd, s3, mu_true):
    """Friction inverted from b with the stress (V, R, sd, s3), forward GPS with that
    friction, least-squares scale alpha and the errors."""
    par = K.to_remote(build(V, R, sd, s3))
    keep = []
    m, s = T.build_model(P, tri, keep)
    r = K.remote(keep, **par); m.addRemote(r)
    inv = arch.FrictionInversion(m); ser = arch.Serie(3, b.ravel().tolist()); keep += [inv, ser]
    inv.setRemote(r); inv.setBurgers(ser); inv.useAnisotropy(False); inv.run()
    mu = np.array(inv.dipFriction().asArray())
    up, bp = gps(P, tri, par, mu, X)
    e = mu - mu_true
    row = dict(sigma_d=float(sd), alpha=float(u @ up / (up @ up)), rms=float(np.sqrt(np.mean(e ** 2))),
               bias=float(e.mean()), corr=float(np.corrcoef(mu, mu_true)[0, 1]),
               data_misfit=float(np.linalg.norm(up - u) / np.linalg.norm(u)),
               slip_misfit=float(np.linalg.norm(bp[:, 1:] - b[:, 1:]) / np.linalg.norm(b[:, 1:])))
    print("   ", {k_: round(v, 4) for k_, v in row.items()}, flush=True)
    return row


def loop(b, P, tri, X, u, V, R, sd0, s3, mu_true):
    hist, sd = [], sd0
    for k in range(KMAX):
        row = dict(k=k, **evaluate(b, P, tri, X, u, V, R, sd, s3, mu_true)); hist.append(row)
        if abs(row["alpha"] - 1) < EPS:
            break
        sd *= row["alpha"]
    return hist


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=HERE)
    ap.add_argument("--plot", action="store_true"); a = ap.parse_args()
    path = os.path.join(a.out, "magnitude_loop.json")
    if not a.plot:
        uv, P, tri = T.mesh(); n = len(tri); C = P[tri].mean(axis=1); uvc = uv[tri].mean(axis=1)
        t0 = T.invert(P, tri, np.zeros((n, 3)), True)[2]
        rt = np.hypot(t0[:, 1], t0[:, 2]) / np.abs(t0[:, 0])
        FA = T.smooth(C, T.letters(uvc), 250.0)
        mu_true = rt * (0.95 - 0.35 * FA)
        X = K.gps_grid()
        u, b = gps(P, tri, T.STRESS, mu_true, X)
        # admissible range: residual shear keeps its sense while sigma_d > max(drop / resolved shear) sigma_d
        t = T.invert(P, tri, b, True)[2]; ds = t[:, 1:] - t0[:, 1:]
        cos = (ds * t0[:, 1:]).sum(1) / np.linalg.norm(ds, axis=1) / np.linalg.norm(t0[:, 1:], axis=1)
        ratio = np.linalg.norm(ds, axis=1) / np.linalg.norm(t0[:, 1:], axis=1)
        # frictionless mechanical stress inversion by superposition
        G = np.array([gps(P, tri, par, None, X)[0] for par in UNITS]).T
        c, *_ = np.linalg.lstsq(G, u, rcond=None)
        sig_f = np.array([[c[0], c[2], 0], [c[2], c[1], 0], [0, 0, c[3]]])
        sig_t = K.tensor(**T.STRESS)
        wt, Vt = principal(sig_t); wf, Vf = principal(sig_f)
        Rt = (wt[1] - wt[2]) / (wt[0] - wt[2]); Rf = (wf[1] - wf[2]) / (wf[0] - wf[2])
        sd_t, sd_f, s3 = wt[2] - wt[0], wf[2] - wf[0], wt[2]
        print(f"true: sigma_d {sd_t / 1e6:.1f} MPa, R {Rt:.3f};  frictionless inversion: sigma_d {sd_f / 1e6:.1f} MPa, "
              f"R {Rf:.3f}, sigma_H azimuth {K.to_remote(sig_f)['theta']:.1f} (true {T.STRESS['theta']:.1f})", flush=True)
        print(f"stress drop vs resolved shear: cos in [{cos.min():.6f}, {cos.max():.6f}];  "
              f"sigma_d,min = {ratio.max() * sd_t / 1e6:.1f} MPa", flush=True)
        out = dict(true=dict(sigma_d=float(sd_t), R=float(Rt), s3=float(s3)),
                   threshold=float(ratio.max() * sd_t),
                   frictionless=dict(sigma_d=float(sd_f), R=float(Rf), theta=K.to_remote(sig_f)["theta"]))
        print("(A) orientation and shape from the frictionless inversion", flush=True)
        out["A"] = loop(b, P, tri, X, u, Vf, Rf, sd_f, s3, mu_true)
        print("(B) true orientation and shape, magnitude unknown", flush=True)
        out["B"] = loop(b, P, tri, X, u, Vt, Rt, sd_f, s3, mu_true)
        print("scan of sigma_d, true orientation and shape", flush=True)
        out["scanB"] = [evaluate(b, P, tri, X, u, Vt, Rt, x * 1e6, s3, mu_true) for x in SCAN]
        print("scan of sigma_d, frictionless orientation and shape", flush=True)
        out["scanA"] = [evaluate(b, P, tri, X, u, Vf, Rf, x * 1e6, s3, mu_true) for x in SCAN]
        json.dump(out, open(path, "w"), indent=1)
    plot(path, a.out)


def plot(path, out):
    d = json.load(open(path)); sdt = d["true"]["sigma_d"] / 1e6
    mpl.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    B, O, G = "#1F4E79", "#B5551D", "#D5DAE1"
    sty = {"A": dict(color=O, marker="s", ms=2.5, label="frictionless orientation, shape"),
           "B": dict(color=B, marker="o", ms=2.5, label="true orientation, shape")}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw=dict(wspace=0.45))
    for ax in axs[1:]:
        ax.axvspan(d["threshold"] / 1e6, 1e9, color=G, lw=0, zorder=0)
        ax.axvline(sdt, color="k", lw=0.6, ls=":")
    ax = axs[0]
    for v in ("A", "B"):
        h = d[v]; ax.plot([x["k"] for x in h], [x["sigma_d"] / 1e6 for x in h], "-", **sty[v])
    ax.axhline(sdt, color="k", lw=0.6, ls=":")
    ax.set_xlabel("iteration $k$"); ax.set_ylabel(r"$\sigma_d$ (MPa)"); ax.set_ylim(0, 1.1 * sdt)
    ax.legend(fontsize=6, loc="lower right")
    ax = axs[1]
    for v in ("A", "B"):
        sc = d["scan" + v]
        ax.semilogy([x["sigma_d"] / 1e6 for x in sc], [max(x["data_misfit"], 1e-6) for x in sc], "-", **sty[v])
    ax.set_xlabel(r"$\sigma_d$ (MPa)"); ax.set_ylabel("GPS misfit (relative)")
    ax = axs[2]
    for v in ("A", "B"):
        sc = d["scan" + v]
        ax.plot([x["sigma_d"] / 1e6 for x in sc], [x["bias"] for x in sc], "-", **sty[v])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel(r"$\sigma_d$ (MPa)"); ax.set_ylabel(r"mean error on $\mu$")
    for ax in axs[1:]:
        ax.set_xlim(0, 1.05 * max(x["sigma_d"] for x in d["scanB"]) / 1e6)
    for x, l in zip(axs, "abc"):
        x.text(-0.3, 1.02, l, transform=x.transAxes, fontweight="bold", va="bottom")
    fig.savefig(os.path.join(out, "fig_magnitude_loop.pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()
