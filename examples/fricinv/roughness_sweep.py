#!/usr/bin/env python3
"""Numerical check of the conditioning of the nodal friction-cohesion fit (paper,
Eq. "error"):

    delta_mu ~ delta_tau / (sqrt(n) std(sigma))  ~  delta_tau / (2 sqrt(n) tau_s std(psi)),
    delta_c  ~ delta_mu |mean(sigma)|

with n the number of elements around a node, std(sigma) the spread of their normal
traction, std(psi) the angular spread of their normals (the roughness) and tau_s the
resolved shear: tau_0, the shear stress resolved on the plane by the remote stress (the
driving shear), not the frictional shear left after sliding.

Fault and remote stress of synthetic_tests.py, flexure removed, corrugation of amplitude
A (swept) and wavelength WAVE.  Uniform Coulomb friction MU and cohesion C0 (arch's
Coulomb, GMRES with the TIC fix), exact slip.  The element tractions are perturbed by a
Gaussian noise of std DTAU on the shear magnitude, NREAL times; the nodal fit (one-ring
stencil, as in synthetic_tests.nodal_fit) gives the empirical scatter of mu and c at every
node, compared with the two forms above.

    python3 examples/fricinv/roughness_sweep.py [--out DIR]   # roughness_sweep.json, fig_roughness.pdf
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
MU, C0, DTAU, NREAL = 0.10, 1.0e6, 0.1e6, 200
AMPS = [0.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0]
WAVE = 2000.0


def forward(P, tri):
    keep = []
    m, s = T.build_model(P, tri, keep)
    co = arch.Coulomb(); co.setFriction(MU); co.setCohesion(C0)
    s.addTic(co); keep.append(co)
    m.addRemote(K.remote(keep, **T.STRESS))
    assert K.solve(m, keep)
    return np.array(s.displ(True, True)).reshape(-1, 3)


def stencils(tri, nv):
    inc = [[] for _ in range(nv)]
    for e, t in enumerate(tri):
        for v in t:
            inc[v].append(e)
    return [np.array(x) for x in inc]


def run_amplitude(A, rng):
    T.AMP, T.FLEX, T.WAVE = A, 0.0, WAVE
    uv, P, tri = T.mesh()
    b = forward(P, tri)
    _, _, t = T.invert(P, tri, b, False)
    sig = np.abs(t[:, 0]); tau = np.hypot(t[:, 1], t[:, 2])
    t0 = T.invert(P, tri, np.zeros_like(b), False)[2]          # remote traction only
    tau0 = np.hypot(t0[:, 1], t0[:, 2])                          # shear resolved by the remote stress
    a, b_, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    nrm = np.cross(b_ - a, c - a); nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    law = np.abs(tau - (MU * sig + C0)).max()
    rows = []
    for st in stencils(tri, len(P)):
        n = len(st)
        if n < 3:
            continue
        x = sig[st]
        sd = x.std()
        if sd <= 0:
            continue
        # angular spread of the normals about their mean
        nm = nrm[st].mean(axis=0); nm /= np.linalg.norm(nm)
        psi = np.arccos(np.clip(nrm[st] @ nm, -1, 1))
        sd_psi = np.sqrt(np.mean(psi ** 2))
        # noisy shear, NREAL realisations, closed-form least squares
        y = tau[st][None, :] + DTAU * rng.standard_normal((NREAL, n))
        xm, ym = x.mean(), y.mean(axis=1)
        mu_hat = ((y * x[None, :]).mean(axis=1) - xm * ym) / (sd ** 2)
        c_hat = ym - mu_hat * xm
        rows.append(dict(n=n, sd_sigma=sd, sd_psi=sd_psi, tau_s=float(tau[st].mean()),
                         tau_remote=float(tau0[st].mean()), sigma=float(xm),
                         dmu=float(mu_hat.std()), dc=float(c_hat.std()), bias_mu=float(mu_hat.mean() - MU)))
    return dict(amp=A, law_residual_MPa=float(law / 1e6), triangles=int(len(tri)), nodes=rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=HERE)
    ap.add_argument("--plot", action="store_true"); a = ap.parse_args()
    path = os.path.join(a.out, "roughness_sweep.json")
    if not a.plot:
        rng = np.random.default_rng(11)
        res = []
        for A in AMPS:
            r = run_amplitude(A, rng); res.append(r)
            nd = r["nodes"]
            if nd:
                ratio = np.array([q["dmu"] * np.sqrt(q["n"]) * q["sd_sigma"] / DTAU for q in nd])
                print(f"A {A:5.0f} m: law residual {r['law_residual_MPa']:.1e} MPa, {len(nd)} nodes, "
                      f"median std(psi) {np.degrees(np.median([q['sd_psi'] for q in nd])):.2f} deg, "
                      f"median dmu {np.median([q['dmu'] for q in nd]):.3g}, "
                      f"dmu / form-1 prediction: median {np.median(ratio):.3f}", flush=True)
            else:
                print(f"A {A:5.0f} m: no node with a spread of normal traction (planar)", flush=True)
        json.dump(dict(mu=MU, c0=C0, dtau=DTAU, nreal=NREAL, wave=WAVE, runs=res), open(path, "w"), indent=1)
    plot(path, a.out)


def plot(path, out):
    d = json.load(open(path)); dtau = d["dtau"]
    mpl.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    cmap = plt.get_cmap("viridis")
    runs = [r for r in d["runs"] if r["nodes"] and r["amp"] > 0]     # planar: no geometric spread
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw=dict(wspace=0.42))
    lo, hi = np.inf, 0
    for i, r in enumerate(runs):
        col = cmap(i / max(len(runs) - 1, 1))
        q = r["nodes"]
        n = np.array([x["n"] for x in q]); sds = np.array([x["sd_sigma"] for x in q])
        sdp = np.array([x["sd_psi"] for x in q]); ts = np.array([x["tau_remote"] for x in q])
        dmu = np.array([x["dmu"] for x in q]); dc = np.array([x["dc"] for x in q]); sg = np.array([x["sigma"] for x in q])
        p1 = dtau / (np.sqrt(n) * sds); p2 = dtau / (2 * np.sqrt(n) * ts * sdp)
        axs[0].loglog(p1, dmu, ".", ms=1.5, color=col, label=f"$A$ = {r['amp']:.0f} m")
        axs[1].loglog(p2, dmu, ".", ms=1.5, color=col)
        axs[2].loglog(dmu * np.abs(sg) / 1e6, dc / 1e6, ".", ms=1.5, color=col)
        lo, hi = min(lo, p1.min(), dmu.min()), max(hi, p1.max(), dmu.max())
    for ax, xl in ((axs[0], r"$\delta\tau / (\sqrt{n}\,\mathrm{std}\,\sigma_n)$"),
                   (axs[1], r"$\delta\tau / (2\sqrt{n}\,\tau_0\,\mathrm{std}\,\psi)$")):
        ax.plot([lo, hi], [lo, hi], "k-", lw=0.6)
        ax.set_xlabel(xl); ax.set_ylabel(r"$\delta\mu$ (empirical)")
    xs = axs[2].get_xlim(); axs[2].plot(xs, xs, "k-", lw=0.6)
    axs[2].set_xlabel(r"$\delta\mu\,|\bar\sigma_n|$ (MPa)"); axs[2].set_ylabel(r"$\delta c$ (MPa)")
    axs[0].legend(fontsize=5.5, markerscale=4, loc="upper left")
    for x, l in zip(axs, "abc"):
        x.text(-0.3, 1.02, l, transform=x.transAxes, fontweight="bold", va="bottom")
    fig.savefig(os.path.join(out, "fig_roughness.pdf"), bbox_inches="tight", dpi=300)


if __name__ == "__main__":
    main()
