#!/usr/bin/env python3
"""Friction inversion with a wrong orientation of the anisotropy (paper: "An
identifiability limit").

Fault and remote stress of the synthetic tests (synthetic_tests.py).  Truth: an
orthotropic friction of uniform principal values, mu_1 along an axis at ALPHA_TRUE from
strike (towards dip) and mu_2 across it, imposed with CoulombOrtho (rectangular law,
theta = ALPHA_TRUE); exact slip.  For each imposed alpha, the traction of every element is
rotated into the imposed axes and read as mu_1' = |t_1| / |t_n|, mu_2' = |t_2| / |t_n|.

Three measures against the error d_alpha = alpha - ALPHA_TRUE:
  1. rms error of mu_1', mu_2' (the degradation);
  2. their spread over the fault (zero at every alpha: with uniform principal frictions
     and both components sliding, every element traction has the same direction, so a
     uniform friction does not select alpha);
  3. the misfit of the slip recomputed by a forward model with (mu_1', mu_2', alpha).

    python3 examples/fricinv/wrong_alpha.py [--out DIR]     # wrong_alpha.json, fig_wrong_alpha.pdf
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
ALPHA_TRUE, MU1, MU2 = -20.0, 0.30, 0.12


def forward(P, tri, mu1, mu2, alpha):
    """CoulombOrtho: 'strike' friction along the axis at alpha, 'dip' friction across it."""
    keep = []
    m, s = T.build_model(P, tri, keep)
    o = arch.CoulombOrtho()
    o.setFrictionsStrike(np.asarray(mu1, float).tolist()); o.setFrictionsDip(np.asarray(mu2, float).tolist())
    o.setTheta(float(alpha))
    s.addTic(o); keep.append(o)
    m.addRemote(K.remote(keep, **T.STRESS))
    assert K.solve(m, keep)
    return np.array(s.displ(True, True)).reshape(-1, 3)


def read(t, alpha):
    """mu_1', mu_2' from the element tractions (normal, strike, dip) in axes at alpha."""
    c, s = np.cos(np.radians(alpha)), np.sin(np.radians(alpha))
    t1 = c * t[:, 1] + s * t[:, 2]
    t2 = -s * t[:, 1] + c * t[:, 2]
    return np.abs(t1) / np.abs(t[:, 0]), np.abs(t2) / np.abs(t[:, 0])


def plot(out_dir):
    d = json.load(open(os.path.join(out_dir, "wrong_alpha.json")))
    rows = d["rows"]
    r = {k: np.array([x[k] for x in rows]) for k in rows[0]}
    exact = r["slip_misfit"] < 1e-8                    # orientations that reproduce the slip
    lo, hi = r["d_alpha"][exact].min(), r["d_alpha"][exact].max()
    mpl.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    B, O, G = "#1F4E79", "#B5551D", "#D5DAE1"
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw=dict(wspace=0.4))
    for ax in axs:
        ax.axvspan(lo, hi, color=G, lw=0, zorder=0)
    ax = axs[0]
    ax.plot(r["d_alpha"], r["mean1"], "-o", ms=2.5, color=B, label=r"$\mu_1'$")
    ax.plot(r["d_alpha"], r["mean2"], "-o", ms=2.5, color=O, label=r"$\mu_2'$")
    ax.axhline(d["mu1"], color=B, lw=0.6, ls=":"); ax.axhline(d["mu2"], color=O, lw=0.6, ls=":")
    ax.set_xlabel(r"error on the orientation $\Delta\alpha$ (deg)"); ax.set_ylabel("recovered friction")
    ax.legend(fontsize=6.5, loc="center left")
    ax = axs[1]
    ax.plot(r["d_alpha"], r["rms1"], "-o", ms=2.5, color=B, label=r"$\mu_1'$")
    ax.plot(r["d_alpha"], r["rms2"], "-o", ms=2.5, color=O, label=r"$\mu_2'$")
    ax.set_xlabel(r"$\Delta\alpha$ (deg)"); ax.set_ylabel("rms error on the friction")
    ax.legend(fontsize=6.5, loc="upper center")
    ax = axs[2]
    ax.semilogy(r["d_alpha"], np.maximum(r["slip_misfit"], 1e-16), "-o", ms=2.5, color="#44546A")
    ax.set_xlabel(r"$\Delta\alpha$ (deg)"); ax.set_ylabel("slip misfit (rms / max slip)")
    for x, l in zip(axs, "abc"):
        x.text(-0.27, 1.02, l, transform=x.transAxes, fontweight="bold", va="bottom")
    fig.savefig(os.path.join(out_dir, "fig_wrong_alpha.pdf"), bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=HERE)
    ap.add_argument("--plot", action="store_true", help="only redraw the figure from wrong_alpha.json")
    a = ap.parse_args()
    if a.plot:
        return plot(a.out)
    uv, P, tri = T.mesh(); n = len(tri)
    mu1, mu2 = np.full(n, MU1), np.full(n, MU2)
    b = forward(P, tri, mu1, mu2, ALPHA_TRUE)
    stuck = float(np.mean((np.abs(b[:, 1]) < 1e-9) | (np.abs(b[:, 2]) < 1e-9)))
    _, _, t = T.invert(P, tri, b, True)
    scale = np.abs(b[:, 1:]).max()
    rows = []
    for d in np.arange(-45.0, 45.01, 5.0):
        m1, m2 = read(t, ALPHA_TRUE + d)
        bf = forward(P, tri, m1, m2, ALPHA_TRUE + d)
        rows.append(dict(d_alpha=float(d),
                         rms1=float(np.sqrt(np.mean((m1 - MU1) ** 2))), rms2=float(np.sqrt(np.mean((m2 - MU2) ** 2))),
                         mean1=float(m1.mean()), mean2=float(m2.mean()), std1=float(m1.std()), std2=float(m2.std()),
                         slip_misfit=float(np.sqrt(np.mean((bf[:, 1:] - b[:, 1:]) ** 2)) / scale)))
        print(rows[-1], flush=True)
    json.dump(dict(alpha_true=ALPHA_TRUE, mu1=MU1, mu2=MU2, stuck=stuck, rows=rows),
              open(os.path.join(a.out, "wrong_alpha.json"), "w"), indent=1)
    plot(a.out)
    print("stuck components:", stuck, " written to", a.out)


if __name__ == "__main__":
    main()
