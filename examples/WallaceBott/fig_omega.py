#!/usr/bin/env python3
"""Master figure of HDR ch. 5: the mean misfit omega_bar between Wallace-Bott and mechanical slip
directions as a function of each parameter of Lejri et al. (2015), recomputed with arch
(omega_sweep.py).  For each configuration, the line is the mean of omega_bar over the Andersonian
domain (states where at least one element slips), the shaded marker its 90th percentile.

    python3 fig_omega.py [-o output.pdf]
"""
import argparse
import glob
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ACCENT, GREEN, SLATE, RULE = "#2A6496", "#B5551D", "#4F7A3A", "#44546A", "#9AA5B1"
MU_COL = {0.0: "#0d366b", 0.3: "#2a78d6", 0.6: "#6da7ec", 0.9: "#b7d3f6"}
S3_COL = {0.0: "#0d366b", 0.3: "#2a78d6", 0.6: "#6da7ec"}
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
    "font.size": 7.2, "figure.dpi": 200, "mathtext.fontset": "cm",
    "axes.edgecolor": RULE, "axes.labelcolor": SLATE, "xtick.color": SLATE,
    "ytick.color": SLATE, "text.color": SLATE, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
})
THRESH = 5.0


def load():
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "results", "job*.json")))]


def series(R, sel, xkey, mu):
    pts = sorted(((xkey(r), r) for r in R if sel(r) and r["mu"] == mu and r["mean"] is not None), key=lambda p: p[0])
    return [p[0] for p in pts], [p[1]["mean"] for p in pts], [p[1]["p90"] for p in pts]


def deco(ax, title, xlabel):
    ax.axhline(THRESH, color=ACCENT, lw=0.8, ls="--")
    ax.set_title(title, loc="left", fontsize=7.6)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", color="#e6e5e1", lw=0.5)


def main(out):
    R = load()
    planar = {r["mu"]: r for r in R if r["geom"] == "planar"}
    fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.35), sharey=True,
                            gridspec_kw=dict(width_ratios=[1.35, 1.35, 0.7, 0.9, 1.1]))
    a, b, c, d, e = axs
    for mu, col in MU_COL.items():
        x, m, p = series(R, lambda r: r["geom"].startswith("delta") and r["family"] == "geometry", lambda r: int(r["geom"][5:]), mu)
        a.plot(x, m, "-o", color=col, ms=2.8, lw=1.2, label=f"$\\mu = {mu:g}$")
        a.plot(x, p, "_", color=col, ms=6, mew=1.2)
        x, m, p = series(R, lambda r: r["geom"].startswith("Am"), lambda r: float(r["geom"][2:]), mu)
        b.plot(x, m, "-o", color=col, ms=2.8, lw=1.2)
        b.plot(x, p, "_", color=col, ms=6, mew=1.2)
        x, m, p = series(R, lambda r: r["family"] == "surface", lambda r: 1 if r["half"] else 0, mu)
        c.plot(x, m, "-o", color=col, ms=2.8, lw=1.2)
        c.plot(x, p, "_", color=col, ms=6, mew=1.2)
        x, m, p = series(R, lambda r: r["geom"] == "delta30" and r["family"] in ("geometry", "poisson"), lambda r: r["nu"], mu)
        if len(x) > 1:
            d.plot(x, m, "-o", color=col, ms=2.8, lw=1.2)
            d.plot(x, p, "_", color=col, ms=6, mew=1.2)
        if mu in planar and planar[mu]["mean"] is not None:
            for ax in (a, b):
                ax.axhline(planar[mu]["mean"], color=col, lw=0.6, ls=":")
    for s3, col in S3_COL.items():
        pts = sorted((r["P"], r) for r in R if r["family"] == "pressure" and r["s3"] == s3 and r["mean"] is not None)
        base = next((r for r in R if r["geom"] == "delta30" and r["family"] == "geometry" and r["mu"] == 0.0), None)
        xs = ([0.0] if (base is not None and s3 == 0.0) else []) + [p[0] for p in pts]
        ms_ = ([base["mean"]] if (base is not None and s3 == 0.0) else []) + [p[1]["mean"] for p in pts]
        ps_ = ([base["p90"]] if (base is not None and s3 == 0.0) else []) + [p[1]["p90"] for p in pts]
        e.plot(xs, ms_, "-s", color=col, ms=2.8, lw=1.2, label=f"$\\sigma_3/\\sigma_1 = {s3:g}$")
        e.plot(xs, ps_, "_", color=col, ms=6, mew=1.2)
    deco(a, "(a) intersecting faults", "angle between strikes $\\delta$ (°)")
    a.set_xticks([30, 60, 90, 120, 150])
    deco(b, "(b) corrugated fault", "amplitude / wavelength $A_m$")
    deco(c, "(c) free surface", "")
    c.set_xticks([0, 1]); c.set_xticklabels(["whole\nspace", "half\nspace"]); c.set_xlim(-0.4, 1.4)
    deco(d, "(d) Poisson's ratio", "$\\nu$ ($\\delta = 30°$)")
    deco(e, "(e) fluid pressure", "$P/\\sigma_1$ ($\\delta = 30°$, $\\mu = 0$)")
    a.set_ylabel("mean misfit $\\bar{\\omega}$ (°)")
    a.legend(loc="upper left", fontsize=6, frameon=False, handlelength=1.4)
    e.legend(loc="upper left", fontsize=6, frameon=False, handlelength=1.4)
    a.text(150, THRESH + 0.4, "5°", color=ACCENT, fontsize=6.5, ha="right")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(out)
    print("written", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", default="/Users/fmaerten/devs/HDR/figures/ch05/omega_master.pdf")
    main(ap.parse_args().o)
