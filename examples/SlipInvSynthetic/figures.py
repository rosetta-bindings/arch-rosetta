#!/usr/bin/env python3
# ============================================================================
# Figures of the synthetic mixed-data slip inversion (synthetic.py):
#
#   synth_setup.png : map of the synthetic observations, and the true slip
#   synth_slip.png  : true slip and slip recovered from each data subset
#   synth_fit.png   : observed vs predicted data for the joint inversion
#   synth_eps.png   : slip error and misfit vs regularization (sweep_eps.py)
#
# Usage: ./figures.py [results.npz] [-o output_dir]
# ============================================================================

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BEND = np.radians(15.0)

# discrete palettes, flat fills
SLIP_CMAP = ListedColormap(plt.get_cmap("YlOrRd")(np.linspace(0.05, 1.0, 9)))
SLIP_NORM = BoundaryNorm(np.linspace(0, 4.5, 10), SLIP_CMAP.N, clip=True)
LOS_CMAP = ListedColormap(plt.get_cmap("RdBu_r")(np.linspace(0, 1, 16)))
RES_CMAP = ListedColormap(plt.get_cmap("RdBu_r")(np.linspace(0, 1, 12)))
CASE_LABEL = {
    "InSAR": "InSAR only",
    "GPS": "GPS only",
    "InSAR+GPS": "InSAR + GPS",
    "Stress-derived": "Stress-derived only",
    "All": "All data",
}


def load(path):
    r = dict(np.load(path))
    meta_path = os.path.splitext(path)[0] + ".json"
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    return r, meta


def unfold(pos):
    """Along-strike distance (km) and depth (km) of the fault vertices."""
    y = pos[:, 1]
    s = np.where(y > 0, y / np.cos(BEND), y)
    return s, -pos[:, 2]


def tri_centers(pos, idx):
    t = idx.reshape(-1, 3)
    return pos[t].mean(axis=1), t


def strike_unit(c):
    """Horizontal along-strike unit vector at triangle centres c."""
    u = np.tile([0.0, 1.0, 0.0], (len(c), 1))
    u[c[:, 1] > 0] = [np.sin(BEND), np.cos(BEND), 0.0]
    return u


def plot_slip(ax, r, key, title):
    pos, idx = r["pos"], r["idx"]
    s, d = unfold(pos)
    c, t = tri_centers(pos, idx)
    g = r[f"gslip_{key}"] * 1000.0  # m
    mag = np.linalg.norm(g, axis=1)
    tri = Triangulation(s, -d, t)
    im = ax.tripcolor(tri, facecolors=mag, cmap=SLIP_CMAP, norm=SLIP_NORM, edgecolors="0.4", linewidth=0.15)
    # slip vectors (in-plane), every other element
    cs, cd = unfold(c)
    h = np.sum(g * strike_unit(c), axis=1)
    v = g[:, 2]
    sel = np.arange(len(c)) % 4 == 0
    ax.quiver(cs[sel], -cd[sel], h[sel], v[sel], scale=40, width=0.004, color="k")
    ax.set_aspect("equal")
    ax.set_xlim(s.min() - 0.5, s.max() + 0.5)
    ax.set_ylim(-d.max() - 0.5, 0.5)
    ax.set_title(title, fontsize=9, loc="left")
    ax.tick_params(labelsize=7)
    return im


def trace_xy(pos):
    t = pos[np.abs(pos[:, 2]) < 1e-9]
    return t[np.argsort(t[:, 1])][:, :2]


def plot_trace(ax, pos, **kw):
    t = trace_xy(pos)
    ax.plot(t[:, 0], t[:, 1], "k", lw=1.5, **kw)


def map_axes(ax, title):
    ax.set_xlim(-30, 30)
    ax.set_ylim(-30, 30)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9, loc="left")
    ax.tick_params(labelsize=7)


def grid_image(ax, p, v, vmax, cmap):
    """InSAR points are on a 2 km grid: draw each as a 2 km square."""
    n = int(round(2 * vmax / (2 * vmax / cmap.N)))
    norm = BoundaryNorm(np.linspace(-vmax, vmax, cmap.N + 1), cmap.N, clip=True)
    g = np.arange(-30.0, 30.01, 2.0)
    img = np.full((len(g), len(g)), np.nan)
    ix = np.rint((p[:, 0] + 30) / 2).astype(int)
    iy = np.rint((p[:, 1] + 30) / 2).astype(int)
    img[iy, ix] = v
    edges = np.arange(-31.0, 31.01, 2.0)
    del n
    return ax.pcolormesh(edges, edges, img, cmap=cmap, norm=norm)


def strike_ticks(ax, p, n, color, lw=1.4, L=1.6):
    """Joint traces in map view: the strike of the plane of normal n."""
    nh = n[:, :2] / np.linalg.norm(n[:, :2], axis=1)[:, None]
    t = np.c_[-nh[:, 1], nh[:, 0]]
    for (x, y), (a, b) in zip(p[:, :2], t):
        ax.plot([x - L * a, x + L * a], [y - L * b, y + L * b], color=color, lw=lw, solid_capstyle="round")


def fig_setup(r, out):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw=dict(width_ratios=[1, 1.35]))
    ax = axs[0]
    im = grid_image(ax, r["data_insar_pos"], 1000 * r["data_insar_obs"], 0.4, LOS_CMAP)
    plot_trace(ax, r["pos"])
    g = r["data_gps_pos"]
    u = 1000 * r["data_gps_obs"]
    ax.quiver(g[:, 0], g[:, 1], u[:, 0], u[:, 1], scale=6, width=0.005, color="k")
    ax.plot(g[:, 0], g[:, 1], "k^", ms=3)
    strike_ticks(ax, r["data_joints_pos"], r["data_joints_obs"], "#2a7a2a")
    p = r["data_slickenlines_pos"]
    ax.plot(p[:, 0], p[:, 1], "s", ms=3.5, mfc="#7a3fb0", mec="none")
    p = r["data_aftershocks_pos"]
    ax.plot(p[:, 0], p[:, 1], "o", ms=3.5, mfc="none", mec="#c06000", mew=1)
    map_axes(ax, "(a) Synthetic observations")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("LOS displacement (m)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.plot([], [], "k^", ms=3, label="GPS (horizontal)")
    ax.plot([], [], color="#2a7a2a", lw=1.4, label="joint traces")
    ax.plot([], [], "s", ms=3.5, mfc="#7a3fb0", mec="none", label="striations")
    ax.plot([], [], "o", ms=3.5, mfc="none", mec="#c06000", label="focal mechanisms (2-13 km)")
    ax.legend(loc="lower left", fontsize=6.5, framealpha=0.9)
    ax.set_xlabel("x (km)", fontsize=8)
    ax.set_ylabel("y (km)", fontsize=8)

    im = plot_slip(axs[1], r, "true", "(b) True slip (forward BEM model)")
    axs[1].set_xlabel("along strike (km)", fontsize=8)
    axs[1].set_ylabel("depth (km)", fontsize=8)
    cb = fig.colorbar(im, ax=axs[1], orientation="horizontal", fraction=0.06, pad=0.18)
    cb.set_label("slip (m)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_slip(r, meta, out):
    panels = ["true", "InSAR", "GPS", "InSAR+GPS", "Stress-derived", "All"]
    fig, axs = plt.subplots(3, 2, figsize=(10.5, 7.6), gridspec_kw=dict(hspace=0.42, wspace=0.12))
    tab = meta.get("table", {})
    for ax, k in zip(axs.ravel(), panels):
        if k == "true":
            im = plot_slip(ax, r, "true", "True slip")
            continue
        e = tab.get(k, {}).get("slip_error")
        lab = CASE_LABEL[k] + (f" — slip error {100 * e:.0f}%" if e is not None else "")
        im = plot_slip(ax, r, k, lab)
    for ax in axs[:, 0]:
        ax.set_ylabel("depth (km)", fontsize=7)
    for ax in axs[-1]:
        ax.set_xlabel("along strike (km)", fontsize=8)
    cb = fig.colorbar(im, ax=axs, orientation="horizontal", fraction=0.03, pad=0.07, aspect=50)
    cb.set_label("slip (m)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def ang_axes(a, b):
    return np.degrees(np.arccos(np.abs(np.sum(a * b, axis=1)).clip(0, 1)))


def ang_dirs(a, b):
    return np.degrees(np.arccos(np.sum(a * b, axis=1).clip(-1, 1)))


def fig_fit(r, out):
    fig = plt.figure(figsize=(10, 7.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.82], hspace=0.32, wspace=0.35)
    p = r["data_insar_pos"]
    obs, pred = 1000 * r["data_insar_obs"], 1000 * r["pred_insar"]
    for k, (v, title, vmax, cmap) in enumerate(
        [
            (obs, "(a) InSAR observed", 0.4, LOS_CMAP),
            (pred, "(b) InSAR predicted", 0.4, LOS_CMAP),
            (obs - pred, "(c) InSAR residual", 0.012, RES_CMAP),
        ]
    ):
        ax = fig.add_subplot(gs[0, k])
        im = grid_image(ax, p, v, vmax, cmap)
        plot_trace(ax, r["pos"])
        map_axes(ax, title)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.1)
        cb.ax.tick_params(labelsize=6)
        cb.set_label("m", fontsize=7)
        if k == 2:
            rms = np.sqrt(np.mean((obs - pred) ** 2))
            ax.text(0.03, 0.03, f"rms {1000 * rms:.1f} mm", transform=ax.transAxes, fontsize=7)

    # GPS
    ax = fig.add_subplot(gs[0, 3])
    g = r["data_gps_pos"]
    uo, up = 1000 * r["data_gps_obs"], 1000 * r["pred_gps"]
    plot_trace(ax, r["pos"])
    ax.quiver(g[:, 0], g[:, 1], uo[:, 0], uo[:, 1], scale=4, width=0.012, color="0.55", label="observed")
    ax.quiver(g[:, 0], g[:, 1], up[:, 0], up[:, 1], scale=4, width=0.004, color="#d62728", label="predicted")
    map_axes(ax, "(d) GPS, horizontal")
    ax.legend(loc="lower left", fontsize=6.5)
    rms = np.sqrt(np.mean((uo - up) ** 2))
    ax.text(0.97, 0.03, f"rms {1000 * rms:.1f} mm", transform=ax.transAxes, fontsize=7, ha="right")

    # joints, observed vs predicted traces
    ax = fig.add_subplot(gs[1, 0:2])
    plot_trace(ax, r["pos"])
    strike_ticks(ax, r["data_joints_pos"], r["data_joints_obs"], "0.55", lw=3.2, L=1.3)
    strike_ticks(ax, r["data_joints_pos"], r["pred_joints"], "#d62728", lw=0.9, L=1.3)
    ax.set_xlim(-14, 14)
    ax.set_ylim(-24, 24)
    ax.set_aspect("equal")
    ax.set_title("(e) Joints: observed (grey), predicted (red)", fontsize=9, loc="left")
    ax.tick_params(labelsize=7)

    # angular residuals: inverted vs noise (true model)
    ax = fig.add_subplot(gs[1, 2:4])
    bins = np.arange(0, 32.5, 2.5)
    sets = [
        ("joints", ang_axes, "joints"),
        ("slickenlines", ang_dirs, "striations"),
        ("aftershocks", ang_dirs, "focal mechanisms"),
    ]
    colors = ["#2a7a2a", "#7a3fb0", "#c06000"]
    # filled bars, side by side within each bin
    w = (bins[1] - bins[0]) / (len(sets) + 1)
    for j, ((k, f, lab), col) in enumerate(zip(sets, colors)):
        res = f(r[f"pred_{k}"], r[f"data_{k}_obs"])
        # noise level: misfit of the true slip, through the same prediction
        noise = f(r[f"predtrue_{k}"], r[f"data_{k}_obs"])
        h, _ = np.histogram(res, bins=bins)
        ax.bar(bins[:-1] + (j + 0.5) * w + w / 2, h, width=w, color=col, edgecolor="none",
               label=f"{lab}: mean {np.mean(res):.1f}° (true slip: {np.mean(noise):.1f}°)")
    ax.set_xticks(bins[::2])
    ax.set_xlim(bins[0], bins[-1])
    ax.set_xlabel("angle between observed and predicted (deg)", fontsize=8)
    ax.set_ylabel("count", fontsize=8)
    ax.set_title("(f) Orientation residuals", fontsize=9, loc="left")
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_eps(sweep, out, eps_used=None):
    """Slip error and InSAR/joint misfits against the regularization weight."""
    cases = ["InSAR", "GPS", "InSAR+GPS", "Stress-derived", "All"]
    colors = {"InSAR": "#1f77b4", "GPS": "#555555", "InSAR+GPS": "#7a3fb0", "Stress-derived": "#2a7a2a", "All": "#d62728"}
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for c in cases:
        rows = sorted((float(k.split("|")[1]), v) for k, v in sweep.items() if k.split("|")[0] == c)
        if not rows:
            continue
        e = [x for x, _ in rows]
        axs[0].plot(e, [100 * v["slip_error"] for _, v in rows], "o-", color=colors[c], label=CASE_LABEL[c], lw=1.4, ms=4)
        axs[1].plot(e, [v["aftershocks"] for _, v in rows], "o-", color=colors[c], lw=1.4, ms=4)
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlabel(r"regularization $\varepsilon$", fontsize=8)
        ax.tick_params(labelsize=7)
        if eps_used:
            ax.axvline(eps_used, color="0.7", lw=0.8, ls="--")
    axs[0].set_yscale("log")
    axs[0].set_ylabel("slip error (%)", fontsize=8)
    axs[0].set_title("(a) Error on the recovered slip", fontsize=9, loc="left")
    axs[0].legend(fontsize=7)
    axs[1].set_ylabel("mean angle (deg)", fontsize=8)
    axs[1].set_title("(b) Misfit to the focal-mechanism slip vectors", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default=os.path.join(HERE, "results.npz"))
    ap.add_argument("-o", "--outdir", default=HERE)
    a = ap.parse_args()
    r, meta = load(a.results)
    os.makedirs(a.outdir, exist_ok=True)
    fig_setup(r, os.path.join(a.outdir, "synth_setup.png"))
    fig_slip(r, meta, os.path.join(a.outdir, "synth_slip.png"))
    fig_fit(r, os.path.join(a.outdir, "synth_fit.png"))
    sweep = os.path.join(HERE, "sweep_eps.json")
    if os.path.exists(sweep):
        fig_eps(json.load(open(sweep)), os.path.join(a.outdir, "synth_eps.png"), meta.get("eps"))
    print(f"figures written to {a.outdir}")


if __name__ == "__main__":
    main()
