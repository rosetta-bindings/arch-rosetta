#!/usr/bin/env python3
# ============================================================================
# Hector Mine: side-by-side comparison of this arch inversion with the
# published Poly3Dinv result, Maerten et al. (2005), BSSA 95(5), Fig. 5b
# (curviplanar model: northern Lavic Lake, NE branch, southern Lavic Lake -
# Bullion; the same three segments as hector3flt.in).
#
#   left : the published figure (maerten2005_fig5b.png, cropped from the paper)
#   right: strike slip on the faults, viewed from the SW like the paper (the NE
#          branch drawn above the main fault, dashed line at the junction), and
#          the descending InSAR residual (data - model - ramp)
#
# Usage: ./fig_compare.py [--smooth 1] [--ramp-iter 4] [-o hector_compare.png]
# ============================================================================

import argparse
import contextlib
import io
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import main as M  # noqa: E402

arch = M.arch

LOS = (-0.38, 0.07, -0.92)
STRIKE_AZ = 151.0  # deg: mean trace of the Lavic Lake fault, towards the SE
NE_OFFSET = 25.0  # km: the NE branch is drawn this far above the main fault

# Strike-slip palette of the paper (0 -> 6 m), discrete so the triangles keep
# flat, uniform colors.
SLIP_CMAP = ListedColormap(
    LinearSegmentedColormap.from_list(
        "p3d",
        ["#ffffff", "#f0a0e8", "#e020c0", "#7020b0", "#2040d0", "#2090e0",
         "#20a050", "#90d020", "#f8f000", "#f89000", "#e01010"],
    )(np.linspace(0, 1, 12))
)
SLIP_NORM = BoundaryNorm(np.linspace(0, 6, 13), SLIP_CMAP.N, clip=True)
RES_CMAP = ListedColormap(
    LinearSegmentedColormap.from_list("res", ["#1f4fd0", "#7fa8f0", "#ffffff", "#f08fb0", "#d01040"])(
        np.linspace(0, 1, 16)
    )
)
RES_NORM = BoundaryNorm(np.linspace(-0.2, 0.2, 17), RES_CMAP.N, clip=True)


def invert(smooth, ramp_iter):
    """Same pipeline as main.py; returns what the figure needs."""
    _, vertices, segments = M.parse_poly3d(os.path.join(HERE, "hector3flt.in"))
    with contextlib.redirect_stdout(io.StringIO()):
        model = arch.Model()
        model.setHalfSpace(True)
        model.setMaterial(0.25, 75000.0, 0.0)
        M.build_surfaces(model, vertices, segments)
        dics = M.add_constraints(segments, vertices, M.pinned_elements(segments, vertices))

    pos, u = M.read_insar(os.path.join(HERE, "dpqgrid.dat"), 0.001)
    ramp = [0.0, 0.0, 0.0]
    for it in range(ramp_iter + 1):
        offset = M.ramp_at(ramp, pos)
        insar = arch.SlipInsarData(pos, [u[k] - offset[k] for k in range(len(u))], arch.Vector3(*LOS))
        inversion = arch.SlipInversion(model)
        inversion.addData(insar, 1.0)
        inversion.setRegularization(smooth)
        inversion.setMaxIter(20000)
        inversion.setEps(1e-10)
        inversion.solve()
        predicted = M.predicted_los(model, pos, LOS)
        if it < ramp_iter:
            ramp = M.fit_ramp(pos, [None if p is None else u[k] - p for k, p in enumerate(predicted)])

    offset = M.ramp_at(ramp, pos)
    residual = np.array([np.nan if p is None else u[k] - p - offset[k] for k, p in enumerate(predicted)])
    assert dics
    # model units are km: convert displacements to m
    return segments, vertices, np.array(pos).reshape(-1, 3), 1000.0 * residual


def plot_slip(ax, segments, vertices):
    az = np.radians(STRIKE_AZ)
    s_hat = np.array([np.sin(az), np.cos(az)])  # along strike, towards the SE
    names = {s["name"]: s for s in segments}

    # junction of the three segments = the vertex they share at the surface
    traces = [
        {tuple(np.round(vertices[g][:2], 1)) for t in s["tris"] for g in t if abs(vertices[g][2]) < 0.5}
        for s in segments
    ]
    junction = np.array(sorted(set.intersection(*traces))[0])

    for name, dz in (("seg1", 0.0), ("seg3", 0.0), ("seg2", NE_OFFSET)):
        seg = names[name]
        xyz = np.array([vertices[g] for g in seg["order"]])
        s = (xyz[:, :2] - junction) @ s_hat
        z = xyz[:, 2] + dz
        tris = np.array([[seg["local"][g] for g in t] for t in seg["tris"]])
        # per-element strike slip (arch local axis 1), right lateral > 0, in m
        d = np.array(seg["surface"].displ(True, True)).reshape(-1, 3)
        slip = -1000.0 * d[:, 1]
        tri = Triangulation(s, z, tris)
        im = ax.tripcolor(tri, facecolors=slip, cmap=SLIP_CMAP, norm=SLIP_NORM, edgecolors="k", linewidth=0.25)
        print(f"  {name}: peak strike slip {slip.max():.2f} m")

    ax.plot([0, 0], [0, NE_OFFSET - 1.0], "k--", lw=0.8)
    ax.set_aspect("equal")
    ax.axis("off")
    x0 = ax.get_xlim()[0] - 2.0  # 20 km scale bar, as in the paper
    ax.plot([x0, x0], [-21, -1], "k", lw=1.2)
    ax.text(x0 - 1.0, -11, "20 km", rotation=90, ha="right", va="center", fontsize=8)
    ax.set_xlim(x0 - 4.0, None)
    ax.text(0.02, 0.98, "NW", transform=ax.transAxes, va="top", fontsize=8)
    ax.text(0.98, 0.98, "SE", transform=ax.transAxes, va="top", ha="right", fontsize=8)
    ax.text(0.02, 0.55, "NE branch", transform=ax.transAxes, fontsize=8, style="italic")
    return im


def plot_residual(ax, segments, vertices, pos, residual):
    from scipy.interpolate import NearestNDInterpolator
    from scipy.spatial import Delaunay

    # each (quadtree-decimated) data point colors its nearest-neighbor cell,
    # clipped to the footprint of the data
    ok = np.isfinite(residual)
    gx, gy = np.meshgrid(np.linspace(540, 602, 400), np.linspace(3785, 3852, 430))
    field = NearestNDInterpolator(pos[ok, :2], residual[ok])(gx, gy)
    inside = Delaunay(pos[ok, :2]).find_simplex(np.c_[gx.ravel(), gy.ravel()]) >= 0
    field[~inside.reshape(gx.shape)] = np.nan  # no data
    ax.set_facecolor("#c8c8c8")
    im = ax.pcolormesh(gx, gy, field, cmap=RES_CMAP, norm=RES_NORM, shading="auto", rasterized=True)

    for seg in segments:  # surface traces
        pts = sorted(
            {tuple(vertices[g][:2]) for t in seg["tris"] for g in t if abs(vertices[g][2]) < 0.5},
            key=lambda p: -p[1],
        )
        p = np.array(pts)
        ax.plot(p[:, 0], p[:, 1], "k", lw=1.2)

    ax.set_xlim(540, 602)
    ax.set_ylim(3785, 3852)
    ax.set_aspect("equal")
    ax.set_xticks([550, 600])
    ax.set_yticks([3800, 3850])
    ax.tick_params(labelsize=8)
    rms = np.sqrt(np.nanmean(residual**2))
    ax.text(0.03, 0.03, f"rms {100 * rms:.1f} cm", transform=ax.transAxes, fontsize=8)
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smooth", type=float, default=1.0)
    p.add_argument("--ramp-iter", type=int, default=4)
    p.add_argument("-o", "--output", default=os.path.join(HERE, "hector_compare.png"))
    a = p.parse_args()

    segments, vertices, pos, residual = invert(a.smooth, a.ramp_iter)

    fig = plt.figure(figsize=(9.0, 8.6))
    left = fig.add_axes([0.01, 0.02, 0.40, 0.94])
    left.imshow(plt.imread(os.path.join(HERE, "maerten2005_fig5b.png")))
    left.axis("off")
    left.set_title("(a) Maerten et al. (2005), Fig. 5b — Poly3Dinv\nasc. + desc. InSAR and GPS", fontsize=9)

    ax1 = fig.add_axes([0.47, 0.50, 0.50, 0.44])
    im1 = plot_slip(ax1, segments, vertices)
    ax1.set_title(f"(b) This study — desc. InSAR only, ε = {a.smooth:g}", fontsize=9)
    cax1 = fig.add_axes([0.58, 0.50, 0.28, 0.015])
    cb = fig.colorbar(im1, cax=cax1, orientation="horizontal", ticks=[0, 2, 4, 6])
    cb.set_label("Strike-slip (m)", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    ax2 = fig.add_axes([0.54, 0.06, 0.38, 0.36])
    im2 = plot_residual(ax2, segments, vertices, pos, residual)
    ax2.set_title("(c) Descending InSAR residual", fontsize=9)
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.04, pad=0.02, ticks=[-0.2, -0.1, 0, 0.1, 0.2])
    cb2.set_label("Residual (m)", fontsize=8)
    cb2.ax.tick_params(labelsize=7)

    fig.savefig(a.output, dpi=300)
    print(f"figure written to {a.output}")


if __name__ == "__main__":
    main()
