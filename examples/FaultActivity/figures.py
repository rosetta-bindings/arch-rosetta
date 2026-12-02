#!/usr/bin/env python3
"""Figures of the fault-activity validation (HDR ch. 11, Validation).

  activity_coupling.pdf : Experiment 1, coupling error of Boolean and pairwise switching
  activity_recovery.pdf : Experiment 3, recovery of the active set vs noise and data density
  activity_friction.pdf : Experiment 4, friction reading on one fault, two faults, a kinked fault
  activity_setup.pdf    : the configurations C1, C2 and the kinked fault, in oblique 3D view
  activity_natural.pdf  : configuration C3, the intersecting faults of s1.ts, and tau_d/sigma_n on them
  activity_natural_slip.pdf : C3, slip recovered with one fault locked, corrected vs uncorrected
  coulomb_superposition.pdf : linearised friction on C3 -- solve-free approximations and the
                              frozen-direction law (HDR ch. 12)

Usage: ./figures.py [-o output_dir]
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED = "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "lines.linewidth": 2,
    "legend.frameon": False, "savefig.bbox": "tight",
})


def load(name):
    return json.load(open(os.path.join(HERE, name)))


def coupling(out):
    r = load("e1_coupling.json")["rows"]
    x = np.array([o["d_over_L"] for o in r])
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.loglog(x, [o["slip_boolean"] for o in r], "-o", color=BLUE, ms=5, label="Boolean")
    ax.loglog(x, [o["slip_pairwise"] for o in r], "-s", color=ORANGE, ms=5, label="pairwise")
    ax.set_xlabel("spacing $d/L$")
    ax.set_ylabel("relative slip error on fault 1")
    ax.text(x[-1], r[-1]["slip_boolean"] * 1.4, "Boolean", color=INK, ha="right")
    ax.text(x[-1], r[-1]["slip_pairwise"] * 1.6, "pairwise", color=INK, ha="right")
    ax.axvspan(x[0] * 0.9, 0.15, color="#f0efec", zorder=0, lw=0)
    ax.text(0.048, 1.2e-5, "pairwise\nworse\nthan Boolean", color=MUTED, fontsize=8)
    ax.legend(loc="upper right")
    fig.savefig(os.path.join(out, "activity_coupling.pdf"))
    plt.close(fig)


def recovery(out):
    e3 = load("e2_e3_network.json")["e3"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True)
    nz = [r["noise"] * 100 for r in e3["noise"]]
    a.plot(nz, [r["recovery_fixed_point"] for r in e3["noise"]], "-o", color=BLUE, ms=5, label="fixed point")
    a.plot(nz, [r["recovery_uncorrected"] for r in e3["noise"]], "--s", color=ORANGE, ms=5, label="uncorrected")
    a.set_xlabel("noise (% of rms datum)")
    a.set_ylabel("recovery rate of $\\mathcal{A}^\\star$")
    a.set_ylim(0, 1.05)
    a.legend(loc="lower left")
    a.set_title("(a) 159 points", loc="left", fontsize=9)
    sp = e3["sparse"]
    b.plot([s["n_points"] for s in sp], [s["recovery"] for s in sp], "-o", color=BLUE, ms=5)
    b.set_xscale("log")
    b.set_xlabel("number of observation points")
    b.set_title("(b) noise 5 %", loc="left", fontsize=9)
    fig.savefig(os.path.join(out, "activity_recovery.pdf"))
    plt.close(fig)


def friction(out):
    r = load("e4_friction.json")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.6))
    mu = [o["mu_true"] for o in r["a"]]
    a.plot([0, 0.5], [0, 0.5], color=MUTED, lw=1)
    a.plot(mu, [o["mu_read"] for o in r["a"]], "o", color=BLUE, ms=6)
    a.axvline(r["a"][0]["mu_inf"], color=MUTED, lw=1, ls=":")
    a.text(r["a"][0]["mu_inf"] - 0.01, 0.03, "$\\mu_\\infty$", color=MUTED, ha="right")
    a.set_xlabel("imposed $\\mu^\\star$")
    a.set_ylabel("read $\\mu_f$")
    a.set_title("(a) one fault", loc="left", fontsize=9)
    for dl, col, mk in ((0.2, ORANGE, "s"), (1.0, BLUE, "o")):
        rows = [x for x in r["b"] if x["d_over_L"] == dl]
        m2 = [x["faults"][1]["mu_true"] for x in rows]
        b.plot(m2, [x["faults"][0]["mu_read"] for x in rows], "-" + mk, color=col, ms=5, label=f"$d/L={dl:g}$")
    b.axhline(0.2, color=MUTED, lw=1)
    b.set_xlabel("$\\mu_2^\\star$ of the neighbour")
    b.set_ylabel("read $\\mu_1$ ($\\mu_1^\\star = 0.2$)")
    b.legend(loc="upper left")
    b.set_title("(b) two faults", loc="left", fontsize=9)
    k = [o["kink"] for o in r["c"]]
    c.plot(k, [o["mu_read"] for o in r["c"]], "-o", color=BLUE, ms=5)
    c.axhline(0.2, color=MUTED, lw=1)
    c.set_xlabel("kink angle (°)")
    c.set_ylabel("read $\\mu_f$ ($\\mu^\\star = 0.2$)")
    c.set_ylim(0, 0.3)
    c.set_title("(c) kinked fault", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "activity_friction.pdf"))
    plt.close(fig)


def setup(out):
    """Oblique 3D views of the fault configurations (meshes as built for arch)."""
    import sys
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    sys.path.insert(0, HERE)
    from common import mesh, obs_grid  # noqa: E402  (loads the arch binding)
    from e2_e3_network import FAULTS, TRUE_B  # noqa: E402
    from e4_friction import kinked, planar  # noqa: E402

    GREY = "#b9b8b3"

    def draw(ax, f, color, label=None, dz=0.9, at="center"):
        pos, idx, _, _ = mesh(f)
        P = np.array(pos).reshape(-1, 3) / 1e3
        T = np.array(idx).reshape(-1, 3)
        ax.add_collection3d(Poly3DCollection(P[T], facecolor=color, edgecolor=color, linewidth=0.3))
        if label:
            top = P[P[:, 2] > P[:, 2].max() - 1e-6]
            c = {"center": top.mean(axis=0), "north": top[np.argmax(top[:, 1])],
                 "south": top[np.argmin(top[:, 1])]}[at]
            ax.text(c[0], c[1], c[2] + dz, label, color=INK, fontsize=9, ha="center", fontweight="bold")

    def frame(ax, lim, title, elev=24, azim=-55):
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-10, 0)
        ax.set_box_aspect((2 * lim, 2 * lim, 10))
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("East (km)", labelpad=-4); ax.set_ylabel("North (km)", labelpad=-4)
        ax.set_zlabel("z (km)", labelpad=-6)
        ax.tick_params(pad=-2, labelsize=7)
        for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
            a_.set_major_locator(MaxNLocator(4))
            a_.pane.set_facecolor("#f6f5f2"); a_.pane.set_edgecolor("#e6e5e1")
            a_._axinfo["grid"]["color"] = "#e6e5e1"
        ax.set_title(title, loc="left", fontsize=9)
        ax.plot([-lim, lim, lim, -lim, -lim], [-lim, -lim, lim, lim, -lim], [0] * 5, color=MUTED, lw=0.6)

    fig = plt.figure(figsize=(7.0, 7.4))
    a = fig.add_axes([0.0, 0.60, 0.5, 0.40], projection="3d")
    frame(a, 8, "(a) C1, two parallel faults ($d/L = 0.2$)")
    draw(a, planar(0.0), BLUE, "1", at="north")
    draw(a, planar(2000.0), ORANGE, "2", at="north")

    c = fig.add_axes([0.5, 0.60, 0.5, 0.40], projection="3d")
    frame(c, 6, "(b) kinked fault ($30\\degree$)")
    k30 = kinked(30.0)["segments"]
    draw(c, k30[0], BLUE, None)
    draw(c, k30[1], ORANGE, None)

    b = fig.add_axes([0.0, 0.0, 1.0, 0.56], projection="3d")
    frame(b, 12, "(c) C2, a network of five faults", elev=38, azim=-62)
    where = {0: "south", 1: "center", 2: "center", 3: "south", 4: "center"}
    RAMP = {0.4: "#86b6ef", 0.7: "#2a78d6", 0.9: "#184f95"}     # blue ramp steps 250 / 450 / 600
    for k, f in enumerate(FAULTS):
        draw(b, f, RAMP[TRUE_B[k]] if k in TRUE_B else GREY, str(k), at=where[k])
    X = obs_grid(FAULTS) / 1e3
    sel = (np.abs(X[:, 0]) <= 12) & (np.abs(X[:, 1]) <= 12)
    b.scatter(X[sel, 0], X[sel, 1], X[sel, 2], s=3, color=INK, depthshade=False)
    b.legend(handles=[Patch(color=RAMP[0.9], label="active, $\\beta^\\star = 0.9$ (fault 2)"),
                      Patch(color=RAMP[0.7], label="active, $\\beta^\\star = 0.7$ (fault 0)"),
                      Patch(color=RAMP[0.4], label="active, $\\beta^\\star = 0.4$ (fault 1)"),
                      Patch(color=GREY, label="inactive (faults 3, 4)"),
                      plt.Line2D([], [], ls="", marker="o", ms=3, color=INK, label="stress observations, 5 km depth")],
             loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=8, ncol=2)
    fig.savefig(os.path.join(out, "activity_setup.pdf"))
    plt.close(fig)


def natural(out, ts="/Users/fmaerten/devs/data/s1.ts"):
    """C3: the two intersecting faults of s1.ts (attribute U dropped on load)."""
    import sys
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    sys.path.insert(0, HERE)
    from common import obs_grid, read_tsurf, tsurf_fault  # noqa: E402
    from e5_natural import STRESS, ratios  # noqa: E402

    surfs = read_tsurf(ts)
    F = [tsurf_fault(s_) for s_ in surfs]
    X = obs_grid(F, n=17, L=5000.0, z=-3500.0, clear=300.0) / 1e3
    BINS = np.arange(0.10, 0.56, 0.05)
    CMAP = ListedColormap(["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#104281",
                           "#0d366b", "#0a2a55"][:len(BINS) - 1])
    NORM = BoundaryNorm(BINS, CMAP.N, clip=True)

    def frame(ax, title):
        ax.set_xlim(-2, 3.2); ax.set_ylim(-2.4, 2.2); ax.set_zlim(-4.6, -2.2)
        ax.set_box_aspect((5.2, 4.6, 2.4))
        ax.view_init(elev=32, azim=58)
        ax.set_xlabel("East (km)", labelpad=-4); ax.set_ylabel("North (km)", labelpad=-4)
        ax.set_zlabel("")
        ax.tick_params(pad=-2, labelsize=7)
        for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
            a_.set_major_locator(MaxNLocator(4))
            a_.pane.set_facecolor("#f6f5f2"); a_.pane.set_edgecolor("#e6e5e1")
            a_._axinfo["grid"]["color"] = "#e6e5e1"
        ax.set_title(title, loc="left", fontsize=9)

    fig = plt.figure(figsize=(7.2, 3.2))
    a = fig.add_axes([0.02, 0.0, 0.46, 1.0], projection="3d")
    frame(a, "(a) FaultS1 and FaultS2 (s1.ts)")
    for s_, col in zip(surfs, (BLUE, ORANGE)):
        P, T = s_["P"] / 1e3, s_["T"]
        a.add_collection3d(Poly3DCollection(P[T], facecolor=col, edgecolor="white", linewidth=0.2))
    sel = (X[:, 0] > -2) & (X[:, 0] < 3.2) & (X[:, 1] > -2.4) & (X[:, 1] < 2.2)
    a.scatter(X[sel, 0], X[sel, 1], X[sel, 2], s=2, color=INK, depthshade=False)
    a.legend(handles=[Patch(color=BLUE, label="FaultS1, dip 40° W"), Patch(color=ORANGE, label="FaultS2, dip 76° SSE"),
                      plt.Line2D([], [], ls="", marker="o", ms=3, color=INK, label="observations, 3.5 km")],
             loc="upper left", bbox_to_anchor=(0.0, 0.97), fontsize=7, ncol=1)

    b = fig.add_axes([0.45, 0.0, 0.47, 1.0], projection="3d")
    frame(b, "(b) $\\tau_d/\\sigma_n$ of the remote stress")
    for s_ in surfs:
        f = tsurf_fault(s_)
        P, T = s_["P"] / 1e3, s_["T"]
        b.add_collection3d(Poly3DCollection(P[T], facecolor=CMAP(NORM(ratios(f))), edgecolor="white", linewidth=0.2))
    cax = fig.add_axes([0.955, 0.25, 0.014, 0.5])
    sm = plt.cm.ScalarMappable(norm=NORM, cmap=CMAP)
    cb = fig.colorbar(sm, cax=cax, ticks=BINS[::2])
    cb.ax.tick_params(labelsize=7)
    cb.set_label("$\\tau_d/\\sigma_n$ = $\\mu_\\infty$ locally", fontsize=8)
    fig.savefig(os.path.join(out, "activity_natural.pdf"))
    plt.close(fig)


def natural_slip(out, ts="/Users/fmaerten/devs/data/s1.ts"):
    """C3: slip recovered on the active fault(s), the other one locked, by the coupling-corrected
    fixed point (top) and by the uncorrected single-basis inversion (bottom); one colour bar."""
    import sys
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    sys.path.insert(0, HERE)
    from common import Net, read_tsurf, tsurf_fault  # noqa: E402
    from e5_natural import STRESS  # noqa: E402

    rec = {c["case"]: c for c in load("e5_natural.json")["recovery"]}
    surfs = read_tsurf(ts)
    F = [tsurf_fault(s_) for s_ in surfs]

    def mag(net, k):
        return np.linalg.norm(net.slip(k)[:, 1:], axis=1)          # shear slip, normal fixed

    full = Net(F, stress=STRESS).solve()
    b_full = [mag(full, k) for k in (0, 1)]
    b_alone = [mag(Net([F[k]], stress=STRESS).solve(), 0) for k in (0, 1)]

    def beta(case, which, k):
        return rec[case][which]["beta"].get(str(k))

    both_t = [0.8 * b_full[0], 0.3 * b_full[1]]
    panels = [
        ("(a) both active, $\\beta^\\star = (0.8, 0.3)$", both_t),
        ("(b) FaultS1 active, FaultS2 locked", [beta("S1 only", "fixed_point", 0) * b_alone[0], None]),
        ("(c) FaultS2 active, FaultS1 locked", [None, beta("S2 only", "fixed_point", 1) * b_alone[1]]),
        ("(d) frictionless full network, $\\beta = 1$", b_full),
        ("(e) as (b), uncorrected", [beta("S1 only", "uncorrected", 0) * b_full[0], None]),
        ("(f) as (c), uncorrected", [None, beta("S2 only", "uncorrected", 1) * b_full[1]]),
    ]
    vmax = max(float(v.max()) for _, bb in panels for v in bb if v is not None)
    BINS = np.arange(0.0, np.ceil(vmax / 0.25) * 0.25 + 1e-9, 0.25)
    RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
            "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
    CMAP = ListedColormap(RAMP[:len(BINS) - 1])
    NORM = BoundaryNorm(BINS, CMAP.N, clip=True)
    GREY = "#b9b8b3"
    # differences uncorrected - corrected, diverging blue <-> red, grey midpoint
    diffs = [None,
             [panels[4][1][0] - panels[1][1][0], None],
             [None, panels[5][1][1] - panels[2][1][1]]]
    dmax = max(float(np.abs(v).max()) for dd in diffs if dd for v in dd if v is not None)
    step = 0.05 if dmax <= 0.3 else 0.1
    top = np.ceil(dmax / step) * step
    DBINS = np.concatenate([-np.arange(top, step / 2, -step), [-step / 2, step / 2], np.arange(step, top + 1e-9, step)])
    nside = (len(DBINS) - 2) // 2
    blues = ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#cde2fb"][-nside:] if nside <= 5 else None
    reds = ["#f9d4d3", "#f2a3a2", "#e97170", "#e34948", "#b8302f"][:nside]
    DCMAP = ListedColormap(blues + ["#f0efec"] + reds)
    DNORM = BoundaryNorm(DBINS, DCMAP.N, clip=True)

    def view(ax, title):
        ax.set_xlim(-2, 3.2); ax.set_ylim(-2.4, 2.2); ax.set_zlim(-4.6, -2.2)
        ax.set_box_aspect((5.2, 4.6, 2.4))
        ax.view_init(elev=32, azim=58)
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
        for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
            a_.set_major_locator(MaxNLocator(4))
            a_.pane.set_facecolor("#f6f5f2"); a_.pane.set_edgecolor("#e6e5e1")
            a_._axinfo["grid"]["color"] = "#e6e5e1"
        ax.set_title(title, loc="left", fontsize=8, pad=-2)

    def paint(ax, values, cmap, norm):
        for k, s_ in enumerate(surfs):
            P, T = s_["P"] / 1e3, s_["T"]
            fc = GREY if values[k] is None else cmap(norm(values[k]))
            ax.add_collection3d(Poly3DCollection(P[T], facecolor=fc, edgecolor="white", linewidth=0.15))
        if any(v is None for v in values):
            k = [v is None for v in values].index(True)
            c = surfs[k]["P"].mean(axis=0) / 1e3
            ax.text(c[0], c[1], surfs[k]["P"][:, 2].max() / 1e3 + 0.3, "locked", color=INK, fontsize=7, ha="center")

    fig = plt.figure(figsize=(7.4, 7.6))
    W, H, RH = 0.30, 0.33, 0.325
    for i, (title, bb) in enumerate(panels):
        r_, c_ = divmod(i, 3)
        ax = fig.add_axes([0.005 + c_ * W, 0.665 - r_ * RH, W, H], projection="3d")
        view(ax, title)
        paint(ax, bb, CMAP, NORM)
    for c_, (title, dd) in enumerate(zip(["", "(g) (e) $-$ (b)", "(h) (f) $-$ (c)"], diffs)):
        if dd is None:
            continue
        ax = fig.add_axes([0.005 + c_ * W, 0.665 - 2 * RH, W, H], projection="3d")
        view(ax, title)
        paint(ax, dd, DCMAP, DNORM)
    cax = fig.add_axes([0.93, 0.40, 0.013, 0.52])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, ticks=BINS[::2])
    cb.ax.tick_params(labelsize=7)
    cb.set_label("shear slip (m), panels (a)–(f)", fontsize=8)
    dax = fig.add_axes([0.06, 0.09, 0.2, 0.014])
    db = fig.colorbar(plt.cm.ScalarMappable(norm=DNORM, cmap=DCMAP), cax=dax, orientation="horizontal",
                      ticks=np.round(np.arange(-top, top + 1e-9, 2 * step), 2))
    db.ax.tick_params(labelsize=7)
    db.set_label("slip difference (m), (g)–(h)\nuncorrected $-$ corrected", fontsize=8)
    fig.savefig(os.path.join(out, "activity_natural_slip.pdf"))
    plt.close(fig)
    return dict(vmax=vmax, s1_alone_max=float(b_alone[0].max()), s1_full_max=float(b_full[0].max()),
                s2_alone_max=float(b_alone[1].max()), s2_full_max=float(b_full[1].max()),
                s2_err=float(np.linalg.norm(beta("S2 only", "uncorrected", 1) * b_full[1] - 0.5 * b_alone[1])
                             / np.linalg.norm(0.5 * b_alone[1])),
                s1_err=float(np.linalg.norm(beta("S1 only", "uncorrected", 0) * b_full[0] - 0.6 * b_alone[0])
                             / np.linalg.norm(0.6 * b_alone[0])))


def coulomb_superposition(out):
    """Relative stress error at the observation points of C3 against the Coulomb solve, vs
    friction: normalised by the true (frictional) response (top) and by the frictionless one
    (bottom); solve-free approximations (left) and the frozen law (right)."""
    e7 = load("e7_linearised.json")["summary"]
    e8 = load("e8_frozen.json")["summary"]
    mus = [0.1, 0.2, 0.3, 0.4, 0.5]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.4), sharex=True)
    for row, (suf7, suf8, ylab) in enumerate(((("stress_median", "stress_p90"), ("median", "p90"),
                                               "error / true response"),
                                              (("stress_median_f", "stress_p90_f"), ("median_f", "p90_f"),
                                               "error / frictionless response"))):
        a, b = axs[row]
        for key, col, mk, lab in (("frictionless", MUTED, "^", "friction ignored"),
                                  ("beta_fault", BLUE, "o", "$\\beta$ per fault"),
                                  ("beta_element", ORANGE, "s", "$\\beta$ per element")):
            a.plot(mus, [e7[str(m)][key][suf7[0]] for m in mus], "-" + mk, color=col, ms=5, label=lab)
            a.plot(mus, [e7[str(m)][key][suf7[1]] for m in mus], ":", color=col, lw=1)
        for d, col, mk in (("10", BLUE, "o"), ("30", ORANGE, "s")):
            b.plot(mus, [e8[str(m)][f"dtheta_{d}"][suf8[0]] for m in mus], "-" + mk, color=col, ms=5,
                   label=f"frozen law, reference rotated {d}°")
            b.plot(mus, [e8[str(m)][f"dtheta_{d}"][suf8[1]] for m in mus], ":", color=col, lw=1)
        b.plot(mus, [e7[str(m)]["beta_fault"][suf7[0]] for m in mus], "--", color=MUTED, lw=1.2,
               label="$\\beta$ per fault, for comparison")
        for ax in (a, b):
            ax.set_yscale("log")
            ax.axhline(0.1, color=MUTED, lw=0.6, ls="--")
        a.set_ylabel(ylab)
        lo, hi = (1e-2, 1e3) if row == 0 else (1e-3, 2.0)
        a.set_ylim(lo, hi); b.set_ylim(lo, hi)
        b.set_yticklabels([])
        if row == 0:
            a.set_title("(a) solve-free approximations", loc="left", fontsize=9)
            b.set_title("(b) frozen state and direction", loc="left", fontsize=9)
            a.legend(loc="upper left", fontsize=7.5)
            b.legend(loc="upper left", fontsize=7.5)
            b.text(0.5, 1.6e-2, "rotated 0°: exact ($< 10^{-12}$)", ha="right", fontsize=8, color=INK)
        else:
            a.set_title("(c) as (a), normalised by the frictionless response", loc="left", fontsize=9)
            b.set_title("(d) as (b), same normalisation", loc="left", fontsize=9)
            a.set_xlabel("friction $\\mu$"); b.set_xlabel("friction $\\mu$")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "coulomb_superposition.pdf"))
    plt.close(fig)


def coulomb_iterated(out):
    """Convergence of the iterated frozen basis (e9_iterated.json): tensor error per pass."""
    rows = load("e9_iterated.json")
    pick = lambda il, mu, rho: next(r for r in rows if r["load"] == il and r["mu"] == mu and r["rho"] == rho)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    cols = {0.1: "#86b6ef", 0.2: "#3987e5", 0.3: "#1c5cab", 0.4: "#0d366b"}
    for mu in (0.1, 0.2, 0.3, 0.4):
        h = pick(0, mu, 0.1)["history"]
        a.plot([x["passno"] for x in h], [x["tensor_err"] for x in h], "-o", ms=3.5, color=cols[mu],
               label=f"$\\mu = {mu:g}$")
    a.set_yscale("log")
    a.set_xlabel("pass")
    a.set_ylabel("relative error of the remote tensor")
    a.set_title("(a) normal faulting, trust region 10 %", loc="left", fontsize=9)
    a.legend(loc="upper right", fontsize=8)
    for rho, col, mk, lab in ((None, ORANGE, "s", "no trust region"), (0.3, MUTED, "^", "trust region 30 %"),
                              (0.1, BLUE, "o", "trust region 10 %")):
        h = pick(2, 0.3, rho)["history"]
        b.plot([x["passno"] for x in h], [x["tensor_err"] for x in h], "-" + mk, ms=3.5, color=col, label=lab)
    b.set_xlabel("pass")
    b.set_title("(b) strike-slip, $\\mu = 0.3$", loc="left", fontsize=9)
    b.legend(loc="lower left", fontsize=8)
    b.text(9.5, 0.55, "spurious fixed point", color=INK, fontsize=8, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "coulomb_iterated.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", default=HERE)
    o = ap.parse_args().o
    coupling(o)
    recovery(o)
    friction(o)
    setup(o)
    natural(o)
    natural_slip(o)
    coulomb_superposition(o.replace("ch11", "ch12"))
    coulomb_iterated(o.replace("ch11", "ch12"))
    print("figures written to", o)
