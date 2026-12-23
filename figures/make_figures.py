"""Draw the figures of the paper at their printed width, so that a font size here is the size on paper.

The curves are read from plotted_data.json, which holds the lines shown in the published figures. Fig. D4 compares individual
simulated events. Its data are not included, so that figure is skipped.

Run:  python figures/make_figures.py      (writes PDFs to figures/output)
"""

import json
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Ellipse, Circle, FancyArrowPatch, FancyBboxPatch, Patch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("FIG_OUT", os.path.join(HERE, "output"))
D = json.load(open(os.path.join(HERE, "plotted_data.json")))
NAVY = "#172A45"
BLUE = "#2F5F9E"
ORANGE = "#B8540F"
RED = "#B3301F"
GREY = "#4F5966"
GREEN = "#1F7A48"
LG = "#8A929C"
PURPLE = "#6B3FA0"
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "legend.handlelength": 1.9,
        "legend.borderaxespad": 0.2,
    }
)
COL, FULL = 3.375, 7.0
FIGS = {}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    FIGS[name] = fig


def canvas(w, h):
    """Axes in inches: (0,0) bottom left, (w,h) top right."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def arrow(ax, p0, p1, col=GREY, st="<|-|>", lw=1.0, ms=8, z=6, **k):
    ax.add_patch(
        FancyArrowPatch(p0, p1, arrowstyle=st, mutation_scale=ms, color=col, lw=lw, zorder=z, shrinkA=0, shrinkB=0, **k)
    )


def charge(ax, x, y, sign=1, r=0.075, fs=9, image=False, z=7):
    col = RED if sign > 0 else BLUE
    ax.add_patch(Circle((x, y), r, fc="white" if image else col, ec=col, ls="--" if image else "-", lw=1.0, zorder=z))
    ax.plot([x - 0.55 * r, x + 0.55 * r], [y, y], color=col if image else "white", lw=1.1, zorder=z + 1)
    if sign > 0:
        ax.plot([x, x], [y - 0.55 * r, y + 0.55 * r], color=col if image else "white", lw=1.1, zorder=z + 1)


def T(ax, x, y, s, col="black", ha="center", va="center", fs=9, **k):
    return ax.text(x, y, s, color=col, ha=ha, va=va, fontsize=fs, zorder=10, **k)


# ------------------------------------------------------------------ Fig. 1
def fig01():
    w, h = COL, 2.06
    fig, ax = canvas(w, h)
    x0, x1, yb, yt = 0.38, 3.36, 0.25, 1.38
    ax.add_patch(Rectangle((x0, yb), x1 - x0, yt - yb, fc="#E3DFD6"))
    ax.add_patch(Rectangle((x0, yt), x1 - x0, 0.10, fc="#BFCBDB"))
    P = 0.58
    gx = x0 + 0.33 + P * np.arange(5)
    for g in gx:
        ax.add_patch(Rectangle((g - 0.17, yt + 0.10), 0.34, 0.10, fc=NAVY))
        ax.add_patch(Circle((g, yt + 0.05), 0.036, fc=GREEN, zorder=5))
    gam = 1.00
    arrow(ax, (gam, h - 0.02), (gam, 0.90), ORANGE, "-|>", 1.7, 11)
    T(ax, gam - 0.07, h - 0.10, r"$\gamma$ ray", ORANGE, "right")
    arrow(ax, (gam, 0.90), (0.62, 0.19), ORANGE, "-|>", 1.2, 10, ls="--")
    T(ax, 0.85, 0.37, r"scattered $\gamma$", ORANGE, "left")
    tx = np.array([gam, 1.20, 1.44, 1.64, 1.86])
    ty = np.array([0.90, 0.80, 0.76, 0.67, 0.62])
    ax.plot(tx, ty, color=ORANGE, lw=1.8, zorder=4)
    T(ax, 1.93, 0.58, "fast electron leaves\nelectron–hole pairs", ORANGE, "left")
    ends = {
        1: [0.80, 1.16, 1.42, 1.72, 2.05, 1.98],
        -1: [0.90, 1.08, 1.52, 1.62, 1.80, 2.16],
    }  # illustrative end points
    for k in range(6):
        a = np.interp(k / 5, np.linspace(0, 1, 5), tx)
        b = np.interp(k / 5, np.linspace(0, 1, 5), ty)
        for sg, col in ((1, RED), (-1, BLUE)):
            e = ends[sg][k]
            arrow(ax, (a, b), (e, yt), col, "-|>", 0.7, 5, 3, alpha=0.8)
            ax.add_patch(Circle((e, yt + 0.02), 0.032, fc=col, zorder=6))
    T(ax, 2.27, 1.12, "electrons (blue),\nholes (red)", NAVY, "left")
    T(ax, x1 - 0.06, 0.34, "silicon", GREY, "right")
    arrow(ax, (0.27, yb), (0.27, yt))
    T(ax, 0.13, (yb + yt) / 2, "$L$ = 0.35 mm", GREY, "center", rotation=90)
    arrow(ax, (x0, 0.10), (x1, 0.10))
    ax.text(
        (x0 + x1) / 2,
        0.10,
        "die 10 mm wide",
        color=GREY,
        ha="center",
        va="center",
        fontsize=9,
        zorder=10,
        bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none"),
    )
    yp = yt + 0.30
    arrow(ax, (gx[3], yp), (gx[4], yp))
    for g in gx[3:5]:
        ax.plot([g, g], [yt + 0.21, yp + 0.05], color=GREY, lw=0.7)
    T(ax, (gx[3] + gx[4]) / 2, yp + 0.15, "pitch 100 nm", GREY)
    ax.add_patch(Rectangle((gx[2] - 0.25, yt - 0.06), 0.50, 0.32, fill=False, ec=RED, lw=1.3, zorder=8))
    T(ax, gx[2], yt + 0.38, "Fig. 2", RED)
    save(fig, "fig01_chip_overview")


# ------------------------------------------------------------------ Fig. 2
def fig02():
    w, h = FULL, 3.30
    fig, ax = canvas(w, h)

    def section(X, name, eq, dev):
        W = 2.42
        T(ax, X, h - 0.10, name, "black", "left", weight="bold", fs=9.5)
        T(ax, X + W / 2, h - 0.36, eq, NAVY, fs=11)
        g0, g1 = 2.10, 2.32
        ax.add_patch(Rectangle((X, g0), W, g1 - g0, fc=NAVY))
        T(ax, X + W / 2, (g0 + g1) / 2, "metal gate ($z=0$)", "white")
        xd, xq = X + 0.72, X + 1.78
        if dev == "MOS":
            yi = 1.50
            ax.add_patch(Rectangle((X, yi), W, g0 - yi, fc="#BFCBDB"))
            ax.add_patch(Rectangle((X, 0), W, yi, fc="#E3DFD6"))
            ax.plot([X, X + W], [yi, yi], color=NAVY, lw=0.9)
            T(ax, X + 1.22, 1.96, "SiO$_2$", NAVY)
            T(ax, X + W - 0.07, 0.12, "Si", GREY, "right")
            yd = yi - 0.13
            yq = yi
            arrow(ax, (X + 0.13, g0), (X + 0.13, yd))
            T(ax, X + 0.18, 1.80, "$z_d$ =\n9.5 nm", GREY, "left")
            arrow(ax, (xq + 0.22, g0), (xq + 0.22, yi))
            T(ax, xq + 0.26, 1.80, "$z_t$ =\n8 nm", GREY, "left")
            arrow(ax, (xd, yd), (xd, yd + 0.50), RED, "-|>", 1.5, 10)
            T(ax, xd + 0.06, yd + 0.40, "$E_z$", RED, "left", fs=10)
            half = 0.26
            dw = "dot 20 nm"
            rng = "75–400 nm"
        else:
            yo = 1.94
            ax.add_patch(Rectangle((X, yo), W, g0 - yo, fc="#BFCBDB"))
            ax.add_patch(Rectangle((X, 0), W, yo, fc="#EFE8D6"))
            yd = yq = 1.37
            ax.add_patch(Rectangle((X, yd - 0.11), W, 0.22, fc="#C4DEC8"))
            T(ax, X + W / 2, 2.02, "oxide, 10 nm", NAVY)
            T(ax, X + 1.24, 1.72, "SiGe", GREY)
            T(ax, X + W - 0.05, yd, "Si well", GREEN, "right")
            arrow(ax, (X + 0.13, g0), (X + 0.13, yd))
            T(ax, X + 0.18, 1.70, "$z_d=z_t$\n= 53 nm", GREY, "left")
            arrow(ax, (xd, yd), (xd - 0.50, yd), RED, "-|>", 1.5, 10)
            T(ax, X + 0.30, yd - 0.22, "$E_x$", RED, fs=10)
            half = 0.32
            dw = "dot 56 nm"
            rng = "0.4–1.3 µm"
        ax.add_patch(Ellipse((xd, yd), 2 * half, 0.16, fc=GREEN, zorder=5))
        charge(ax, xq, yq)
        charge(ax, xq, 2.60, -1, image=True)
        T(ax, xq - 0.13, 2.60, "image $-q$", BLUE, "right")
        ax.plot([xq, xq], [yq, 2.52], color=GREY, ls=":", lw=0.9, zorder=6)
        ye = yd - 0.25 if dev == "MOS" else yd - 0.27
        for s in (-1, 1):
            ax.plot([xd + s * half] * 2, [yd - 0.02, ye - 0.04], color=GREEN, lw=0.7)
        arrow(ax, (xd - half, ye), (xd + half, ye), GREEN, ms=6)
        T(ax, xd + 0.02, ye - 0.14, dw, GREEN)
        T(ax, xq + 0.02, yq - 0.24, "charge $q$", RED)
        yr = 0.58
        for x in (xd, xq):
            ax.plot([x, x], [yr - 0.05, (ye - 0.23) if x == xd else yq - 0.34], color=GREY, ls=":", lw=0.9)
        arrow(ax, (xd, yr), (xq, yr))
        T(ax, (xd + xq) / 2, yr - 0.15, "lateral distance $r$", GREY)
        T(ax, (xd + xq) / 2, yr - 0.32, "(damage range " + rng + ")", GREY)

    section(0.0, "(a) Si MOS, side view", r"$\delta f=a_z\,E_z$", "MOS")
    section(2.52, "(b) Si/SiGe, side view", r"$\delta f=a_x\,E_x$", "SiGe")
    X = 5.06
    W = w - X
    T(ax, X, h - 0.10, "(c) Si/SiGe, top view", "black", "left", weight="bold", fs=9.5)
    for x, y in ((X + 0.08, 2.30), (X + 1.06, 2.30), (X + 0.08, 0.78), (X + 1.06, 0.78)):
        ax.add_patch(Rectangle((x, y), 0.80, 0.42, fc="#B4BAC2", ec=LG, lw=0.6))
    for x, y in ((X + 0.48, 2.51), (X + 1.46, 0.99)):
        T(ax, x, y, "magnet")
    xd, yd = X + 0.84, 1.80
    ax.add_patch(Ellipse((xd, yd), 0.32, 0.32, fc=GREEN, zorder=4))
    charge(ax, X + 1.66, yd + 0.24)
    ax.plot([xd, X + 1.66], [yd, yd + 0.24], color=GREY, ls=":", lw=1.0, zorder=5)
    ax.plot([xd, X + 1.62], [yd, yd], color=GREY, ls=":", lw=0.8, zorder=5)
    T(ax, X + 1.28, yd + 0.24, "$r$", GREY, fs=10)
    T(ax, X + 1.52, yd + 0.08, r"$\varphi$", GREY, fs=10)
    arrow(ax, (xd, yd), (xd + 0.36, yd), RED, "-|>", 1.5, 9)
    T(ax, X + 1.10, yd - 0.14, r"$\delta x$", RED, "left", fs=10)
    arrow(ax, (X + 0.06, yd), (X + 0.50, yd), NAVY, "-|>", 1.6, 10)
    T(ax, X + 0.24, yd + 0.17, r"$\mathbf{B}_0$", NAVY, fs=10)
    for s in (-1, 1):
        ax.plot([xd + 0.16 * s] * 2, [yd + 0.02, yd + 0.30], color=GREEN, lw=0.7)
    arrow(ax, (xd - 0.16, yd + 0.27), (xd + 0.16, yd + 0.27), GREEN, ms=5)
    T(ax, xd, yd + 0.39, "56 nm", GREEN)
    arrow(ax, (X + 0.10, 1.42), (X + 1.74, 1.42), ORANGE, "-|>", 1.3, 9)
    T(ax, X + 1.84, 1.42, "$x$", ORANGE, fs=10)
    T(ax, X + 0.92, 1.30, r"$G=\partial B_\parallel/\partial x$ = 0.05 mT/nm", ORANGE)
    T(ax, X + W / 2, 0.52, r"$\delta x=-eE_x/m^{*}\omega_0^2$", NAVY, fs=10.5)
    T(ax, X + W / 2, 0.20, r"$\delta f=(g\mu_B/h)\,G\,\delta x$", NAVY, fs=10.5)
    save(fig, "fig02_geometry")


# ------------------------------------------------------------------ data figures
def logfmt(ax, x=True, y=True):
    for a, on in ((ax.xaxis, x), (ax.yaxis, y)):
        if on:
            a.set_minor_formatter(matplotlib.ticker.NullFormatter())


def fig03():
    d = D["fig03"]
    fig, ax = plt.subplots(figsize=(COL, 3.0), layout="constrained")
    ax.axvspan(1e-2, 0.3, color="#E6E8EB", lw=0)
    for k, c, n in (("MOS", BLUE, "Si MOS"), ("SiGe", ORANGE, "Si/SiGe")):
        ax.loglog(*d[k], color=c, lw=1.8)
        ax.loglog(*d[k + "_pl"], color=c, lw=1.2, ls="--")
    T(ax, 2e-5, 8.5, "Si MOS", BLUE)
    T(ax, 2e-5, 0.75, "Si/SiGe", ORANGE)
    T(ax, 0.055, 0.2, "near-dot\nphysics", GREY, fs=8.5)
    ax.legend(
        handles=[
            Line2D([], [], color="black", lw=1.8, label="exact field"),
            Line2D([], [], color="black", lw=1.2, ls="--", label="far-field power law"),
        ],
        loc="upper left",
    )
    ax.set_xlim(1e-6, 0.3)
    ax.set_ylim(*d["ylim"])
    ax.set_xticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    ax.set_xlabel(r"infidelity budget $\mathcal{I}_*$ (1 µs idle)")
    ax.set_ylabel(r"threshold dose $D_{1\%}$ (µrad)")
    r = ax.twinx()
    r.spines["right"].set_visible(True)
    r.set_yscale("log")
    r.set_ylim(*d["ylim_r"])
    r.set_ylabel("time at ground level (min)")
    logfmt(ax)
    logfmt(r)
    save(fig, "fig03_Dx_vs_budget")


def fig04():
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 3.0), layout="constrained", sharey=True)
    for ax, dev, n, u in ((axs[0], "MOS", "(a) Si MOS", "hours"), (axs[1], "SiGe", "(b) Si/SiGe", "minutes")):
        d = D["fig04"][dev]
        for k, c, ls in (("mean", "black", "-"), ("0.1%", ORANGE, "-"), ("1%", GREEN, "-"), ("10%", BLUE, "-")):
            if k + "_band" in d:
                ax.fill(*d[k + "_band"], color=c, alpha=0.22, lw=0)
            ax.plot(*d[k], color=c, lw=1.6)
            if k + "_dot" in d:
                ax.plot(*d[k + "_dot"], color=c, lw=1.4, ls=(0, (1, 1.5)))
        for v in (1e-3, 1e-4):
            ax.axhline(v, color=GREY, lw=0.7, ls="--", zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*d["xlim"])
        ax.set_ylim(1e-8, 1)
        ax.set_title(n, weight="bold")
        ax.set_xlabel(f"time since calibration at ground level ({u})")
        logfmt(ax)
        ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
    axs[0].set_ylabel("infidelity per 1 µs idle")
    H = [
        Line2D([], [], color=c, lw=1.6, label=l)
        for c, l in ((ORANGE, "worst 0.1%"), (GREEN, "worst 1%"), (BLUE, "worst 10%"), ("black", "mean"))
    ]
    fig.legend(
        handles=H
        + [
            Patch(color=LG, alpha=0.4, label="range over energies"),
            Line2D([], [], color=GREY, lw=1.4, ls=(0, (1, 1.5)), label="closed form"),
        ],
        loc="outside lower center",
        ncols=6,
        columnspacing=1.3,
    )
    save(fig, "fig04_single_qubit_distribution")


S2 = np.sqrt(2)


def patch(ax, d=5, s1=17, s2=11):
    k = (np.arange(d) - (d - 1) / 2) * S2
    X, Y = np.meshgrid(k, k)
    km = (np.arange(d - 1) - (d - 2) / 2) * S2
    MX, MY = np.meshgrid(km, km)
    e = (d - 1) / 2 * S2 + S2 / 2
    a, b = km[::2], km[1::2]
    bx = np.concatenate([a, b, np.full(len(b), -e), np.full(len(a), e)])
    by = np.concatenate([np.full(len(a), e), np.full(len(b), -e), a, b])
    ax.scatter(np.r_[MX.ravel(), bx], np.r_[MY.ravel(), by], s=s2, marker="s", color=LG, zorder=3, lw=0)
    ax.scatter(X, Y, s=s1, color=GREEN, zorder=4, lw=0)
    return X.ravel(), Y.ravel()


def fig05():
    w = 3.36
    hh = 2.45
    fig = plt.figure(figsize=(w, hh))
    axs = [fig.add_axes([0.0, 0.15, 0.5, 0.74]), fig.add_axes([0.5, 0.15, 0.5, 0.74])]
    for ax in axs:
        ax.axis("off")
        ax.set_aspect("equal")
        ax.set_xlim(-4.6, 4.7)
        ax.set_ylim(-5.0, 5.0)
    ax = axs[0]
    patch(ax)
    ax.set_title("distance-$d$ patch ($d=5$)", loc="center", pad=3)
    arrow(ax, (-2 * S2, -4.05), (-S2, -4.05))
    T(ax, -0.75 * S2, -4.05, r"$\ell=\sqrt{2}\,\ell_q$ = 141 nm", GREY, "left", fs=8.5)
    arrow(ax, (-2 * S2, 2 * S2), (-1.5 * S2, 2.5 * S2), ms=6)
    T(ax, -1.3 * S2, 4.3, r"pitch $\ell_q$ = 100 nm", GREY, "center", fs=8.5)
    ax = axs[1]
    patch(ax)
    ax.set_title("correctable errors", loc="center", pad=3)
    for i, j in ((0, 0), (1, 1)):
        ax.scatter([i * S2], [j * S2], s=70, fc="none", ec=RED, lw=1.6, zorder=6)
    T(ax, 0, -4.6, r"2 errors $\leq t(5)=2$", NAVY)
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=GREEN, ms=5, label="data qubit"),
            Line2D([], [], marker="s", ls="", color=LG, ms=4.5, label="measure qubit"),
        ],
        loc="lower center",
        ncols=2,
        handletextpad=0.2,
    )
    save(fig, "fig05a_patch_layout")
    fig = plt.figure(figsize=(w, hh))
    R0 = 1.81
    rs = np.random.default_rng(1)
    dx = rs.uniform(-4.2, 4.2, 3)
    dy = rs.uniform(-4.2, 4.2, 3)
    sg = rs.choice([-1, 1], 3)
    for i, (cx, cy, t, xl, yl, box) in enumerate(
        (
            (0.6, 0.3, "charges near the patch", (-5.3, 6.4), (-5.3, 6.4), [0.0, 0.15, 0.46, 0.74]),
            (6.6, 3.4, "same charges, displaced", (-4.2, 12.8), (-6.6, 10.4), [0.46, 0.15, 0.54, 0.74]),
        )
    ):
        ax = fig.add_axes(box)
        ax.axis("off")
        ax.set_aspect("equal")
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        fig.text(box[0] + box[2] / 2, 0.955, t, ha="center", va="center", fontsize=9)
        X, Y = patch(ax, s1=14 if i == 0 else 9, s2=9 if i == 0 else 6)
        px, py = cx + dx, cy + dy
        for x, y, q in zip(px, py, sg):
            ax.add_patch(Circle((x, y), R0, fc="#E9A15B", ec=ORANGE, alpha=0.33, lw=0.8, zorder=1))
            ax.add_patch(Circle((x, y), 0.24, fc=RED if q > 0 else BLUE, zorder=7))
        bad = [(a, b) for a, b in zip(X, Y) if np.min(np.hypot(px - a, py - b)) < R0]
        k = len(bad)
        ax.scatter(*np.array(bad).T, s=52 if i == 0 else 34, fc="none", ec=RED, lw=1.4, zorder=6)
        if i:
            arrow(ax, (0, 0), (cx, cy), NAVY, "-|>", 1.3, 9)
        fig.text(
            box[0] + box[2] / 2,
            0.13,
            (f"$k={k}>t=2$:\ncorrelated error event" if k > 2 else f"$k={k}\\leq t=2$:\ncorrectable"),
            color=RED if k > 2 else NAVY,
            ha="center",
            va="top",
            fontsize=9,
        )
    save(fig, "fig05b_patch_near_zones")


def fig06():
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 3.05), layout="constrained", sharey=True)
    for ax, dev, n in ((axs[0], "MOS", "(a) Si MOS"), (axs[1], "SiGe", "(b) Si/SiGe")):
        d = D["fig06"][dev]
        for v, l in ((1 / 60, "1 min"), (1, "1 h"), (24, "1 day")):
            ax.axhline(v, color="#C9CED5", lw=0.8, zorder=0)
            ax.text(1.01, v, l, transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=GREY)
        for k, c, ls, lw in (
            ("single", GREY, (0, (1, 1.5)), 1.5),
            ("idle", "black", "-", 1.8),
            ("cz", RED, (0, (5, 2)), 1.6),
            ("drive", PURPLE, (0, (6, 2, 1.2, 2)), 1.6),
        ):
            if k in d:
                ax.loglog(*d[k], color=c, ls=ls, lw=lw)
        ax.set_xlim(1e-5, 1e-1)
        ax.set_ylim(3e-3, 100)
        ax.set_title(n, weight="bold")
        ax.set_xlabel(r"level $\mathcal{I}_c$")
        logfmt(ax)
    axs[0].set_ylabel("time until 1% of $d=25$\npatches had an event (h)")
    fig.legend(
        handles=[
            Line2D([], [], color="black", lw=1.8, label="idle (Stark)"),
            Line2D([], [], color=RED, lw=1.6, ls=(0, (5, 2)), label="idle + tilted CZ"),
            Line2D([], [], color=PURPLE, lw=1.6, ls=(0, (6, 2, 1.2, 2)), label=r"driven $\pi$ gate, 10 MHz"),
            Line2D([], [], color=GREY, lw=1.5, ls=(0, (1, 1.5)), label="1% of single qubits"),
        ],
        loc="outside lower center",
        ncols=4,
        columnspacing=1.5,
    )
    save(fig, "fig06_patch_vs_level")


def figA1():
    d = D["figA1"]
    fig, ax = plt.subplots(figsize=(COL, 3.2), layout="constrained")
    ax.loglog(*d["MOS"], color=BLUE, lw=1.8)
    ax.loglog(*d["MOS_si"], color=BLUE, lw=1.4, ls=(0, (1, 1.5)))
    ax.loglog(*d["MOS_ff"], color=BLUE, lw=1.2, ls="--")
    ax.loglog(*d["SiGe"], color=ORANGE, lw=1.8)
    ax.loglog(*d["SiGe_ff"], color=ORANGE, lw=1.2, ls="--")
    T(ax, 1.4e2, 1.6e7, "Si/SiGe, $|E_x|$", ORANGE, "left")
    T(ax, 1.75, 1.2e2, "Si MOS,\n$|E_z|$", BLUE, "left")
    ax.legend(
        handles=[
            Line2D([], [], color="black", lw=1.8, label="exact, layered stack"),
            Line2D([], [], color="black", lw=1.2, ls="--", label="far field"),
            Line2D([], [], color=BLUE, lw=1.4, ls=(0, (1, 1.5)), label="silicon everywhere (Si MOS)"),
        ],
        loc="lower left",
    )
    ax.set_ylim(1e-5, 1e8)
    ax.set_xlim(1.5, 7e3)
    ax.set_yticks([1e-4, 1e-2, 1, 1e2, 1e4, 1e6, 1e8])
    ax.set_xlabel("lateral distance $r$ of the charge (nm)")
    ax.set_ylabel("field at the dot per charge (V/m)")
    logfmt(ax)
    save(fig, "figA1_field_gate_stack")


def figA2():
    w, h = COL, 4.35
    fig, ax = canvas(w, h)
    T(ax, 0.02, h - 0.10, "(a) top view", "black", "left", weight="bold")
    for x, y in ((0.05, 3.62), (2.05, 3.62), (0.05, 2.42), (2.05, 2.42)):
        ax.add_patch(Rectangle((x, y), 1.27, 0.46, fc="#B4BAC2", ec=LG, lw=0.6))
    T(ax, 0.685, 3.85, "micromagnet")
    T(ax, 2.685, 2.65, "micromagnet")
    yd = 3.25
    arrow(ax, (0.05, yd), (0.62, yd), NAVY, "-|>", 1.6, 10)
    T(ax, 0.30, yd + 0.17, r"$\mathbf{B}_0$", NAVY, fs=10)
    charge(ax, 0.95, yd)
    arrow(ax, (1.05, yd), (1.42, yd), RED, "-|>", 1.4, 9)
    T(ax, 1.22, yd + 0.17, "$E_x$", RED, fs=10)
    ax.add_patch(Ellipse((1.68, yd), 0.34, 0.22, fc=GREEN))
    T(ax, 1.68, yd - 0.22, "dot", GREEN)
    arrow(ax, (2.05, yd), (3.10, yd), ORANGE, "-|>", 1.4, 10)
    T(ax, 3.22, yd, "$x$", ORANGE, fs=10)
    T(ax, 2.58, yd + 0.19, r"gradient $\partial B_\parallel/\partial x$", ORANGE)
    T(ax, 0.02, 2.20, "(b) confinement along $x$", "black", "left", weight="bold")
    b = fig.add_axes([0.03, 0.055, 0.94, 0.40])
    b.set_xlim(-2.6, 2.6)
    b.set_ylim(-0.55, 3.9)
    b.set_xticks([])
    b.set_yticks([])
    b.set_xlabel("$x$", labelpad=2)
    x = np.linspace(-2.6, 2.6, 400)
    s = -0.62
    g = lambda x, c: 1.5 * np.exp(-(((x - c) / 0.42) ** 2) / 1.0)
    b.plot(x, 0.72 * x**2, color=NAVY, lw=1.6)
    b.plot(x, 0.72 * (x - s) ** 2 - 0.72 * s**2, color=RED, lw=1.5, ls="--")
    b.fill_between(x, 0, g(x, 0), color=GREEN, alpha=0.25, lw=0)
    b.plot(x, g(x, 0), color=GREEN, lw=1.4)
    b.plot(x, g(x, s), color=GREEN, lw=1.3, ls="--")
    arrow(b, (0, 1.66), (s, 1.66), ORANGE, "-|>", 1.4, 9)
    T(b, -0.30, 1.98, r"$\delta x=-eE_x/m^{*}\omega_0^2$", ORANGE, fs=9.5)
    T(b, -0.30, 2.95, r"$\delta f=\frac{g\mu_B}{h}\,\frac{\partial B_\parallel}{\partial x}\,\delta x$", ORANGE, fs=11)
    b.legend(
        handles=[
            Line2D([], [], color=NAVY, lw=1.6, label="no field"),
            Line2D([], [], color=RED, lw=1.5, ls="--", label="with $E_x$"),
        ],
        loc="lower right",
        bbox_to_anchor=(1.01, 1.0),
        ncols=2,
        columnspacing=1,
    )
    save(fig, "figA2_micromagnet")


def figB1():
    w, h = 6.3, 3.42
    fig = plt.figure(figsize=(w, h))
    rng = np.random.default_rng(3)
    for i, (dev, sc, R, L, t) in enumerate(
        (
            ("MOS", 0.52, (0.075, 0.181, 0.404), 0.1, "(a) Si MOS: disks"),
            ("SiGe", 1.55, (0.411, 0.741, 1.330), 0.5, "(b) Si/SiGe: two lobes along the gradient"),
        )
    ):
        ax = fig.add_axes([(0.0 + 3.2 * i) / w, 0, 3.1 / w, 3.1 / h])
        ax.set_xlim(-sc, sc)
        ax.set_ylim(-sc, sc)
        ax.axis("off")
        ax.set_title(t, weight="bold", pad=5)
        ax.add_patch(Rectangle((-sc, -sc), 2 * sc, 2 * sc, fc="#EDF0F4", zorder=0))
        ph = np.linspace(0, 2 * np.pi, 721)
        pts = rng.uniform(-0.93 * sc, 0.93 * sc, (22, 2))
        sg = rng.choice([-1, 1], 22)
        for r0, c in zip(R[::-1], ("#8A480C", "#B8640F", "#D98324")):
            rr = r0 * (np.ones_like(ph) if dev == "MOS" else np.abs(np.cos(ph)) ** 0.25)
            ax.fill(rr * np.cos(ph), rr * np.sin(ph), color=c, alpha=0.15, lw=0)
            ax.plot(rr * np.cos(ph), rr * np.sin(ph), color=c, lw=1.5)
        for j, (r0, l) in enumerate(zip(R, (r"$10^{-2}$", r"$\mathcal{I}_*=10^{-4}$", r"$10^{-6}$"))):
            a = np.pi / 2 if dev == "MOS" else np.arctan(np.sqrt(4))
            rr = r0 if dev == "MOS" else r0 * np.cos(a) ** 0.25
            lx, ly = (0, r0) if dev == "MOS" else (rr * np.cos(a), rr * np.sin(a))
            T(ax, lx, ly, l, "#6E3806", fs=9.5, bbox=dict(boxstyle="round,pad=.12", fc="white", ec="none", alpha=0.92))
        keep = [
            (x, y, s)
            for (x, y), s in zip(pts, sg)
            if not (y < -0.72 * sc)
            and all(
                abs(y - yy) > 0.17 * sc or abs(x - xx) > 0.30 * sc
                for xx, yy in (
                    [(0, q) for q in R] if dev == "MOS" else [(0.447 * q * 0.818, 0.894 * q * 0.818) for q in R]
                )
            )
        ]
        for x, y, s in keep:
            charge(ax, x, y, s, r=0.034 * sc, z=4)
        dd = 0.02 if dev == "MOS" else 0.056
        ax.add_patch(Ellipse((0, 0), max(dd, 0.05 * sc), max(dd, 0.05 * sc), fc=GREEN, zorder=6))
        ax.plot([0.52 * sc, 0.52 * sc + L], [-0.92 * sc] * 2, color=NAVY, lw=2.4)
        T(ax, 0.52 * sc + L / 2, -0.84 * sc, f"{int(1000*L)} nm", NAVY)
        if dev == "SiGe":
            arrow(ax, (-0.95 * sc, -0.92 * sc), (-0.45 * sc, -0.92 * sc), ORANGE, "-|>", 1.5, 10)
            T(ax, -0.70 * sc, -0.84 * sc, "gradient $x$", ORANGE)
    save(fig, "figB1_near_zones")


def figD1():
    w, h = FULL, 3.75
    fig, ax = canvas(w, h)
    arrow(ax, (0.12, 0.25), (0.12, 3.45), st="-|>")
    T(ax, 0.05, 3.60, "energy", GREY, "left")
    T(ax, 2.6, 3.62, "one electron in the dot", NAVY, weight="bold", fs=9.5)
    T(ax, 6.05, 3.62, "other charge states", RED, weight="bold", fs=9.5)
    T(ax, 6.05, 3.42, "(not on the energy scale)", RED)
    y0d, y0u, y1d, y1u = 0.60, 1.55, 2.05, 3.10
    c0, c1 = (y0d + y0u) / 2, (y1d + y1u) / 2
    xa, xb = 1.05, 3.10
    Ln = 1.15
    for x, y, t, c in (
        (xa, y0d, r"$|0,\downarrow\rangle$ (comp. 0)", NAVY),
        (xa, y0u, r"$|0,\uparrow\rangle$ (comp. 1)", NAVY),
        (xb, y1d, r"$|1,\downarrow\rangle$", BLUE),
        (xb, y1u, r"$|1,\uparrow\rangle$", BLUE),
    ):
        ax.plot([x, x + Ln], [y, y], color=c, lw=2.4)
        T(ax, x + Ln / 2, y + 0.13, t, c, fs=9.5)
    for x, y in ((xa, c0), (xb, c1)):
        ax.plot([x, x + Ln], [y, y], color=GREY, lw=0.9, ls=":")
    T(ax, xa + Ln / 2, 0.30, "lower valley (0)", NAVY)
    T(ax, xb + Ln / 2, y1d - 0.17, "upper valley (1)", BLUE)
    arrow(ax, (0.93, y0d), (0.93, y0u))
    T(ax, 0.88, c0, "$\\hbar(\\omega_Z$\n$+\\nu_0)$", GREY, "right", fs=9.5)
    arrow(ax, (xb + Ln + 0.12, y1d), (xb + Ln + 0.12, y1u))
    T(ax, xb + Ln + 0.17, c1, "$\\hbar(\\omega_Z$\n$+\\nu_1)$", GREY, "left", fs=9.5)
    arrow(ax, (2.62, c0), (2.62, c1))
    ax.plot([xa + Ln, 2.70], [c0, c0], color=GREY, lw=0.6, ls=":")
    ax.plot([2.55, xb], [c1, c1], color=GREY, lw=0.6, ls=":")
    T(ax, 2.56, 2.35, r"$\Delta_v=\hbar\omega_v$", GREY, "right", fs=9.5)
    arrow(ax, (xa + Ln + 0.03, y0u + 0.02), (xb - 0.03, y1d - 0.02), ORANGE, lw=1.3, ls="--")
    T(ax, 1.94, 1.92, r"$\frac{1}{2}\hbar\Delta_a$ (spin–valley)", ORANGE, "center")
    arrow(ax, (xb + 0.55, y1d - 0.28), (xa + Ln + 0.05, y0d), BLUE, "-|>", 1.2, 10, connectionstyle="arc3,rad=-.25")
    T(ax, 3.50, 1.02, "collective valley jump $T_-$\n(both spins together)", BLUE, "left")
    T(
        ax,
        2.45,
        0.30,
        r"valley drive $\zeta=e\,\mathbf{E}\cdot\mathbf{d}_{01}$: $|0,s\rangle\leftrightarrow|1,s\rangle$",
        GREEN,
        "left",
    )
    ax.plot([4.90, 4.98, 4.98, 4.90], [y0d, y0d, y1u, y1u], color=GREY, lw=1)
    m = (y0d + y1u) / 2
    ax.plot([4.98, 5.06], [m, m], color=GREY, lw=1)
    ax.plot([5.13] * 2, [0.15, 3.65], color=GREY, lw=0.8, ls="--")
    for yb, t, s in (
        (2.42, r"$|\varnothing\rangle$ empty dot", "recombination, ionization,\ntunneling out"),
        (0.98, r"$|D\rangle$ doubly occupied", "capture of a\nsecond electron"),
    ):
        ax.add_patch(FancyBboxPatch((5.42, yb), 1.40, 0.32, boxstyle="round,pad=.04", fc="#FBEAEA", ec=RED, lw=1))
        T(ax, 6.12, yb + 0.16, t, RED, fs=9.5)
        T(ax, 6.12, yb - 0.22, s, RED)
        arrow(ax, (5.06, m), (5.37, yb + 0.16), RED, "-|>", 1.1, 9)
    save(fig, "figD1_level_diagram")


def figD2():
    w, h = 3.36, 3.0

    def scene():
        fig, ax = canvas(w, h)
        ax.add_patch(Rectangle((0, 2.78), w, 0.22, fc=NAVY))
        T(ax, w / 2, 2.89, "gate", "white")
        ax.add_patch(Rectangle((0, 2.56), w, 0.22, fc="#C9D3E2"))
        ax.add_patch(Rectangle((0, 0), w, 2.56, fc="#EBE8E0"))
        return fig, ax

    fig, ax = scene()
    xd = 1.68
    ax.add_patch(Ellipse((xd, 2.47), 0.44, 0.17, fc=GREEN, zorder=5))
    ax.add_patch(Ellipse((xd, 2.47), 1.0, 0.46, fc="none", ec=ORANGE, ls=":", lw=1.3, zorder=5))
    for xa, xb, s in ((0.10, 0.62, 1), (3.0, 2.72, -1), (0.75, 1.36, 1)):
        t = np.linspace(0, 1, 40)
        ax.plot(
            xa + (xb - xa) * t, 0.02 + 2.52 * t + 0.06 * np.sin(9 * t), color=RED if s > 0 else BLUE, lw=1.1, zorder=2
        )
        charge(ax, xb, 2.56, s, r=0.07)
    t = np.linspace(0, 1, 30)
    ax.plot(2.12 - 0.36 * t, 0.02 + 2.38 * t, color=RED, lw=1.1, ls="--", zorder=2)
    bb = dict(boxstyle="round,pad=.15", fc="#EBE8E0", ec="none")
    T(ax, 0.04, 1.98, "close charges: strong field,\nloss of the dot electron", ORANGE, "left", fs=8.5, bbox=bb)
    T(ax, 0.04, 1.52, "moving charges: field changes\nduring the strike", NAVY, "left", fs=8.5, bbox=bb)
    T(ax, 0.04, 1.06, "both signs, trapped while cold", NAVY, "left", fs=8.5, bbox=bb)
    T(
        ax,
        0.04,
        0.55,
        "carrier at the dot: capture ($|D\\rangle$),\nrecombination or ionization ($|\\varnothing\\rangle$)",
        RED,
        "left",
        fs=8.5,
        bbox=bb,
    )
    T(ax, 0.04, 0.12, "silicon substrate", GREY, "left", fs=8.5, bbox=bb)
    ax.add_patch(
        FancyBboxPatch((2.16, 0.78), 1.14, 1.42, boxstyle="round,pad=.03", fc="white", ec=GREY, lw=0.9, zorder=8)
    )
    T(ax, 2.73, 2.10, "spin–valley levels", GREY, fs=8.5)
    for y, l, c in (
        (1.00, r"$|0,\downarrow\rangle$", NAVY),
        (1.22, r"$|0,\uparrow\rangle$", NAVY),
        (1.62, r"$|1,\downarrow\rangle$", BLUE),
        (1.84, r"$|1,\uparrow\rangle$", BLUE),
    ):
        ax.plot([2.26, 2.82], [y, y], color=c, lw=1.7, zorder=9)
        T(ax, 2.88, y, l, c, "left", fs=8.5)
    arrow(ax, (2.36, 1.22), (2.36, 1.62), ORANGE, ms=6, z=9)
    T(ax, 2.42, 1.42, "valley hotspot", ORANGE, "left", fs=8)
    T(ax, xd, 2.47, "qubit", "white", fs=8)
    save(fig, "figD2a_cartoon_full_model")
    fig, ax = scene()
    ax.add_patch(Ellipse((xd, 2.47), 0.44, 0.17, fc=GREEN, zorder=5))
    T(ax, xd, 2.47, "qubit", "white", fs=8)
    for x, s in ((0.35, -1), (0.95, 1), (2.35, -1), (3.0, 1)):
        charge(ax, x, 2.56, s, r=0.07)
        arrow(ax, (x, 2.55), (xd + 0.24 * np.sign(x - xd), 2.48), RED if s > 0 else BLUE, "-|>", 0.9, 7, 4)
    T(ax, w / 2, 2.19, r"each charge shifts $\delta f=a_iE_i(\mathbf{r})$", NAVY, fs=9.5)
    T(ax, 0.08, 1.93, "Kept", GREEN, "left", weight="bold", fs=9.5)
    for i, s in enumerate(
        (
            "every trapped charge, both signs",
            "exact field of the gate stack, point dot",
            "charge-state loss, as a separate rate",
        )
    ):
        T(ax, 0.12, 1.72 - 0.185 * i, "• " + s, GREEN, "left")
    T(ax, 0.08, 1.10, "Dropped", GREY, "left", weight="bold", fs=9.5)
    for i, s in enumerate(
        (
            "capture, recombination, ionization at the dot",
            "carrier motion during the strike",
            "valley mixing, excitation, and hotspot",
            "losses on the way to the surface",
        )
    ):
        T(ax, 0.12, 0.89 - 0.185 * i, "• " + s, GREY, "left")
    T(ax, w - 0.06, 0.10, "silicon substrate", GREY, "right", fs=8.5)
    save(fig, "figD2b_cartoon_reduced_model")


def figD3():
    fig, ax = plt.subplots(figsize=(COL, 2.75), layout="constrained")
    for i, (a, b) in enumerate(((0.103, 0.000314), (1.32, 0.00246))):
        ax.bar(i - 0.19, a, 0.38, bottom=0, color=BLUE)
        ax.bar(i + 0.19, b, 0.38, color=ORANGE, hatch="//", ec="white", lw=0)
        T(ax, i - 0.19, a * 1.45, f"{a:g}")
        T(ax, i + 0.19, b * 1.45, ("0.00031", "0.0025")[i])
        T(ax, i + 0.19, 6, ("×329", "×536")[i], NAVY, weight="bold", fs=10)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 15)
    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1], ["Si MOS", "Si/SiGe"], fontsize=9)
    ax.set_ylabel("area per charge (µm²)")
    logfmt(ax, x=False)
    fig.legend(
        handles=[
            Patch(color=BLUE, label="Stark damage"),
            Patch(fc=ORANGE, hatch="//", ec="white", label="reactions at the dot"),
        ],
        loc="outside lower center",
        ncols=2,
    )
    save(fig, "figD3_stark_vs_reaction_area")


def figD4():
    if "figD4" not in D:
        print("Fig. D4 skipped: its event data are not included")
        return
    d = D["figD4"]
    fig, ax = plt.subplots(figsize=(COL, 3.2), layout="constrained")
    ax.plot([1e-7, 1], [1e-7, 1], color="black", lw=0.8, zorder=5)
    for k, c, m, n in (("SiGe", ORANGE, "o", "Si/SiGe (4,351 pairs)"), ("MOS", BLUE, "^", "Si MOS (1,618 pairs)")):
        ax.scatter(*d[k], s=7, marker=m, color=c, lw=0, label=n, rasterized=False, zorder=3)
    for v in (1e-4, 1e-2):
        ax.axhline(v, color=LG, lw=0.8, ls=":")
        ax.axvline(v, color=LG, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(3e-7, 1.4)
    ax.set_ylim(3e-7, 1.4)
    tk = [1e-6, 1e-4, 1e-2, 1]
    ax.set_xticks(tk)
    ax.set_yticks(tk)
    ax.set_xlabel("infidelity, full model")
    ax.set_ylabel("infidelity, reduced model")
    logfmt(ax)
    ax.legend(loc="upper left", handletextpad=0.2, markerscale=1.8, bbox_to_anchor=(0, 1.0))
    save(fig, "figD4_full_vs_reduced")


def figD5():
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.95), layout="constrained")
    for ax, dev, n, u, top in ((axs[0], "MOS", "(a) Si MOS", "min", 32), (axs[1], "SiGe", "(b) Si/SiGe", "s", 260)):
        d = D["figD5"][dev]
        x = np.array([3, 7, 15, 25])
        ax.plot(x, d["formula"], color="black", lw=1.5)
        for j, (k, m) in enumerate(
            (("30 keV", "o"), ("200 keV", "s"), ("662 keV", "^"), ("2.6 MeV", "D"), ("15 MeV", "v"))
        ):
            ax.plot(x + 0.22 * (j - 2), d[k], m, mfc="none", mec=BLUE, ms=5, mew=1)
        ax.errorbar(x, d["pooled"], yerr=d["err"], fmt="o", color=ORANGE, ms=5.5, capsize=2.5, lw=1.4, zorder=6)
        ax.set_xticks(x)
        ax.set_ylim(0, top)
        ax.set_xlabel("code distance $d$")
        ax.set_ylabel(f"time until 1% of patches\nhad an event ({u})")
        ax.set_title(n, weight="bold")
    H = [
        Line2D([], [], color="black", lw=1.5, label="independent charges"),
        Line2D([], [], color=ORANGE, marker="o", ms=5.5, lw=1.4, label=r"strikes, combined ($\pm1\sigma$)"),
    ] + [
        Line2D([], [], ls="", marker=m, mfc="none", mec=BLUE, ms=5, label=k)
        for k, m in (("30 keV", "o"), ("200 keV", "s"), ("662 keV", "^"), ("2.6 MeV", "D"), ("15 MeV", "v"))
    ]
    fig.legend(handles=H, loc="outside lower center", ncols=7, columnspacing=0.9, handletextpad=0.3, handlelength=1.4)
    save(fig, "figD5_patch_strikes_vs_closed_form")


def figE1():
    d = D["figE1"]
    fig, ax = plt.subplots(figsize=(COL, 3.45), layout="constrained")
    for a, b, t in ((5e3, 5e4, "commercial electronics"), (1e5, 1e6, "radiation-hardened electronics")):
        ax.axhspan(a, b, color="#D3D7DC", lw=0)
        T(ax, 1.4e-7, np.sqrt(a * b), t, "black", "left")
    LS = {"0.1%": (0, (1, 1.5)), "1%": "-", "10%": (0, (5, 2))}
    for dev, c in (("MOS", BLUE), ("SiGe", ORANGE)):
        for k, ls in LS.items():
            ax.loglog(*d[dev + k], color=c, ls=ls, lw=1.5)
    T(ax, 1.4e-7, 6e-5, "Si MOS", BLUE, "left")
    T(ax, 3e-3, 5e-8, "Si/SiGe", ORANGE, "left")
    ax.set_xlim(1e-7, 0.4)
    ax.set_ylim(3e-9, 1e7)
    ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6])
    ax.set_xticks([1e-7, 1e-5, 1e-3, 1e-1])
    ax.set_xlabel("infidelity per 1 µs idle")
    ax.set_ylabel("dose since calibration (rad)")
    logfmt(ax)
    fig.legend(
        handles=[Line2D([], [], color="black", lw=1.5, ls=LS[k], label=k) for k in LS],
        loc="outside lower center",
        ncols=3,
        title="fraction of qubits over budget",
        title_fontsize=8.5,
    )
    save(fig, "figE1_dose_vs_electronics")


ALL = [fig01, fig02, fig03, fig04, fig05, fig06, figA1, figA2, figB1, figD1, figD2, figD3, figD4, figD5, figE1]
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in ALL:
        f()
