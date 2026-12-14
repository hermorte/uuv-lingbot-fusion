"""Where along the run does LingBot-Map's rotation go wrong?
  python -m dvl_fusion.plot_rotation --est est_lingbot.txt --gtcsv GT_*.csv --extrinsic R_cb.txt --out fig"""
import argparse, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from .core import load_tum
from .diagnose import load_gt_csv, ang

PHASES = [(6, 40, "approach"), (40, 66, "inside ship"), (90, 107, "bow turn"),
          (160, 192, "far-side turn"), (228, 282, "back at start + turn")]


def const_align(Rgt, Rlb):
    M = np.einsum("nij,nkj->ik", Rgt, Rlb)
    U, _, Vt = np.linalg.svd(M)
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--est", required=True); ap.add_argument("--gtcsv", required=True); ap.add_argument("--extrinsic", required=True)
    ap.add_argument("--prefix", type=float, default=10.0); ap.add_argument("--out", default="rotation_error")
    ap.add_argument("--title", default=""); ap.add_argument("--no-phases", action="store_true")
    a = ap.parse_args()
    t, p, R = load_tum(a.est)
    tg, pg, Rbg = load_gt_csv(sorted(glob.glob(a.gtcsv))[0])
    R_cb = np.loadtxt(a.extrinsic).reshape(3, 3)
    j = np.clip(np.searchsorted(tg, t), 1, len(tg) - 1); j = np.where(np.abs(tg[j - 1] - t) < np.abs(tg[j] - t), j - 1, j)
    G, Rb = pg[j], Rbg[j]
    Rgt = np.einsum("nij,kj->nik", Rb, R_cb)
    tt = t - tg[0]

    Ra = const_align(Rgt, R)
    e_glob = ang(np.einsum("nji,njk->nik", Rgt, np.einsum("ij,njk->nik", Ra, R)))
    m = tt <= a.prefix
    Rp = const_align(Rgt[m], R[m])
    e_pre = ang(np.einsum("nji,njk->nik", Rgt, np.einsum("ij,njk->nik", Rp, R)))

    L = max(1, int(round(1.0 / np.median(np.diff(t)))))
    rate_lb = ang(np.einsum("nji,njk->nik", R[:-L], R[L:])) / (L * np.median(np.diff(t)))
    rate_gt = ang(np.einsum("nji,njk->nik", Rb[:-L], Rb[L:])) / (L * np.median(np.diff(t)))
    tm = 0.5 * (tt[:-L] + tt[L:])

    fig = plt.figure(figsize=(15, 9.5)); gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5])
    ax = fig.add_subplot(gs[:, 0])
    pts = np.c_[G[:, 1], G[:, 0]].reshape(-1, 1, 2)
    lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], 1), cmap="inferno_r", linewidths=3)
    lc.set_array(np.clip(e_glob[:-1], 0, np.percentile(e_glob, 98))); ax.add_collection(lc)
    ax.autoscale(); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.plot(G[0, 1], G[0, 0], "go", ms=9, label="start")
    for k in range(0, len(tt), max(1, int(30 / np.median(np.diff(t))))):
        ax.annotate(f"{tt[k]:.0f}s", (G[k, 1], G[k, 0]), fontsize=8, color="0.3", xytext=(3, 3), textcoords="offset points")
    fig.colorbar(lc, ax=ax, label="orientation error [deg] (whole-run alignment)", orientation="horizontal", pad=0.08, shrink=0.9)
    ax.set(xlabel="East [m]", ylabel="North [m]", title="Orientation error along the path"); ax.legend(loc="best")

    def shade(axx):
        if a.no_phases: return
        for (t0, t1, name) in PHASES:
            if t0 >= tt[-1]: continue
            t1 = min(t1, tt[-1])
            axx.axvspan(t0, t1, color="0.9", zorder=0)
            axx.text(0.5 * (t0 + t1), 1.0, name, transform=axx.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color="0.35")

    ax = fig.add_subplot(gs[0, 1]); shade(ax)
    ax.plot(tt, e_glob, color="#b3329b", lw=1.3, label=f"aligned on whole run (median {np.median(e_glob):.1f} deg)")
    ax.plot(tt, e_pre, color="#1f6fd1", lw=1.3, label=f"aligned on first {a.prefix:.0f} s = accumulated drift")
    ax.set(ylabel="orientation error [deg]", xlim=(0, tt[-1])); ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="upper left")

    ax = fig.add_subplot(gs[1, 1]); shade(ax)
    ax.plot(tm, np.abs(rate_lb - rate_gt), color="#e8730c", lw=1.1, label="|LingBot - GT| rotation rate (1 s)")
    ax.plot(tm, rate_gt, color="k", lw=1, alpha=0.6, label="GT rotation rate")
    ax.set(xlabel="time [s]", ylabel="deg/s", xlim=(0, tt[-1])); ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="upper left")

    if a.title: fig.suptitle(a.title)
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(f"{a.out}.{ext}", dpi=170)
    print(f"orientation error: whole-run aligned median {np.median(e_glob):.1f} deg, max {e_glob.max():.1f} deg at t={tt[np.argmax(e_glob)]:.0f} s;"
          f" start-aligned at end {e_pre[-1]:.1f} deg -> {a.out}.png/.pdf")
    for (t0, t1, name) in PHASES:
        mm = (tt >= t0) & (tt < t1)
        if mm.any():
            r = np.abs(rate_lb - rate_gt)[(tm >= t0) & (tm < t1)]
            print(f"   {name:22s} {t0:3d}-{t1:3d} s: orientation err median {np.median(e_glob[mm]):5.1f} deg, rate err median {np.median(r):.2f} deg/s")


if __name__ == "__main__":
    main()
