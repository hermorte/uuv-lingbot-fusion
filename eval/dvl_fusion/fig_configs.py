"""Main comparison figure: the five sensor configurations, full-trajectory and start-anchored ATE.
Run (fusion-env): cd ~/eval && python -m dvl_fusion.fig_configs"""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .core import load_tum, umeyama
from .paper_figs import style, save, load_pg, BLUE, ORANGE, INK, COL2, CLEAR, TURBID, N_DR, N_ON, RUNS

T_ANCHOR = 10.0
CONFIGS = [
    ("LingBot-Map alone", "est_lingbot.txt", True),
    ("LingBot-Map + DVL\n(scale correction)", "est_scalecorr_a0.txt", False),
    ("LingBot-Map + IMU\n(pose graph, IMU scale)", "est_pose_graph_nodvl_imu_start.txt", False),
    ("IMU + DVL\n(dead reckoning)", ("paper_tuned", N_DR), False),
    ("IMU + DVL + LingBot-Map\n(online, tuned)", ("paper_tuned", N_ON), False),
    ("IMU + DVL + depth\n(online)", ("paper_depth_novision", N_ON), False),
    ("IMU + DVL + depth + LingBot-Map\n(online, tuned)", ("paper_tuned_depth", N_ON), False),
]

def positions(run, src, te):
    res = os.path.join(RUNS, f"{run}_s1", "results")
    if isinstance(src, tuple):
        d = load_pg(run, src[0]); return d["traj"][d["row"][src[1]]]
    t, p, _ = load_tum(os.path.join(res, src))
    j = np.clip(np.searchsorted(t, te), 1, len(t) - 1); j = np.where(np.abs(t[j - 1] - te) < np.abs(t[j] - te), j - 1, j)
    return p[j]

def ate(P, G, te, mask, scale, anchor):
    sel = mask & (te - te[0] <= T_ANCHOR) if anchor else mask
    s, R, t = umeyama(P[sel], G[sel], scale)
    E = G[mask] - (s * P[mask] @ R.T + t)
    return float(np.sqrt(np.mean(np.sum(E ** 2, 1)))), float(np.linalg.norm(E[-1]))

def main():
    style()
    vals = {}
    for run in (CLEAR, TURBID):
        d = load_pg(run, "paper_tuned"); te, G, m = d["te"], d["gt"], d["mask"]
        L = np.linalg.norm(np.diff(G[m], axis=0), axis=1).sum()
        print(f"\n{run}  ({L:.0f} m, t <= {te[m][-1]:.0f} s)")
        print(f"  {'configuration':48s} {'full':>7s} {'start':>7s} {'final':>14s}")
        for lab, src, sim3 in CONFIGS:
            P = positions(run, src, te)
            full = ate(P, G, te, m, sim3, False)[0]
            start, fin = ate(P, G, te, m, sim3, True)
            vals[(lab, run)] = (full, start, fin)
            print(f"  {lab.replace(chr(10), ' '):48s} {full:6.2f}m {start:6.2f}m {fin:6.2f}m={100 * fin / L:4.1f}%")
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 3.7), sharey=True)
    y = np.arange(len(CONFIGS))[::-1]
    for k, (ax, title) in enumerate(zip(axes, ["Aligned over the whole trajectory", "Start-anchored (first 10 s)"])):
        for off, run, col, mk, name in [(0.14, CLEAR, BLUE, "o", "Clear water (Run 15)"),
                                        (-0.14, TURBID, ORANGE, "s", "Turbid water (Run 16)")]:
            v = [vals[(c[0], run)][k] for c in CONFIGS]
            ax.scatter(v, y + off, s=26, marker=mk, color=col, edgecolor="white", linewidth=0.8, label=name, zorder=3)
            for x, yy in zip(v, y + off):
                ax.text(x * 1.12, yy, f"{x:.2f}", va="center", fontsize=6.5, color=INK)
        ax.set_xscale("log"); ax.set_xlim(0.3, max(40, 2 * max(v[k] for v in vals.values())))
        ax.set_title(title); ax.set_xlabel("ATE [m] (log scale)")
        ax.set_xticks([0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
        ax.grid(axis="y", visible=False); ax.minorticks_off(); ax.set_ylim(-0.6, len(CONFIGS) - 0.4)
    axes[0].set_yticks(y); axes[0].set_yticklabels([c[0] for c in CONFIGS])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.6, 1.06))
    fig.tight_layout()
    save(fig, "fig_configurations")

if __name__ == "__main__":
    main()
