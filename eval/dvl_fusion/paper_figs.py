"""Paper figures (vector PDF + PNG) -> ~/runs/figs/paper/
Needs: pg_paper_default.npz / pg_paper_tuned.npz in Run15 and Run16 results (pose_graph --label paper_*),
       ~/runs/weight_sweep.log, est_lingbot.txt + gt_tum.txt per run.
Run (fusion-env): cd ~/eval && python -m dvl_fusion.paper_figs
"""
import glob, os, re, traceback
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"          # validated categorical slots 1-3
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
RUNS = os.path.expanduser("~/runs"); OUT = os.path.join(RUNS, "figs", "paper")
COL1, COL2 = 3.5, 7.16                                            # single / double column width [in]
CLEAR, TURBID = "Run15_degraded_DVLlog_IMUlog", "Run16_turbid_degraded_DVLlog_IMUlog"
PHASES = [(40, 66), (90, 107), (160, 192)]
N_DR, N_BATCH, N_ON = "IMU+DVL dead reckoning", "Pose graph IMU+DVL+LingBot", "Pose graph online (iSAM2)"


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.axisbelow": True,
        "lines.linewidth": 1.4, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig); print("saved", os.path.join(OUT, name + ".pdf"))


def shade(ax):
    for t0, t1 in PHASES:
        ax.axvspan(t0, t1, color=GRID, alpha=0.6, lw=0, zorder=0)


# ------------------------------------------------------------------ data
COND = [("Clear water", r"^Run(1|2|10|11|12|13|14|15)_"), ("Camera noise", r"^Run(4|9)_"),
        ("Low brightness", r"^Run6_"), ("Zero saturation", r"^Run8_"),
        ("Low brightness + zero saturation", r"^Run5_"), ("Turbid water", r"^Run(3|7|16)_")]


def is_fov60(run):
    m = re.match(r"^Run(\d+)_", run)
    return "60fov" in run or (m is not None and int(m.group(1)) >= 10)


def load_conditions():
    from .core import load_tum, ate
    rows = []
    for d in sorted(glob.glob(os.path.join(RUNS, "*", "results"))):
        run = d.split(os.sep)[-2]
        e, g = os.path.join(d, "est_lingbot.txt"), os.path.join(d, "gt_tum.txt")
        cond = next((c for c, rx in COND if re.match(rx, run)), None)
        if cond is None or not (os.path.exists(e) and os.path.exists(g)):
            continue
        te, pe, _ = load_tum(e); tg, pg, _ = load_tum(g)
        r, _ = ate(te, pe, tg, pg, True)
        L = np.linalg.norm(np.diff(pg, axis=0), axis=1).sum()
        rows.append(dict(cond=cond, run=run, ate=r, pct=100 * r / L, fov60=is_fov60(run)))
    return rows


def load_pg(run, label):
    z = np.load(os.path.join(RUNS, f"{run}_s1", "results", f"pg_{label}.npz"), allow_pickle=True)
    names = [str(n) for n in z["names"]]
    d = {k: z[k] for k in z.files}
    d["row"] = {n: i for i, n in enumerate(names)}
    return d


def lingbot_sim3(run, te, gt):
    """LingBot raw trajectory with full-run Sim(3) alignment to GT (oracle scale)."""
    from .core import load_tum, umeyama
    tl, pl, _ = load_tum(os.path.join(RUNS, f"{run}_s1", "results", "est_lingbot.txt"))
    j = np.clip(np.searchsorted(tl, te), 1, len(tl) - 1); j = np.where(np.abs(tl[j - 1] - te) < np.abs(tl[j] - te), j - 1, j)
    s, R, t = umeyama(pl[j], gt, True)
    return s * pl[j] @ R.T + t


def se3_ate(P, gt, mask):
    from .core import umeyama
    s, R, t = umeyama(P[mask], gt[mask], False)
    return float(np.sqrt(np.mean(np.sum((P[mask] @ R.T + t - gt[mask]) ** 2, 1))))


_SR, _ST = r"$\sigma_\mathrm{rot}$", r"$\sigma_\mathrm{trans}$"
SWEEP_LABELS = {"A": "No vision (IMU + DVL)", "B": f"1–25 s, {_SR} 5°", "C": f"1–100 s, {_SR} 5°",
                "D": f"1–100 s, {_SR} 2°", "E": f"1–100 s, {_SR} 1°", "F": f"1–100 s, {_SR} 2°, {_ST} 5%",
                "G": f"1–100 s, {_SR} 2°, gyro σ ×3", "H": f"25–100 s, {_SR} 2°"}


def parse_sweep(path):
    res, cur = {}, None
    rx = re.compile(r"Pose graph.*?\s([\d.]+) m\s+([\d.]+) m \[([\d.]+)\]\s+([\d.]+) /\s+([\d.]+) deg")
    for line in open(path):
        if line.startswith("### "):
            run, lab = [x.strip() for x in line[4:].split("|")]
            cur = (run, lab.split()[0]); continue
        m = rx.search(line)
        if m and cur and cur not in res:
            res[cur] = dict(ate=float(m.group(1)), omax=float(m.group(4)), oend=float(m.group(5)))
    return res


def compute_scale_obs(run=CLEAR, windows=(10, 20, 40, 80)):
    from .vio_scale import window_scale, cum, G
    from .core import load_tum, load_dvl_csv, integrate_body_displacement
    from .check_imu import load_imu
    from .diagnose import load_gt_csv
    from .imu_fusion import SIM, find_csv, nearest, integrate_gyro
    from .repaint_map import local_scale
    cdir = os.path.join(SIM, run, f"{run}_csv"); res = os.path.join(RUNS, f"{run}_s1", "results")
    te, pl, Rl = load_tum(os.path.join(res, "est_lingbot.txt"))
    tg, pg, Rb = load_gt_csv(find_csv(cdir, "basis_xx"))[:3]
    ti, acc, gyr = load_imu(find_csv(cdir, "gyro_x")); R_bc = np.loadtxt(os.path.join(res, "R_bc.txt"))
    keep = (te >= ti[0]) & (te <= min(ti[-1], tg[-1])); te, pl, Rl = te[keep], pl[keep], Rl[keep]
    jg = nearest(tg, te); mask = te <= 276
    sl = integrate_gyro(ti, gyr); A0 = Rb[jg[0]] @ sl([te[0]]).as_matrix()[0].T
    Ri = A0 @ sl(ti).as_matrix(); Rg = A0 @ sl(te).as_matrix()
    Pi = cum(cum(np.einsum("nij,nj->ni", Ri, acc) + G, ti), ti)
    P = np.stack([np.interp(te, ti, Pi[:, k]) for k in range(3)], 1)
    Rc = np.einsum("nij,jk->nik", Rb[jg], R_bc)
    out = {"windows": list(windows), "gt": [], "lingbot": []}
    for W in windows:
        s, _ = window_scale(te, pg[jg], Rg, Rc, R_bc, P, W / 2); ok = mask & np.isfinite(s)
        out["gt"].append(100 * np.mean(np.abs(s[ok] - 1) < 0.1))
        sG = local_scale(te, pl, pg[jg], W / 2)
        s, _ = window_scale(te, pl, Rg, Rl, R_bc, P, W / 2); ok = mask & np.isfinite(s)
        out["lingbot"].append(100 * np.mean(np.abs(s[ok] / sG[ok] - 1) < 0.1))
    dv = [p for p in sorted(glob.glob(os.path.join(cdir, "*.csv"))) if "dvl" in os.path.basename(p).lower()]
    td, vd, _ = load_dvl_csv(dv[0], 3)
    Ld = np.array([np.linalg.norm(d) if (d := integrate_body_displacement(td, vd, te[k], te[k + 1])) is not None else 0.0
                   for k in range(len(te) - 1)])
    sG10 = local_scale(te, pl, pg[jg], 5.0); e = []
    for k in np.where(mask)[0]:
        i0 = max(0, np.searchsorted(te, te[k] - 5)); i1 = min(len(te) - 1, np.searchsorted(te, te[k] + 5))
        js = np.arange(i0, i1 - 5 + 1, 5)
        if len(js) < 2: continue
        sd = sum(Ld[j:j + 5].sum() for j in js) / np.linalg.norm(pl[js + 5] - pl[js], axis=1).sum()
        e.append(abs(sd / sG10[k] - 1))
    out["dvl"] = 100 * np.mean(np.array(e) < 0.1)
    return out


# ------------------------------------------------------------------ figures
def fig_conditions(rows):
    fig, ax = plt.subplots(figsize=(COL1, 2.5))
    conds = [c for c, _ in COND if any(r["cond"] == c for r in rows)]
    for i, c in enumerate(conds):
        rs = [r for r in rows if r["cond"] == c]
        y = len(conds) - 1 - i
        off = np.linspace(-0.18, 0.18, len(rs)) if len(rs) > 1 else [0.0]
        for r, o in zip(sorted(rs, key=lambda r: r["pct"]), off):
            ax.scatter(r["pct"], y + o, s=26, marker="o" if r["fov60"] else "s", color=BLUE,
                       edgecolor="white", linewidth=0.8, zorder=3)
        med = np.median([r["pct"] for r in rs])
        ax.plot([med, med], [y - 0.3, y + 0.3], color=INK, lw=1.2, zorder=4)
    ax.set_yticks(range(len(conds))); ax.set_yticklabels(conds[::-1]); ax.grid(axis="y", visible=False)
    ax.set_xlim(left=0); ax.set_xlabel("ATE after Sim(3) alignment [% of distance travelled]")
    h = [plt.Line2D([], [], ls="", marker="o", color=BLUE, mec="white", ms=5, label="60° FOV"),
         plt.Line2D([], [], ls="", marker="s", color=BLUE, mec="white", ms=5, label="Default FOV"),
         plt.Line2D([], [], color=INK, lw=1.2, label="Median")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3)
    save(fig, "fig_zero_shot_conditions")


def fig_trajectories(data):
    fig, axs = plt.subplots(1, len(data), figsize=(COL2, 3.1))
    for ax, (title, d) in zip(np.atleast_1d(axs), data):
        m = d["mask"]; gt = d["gt"]
        ax.plot(gt[m, 1], gt[m, 0], color=INK, lw=1.8, label="Ground truth", zorder=2)
        ax.plot(d["lb_sim3"][m, 1], d["lb_sim3"][m, 0], color=NEUTRAL, lw=1.0, ls=(0, (4, 2)),
                label="LingBot-Map only (oracle Sim(3))", zorder=1)
        for name, c, ls, lab in [(N_DR, BLUE, "-", "IMU + DVL dead reckoning"),
                                 (N_ON, ORANGE, "-", "Pose graph, online (iSAM2), tuned")]:
            P = d["traj"][d["row"][name]]
            ax.plot(P[m, 1], P[m, 0], color=c, ls=ls, lw=1.2, label=lab, zorder=3)
        ax.scatter(gt[0, 1], gt[0, 0], s=22, color=INK, edgecolor="white", linewidth=0.8, zorder=5)
        ax.set_aspect("equal", adjustable="datalim"); ax.set_title(title)
        ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]")
    h, l = np.atleast_1d(axs)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "fig_trajectories_start_anchored")


def fig_error_time(data):
    fig, axs = plt.subplots(2, len(data), figsize=(COL2, 3.6), sharex=True)
    series = [("default", N_ON, AQUA, (0, (4, 2)), "Pose graph online, default weights"),
              ("tuned", N_DR, BLUE, "-", "IMU + DVL dead reckoning"),
              ("tuned", N_ON, ORANGE, "-", "Pose graph online, tuned weights")]
    for c, (title, dd) in enumerate(data):
        for src, name, col, ls, lab in series:
            d = dd[src]; m = d["mask"]; i = d["row"][name]
            axs[0, c].plot(d["te"][m], d["err"][i][m], color=col, ls=ls, lw=1.2, label=lab)
            axs[1, c].plot(d["te"][m], d["oerr"][i][m], color=col, ls=ls, lw=1.2, label=lab)
        axs[0, c].set_title(title)
        for r in range(2):
            shade(axs[r, c]); axs[r, c].set_ylim(bottom=0)
        axs[1, c].set_xlabel("Time [s]")
    axs[0, 0].set_ylabel("Position error [m]"); axs[1, 0].set_ylabel("Orientation error [°]")
    h, l = axs[0, 0].get_legend_handles_labels()
    order = [1, 0, 2]; fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=3,
                                  bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "fig_error_over_time")


def fig_weights(sweep):
    keys = [k for k in "ABCDEFGH" if (CLEAR, k) in sweep]
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.6), sharey=True)
    lim = {"omax": 12.0, "ate": 1.0}
    for ax, (field, xlab) in zip(axs, [("omax", "Max orientation error [°]"), ("ate", "ATE (SE(3)-aligned) [m]")]):
        for run, col, mk, lab, dy in [(CLEAR, BLUE, "o", "Clear water", 0.17), (TURBID, ORANGE, "s", "Turbid water", -0.17)]:
            for i, k in enumerate(keys):
                if (run, k) not in sweep: continue
                v = sweep[(run, k)][field]; y = len(keys) - 1 - i + dy
                if v > lim[field]:
                    ax.scatter(lim[field] * 0.97, y, marker=">", s=26, color=col, edgecolor="white", linewidth=0.8, zorder=3)
                    ax.text(lim[field] * 0.93, y, f"{v:.1f}", ha="right", va="center", fontsize=6.5, color=INK2)
                else:
                    ax.scatter(v, y, marker=mk, s=26, color=col, edgecolor="white", linewidth=0.8, zorder=3,
                               label=lab if i == 0 else None)
            a0 = sweep.get((run, "A"))
            if a0 and a0[field] <= lim[field]:
                ax.axvline(a0[field], color=col, lw=0.8, alpha=0.5, zorder=1)
        ax.set_xlim(0, lim[field]); ax.set_xlabel(xlab); ax.grid(axis="y", visible=False)
    axs[0].set_yticks(range(len(keys))); axs[0].set_yticklabels([SWEEP_LABELS[k] for k in keys][::-1])
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.6, 1.06))
    fig.tight_layout()
    save(fig, "fig_weight_sweep")


def fig_scale_obs(s):
    w = np.arange(len(s["windows"])); bw = 0.34
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    for vals, off, col, lab in [(s["gt"], -bw / 2 - 0.01, BLUE, "GT trajectory (upper bound)"),
                                (s["lingbot"], bw / 2 + 0.01, ORANGE, "LingBot-Map trajectory")]:
        bars = ax.bar(w + off, vals, width=bw, color=col, label=lab, zorder=3)
        for b, v in zip(bars, vals):
            x = b.get_x() + b.get_width() / 2
            if abs(v - s["dvl"]) < 6 and v > 8:
                ax.text(x, v - 1.0, f"{v:.0f}", ha="center", va="top", fontsize=6.5, color="white")
            else:
                ax.text(x, v + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.axhline(s["dvl"], color=INK2, lw=1.0, ls=(0, (4, 2)), zorder=2)
    ax.text(len(w) - 0.55, s["dvl"] - 1.5, f"DVL, 10 s window: {s['dvl']:.0f}%", ha="right", va="top", fontsize=6.5, color=INK2)
    ax.set_xticks(w); ax.set_xticklabels([f"{x} s" for x in s["windows"]]); ax.grid(axis="x", visible=False)
    ax.set_xlabel("IMU integration window"); ax.set_ylabel("Windows with scale error < 10% [%]")
    ax.set_ylim(0, max(max(s["gt"]), s["dvl"]) * 1.25 + 5); ax.legend(loc="upper right")
    save(fig, "fig_imu_scale_observability")


def fig_summary(rows):
    """rows: list of (method, clear_value, turbid_value)"""
    fig, ax = plt.subplots(figsize=(COL1, 2.3))
    n = len(rows); y = np.arange(n)[::-1]; bh = 0.34
    for off, idx, col, lab in [(bh / 2 + 0.01, 1, BLUE, "Clear water"), (-bh / 2 - 0.01, 2, ORANGE, "Turbid water")]:
        vals = [r[idx] for r in rows]
        bars = ax.barh(y + off, vals, height=bh, color=col, label=lab, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(v + 0.08, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("ATE [m]"); ax.set_xlim(0, max(max(r[1], r[2]) for r in rows) * 1.2); ax.legend(loc="lower right")
    save(fig, "fig_summary_ate")


def main():
    style()
    jobs = []
    jobs.append(("conditions", lambda: fig_conditions(load_conditions())))

    def traj_data():
        out = []
        for run, title in [(CLEAR, "Clear water"), (TURBID, "Turbid water")]:
            d = load_pg(run, "paper_tuned"); d["lb_sim3"] = lingbot_sim3(run, d["te"], d["gt"]); out.append((title, d))
        return out
    jobs.append(("trajectories", lambda: fig_trajectories(traj_data())))
    jobs.append(("error over time", lambda: fig_error_time(
        [(t, {"default": load_pg(r, "paper_default"), "tuned": load_pg(r, "paper_tuned")})
         for r, t in [(CLEAR, "Clear water"), (TURBID, "Turbid water")]])))
    jobs.append(("weight sweep", lambda: fig_weights(parse_sweep(os.path.join(RUNS, "weight_sweep.log")))))
    jobs.append(("scale observability", lambda: fig_scale_obs(compute_scale_obs())))

    def summary():
        rows = {}
        for run, idx in [(CLEAR, 1), (TURBID, 2)]:
            dd, dt = load_pg(run, "paper_default"), load_pg(run, "paper_tuned")
            m, gt = dt["mask"], dt["gt"]
            vals = [("LingBot-Map only (oracle Sim(3))", se3_ate(lingbot_sim3(run, dt["te"], gt), gt, m)),
                    ("IMU + DVL", se3_ate(dt["traj"][dt["row"][N_DR]], gt, m)),
                    ("Pose graph, default", se3_ate(dd["traj"][dd["row"][N_ON]], gt, m)),
                    ("Pose graph, tuned", se3_ate(dt["traj"][dt["row"][N_ON]], gt, m))]
            for k, v in vals:
                rows.setdefault(k, [k, 0, 0])[idx] = v
        fig_summary(list(rows.values()))
    jobs.append(("summary", summary))
    for name, fn in jobs:
        try:
            fn()
        except Exception:
            print(f"!! {name} failed:"); traceback.print_exc()


if __name__ == "__main__":
    main()
