import argparse, pathlib, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--out", default="compare_global")
p.add_argument("--labels", default="")
a = p.parse_args()
labels = a.labels.split(",") if a.labels else None
def umeyama(pe, pg):
    mg, me = pg.mean(0), pe.mean(0)
    U, S, Vt = np.linalg.svd((pe - me).T @ (pg - mg) / len(pg))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    s = np.trace(np.diag(S) @ D) / ((pe - me) ** 2).sum(1).mean()
    return s, R, mg - s * R @ me
runs, rows = [], []
for i, d in enumerate(map(pathlib.Path, a.runs)):
    g = np.loadtxt(d / "results/gt_tum.txt"); e = np.loadtxt(d / "results/est_lingbot.txt")
    name = labels[i] if labels else (d.name[:-3] if d.name.endswith("_s2") else d.name)
    gm = g[np.abs(g[:, 0][None, :] - e[:, 0][:, None]).argmin(1)]
    t, pg, pe = e[:, 0], gm[:, 1:4], e[:, 1:4]
    s, R, tr = umeyama(pe, pg)
    pa = s * (R @ pe.T).T + tr
    err = np.linalg.norm(pa - pg, axis=1)
    seg = np.linalg.norm(np.diff(pg, axis=0), axis=1); path = seg.sum(); cum = np.r_[0, np.cumsum(seg)]
    k = np.searchsorted(cum, cum + 1.0); ok = k < len(pg)
    rpe = np.linalg.norm((pa[k[ok]] - pa[ok]) - (pg[k[ok]] - pg[ok]), axis=1)
    rmse = np.sqrt((err ** 2).mean())
    runs.append(dict(name=name, t=t, pg=pg, pa=pa, err=err, g=g))
    rows.append(dict(run=name, ATE_rmse=f"{rmse:.2f}", ATE_mean=f"{err.mean():.2f}", ATE_median=f"{np.median(err):.2f}",
                     ATE_max=f"{err.max():.2f}", ATE_pct=f"{100*rmse/path:.1f}", RPE_1m=f"{rpe.mean():.2f}",
                     scale=f"{s:.2f}", path_m=f"{path:.1f}"))
cols = list(rows[0].keys()); w = {c: max(len(c), *(len(r[c]) for r in rows)) for c in cols}
print("Global Sim(3) alignment per run (positions in metres)")
print("  ".join(c.ljust(w[c]) for c in cols))
for r in rows: print("  ".join(r[c].ljust(w[c]) for c in cols))
with open(a.out + ".csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=cols); wr.writeheader(); wr.writerows(rows)
G = runs[0]["g"]; tg = G[:, 0]; PG = G[:, 1:4]
def save(fig, tag):
    fig.tight_layout(); fig.savefig(f"{a.out}_{tag}.png", dpi=150); fig.savefig(f"{a.out}_{tag}.pdf"); plt.close(fig)
fig, ax = plt.subplots(figsize=(9, 8))
ax.plot(PG[:, 1], PG[:, 0], "k", lw=2.2, label="ground truth")
for r in runs: ax.plot(r["pa"][:, 1], r["pa"][:, 0], lw=1, label=r["name"])
ax.plot(PG[0, 1], PG[0, 0], "go", ms=8, label="start")
ax.set_xlabel("y east [m]"); ax.set_ylabel("x north [m]"); ax.set_aspect("equal"); ax.grid(alpha=.3)
ax.set_title("Trajectories, top view (Sim(3)-aligned)"); ax.legend(fontsize=8); save(fig, "topview")
fig = plt.figure(figsize=(10, 8)); ax = fig.add_subplot(projection="3d")
ax.plot(PG[:, 0], PG[:, 1], -PG[:, 2], "k", lw=2.2, label="ground truth")
for r in runs: ax.plot(r["pa"][:, 0], r["pa"][:, 1], -r["pa"][:, 2], lw=1, label=r["name"])
ax.set_xlabel("x north [m]"); ax.set_ylabel("y east [m]"); ax.set_zlabel("height = -z [m]")
ax.set_title("Trajectories in 3D (Sim(3)-aligned)"); ax.legend(fontsize=8); save(fig, "3d")
fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
for i, lab in enumerate(["x north [m]", "y east [m]", "z down [m]"]):
    ax[i].plot(tg, PG[:, i], "k", lw=2, label="ground truth")
    for r in runs: ax[i].plot(r["t"], r["pa"][:, i], lw=0.9, label=r["name"])
    ax[i].set_ylabel(lab); ax[i].grid(alpha=.3)
ax[0].legend(fontsize=8, ncol=3); ax[2].set_xlabel("time [s]"); ax[0].set_title("Position over time (Sim(3)-aligned)")
save(fig, "xyz_t")
fig, ax = plt.subplots(figsize=(12, 5))
for r in runs: ax.plot(r["t"], r["err"], lw=1, label=f'{r["name"]} (rmse {np.sqrt((r["err"]**2).mean()):.2f} m)')
ax.set_xlabel("time [s]"); ax.set_ylabel("position error [m]"); ax.grid(alpha=.3)
ax.set_title("Absolute trajectory error over time (global Sim(3) alignment)"); ax.legend(fontsize=8); save(fig, "ate_t")
fig, ax = plt.subplots(figsize=(10, 5))
ax.boxplot([r["err"] for r in runs], showfliers=False)
ax.set_xticks(range(1, len(runs) + 1)); ax.set_xticklabels([r["name"] for r in runs])
ax.set_ylabel("position error [m]"); ax.set_title("ATE distribution per run"); ax.grid(alpha=.3, axis="y")
plt.setp(ax.get_xticklabels(), rotation=20, ha="right"); save(fig, "ate_box")
print(f"\nsaved {a.out}.csv and {a.out}_[topview|3d|xyz_t|ate_t|ate_box].png/.pdf")
