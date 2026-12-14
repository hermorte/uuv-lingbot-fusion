import argparse, pathlib, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--fit", type=float, default=100.0)
p.add_argument("--thr", type=float, default=1.0)
p.add_argument("--win", type=float, default=30.0)
p.add_argument("--out", default="compare_prefix")
a = p.parse_args()
def umeyama(pe, pg):
    mg, me = pg.mean(0), pe.mean(0)
    U, S, Vt = np.linalg.svd((pe - me).T @ (pg - mg) / len(pg))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    s = np.trace(np.diag(S) @ D) / ((pe - me) ** 2).sum(1).mean()
    return s, R, mg - s * R @ me
apply = lambda T, x: T[0] * (T[1] @ x.T).T + T[2]
rms = lambda x: float(np.sqrt((x ** 2).mean())) if len(x) else float("nan")
rows, curves = [], []
for d in map(pathlib.Path, a.runs):
    try:
        g = np.loadtxt(d / "results/gt_tum.txt"); e = np.loadtxt(d / "results/est_lingbot.txt")
    except OSError:
        print("skip", d); continue
    name = d.name[:-3] if d.name.endswith("_s2") else d.name
    g = g[np.abs(g[:, 0][None, :] - e[:, 0][:, None]).argmin(1)]
    t, pg, pe = e[:, 0] - e[0, 0], g[:, 1:4], e[:, 1:4]
    m = t <= a.fit
    Tp = umeyama(pe[m], pg[m]); err = np.linalg.norm(apply(Tp, pe) - pg, axis=1)
    Tg = umeyama(pe, pg); err_g = np.linalg.norm(apply(Tg, pe) - pg, axis=1)
    above = np.where((err > a.thr) & (t > 0))[0]
    t_fail = t[above[0]] if len(above) else float("nan")
    path_fit = np.linalg.norm(np.diff(pg[m], axis=0), axis=1).sum()
    edges = np.arange(0, t[-1] + a.win, a.win); ws, wt = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (t >= lo) & (t < hi)
        if k.sum() >= 10:
            ws.append(umeyama(pe[k], pg[k])[0]); wt.append((lo + hi) / 2)
    curves.append((name, t, err, wt, ws, Tp[0]))
    rows.append(dict(run=name, scale_fit=f"{Tp[0]:.2f}", scale_global=f"{Tg[0]:.2f}",
        ATE_fit_part=f"{rms(err[m]):.2f}", ATE_fit_pct=f"{100*rms(err[m])/max(path_fit,1e-9):.1f}",
        ATE_rest=f"{rms(err[~m]):.2f}", ATE_whole_prefix=f"{rms(err):.2f}",
        ATE_global=f"{rms(err_g):.2f}", ATE_global_first=f"{rms(err_g[m]):.2f}",
        max_err=f"{err.max():.1f}", t_fail=f"{t_fail:.0f}"))
fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
for name, t, err, wt, ws, s in curves:
    ax[0].plot(t, err, lw=1, label=name)
    ax[1].step(wt, np.array(ws) / s, where="mid", lw=1, label=name)
ax[0].axvspan(0, a.fit, color="g", alpha=0.08, label=f"alignment window (first {a.fit:.0f} s)")
ax[0].axhline(a.thr, c="k", ls=":", lw=0.8)
ax[0].set_ylabel("position error [m]"); ax[0].set_title(f"Error with scale/pose fitted on the first {a.fit:.0f} s")
ax[0].legend(fontsize=8, ncol=2)
ax[1].axhline(1, c="k", ls="--", lw=0.8)
ax[1].set_ylabel(f"scale per {a.win:.0f} s / fitted scale"); ax[1].set_xlabel("time [s]")
ax[1].set_title("Scale drift (1 = same scale as in the alignment window)"); ax[1].legend(fontsize=8, ncol=2)
plt.tight_layout(); plt.savefig(a.out + ".png", dpi=140); plt.savefig(a.out + ".pdf")
cols = list(rows[0].keys())
w = {c: max(len(c), *(len(r[c]) for r in rows)) for c in cols}
print("  ".join(c.ljust(w[c]) for c in cols))
for r in rows: print("  ".join(r[c].ljust(w[c]) for c in cols))
with open(a.out + ".csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=cols); wr.writeheader(); wr.writerows(rows)
print(f"\nsaved {a.out}.png/.pdf/.csv")
