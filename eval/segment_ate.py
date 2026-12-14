import argparse, pathlib, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--edges", default="0,45,120,200,285")
p.add_argument("--out", default="segment_ate")
a = p.parse_args()
edges = [float(x) for x in a.edges.split(",")]
def umeyama(pe, pg):
    mg, me = pg.mean(0), pe.mean(0)
    U, S, Vt = np.linalg.svd((pe - me).T @ (pg - mg) / len(pg))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    s = np.trace(np.diag(S) @ D) / ((pe - me) ** 2).sum(1).mean()
    return s, R, mg - s * R @ me
rows = []
for d in map(pathlib.Path, a.runs):
    try:
        g = np.loadtxt(d / "results/gt_tum.txt"); e = np.loadtxt(d / "results/est_lingbot.txt")
    except OSError:
        print("skip", d); continue
    name = d.name[:-3] if d.name.endswith("_s2") else d.name
    g = g[np.abs(g[:, 0][None, :] - e[:, 0][:, None]).argmin(1)]
    t, pg, pe = e[:, 0] - e[0, 0], g[:, 1:4], e[:, 1:4]
    r = {"run": name}
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (t >= lo) & (t < hi)
        if k.sum() < 10:
            r[f"{lo:.0f}-{hi:.0f}s"] = ""; continue
        s, R, tr = umeyama(pe[k], pg[k])
        err = np.linalg.norm(s * (R @ pe[k].T).T + tr - pg[k], axis=1)
        path = np.linalg.norm(np.diff(pg[k], axis=0), axis=1).sum()
        r[f"{lo:.0f}-{hi:.0f}s"] = f"{np.sqrt((err**2).mean()):.2f} ({100*np.sqrt((err**2).mean())/path:.1f}%, s={s:.1f})"
    rows.append(r)
cols = list(rows[0].keys())
w = {c: max(len(c), *(len(x[c]) for x in rows)) for c in cols}
print("ATE rmse per segment [m] (% of segment path length, fitted scale)")
print("  ".join(c.ljust(w[c]) for c in cols))
for x in rows: print("  ".join(x[c].ljust(w[c]) for c in cols))
with open(a.out + ".csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=cols); wr.writeheader(); wr.writerows(rows)
segs = cols[1:]
vals = np.array([[float(x[c].split()[0]) if x[c] else np.nan for c in segs] for x in rows])
fig, ax = plt.subplots(figsize=(13, 5)); wbar = 0.8 / len(rows)
for i, x in enumerate(rows):
    ax.bar(np.arange(len(segs)) + i * wbar, vals[i], wbar, label=x["run"])
ax.set_xticks(np.arange(len(segs)) + 0.4 - wbar / 2); ax.set_xticklabels(segs)
ax.set_ylabel("ATE rmse [m] (segment aligned separately)"); ax.set_xlabel("segment of the replayed path")
ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(a.out + ".png", dpi=140); plt.savefig(a.out + ".pdf")
print(f"\nsaved {a.out}.csv/.png/.pdf")
