import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
g = np.loadtxt(sys.argv[1]); e = np.loadtxt(sys.argv[2]); out = sys.argv[3]
g = g[np.abs(g[:, 0][None, :] - e[:, 0][:, None]).argmin(1)]
pg, pe, t = g[:, 1:4], e[:, 1:4], e[:, 0]
mg, me = pg.mean(0), pe.mean(0)
U, S, Vt = np.linalg.svd((pe - me).T @ (pg - mg) / len(pg))
D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); Ra = Vt.T @ D @ U.T
s = np.trace(np.diag(S) @ D) / ((pe - me) ** 2).sum(1).mean()
pa = s * (Ra @ pe.T).T + (mg - s * Ra @ me)
err = np.linalg.norm(pa - pg, axis=1)
step_g = np.linalg.norm(np.diff(pg, axis=0), axis=1); step_e = np.linalg.norm(np.diff(pa, axis=0), axis=1)
jumps = np.where(step_e > 5 * np.median(step_g) + 0.3)[0]
fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
ax[0].plot(t, err, lw=1); ax[0].set_ylabel("ATE [m]"); ax[0].set_title("Position error after Sim(3) alignment")
ax[1].plot(t[1:], step_e, lw=0.8, label="estimate (scaled)"); ax[1].plot(t[1:], step_g, lw=1, label="ground truth")
ax[1].scatter(t[1:][jumps], step_e[jumps], c="r", s=12, zorder=3, label="jumps")
ax[1].set_ylabel("step per frame [m]"); ax[1].legend(); ax[1].set_yscale("log")
for i, lab in enumerate("xyz"):
    ax[2].plot(t, pg[:, i], c=f"C{i}", lw=1.2, label=f"GT {lab}"); ax[2].plot(t, pa[:, i], c=f"C{i}", lw=0.8, ls="--")
ax[2].set_ylabel("position [m]"); ax[2].set_xlabel("time [s]"); ax[2].legend(ncol=3, fontsize=8)
plt.tight_layout(); plt.savefig(out, dpi=130)
print(f"saved {out}; scale {s:.2f}; {len(jumps)} jump frames; biggest at t =",
      ", ".join(f"{t[1:][j]:.1f}s ({step_e[j]:.1f} m)" for j in jumps[np.argsort(-step_e[jumps])][:5]))
