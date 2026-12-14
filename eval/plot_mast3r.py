"""Plot a MASt3R-SLAM keyframe trajectory (TUM, timestamps = idx/30) against GT (TUM, NED)."""
import argparse, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

def umeyama(X, Y):                      # Sim(3): Y ~ s R X + t
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, D, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0: S[2, 2] = -1
    R = U @ S @ Vt; s = np.trace(np.diag(D) @ S) / Xc.var(0).sum()
    return s, R, my - s * R @ mx

ap = argparse.ArgumentParser()
ap.add_argument("est"); ap.add_argument("--gt"); ap.add_argument("--hz", type=float, default=10)
ap.add_argument("--duration", type=float, default=285); ap.add_argument("--out", default="mast3r.png")
ap.add_argument("--title", default="MASt3R-SLAM")
a = ap.parse_args()

E = np.loadtxt(a.est); te = np.round(E[:, 0] * 30) / a.hz; pe = E[:, 1:4]
fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
msg = f"{len(E)} keyframes, tracked {te[0]:.1f}-{te[-1]:.1f} s of {a.duration:.0f} s ({100*(te[-1]-te[0])/a.duration:.0f}%)"

if a.gt:
    G = np.loadtxt(a.gt); tg = G[:, 0] - G[0, 0]; pg = G[:, 1:4]
    j = np.clip(np.searchsorted(tg, te), 1, len(tg) - 1)
    j = np.where(np.abs(tg[j - 1] - te) < np.abs(tg[j] - te), j - 1, j)
    s, R, t = umeyama(pe, pg[j]); pa = s * pe @ R.T + t
    err = np.linalg.norm(pa - pg[j], axis=1); rmse = np.sqrt((err**2).mean())
    msg += f", ATE RMSE (tracked part) {rmse:.2f} m, scale {s:.3f}"
    ax[0].plot(pg[:, 1], pg[:, 0], color="0.6", lw=1.5, label="GT")
    ax[0].plot(pa[:, 1], pa[:, 0], ".-", color="C1", ms=3, label="MASt3R-SLAM (Sim3)")
    ax[0].plot(pa[-1, 1], pa[-1, 0], "rx", ms=12, mew=3, label=f"lost at {te[-1]:.0f} s")
    ax[0].plot(pg[j[-1], 1], pg[j[-1], 0], "ro", mfc="none", ms=12)
    ax[0].set_xlabel("East [m]"); ax[0].set_ylabel("North [m]")
    for k, n in enumerate("NED"):
        ax[1].plot(tg, pg[:, k], color=f"C{k}", lw=1, alpha=.5)
        ax[1].plot(te, pa[:, k], ".", color=f"C{k}", ms=3, label=n)
    ax[1].set_ylabel("position [m] (line = GT, dots = est)")
    ax[2].plot(te, err, ".-", color="C3", ms=3); ax[2].set_ylabel("position error [m]")
    ax[2].set_xlim(0, a.duration)
else:
    ax[0].plot(pe[:, 0], pe[:, 2], ".-", ms=3); ax[0].set_xlabel("x"); ax[0].set_ylabel("z")
    for k, n in enumerate("xyz"): ax[1].plot(te, pe[:, k], ".", ms=3, label=n)
    ax[2].plot(te[1:], np.diff(te), "."); ax[2].set_ylabel("time between keyframes [s]")
for x in ax[1:]: x.axvline(te[-1], color="r", ls="--"); x.set_xlabel("time [s]"); x.grid(alpha=.3)
ax[0].axis("equal"); ax[0].grid(alpha=.3); ax[0].legend(); ax[1].legend()
fig.suptitle(f"{a.title}: {msg}"); fig.tight_layout(); fig.savefig(a.out, dpi=130)
print(msg, "->", a.out)
