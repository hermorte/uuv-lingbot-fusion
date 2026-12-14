"""Visual-inertial scale: can the IMU alone (no DVL) give LingBot-Map metric scale?
Per sliding window, least squares for s, v0, c in
    s * (q_k - q_0) = v0 * tau + 0.5 * c * tau^2 + D_k
  q_k : LingBot camera centres rotated into the gyro world (rotation fitted per window)
  D_k : double integral of IMU world acceleration a = R f + g (R from gyro, initial attitude from GT)
  c   : constant world-frame acceleration error (accelerometer bias + gravity leakage from tilt error)
Compared with the true local scale (LingBot -> GT) and the DVL-based scale.
Usage: cd ~/eval && python -m dvl_fusion.vio_scale --run Run15_degraded_DVLlog_IMUlog
"""
import argparse, glob, os
import numpy as np
from .core import load_tum, load_dvl_csv, integrate_body_displacement
from .check_imu import load_imu
from .diagnose import load_gt_csv
from .imu_fusion import SIM, PHASES, find_csv, nearest, integrate_gyro
from .repaint_map import local_scale

G = np.array([0.0, 0.0, 9.81])            # NED gravity: a = R f + g


def cum(x, t):
    return np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(0.5 * (x[1:] + x[:-1]) * np.diff(t)[:, None], 0)])


def window_scale(te, q_all, Rg, Rl, R_bc, P, half):
    s = np.full(len(te), np.nan); sd = np.full(len(te), np.nan)
    for k in range(len(te)):
        idx = np.where(np.abs(te - te[k]) <= half)[0]
        if len(idx) < 10: continue
        U, _, Vt = np.linalg.svd(np.einsum("nij,jk,nlk->il", Rg[idx], R_bc, Rl[idx]))
        R_wl = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        q = q_all[idx] @ R_wl.T
        dq, tau, D = q - q[0], te[idx] - te[idx[0]], P[idx] - P[idx[0]]
        n = len(idx); A = np.zeros((3 * n, 7)); A[:, 0] = dq.ravel()
        for ax in range(3):
            A[ax::3, 1 + ax] = -tau; A[ax::3, 4 + ax] = -0.5 * tau ** 2
        x, res, rank, _ = np.linalg.lstsq(A, D.ravel(), rcond=None)
        if rank < 7: continue
        r = D.ravel() - A @ x; sig2 = r @ r / max(1, 3 * n - 7)
        cov = sig2 * np.linalg.inv(A.T @ A)
        s[k], sd[k] = x[0], np.sqrt(max(cov[0, 0], 0))
    return s, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--tag", default="s1")
    ap.add_argument("--windows", default="10,20,40", help="window lengths [s]")
    ap.add_argument("--rbc", default=None, help="R_bc file (default results/R_bc.txt)")
    ap.add_argument("--tmax", type=float, default=276.0)
    a = ap.parse_args()

    cdir = os.path.join(SIM, a.run, f"{a.run}_csv")
    res = os.path.expanduser(f"~/runs/{a.run}_{a.tag}/results")
    te, pl, Rl = load_tum(os.path.join(res, "est_lingbot.txt"))       # camera centres + c2w (LingBot units)
    tg, pg, Rb = load_gt_csv(find_csv(cdir, "basis_xx"))[:3]
    ti, acc, gyr = load_imu(find_csv(cdir, "gyro_x"))
    R_bc = np.loadtxt(a.rbc or os.path.join(res, "R_bc.txt"))
    keep = (te >= ti[0]) & (te <= min(ti[-1], tg[-1])); te, pl, Rl = te[keep], pl[keep], Rl[keep]
    jg = nearest(tg, te)

    sl = integrate_gyro(ti, gyr)
    A0 = Rb[jg[0]] @ sl([te[0]]).as_matrix()[0].T
    Ri = A0 @ sl(ti).as_matrix(); Rg = A0 @ sl(te).as_matrix()
    aw = np.einsum("nij,nj->ni", Ri, acc) + G                         # world acceleration from IMU
    Pi = cum(cum(aw, ti), ti)
    P = np.stack([np.interp(te, ti, Pi[:, k]) for k in range(3)], 1)

    # DVL path-ratio scale for reference (DVL path / LingBot 1 s-chord path, +-5 s)
    dvls = [p for p in sorted(glob.glob(os.path.join(cdir, "*.csv"))) if "dvl" in os.path.basename(p).lower()]
    sD = None
    if dvls:
        td, vd, valid = load_dvl_csv(dvls[0], 3)
        Ld = np.zeros(len(te) - 1)
        for k in range(len(te) - 1):
            d = integrate_body_displacement(td, vd, te[k], te[k + 1])
            Ld[k] = np.linalg.norm(d) if d is not None else np.nan
        n1 = 5; sD = np.full(len(te), np.nan)
        for k in range(len(te)):
            i0 = max(0, np.searchsorted(te, te[k] - 5)); i1 = min(len(te) - 1, np.searchsorted(te, te[k] + 5))
            js = np.arange(i0, i1 - n1 + 1, n1)
            if len(js) < 2: continue
            path_l = np.linalg.norm(pl[js + n1] - pl[js], axis=1).sum()
            path_d = np.nansum([Ld[j:j + n1].sum() for j in js])
            if path_l > 1e-9: sD[k] = path_d / path_l

    mask = te <= a.tmax
    wins = [float(w) for w in a.windows.split(",")]
    sG = {}; sI = {}
    print(f"{a.run}: LingBot -> metric scale estimated from IMU only (no DVL), sliding windows")
    print(f"{'window':>7s} {'median |err|':>13s} {'within 10%':>11s} {'within 25%':>11s} {'median s_IMU':>13s} {'median s_GT':>12s}")
    for W in wins:
        sG[W] = local_scale(te, pl, pg[jg], W / 2)
        s, sd = window_scale(te, pl, Rg, Rl, R_bc, P, W / 2); sI[W] = (s, sd)
        ok = mask & np.isfinite(s); e = np.abs(s[ok] / sG[W][ok] - 1)
        print(f"{W:6.0f}s {100 * np.median(e):12.1f}% {100 * (e < 0.1).mean():10.0f}% {100 * (e < 0.25).mean():10.0f}% "
              f"{np.median(s[ok]):13.2f} {np.median(sG[W][ok]):12.2f}")
    if sD is not None:
        ok = mask & np.isfinite(sD); e = np.abs(sD[ok] / sG[wins[0]][ok] - 1)
        print(f"  DVL (10 s window, for comparison): median |err| {100 * np.median(e):.1f}%, within 10%: {100 * (e < 0.1).mean():.0f}%")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(wins) + 1, 1, figsize=(13, 3.2 * (len(wins) + 1)), sharex=True)
    for i, W in enumerate(wins):
        s, sd = sI[W]
        ax[i].fill_between(te, s - sd, s + sd, color="tab:green", alpha=.2, lw=0)
        ax[i].plot(te, s, color="tab:green", lw=1, label=f"IMU-only scale ({W:.0f} s window)")
        ax[i].plot(te, sG[W], "k", lw=1.6, label="true local scale (GT)")
        if sD is not None and i == 0: ax[i].plot(te, sD, color="tab:orange", lw=1, label="DVL scale (10 s)")
        med = np.nanmedian(sG[W]); ax[i].set_ylim(0, 3 * med); ax[i].set_ylabel("scale"); ax[i].legend(fontsize=8, loc="upper right")
    acc_h = np.linalg.norm(np.gradient(np.gradient(pg[jg], te, axis=0), te, axis=0), axis=1)
    ax[-1].plot(te, acc_h, color="0.4", lw=0.8); ax[-1].set_ylabel("|GT accel| [m/s²]"); ax[-1].set_xlabel("t [s]")
    ax[-1].set_ylim(0, np.percentile(acc_h, 99))
    for axx in ax:
        for t0, t1, _ in PHASES: axx.axvspan(t0, t1, color="0.85", alpha=.5, lw=0)
        axx.grid(alpha=.3)
    fig.suptitle(f"{a.run}: can the IMU alone give LingBot-Map metric scale? (bottom: excitation)")
    fig.tight_layout(); out = os.path.expanduser(f"~/runs/figs/{a.run.split('_')[0].lower()}_vio_scale.png")
    fig.savefig(out, dpi=130); print("saved", out)


if __name__ == "__main__":
    main()
