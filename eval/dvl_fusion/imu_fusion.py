"""Gyro + DVL + LingBot-Map fusion, evaluated against GT.
  A  LingBot-Map raw
  B  LingBot-Map + causal DVL scale (5 s path-length window)
  C  gyro + DVL dead reckoning (no vision)
  D  gyro rotation + LingBot translation direction + DVL step length
GT is used only for the initial attitude/position and for evaluation.
Usage: cd ~/eval && python -m dvl_fusion.imu_fusion --run Run14_DVLlog_IMUlog
"""
import argparse, glob, os
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
from .core import load_tum, load_dvl_csv, integrate_body_displacement, umeyama
from .check_imu import load_imu
from .diagnose import load_gt_csv

SIM = os.path.expanduser("~/SimEnvGoDot/.godot-home/data/godot/app_userdata/GogdotUUVSim/"
                         "SimulationOutput/UnderwaterOpticsTest")
PHASES = [(40, 66, "inside ship"), (90, 107, "bow turn"), (160, 192, "far-side turn")]


def find_csv(d, key):
    for f in sorted(glob.glob(os.path.join(d, "*.csv"))):
        with open(f) as fh:
            if key in fh.readline():
                return f
    raise FileNotFoundError(f"no csv with column '{key}' in {d}")


def nearest(tg, t):
    j = np.clip(np.searchsorted(tg, t), 1, len(tg) - 1)
    return np.where(np.abs(tg[j - 1] - t) < np.abs(tg[j] - t), j - 1, j)


def rot_angle(Ra, Rb):
    c = (np.einsum("nij,nij->n", Ra, Rb) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def integrate_gyro(ti, w):
    dt = np.diff(ti)
    inc = Rot.from_rotvec(w[:-1] * dt[:, None]).as_matrix()
    R = np.empty((len(ti), 3, 3)); R[0] = np.eye(3)
    for k in range(len(dt)):
        R[k + 1] = R[k] @ inc[k]
    return Slerp(ti, Rot.from_matrix(R))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", default="s1")
    ap.add_argument("--tmax", type=float, default=276.0, help="exclude spline-end snap")
    ap.add_argument("--window", type=float, default=5.0)
    ap.add_argument("--min-beams", type=int, default=3)
    ap.add_argument("--seg", type=float, default=1.0, help="LingBot chord length [s]")
    ap.add_argument("--causal", action="store_true", help="trailing instead of centred chords for D")
    a = ap.parse_args()

    cdir = os.path.join(SIM, a.run, f"{a.run}_csv")
    res = os.path.expanduser(f"~/runs/{a.run}_{a.tag}/results")
    gt_csv, imu_csv = find_csv(cdir, "basis_xx"), find_csv(cdir, "gyro_x")
    dvls = [f for f in sorted(glob.glob(os.path.join(cdir, "*.csv"))) if "dvl" in os.path.basename(f).lower()]
    if not dvls:
        raise FileNotFoundError(f"no DVL csv in {cdir}")
    print("GT ", os.path.basename(gt_csv), "| IMU", os.path.basename(imu_csv), "| DVL", os.path.basename(dvls[0]))

    tg, pg, Rb = load_gt_csv(gt_csv)[:3]
    te, pl, Rl = load_tum(os.path.join(res, "est_lingbot.txt"))
    ti, _, gyr = load_imu(imu_csv)
    td, vd, valid = load_dvl_csv(dvls[0], a.min_beams)
    keep = (te >= max(ti[0], td[0])) & (te <= min(ti[-1], td[-1], tg[-1]))
    te, pl, Rl = te[keep], pl[keep], Rl[keep]
    N, dt, jg = len(te), np.diff(te), nearest(tg, te)
    print(f"frames {N} ({te[0]:.1f}-{te[-1]:.1f} s), DVL bottom-lock {100 * valid.mean():.1f}% of samples")

    # gyro attitude, initialised from GT at first frame (stand-in for AHRS/compass)
    sl = integrate_gyro(ti, gyr)
    A0 = Rb[jg[0]] @ sl([te[0]]).as_matrix()[0].T
    Rg = A0 @ sl(te).as_matrix()
    Rm = A0 @ sl(0.5 * (te[1:] + te[:-1])).as_matrix()

    # per-frame steps
    dl = np.diff(pl, axis=0)                       # LingBot step, LingBot world
    dc = np.einsum("nji,nj->ni", Rl[:-1], dl)      # LingBot step, camera frame
    Ll = np.linalg.norm(dl, axis=1)
    db = np.zeros((N - 1, 3)); ok = np.zeros(N - 1, bool)
    for k in range(N - 1):
        d = integrate_body_displacement(td, vd, te[k], te[k + 1])
        m = (td >= te[k]) & (td <= te[k + 1])
        if d is not None:
            db[k] = d
            ok[k] = m.any() and valid[m].mean() > 0.5
    Ld = np.linalg.norm(db, axis=1)
    print(f"steps with DVL bottom-lock: {100 * ok.mean():.1f}%")

    # camera->body rotation from motion directions (no GT)
    big = ok & (Ld > 0.02) & (Ll > 0.1 * np.median(Ll[Ll > 0]))
    ub = db[big] / Ld[big, None]
    uc = dc[big] / np.linalg.norm(dc[big], axis=1)[:, None]
    U, _, Vt = np.linalg.svd(ub.T @ uc)
    R_bc = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    resid = np.degrees(np.arccos(np.clip(np.sum(ub * (uc @ R_bc.T), 1), -1, 1)))
    print("R_bc (camera->body) from data:\n", np.round(R_bc, 3))
    print(f"  direction residual median {np.median(resid):.1f} deg, 90% {np.percentile(resid, 90):.1f} deg ({big.sum()} steps)")

    # LingBot chords over --seg seconds: frame-to-frame LingBot poses are too jittery
    n = max(1, int(round(a.seg / np.median(dt))))
    half, nw = n // 2, int(round(a.window / np.median(dt)))

    # C: gyro + DVL dead reckoning
    pC = np.zeros((N, 3)); pC[0] = pg[jg[0]]; vhold = np.zeros(3)
    for k in range(N - 1):
        if ok[k]:
            vhold = db[k] / dt[k]; dC = db[k]
        else:
            dC = vhold * dt[k]
        pC[k + 1] = pC[k] + Rm[k] @ dC

    # B: causal scale = DVL path / LingBot chord path, n-frame chords within the last window
    s = np.full(N - 1, np.nan); last = np.nan
    for k in range(N - 1):
        ends = np.arange(k + 1, n - 1, -n)[: max(1, nw // n)]
        if len(ends):
            Lr = np.linalg.norm(pl[ends] - pl[ends - n], axis=1).sum()
            Dr = sum(Ld[i - n:i].sum() for i in ends)
            if Dr > 0.3 and Lr > 1e-9:
                last = Dr / Lr
        s[k] = last
    s[np.isnan(s)] = s[~np.isnan(s)][0] if (~np.isnan(s)).any() else 1.0
    pB = np.zeros((N, 3)); pB[0] = pl[0]
    for k in range(N - 1):
        pB[k + 1] = pB[k] + s[k] * dl[k]

    # D: direction from LingBot chord (camera -> body via R_bc -> world via gyro), length from DVL
    pD = np.zeros((N, 3)); pD[0] = pg[jg[0]]; nfall = 0; resD = []
    for k in range(N - 1):
        if a.causal:
            i0, i1 = max(0, k + 1 - n), k + 1
        else:
            i0, i1 = max(0, k - half), min(N - 1, k + 1 + half)
        im = (i0 + i1) // 2
        dir_w = Rg[im] @ R_bc @ (Rl[im].T @ (pl[i1] - pl[i0]))
        nd = np.linalg.norm(dir_w)
        if ok[k] and nd > 1e-9:
            dD = dir_w / nd * Ld[k]
            ref = Rm[k] @ db[k]
            if Ld[k] > 0.02:
                resD.append(np.degrees(np.arccos(np.clip(dD @ ref / (Ld[k] * np.linalg.norm(ref)), -1, 1))))
        elif ok[k]:
            dD = Rm[k] @ db[k]
        else:
            dD = dir_w * s[k] / (i1 - i0); nfall += 1
        pD[k + 1] = pD[k] + dD
    print(f"chords of {n} frames ({'trailing' if a.causal else 'centred'}): D direction vs DVL median "
          f"{np.median(resD):.1f} deg, 90% {np.percentile(resD, 90):.1f} deg")
    if nfall:
        print(f"D: {nfall} steps without DVL used LingBot chord x last scale")

    # evaluation
    mask = te <= a.tmax
    pgm = pg[jg]

    def ev(P, ws):
        sc, R, tr = umeyama(P[mask], pgm[mask], ws)
        Pa = sc * P @ R.T + tr
        e = np.linalg.norm(Pa - pgm, axis=1)
        return float(np.sqrt(np.mean(e[mask] ** 2))), sc, Pa, e

    V = {"A LingBot raw": pl, "B LingBot + DVL scale": pB,
         "C gyro + DVL (no vision)": pC, "D gyro + LingBot dir + DVL": pD}
    out = {}
    print(f"\nATE RMSE vs GT (t <= {a.tmax:.0f} s)        SE(3)      Sim(3) [scale]")
    for name, P in V.items():
        r3, _, Pa, e = ev(P, False); rs, sc, _, _ = ev(P, True)
        out[name] = (r3, Pa, e)
        print(f"  {name:28s} {r3:7.2f} m  {rs:7.2f} m [{sc:.3f}]")

    rgt = rot_angle(Rb[jg[:-1]], Rb[jg[1:]]) / dt
    rgy = rot_angle(Rg[:-1], Rg[1:]) / dt
    rli = rot_angle(Rl[:-1], Rl[1:]) / dt
    m2 = mask[1:]
    og = rot_angle(Rg, Rb[jg])
    ae = np.abs(rli - rgt)[m2]
    rgt_n = rot_angle(Rb[jg[:-n]], Rb[jg[n:]]) / (te[n:] - te[:-n])
    rli_n = rot_angle(Rl[:-n], Rl[n:]) / (te[n:] - te[:-n])
    print(f"LingBot per-frame rate error: median {np.median(ae):.2f} deg/s, 95% {np.percentile(ae, 95):.1f} deg/s; "
          f"over {a.seg:.0f} s baseline RMSE {np.sqrt(np.mean((rli_n - rgt_n)[mask[n:]] ** 2)):.2f} deg/s")
    print(f"\nrotation-rate error vs GT (RMSE): gyro {np.sqrt(np.mean((rgy - rgt)[m2] ** 2)):.3f} deg/s, "
          f"LingBot {np.sqrt(np.mean((rli - rgt)[m2] ** 2)):.3f} deg/s")
    print(f"gyro orientation error: max {og[mask].max():.2f} deg, at t={te[mask][-1]:.0f}s {og[mask][-1]:.2f} deg")

    def save(path, P, R):
        np.savetxt(path, np.column_stack([te, P, Rot.from_matrix(R).as_quat()]), fmt="%.6f",
                   header="t x y z qx qy qz qw  (body pose, GT world)")
    save(os.path.join(res, "est_imu_dr.txt"), pC, Rg)
    save(os.path.join(res, "est_imu_fused.txt"), pD, Rg)

    # figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"A LingBot raw": "0.55", "B LingBot + DVL scale": "tab:orange",
           "C gyro + DVL (no vision)": "tab:blue", "D gyro + LingBot dir + DVL": "tab:green"}
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    h, v = np.argsort(np.ptp(pgm[mask], 0))[::-1][:2]
    a0 = ax[0, 0]
    a0.plot(pgm[mask, h], pgm[mask, v], "k", lw=2.2, label="GT")
    for name, (r3, Pa, e) in out.items():
        a0.plot(Pa[mask, h], Pa[mask, v], color=col[name], lw=1.3,
                ls="--" if name.startswith("A") else "-", label=f"{name} ({r3:.2f} m)")
    a0.set_aspect("equal"); a0.set_title("Top view, SE(3)-aligned"); a0.legend(fontsize=8); a0.grid(alpha=.3)
    a1 = ax[0, 1]
    for name, (r3, Pa, e) in out.items():
        a1.plot(te[mask], e[mask], color=col[name], lw=1.2, label=name)
    a1.set_title("Position error over time (SE(3))"); a1.set_xlabel("t [s]"); a1.set_ylabel("m"); a1.grid(alpha=.3)
    a2 = ax[1, 0]
    a2.plot(te[1:][m2], rgt[m2], "k", lw=1.8, label="GT")
    a2.plot(te[1:][m2], rli[m2], color="0.55", lw=1, label="LingBot-Map")
    a2.plot(te[1:][m2], rgy[m2], color="tab:blue", lw=1, ls="--", label="gyro")
    a2.set_title("Rotation rate"); a2.set_xlabel("t [s]"); a2.set_ylabel("deg/s"); a2.grid(alpha=.3)
    a3 = ax[1, 1]
    a3.plot(te[mask], og[mask], color="tab:blue")
    a3.set_title("Gyro-only orientation error vs GT"); a3.set_xlabel("t [s]"); a3.set_ylabel("deg"); a3.grid(alpha=.3)
    for axx in (a1, a2, a3):
        for t0, t1, lab in PHASES:
            axx.axvspan(t0, t1, color="0.85", alpha=.5, lw=0)
        axx.legend(fontsize=8) if axx is not a3 else None
    fig.suptitle(f"{a.run}: gyro + DVL + LingBot-Map fusion (grey bands: inside ship, bow turn, far-side turn)")
    fig.tight_layout()
    figdir = os.path.expanduser("~/runs/figs"); os.makedirs(figdir, exist_ok=True)
    stem = os.path.join(figdir, f"{a.run.split('_')[0].lower()}_imu_fusion")
    fig.savefig(stem + ".png", dpi=150); fig.savefig(stem + ".pdf")
    print("\nsaved", stem + ".png/.pdf and est_imu_dr.txt / est_imu_fused.txt in", res)


if __name__ == "__main__":
    main()
