"""Pose-graph fusion with GTSAM.
Variables: one body pose per camera frame.
Factors:  prior on first pose (AHRS/compass stand-in, from GT)
          IMU+DVL odometry between consecutive frames (gyro dR, DVL dp)
          LingBot-Map relative poses at several baselines, in body frame via R_bc,
          metric via causal DVL scale, Cauchy-robust.
Optional degradation of the logged IMU/DVL signals to test whether vision limits drift.
Usage (fusion-env): cd ~/eval && python -m dvl_fusion.pose_graph --run Run14_DVLlog_IMUlog
"""
import argparse, glob, os
import numpy as np
import gtsam
from .core import load_tum, load_dvl_csv, integrate_body_displacement, umeyama
from .check_imu import load_imu
from .diagnose import load_gt_csv
from .imu_fusion import SIM, PHASES, find_csv, nearest, rot_angle, integrate_gyro


def pose(R, t):
    return gtsam.Pose3(gtsam.Rot3(np.asarray(R, float)), np.asarray(t, float))


def intervals(s):
    return [tuple(map(float, p.split("-"))) for p in s.split(",") if p.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--tag", default="s1")
    ap.add_argument("--tmax", type=float, default=276.0)
    ap.add_argument("--min-beams", type=int, default=3)
    ap.add_argument("--label", default="")
    ap.add_argument("--online", action="store_true", help="also run iSAM2 frame by frame (causal estimate)")
    ap.add_argument("--align", choices=["full", "start"], default="full",
                    help="full: best fit over the run (standard ATE); start: pinned at start, LingBot Sim(3) on first 10 s")
    g = ap.add_argument_group("degradation of logged signals")
    g.add_argument("--gyro-bias-dps", type=float, default=0.0, help="constant bias per axis [deg/s], random sign")
    g.add_argument("--gyro-noise-dps", type=float, default=0.0)
    g.add_argument("--dvl-scale-err", type=float, default=0.0, help="0.02 = DVL reads 2%% fast")
    g.add_argument("--dvl-noise", type=float, default=0.0, help="white noise per DVL sample [m/s]")
    g.add_argument("--dvl-dropout", default="", help="e.g. '90-110,160-192' [s] without bottom lock")
    g.add_argument("--seed", type=int, default=0)
    f = ap.add_argument_group("factor noise (odometry sigmas auto-scale with degradation if not given)")
    f.add_argument("--odo-rot-dps", type=float, default=None)
    f.add_argument("--odo-trans-rel", type=float, default=None)
    f.add_argument("--odo-trans-abs", type=float, default=None)
    f.add_argument("--lb-baselines", default="1,5,25", help="LingBot factor baselines [s], 'none' = no vision")
    f.add_argument("--lb-every", type=float, default=1.0)
    f.add_argument("--lb-rot-deg", type=float, default=5.0, help="per sqrt(baseline s)")
    f.add_argument("--lb-trans-rel", type=float, default=0.2)
    f.add_argument("--lb-trans-abs", type=float, default=0.05)
    f.add_argument("--cauchy", type=float, default=1.0)
    f.add_argument("--scale-window", type=float, default=10.0)
    f.add_argument("--no-dvl", action="store_true", help="vision + IMU only: DVL not used at all")
    f.add_argument("--scale-source", choices=["dvl", "imu", "oracle"], default="dvl",
                   help="LingBot scale: DVL path ratio, IMU accelerometer (vio_scale), or GT (upper bound)")
    f.add_argument("--imu-scale-window", type=float, default=40.0)
    f.add_argument("--rbc", default=None, help="camera->body rotation file (default results/R_bc.txt)")
    f.add_argument("--nodvl-trans-sigma", type=float, default=5.0, help="odometry translation sigma without DVL [m]")
    ap.add_argument("--depth-sigma", type=float, default=0.0, help="pressure sensor: absolute depth factor per frame, sigma [m]; 0 = off")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    # ---------- load
    cdir = os.path.join(SIM, a.run, f"{a.run}_csv")
    res = os.path.expanduser(f"~/runs/{a.run}_{a.tag}/results")
    gt_csv, imu_csv = find_csv(cdir, "basis_xx"), find_csv(cdir, "gyro_x")
    dvl_csv = [p for p in sorted(glob.glob(os.path.join(cdir, "*.csv"))) if "dvl" in os.path.basename(p).lower()][0]
    tg, pg, Rb = load_gt_csv(gt_csv)[:3]
    te, pl, Rl = load_tum(os.path.join(res, "est_lingbot.txt"))
    ti, acc, gyr = load_imu(imu_csv)
    td, vd, valid = load_dvl_csv(dvl_csv, a.min_beams)
    keep = (te >= max(ti[0], td[0])) & (te <= min(ti[-1], td[-1], tg[-1]))
    te, pl, Rl = te[keep], pl[keep], Rl[keep]
    N, dt, jg = len(te), np.diff(te), nearest(tg, te)
    md = float(np.median(dt))

    # ---------- degrade
    gyr = gyr + np.radians(a.gyro_bias_dps) * rng.choice([-1.0, 1.0], 3) \
              + np.radians(a.gyro_noise_dps) * rng.standard_normal(gyr.shape)
    vd = vd * (1 + a.dvl_scale_err) + a.dvl_noise * rng.standard_normal(vd.shape)
    valid = valid.copy()
    for t0, t1 in intervals(a.dvl_dropout):
        valid[(td >= t0) & (td <= t1)] = False

    # ---------- gyro attitude (init from GT at first frame)
    sl = integrate_gyro(ti, gyr)
    A0 = Rb[jg[0]] @ sl([te[0]]).as_matrix()[0].T
    Rg = A0 @ sl(te).as_matrix()
    Rm = A0 @ sl(0.5 * (te[1:] + te[:-1])).as_matrix()

    # ---------- DVL per step
    db = np.zeros((N - 1, 3)); ok = np.zeros(N - 1, bool)
    for k in range(N - 1):
        d = integrate_body_displacement(td, vd, te[k], te[k + 1])
        m = (td >= te[k]) & (td <= te[k + 1])
        if d is not None:
            db[k] = d; ok[k] = m.any() and valid[m].mean() > 0.5
    Ld = np.linalg.norm(db, axis=1)
    if a.no_dvl:
        ok[:] = False; db[:] = 0; Ld[:] = 0

    # ---------- dead reckoning (= odometry-only solution of the graph)
    pC = np.zeros((N, 3)); pC[0] = pg[jg[0]]; vhold = np.zeros(3); dk = np.zeros((N - 1, 3))
    for k in range(N - 1):
        if ok[k]:
            vhold = db[k] / dt[k]; d = db[k]
        else:
            d = vhold * dt[k]
        w = Rm[k] @ d; pC[k + 1] = pC[k] + w; dk[k] = Rg[k].T @ w

    # ---------- camera->body rotation from 1 s chords (no GT)
    n1 = max(1, int(round(1.0 / md)))
    UB, UC = [], []
    for i in range(N - 1 - n1):
        j = i + n1
        if not ok[i:j].all():
            continue
        ub, uc = Rg[i].T @ (pC[j] - pC[i]), Rl[i].T @ (pl[j] - pl[i])
        if np.linalg.norm(ub) > 0.1 and np.linalg.norm(uc) > 1e-9:
            UB.append(ub / np.linalg.norm(ub)); UC.append(uc / np.linalg.norm(uc))
    UB, UC = np.array(UB), np.array(UC)
    if a.rbc or a.no_dvl or len(UB) < 10:
        R_bc = np.loadtxt(a.rbc or os.path.join(res, "R_bc.txt")); rres = np.zeros(1)
    else:
        U, _, Vt = np.linalg.svd(UB.T @ UC)
        R_bc = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        rres = np.degrees(np.arccos(np.clip(np.sum(UB * (UC @ R_bc.T), 1), -1, 1)))

    if not (a.rbc or a.no_dvl or len(UB) < 10):
        np.savetxt(os.path.join(res, "R_bc.txt"), R_bc, fmt="%.6f")
    # ---------- causal DVL scale for LingBot (1 s chords within window)
    nw = int(round(a.scale_window / md)); s = np.full(N - 1, np.nan); last = np.nan
    for k in range(N - 1):
        Lr = Dr = 0.0
        for e in np.arange(k + 1, n1 - 1, -n1)[: max(1, nw // n1)]:
            if ok[e - n1:e].all():
                Lr += np.linalg.norm(pl[e] - pl[e - n1]); Dr += Ld[e - n1:e].sum()
        if Dr > 0.3 and Lr > 1e-9:
            last = Dr / Lr
        s[k] = last
    s[np.isnan(s)] = s[~np.isnan(s)][0] if (~np.isnan(s)).any() else 1.0
    if a.no_dvl and a.scale_source == "dvl":
        raise SystemExit("--no-dvl needs --scale-source imu or oracle")
    if a.scale_source != "dvl":
        if a.scale_source == "oracle":
            from .repaint_map import local_scale
            sf = local_scale(te, pl, pg[jg], 10.0)
        else:
            from .vio_scale import window_scale, cum, G
            Ri = A0 @ sl(ti).as_matrix()
            Pi = cum(cum(np.einsum("nij,nj->ni", Ri, acc) + G, ti), ti)
            Pt = np.stack([np.interp(te, ti, Pi[:, j]) for j in range(3)], 1)
            sf, _ = window_scale(te, pl, Rg, Rl, R_bc, Pt, a.imu_scale_window / 2)
            good = np.isfinite(sf) & (sf > 0)
            lo, hi = np.percentile(sf[good], [5, 95])
            sf = np.clip(np.interp(np.arange(N), np.where(good)[0], sf[good]), lo, hi)
        s = 0.5 * (sf[:-1] + sf[1:])
        print(f"scale source {a.scale_source}: median {np.median(s):.2f} [{s.min():.2f}-{s.max():.2f}]")
    if a.no_dvl:                                    # initial guess: gyro rotation x scaled LingBot steps
        pC = np.zeros((N, 3)); pC[0] = pg[jg[0]]
        for k in range(N - 1):
            pC[k + 1] = pC[k] + Rg[k] @ R_bc @ (Rl[k].T @ (pl[k + 1] - pl[k])) * s[k]
        dk[:] = 0.0

    # ---------- graph
    odo_rot = a.odo_rot_dps if a.odo_rot_dps is not None else 0.2 + 3 * a.gyro_bias_dps + 0.2 * a.gyro_noise_dps
    odo_rel = a.odo_trans_rel if a.odo_trans_rel is not None else 0.01 + 2 * abs(a.dvl_scale_err)
    odo_abs = a.odo_trans_abs if a.odo_trans_abs is not None else 0.002 + a.dvl_noise * md
    graph, init = gtsam.NonlinearFactorGraph(), gtsam.Values()
    for k in range(N):
        init.insert(k, pose(Rg[k], pC[k]))
    graph.add(gtsam.PriorFactorPose3(0, pose(Rg[0], pC[0]), gtsam.noiseModel.Diagonal.Sigmas(np.full(6, 1e-3))))
    for k in range(N - 1):
        sr = max(np.radians(odo_rot) * dt[k], 1e-5)
        st = odo_rel * np.linalg.norm(dk[k]) + odo_abs if ok[k] else (a.nodvl_trans_sigma if a.no_dvl else 0.2)
        graph.add(gtsam.BetweenFactorPose3(k, k + 1, pose(Rg[k].T @ Rg[k + 1], dk[k]),
                  gtsam.noiseModel.Diagonal.Sigmas(np.array([sr] * 3 + [st] * 3))))
    lbf = []
    bls = [] if a.lb_baselines.lower() == "none" else [float(x) for x in a.lb_baselines.split(",") if x]
    every = max(1, int(round(a.lb_every / md)))
    for B in bls:
        m = max(1, int(round(B / md)))
        for i in range(0, N - m, every):
            j = i + m
            Rc = Rl[i].T @ Rl[j]; tc = s[i:j].mean() * (Rl[i].T @ (pl[j] - pl[i]))
            Rbm, tbm = R_bc @ Rc @ R_bc.T, R_bc @ tc
            sr = np.radians(a.lb_rot_deg) * np.sqrt(B); st = a.lb_trans_rel * np.linalg.norm(tbm) + a.lb_trans_abs
            base = gtsam.noiseModel.Diagonal.Sigmas(np.array([sr] * 3 + [st] * 3))
            graph.add(gtsam.BetweenFactorPose3(i, j, pose(Rbm, tbm), gtsam.noiseModel.Robust.Create(
                gtsam.noiseModel.mEstimator.Cauchy.Create(a.cauchy), base)))
            lbf.append((i, j, Rbm, tbm, sr, st))
    if a.depth_sigma > 0:                           # pressure sensor: absolute depth (NED z) per frame
        from functools import partial
        def depth_err(z_meas, this, values, H):
            X = values.atPose3(this.keys()[0])
            if H is not None:
                J = np.zeros((1, 6)); J[0, 3:] = X.rotation().matrix()[2, :]; H[0] = J
            return np.array([X.translation()[2] - z_meas])
        zd = pg[jg, 2] + a.depth_sigma * rng.standard_normal(N)
        dn = gtsam.noiseModel.Isotropic.Sigma(1, a.depth_sigma)
        for k in range(N):
            graph.add(gtsam.CustomFactor(dn, [k], partial(depth_err, float(zd[k]))))
        print(f"depth sensor: {N} factors, sigma {a.depth_sigma} m")
    params = gtsam.LevenbergMarquardtParams(); params.setMaxIterations(100)
    result = gtsam.LevenbergMarquardtOptimizer(graph, init, params).optimize()
    pF = np.array([result.atPose3(k).translation() for k in range(N)])
    RF = np.array([result.atPose3(k).rotation().matrix() for k in range(N)])

    # ---------- online: iSAM2, adding each frame's factors when the frame arrives
    if a.online:
        import time
        groups = [[] for _ in range(N)]
        for fi in range(graph.size()):
            fac = graph.at(fi); groups[max(list(fac.keys()))].append(fac)
        ip = gtsam.ISAM2Params(); ip.setRelinearizeThreshold(0.01)
        try:
            ip.relinearizeSkip = 1
        except Exception:
            pass
        isam = gtsam.ISAM2(ip)
        pO = np.zeros((N, 3)); RO = np.zeros((N, 3, 3)); tup = []; last = None
        for k in range(N):
            nf, nv = gtsam.NonlinearFactorGraph(), gtsam.Values()
            for fac in groups[k]:
                nf.add(fac)
            guess = init.atPose3(0) if k == 0 else last.compose(init.atPose3(k - 1).between(init.atPose3(k)))
            nv.insert(k, guess)
            t0 = time.perf_counter(); isam.update(nf, nv); isam.update(); tup.append(time.perf_counter() - t0)
            last = isam.calculateEstimatePose3(k)          # what the vehicle knows at time t_k
            pO[k] = last.translation(); RO[k] = last.rotation().matrix()
        for _ in range(5):
            isam.update()
        fin = isam.calculateEstimate()
        pS = np.array([fin.atPose3(k).translation() for k in range(N)])
        RS = np.array([fin.atPose3(k).rotation().matrix() for k in range(N)])
        tup = 1000 * np.array(tup)
        print(f"iSAM2: update time per frame median {np.median(tup):.1f} ms, 95% {np.percentile(tup, 95):.1f} ms, "
              f"max {tup.max():.1f} ms (real-time budget at 5 Hz: 200 ms)")
        from scipy.spatial.transform import Rotation as _Rot
        np.savetxt(os.path.join(res, f"est_pose_graph_online{('_' + a.label) if a.label else ''}.txt"),
                   np.column_stack([te, pO, _Rot.from_matrix(RO).as_quat()]), fmt="%.6f",
                   header="t x y z qx qy qz qw  (online iSAM2 body pose at each frame time, GT world)")

    # ---------- LingBot factors that ended up down-weighted
    big = 0
    for i, j, Rbm, tbm, sr, st in lbf:
        rel = result.atPose3(i).between(result.atPose3(j))
        er = np.radians(rot_angle(rel.rotation().matrix()[None], Rbm[None])[0])
        et = np.linalg.norm(rel.translation() - tbm)
        big += np.hypot(er / sr, et / st) > 3

    # ---------- evaluation
    mask = te <= a.tmax; pgm = pg[jg]

    m0 = mask & (te <= te[0] + 10.0)

    def ev(P, ws):
        if a.align == "start":
            sc, R, tr = umeyama(P[m0], pgm[m0], True) if ws else (1.0, np.eye(3), np.zeros(3))
        else:
            sc, R, tr = umeyama(P[mask], pgm[mask], ws)
        Pa = sc * P @ R.T + tr
        e = np.linalg.norm(Pa - pgm, axis=1); return float(np.sqrt(np.mean(e[mask] ** 2))), sc, Pa, e

    print(f"{a.run}: {N} frames | degradation: gyro bias {a.gyro_bias_dps} deg/s, gyro noise {a.gyro_noise_dps} deg/s, "
          f"DVL scale err {a.dvl_scale_err:+.3f}, DVL noise {a.dvl_noise} m/s, dropouts '{a.dvl_dropout or 'none'}'")
    print(f"DVL ok on {100 * ok.mean():.1f}% of steps | R_bc residual median {np.median(rres):.1f} deg | "
          f"odometry sigmas: {odo_rot:.2f} deg/s, {100 * odo_rel:.1f}% + {1000 * odo_abs:.0f} mm")
    print(f"factors: {N - 1} odometry, {len(lbf)} LingBot (baselines {bls} s); "
          f"LingBot factors >3 sigma after optimisation: {big} ({100 * big / max(1, len(lbf)):.0f}%)")
    rA, sA, PA, eA = ev(pl, True)
    n1n, n2n = (("Gyro + LingBot steps (no graph)", "Pose graph IMU+LingBot (no DVL)") if a.no_dvl
                else ("IMU+DVL dead reckoning", "Pose graph IMU+DVL+LingBot"))
    rows = [(n1n, pC, Rg), (n2n, pF, RF)]
    if a.online:
        rows += [("Pose graph online (iSAM2)", pO, RO), ("iSAM2 final (smoothed)", pS, RS)]
    print(f"\nATE RMSE (t <= {a.tmax:.0f} s)            SE(3)     Sim(3) [scale]   orient. err max / end")
    print(f"  {'LingBot raw (oracle scale)':30s}     --    {rA:7.2f} m [{sA:.2f}]")
    out = {}
    for name, P, R in rows:
        r3, _, Pa, e = ev(P, False); rs, sc, _, _ = ev(P, True); oe = rot_angle(R, Rb[jg])
        out[name] = (r3, Pa, e, oe)
        print(f"  {name:30s} {r3:7.2f} m {rs:7.2f} m [{sc:.3f}]   {oe[mask].max():5.1f} / {oe[mask][-1]:5.1f} deg")

    if a.align == "start":
        L = np.linalg.norm(np.diff(pgm[mask], axis=0), axis=1).sum()
        for name, (r3, Pa, e, oe) in out.items():
            print(f"  {name:30s} final error {e[mask][-1]:.2f} m = {100 * e[mask][-1] / L:.2f}% of {L:.0f} m travelled")
    tag = f"_{a.label}" if a.label else ""
    np.savez(os.path.join(res, f"pg{tag}.npz"), te=te, gt=pgm, mask=mask, names=np.array(list(out)),
             traj=np.stack([out[n][1] for n in out]), err=np.stack([out[n][2] for n in out]),
             oerr=np.stack([out[n][3] for n in out]), ate=np.array([out[n][0] for n in out]),
             lb_traj=PA, lb_err=eA, lb_ate=rA, align=a.align)
    from scipy.spatial.transform import Rotation as Rot
    np.savetxt(os.path.join(res, f"est_pose_graph{tag}.txt"),
               np.column_stack([te, pF, Rot.from_matrix(RF).as_quat()]), fmt="%.6f",
               header="t x y z qx qy qz qw  (body pose, GT world)")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {n1n: "tab:blue", n2n: "tab:green", "Pose graph online (iSAM2)": "tab:red", "iSAM2 final (smoothed)": "tab:purple"}
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
    h, v = np.argsort(np.ptp(pgm[mask], 0))[::-1][:2]
    ax[0].plot(pgm[mask, h], pgm[mask, v], "k", lw=2.2, label="GT")
    ax[0].plot(PA[mask, h], PA[mask, v], color="0.6", lw=1, ls="--", label=f"LingBot raw, oracle Sim(3) ({rA:.2f} m)")
    for name, (r3, Pa, e, oe) in out.items():
        ax[0].plot(Pa[mask, h], Pa[mask, v], color=col[name], lw=1.3, label=f"{name} ({r3:.2f} m)")
    ax[0].set_aspect("equal"); ax[0].legend(fontsize=8); ax[0].set_title("Top view, " + ("start-anchored" if a.align == "start" else "SE(3)-aligned")); ax[0].grid(alpha=.3)
    for name, (r3, Pa, e, oe) in out.items():
        ax[1].plot(te[mask], e[mask], color=col[name], label=name)
        ax[2].plot(te[mask], oe[mask], color=col[name], label=name)
    ax[1].set_title("Position error [m]"); ax[2].set_title("Orientation error vs GT [deg]")
    for axx in ax[1:]:
        for t0, t1, _ in PHASES:
            axx.axvspan(t0, t1, color="0.85", alpha=.5, lw=0)
        for t0, t1 in intervals(a.dvl_dropout):
            axx.axvspan(t0, t1, color="tab:red", alpha=.15, lw=0)
        axx.set_xlabel("t [s]"); axx.grid(alpha=.3); axx.legend(fontsize=8)
    fig.suptitle(f"{a.run}{tag}: pose graph (grey: ship/turn phases, red: DVL dropout)")
    fig.tight_layout()
    stem = os.path.expanduser(f"~/runs/figs/{a.run.split('_')[0].lower()}_pose_graph{tag}")
    fig.savefig(stem + ".png", dpi=150); fig.savefig(stem + ".pdf"); print("\nsaved", stem + ".png/.pdf")


if __name__ == "__main__":
    main()
