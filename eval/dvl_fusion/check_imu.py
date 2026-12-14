"""Check a Godot IMU log (IMUToCSV) against ground truth from the same run.
  python -m dvl_fusion.check_imu --gtcsv GT_*.csv --imu IMU_*.csv"""
import argparse, csv, glob
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from .diagnose import load_gt_csv, ang


def load_imu(path):
    rows = list(csv.reader(open(path))); n = len(rows[0])
    D = np.array([[float(x) for x in r[:n]] for r in rows[1:] if r])
    return D[:, 0], D[:, 1:4], D[:, 4:7]


def procrustes(A, B):
    U, _, Vt = np.linalg.svd(A.T @ B)
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gtcsv", required=True); ap.add_argument("--imu", required=True)
    a = ap.parse_args()
    tg, pg, Rb = load_gt_csv(sorted(glob.glob(a.gtcsv))[0])
    ti, acc, gyr = load_imu(sorted(glob.glob(a.imu))[0])
    print(f"GT  {len(tg)} rows {tg[0]:.2f}-{tg[-1]:.2f} s ({1 / np.median(np.diff(tg)):.0f} Hz) | "
          f"IMU {len(ti)} rows {ti[0]:.2f}-{ti[-1]:.2f} s ({1 / np.median(np.diff(ti)):.0f} Hz)")

    rv_gt = Rot.from_matrix(np.einsum("nji,njk->nik", Rb[:-1], Rb[1:])).as_rotvec()
    def gyro_int(t0, t1, gy, off=0.0):
        m = (ti + off > t0) & (ti + off <= t1)
        return gy[m].sum(0) * np.median(np.diff(ti)) if m.any() else np.full(3, np.nan)
    best = None
    for off in np.arange(-0.3, 0.31, 0.02):
        rv_imu = np.array([gyro_int(tg[k], tg[k + 1], gyr, off) for k in range(len(tg) - 1)])
        ok = np.isfinite(rv_imu).all(1)
        Q = procrustes(rv_gt[ok], rv_imu[ok])
        r = np.sqrt(np.mean(np.sum((rv_gt[ok] - rv_imu[ok] @ Q.T) ** 2, 1)))
        if best is None or r < best[0]: best = (r, off, Q, rv_imu, ok)
    r, off, Q, rv_imu, ok = best
    vel_ = np.gradient(pg, tg, axis=0); fw_ = np.gradient(vel_, tg, axis=0) - np.array([0, 0, 9.81])
    fb_ = np.einsum("nji,nj->ni", Rb, fw_)
    ai_ = np.stack([np.interp(tg, ti + off, acc[:, c]) for c in range(3)], 1)
    Ag = rv_gt[ok] / np.sqrt(np.mean(rv_gt[ok] ** 2)); Bg = rv_imu[ok] / np.sqrt(np.mean(rv_imu[ok] ** 2))
    Aa = fb_ / np.sqrt(np.mean(fb_ ** 2)); Ba = ai_ / np.sqrt(np.mean(ai_ ** 2))
    Q = procrustes(np.vstack([Ag, Aa]), np.vstack([Bg, Ba]))
    dt = np.diff(tg)[ok][:, None]
    w_gt, w_imu = rv_gt[ok] / dt, (rv_imu[ok] @ Q.T) / dt
    err = w_imu - w_gt
    moving = np.linalg.norm(w_gt, axis=1) > np.radians(1)
    print(f"\n1) Gyro vs GT angular velocity (best time offset {off:+.2f} s)")
    print(f"   axis mapping Q (GT body <- IMU output):\n{np.round(Q, 2)}")
    print(f"   rate error RMSE {np.degrees(np.sqrt(np.mean(np.sum(err ** 2, 1)))):.3f} deg/s, "
          f"mean (bias) {np.round(np.degrees(err.mean(0)), 3)} deg/s, while turning (>1 deg/s): "
          f"{np.degrees(np.sqrt(np.mean(np.sum(err[moving] ** 2, 1)))):.3f} deg/s")
    print(f"   GT turn rate median {np.degrees(np.median(np.linalg.norm(w_gt, axis=1))):.2f} deg/s, max {np.degrees(np.linalg.norm(w_gt, axis=1).max()):.1f} deg/s")

    Rk = Rot.from_matrix(Rb[0]); Rint = []; dti = np.median(np.diff(ti)); k = 0
    for g_t in tg:
        while k < len(ti) and ti[k] + off <= g_t:
            Rk = Rk * Rot.from_rotvec(Q @ gyr[k] * dti); k += 1
        Rint.append(Rk.as_matrix())
    Rint = np.array(Rint)
    e = ang(np.einsum("nji,njk->nik", Rb, Rint))
    print(f"\n2) Gyro-only orientation over the run (no correction): error after 60 s {e[np.searchsorted(tg, tg[0] + 60)]:.2f} deg, "
          f"at end ({tg[-1] - tg[0]:.0f} s) {e[-1]:.2f} deg, max {e.max():.2f} deg")
    print("   (compare: LingBot-Map drifted ~20 deg per minute, 63 deg in the far-side turn)")

    vel = np.gradient(pg, tg, axis=0); accw = np.gradient(vel, tg, axis=0)
    f_body = np.einsum("nji,nj->ni", Rb, accw - np.array([0, 0, 9.81]))
    acc_i = np.stack([np.interp(tg, ti + off, acc[:, c]) for c in range(3)], 1) @ Q.T
    ea = acc_i - f_body
    print(f"\n3) Accelerometer vs GT specific force: RMSE {np.sqrt(np.mean(np.sum(ea ** 2, 1))):.3f} m/s^2, "
          f"mean {np.round(ea.mean(0), 3)} m/s^2, |f| IMU median {np.median(np.linalg.norm(acc_i, axis=1)):.2f} (gravity 9.81)")


if __name__ == "__main__":
    main()
