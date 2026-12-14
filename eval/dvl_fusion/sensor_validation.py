"""Sensor validation figure: simulated gyroscope and DVL against rates/velocities derived from ground truth.
Run (fusion-env): cd ~/eval && python -m dvl_fusion.sensor_validation"""
import glob, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
from .core import load_dvl_csv
from .check_imu import load_imu
from .diagnose import load_gt_csv
from .imu_fusion import SIM, find_csv
from matplotlib.lines import Line2D
from .paper_figs import style, save, BLUE, INK2, COL2
GTC = "#bdbdbd"

RUNS = [("Run14_DVLlog_IMUlog", "Ideal sensors (Run 14)"),
        ("Run15_degraded_DVLlog_IMUlog", "Realistic noise (Run 15)")]
TMAX = 276.0

def gt_body_rates(tg, pg, Rb):
    dt = np.diff(tg)
    rel = np.einsum("nji,njk->nik", Rb[:-1], Rb[1:])
    w = Rot.from_matrix(rel).as_rotvec() / dt[:, None]
    tw = 0.5 * (tg[:-1] + tg[1:])
    v_b = np.einsum("nji,nj->ni", Rb, np.gradient(pg, tg, axis=0))
    return tw, w, tg, v_b

def load(run):
    cdir = os.path.join(SIM, run, f"{run}_csv")
    tg, pg, Rb = load_gt_csv(find_csv(cdir, "basis_xx"))[:3]
    ti, acc, gyr = load_imu(find_csv(cdir, "gyro_x"))
    dvl = [p for p in sorted(glob.glob(os.path.join(cdir, "*.csv"))) if "dvl" in os.path.basename(p).lower()][0]
    td, vd, valid = load_dvl_csv(dvl, 3)
    return tg, pg, Rb, ti, gyr, td, vd, valid

def compare(t_ref, x_ref, t_s, x_s, name, unit):
    m = (t_s >= max(t_ref[0], 0)) & (t_s <= min(t_ref[-1], TMAX))
    ref = np.stack([np.interp(t_s[m], t_ref, x_ref[:, k]) for k in range(3)], 1)
    d = x_s[m] - ref
    print(f"  {name:5s} sensor - GT per axis [{unit}]: mean {np.round(d.mean(0), 4)} | RMS {np.round(np.sqrt((d ** 2).mean(0)), 4)}"
          f" | GT signal RMS {np.round(np.sqrt((ref ** 2).mean(0)), 4)}")
    return m, ref

def main():
    style()
    fig, ax = plt.subplots(2, 2, figsize=(COL2, 3.6), sharex=True)
    for c, (run, title) in enumerate(RUNS):
        print(run)
        tg, pg, Rb, ti, gyr, td, vd, valid = load(run)
        tw, w, tv, vb = gt_body_rates(tg, pg, Rb)
        mi, wref = compare(tw, w, ti, gyr, "gyro", "rad/s")
        md, vref = compare(tv, vb, td, vd, "DVL", "m/s")
        k = np.searchsorted(tg, ti) - 1; ok = (k >= 0) & (k < len(tw)) & (ti <= TMAX)
        cnt = np.bincount(k[ok], None, len(tw))
        gm = np.stack([np.bincount(k[ok], gyr[ok, j], len(tw)) / np.maximum(cnt, 1) for j in range(3)], 1)
        d = gm[cnt > 0] - w[cnt > 0]
        print(f"  gyro averaged over GT intervals: RMS diff {np.round(np.sqrt((d ** 2).mean(0)), 4)} rad/s, mean {np.round(d.mean(0), 5)} rad/s")
        print(f"  DVL bottom lock (>=3 beams) on {100 * valid.mean():.1f}% of samples | IMU {1/np.median(np.diff(ti)):.0f} Hz | DVL {1/np.median(np.diff(td)):.0f} Hz")
        a = ax[0, c]
        a.plot(ti[mi], np.degrees(wref[:, 2]), color=GTC, lw=2.4, zorder=2)
        a.plot(ti[mi], np.degrees(gyr[mi, 2]), color=BLUE, lw=0.6, zorder=3)
        a.set_title(title); a.set_ylabel("Yaw rate [deg/s]")
        a = ax[1, c]
        a.plot(td[md], np.linalg.norm(vref, axis=1), color=GTC, lw=2.4, zorder=2)
        a.plot(td[md], np.linalg.norm(vd[md], axis=1), color=BLUE, lw=0.6, zorder=3)
        a.set_ylabel("Speed [m/s]"); a.set_xlabel("Time [s]")
    fig.legend([Line2D([], [], color=BLUE, lw=1.2), Line2D([], [], color=GTC, lw=2.4)],
               ["Simulated sensor (gyroscope, DVL)", "Derived from ground truth"],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig_sensor_validation")

if __name__ == "__main__":
    main()
