"""python -m dvl_fusion.run --est est_lingbot.txt --dvl "DVL_*.csv" --out est_lingbot_dvl.txt [--gt gt_tum.txt]
   [--extrinsic auto|frd|identity|R.txt] [--estimator path|ls] [--window 5] [--alpha 0] [--bottom-track-only]"""
import argparse, glob
import numpy as np
from .core import FusionConfig, R_CB_FRD, ate, calibrate_extrinsic, fuse, load_dvl_csv, load_tum, save_tum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--est", required=True); ap.add_argument("--dvl", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--gt"); ap.add_argument("--extrinsic", default="auto")
    ap.add_argument("--estimator", default="path", choices=["path", "ls"])
    ap.add_argument("--window", type=float, default=5.0); ap.add_argument("--seg", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=2.0); ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--bottom-track-only", action="store_true"); ap.add_argument("--dvl-time-offset", type=float, default=0.0)
    a = ap.parse_args()

    t, p, R = load_tum(a.est)
    t_d, v_d, valid = load_dvl_csv(sorted(glob.glob(a.dvl))[0], min_valid_beams=3 if a.bottom_track_only else 0)
    t_d = t_d + a.dvl_time_offset
    print(f"LingBot: {len(t)} poses {t[0]:.2f}-{t[-1]:.2f} s | DVL: {len(t_d)} samples {t_d[0]:.2f}-{t_d[-1]:.2f} s, {100 * valid.mean():.0f}% kept")
    t_d, v_d = t_d[valid], v_d[valid]
    if a.extrinsic == "auto":
        R_cb, res, n = calibrate_extrinsic(t, p, R, t_d, v_d, seg_dt=a.seg)
        ang = np.degrees(np.arccos(np.clip((np.trace(R_cb @ R_CB_FRD.T) - 1) / 2, -1, 1)))
        print(f"R_cb (auto, {n} segments, median direction residual {res:.1f} deg, {ang:.1f} deg from FRD preset):\n{np.round(R_cb, 3)}")
    elif a.extrinsic == "frd": R_cb = R_CB_FRD
    elif a.extrinsic == "identity": R_cb = np.eye(3)
    else: R_cb = np.loadtxt(a.extrinsic).reshape(3, 3)

    cfg = FusionConfig(window_s=a.window, seg_dt=a.seg, estimator=a.estimator, tau_s=a.tau, alpha=a.alpha, R_cb=R_cb)
    P, scale, info = fuse(t, p, R, t_d, v_d, cfg)
    save_tum(a.out, t, P, R)
    np.savetxt(a.out.replace(".txt", "_scale.csv"), np.c_[t, scale], delimiter=",", header="t,scale", comments="", fmt="%.6f")
    sc = scale[np.isfinite(scale)]
    print(f"scale [m per LingBot unit]: median {np.median(sc):.3f}, 5-95% {np.percentile(sc, 5):.3f}-{np.percentile(sc, 95):.3f}")
    print("saved", a.out)
    if a.gt:
        tg, pg, _ = load_tum(a.gt)
        for name, pe in [("LingBot raw", p), ("LingBot + DVL", P)]:
            sim3, s = ate(t, pe, tg, pg, True); se3, _ = ate(t, pe, tg, pg, False)
            print(f"{name:15s}  ATE Sim(3) {sim3:6.2f} m (fitted scale {s:6.3f})   ATE SE(3) {se3:6.2f} m")


if __name__ == "__main__":
    main()
