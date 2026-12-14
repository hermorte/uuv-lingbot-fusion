"""Where does the remaining error come from: LingBot rotations, LingBot translation directions, or the DVL?
  python -m dvl_fusion.diagnose --est est_lingbot.txt --gtcsv GT_*.csv --dvl DVL_*.csv --extrinsic R_cb.txt"""
import argparse, csv, glob
import numpy as np
from .core import integrate_body_displacement, load_dvl_csv, load_tum, umeyama


def load_gt_csv(path):
    rows = list(csv.reader(open(path))); n = len(rows[0])
    G = np.array([[float(x) for x in r[:n]] for r in rows[1:] if r])
    b = G[:, 7:16]
    Rb = np.stack([b[:, 0:3], b[:, 3:6], b[:, 6:9]], axis=2)
    U, _, Vt = np.linalg.svd(Rb); Rb = U @ Vt
    return G[:, 0], G[:, 1:4], Rb


def ang(Rm):
    return np.degrees(np.arccos(np.clip((np.trace(Rm, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--est", required=True); ap.add_argument("--gtcsv", required=True); ap.add_argument("--dvl", required=True)
    ap.add_argument("--extrinsic", required=True)
    a = ap.parse_args()
    t, p, R = load_tum(a.est)
    tg, pg, Rbg = load_gt_csv(sorted(glob.glob(a.gtcsv))[0])
    td, vd, _ = load_dvl_csv(sorted(glob.glob(a.dvl))[0])
    R_cb = np.loadtxt(a.extrinsic).reshape(3, 3)
    j = np.clip(np.searchsorted(tg, t), 1, len(tg) - 1); j = np.where(np.abs(tg[j - 1] - t) < np.abs(tg[j] - t), j - 1, j)
    G, Rb = pg[j], Rbg[j]; N = len(t)

    print("1) Rotation: angle of relative rotation over a lag, LingBot vs GT body (frame-independent)")
    for lag_s in [1, 10, 60]:
        L = max(1, int(round(lag_s / np.median(np.diff(t)))))
        if L >= N: continue
        a_lb = ang(np.einsum("nji,njk->nik", R[:-L], R[L:])); a_gt = ang(np.einsum("nji,njk->nik", Rb[:-L], Rb[L:]))
        d = np.abs(a_lb - a_gt)
        print(f"   lag {lag_s:3d} s: |difference| median {np.median(d):5.2f} deg, 90% {np.percentile(d, 90):5.2f} deg (GT turns median {np.median(a_gt):5.1f} deg)")

    Rwc_gt = np.einsum("nij,kj->nik", Rb, R_cb)
    M = np.einsum("nij,nkj->ik", Rwc_gt, R)
    U, _, Vt = np.linalg.svd(M); Ra = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    err = ang(np.einsum("nji,njk->nik", Rwc_gt, np.einsum("ij,njk->nik", Ra, R)))
    print(f"\n2) Absolute camera orientation after one constant alignment: median {np.median(err):.1f} deg, "
          f"90% {np.percentile(err, 90):.1f} deg, first/last 10% {np.median(err[:N // 10]):.1f} / {np.median(err[-N // 10:]):.1f} deg")

    print("\n3) Translation direction over 1 s, in the camera frame: LingBot vs GT (via extrinsic)")
    L = max(1, int(round(1.0 / np.median(np.diff(t)))))
    u = np.einsum("nji,nj->ni", R[:-L], p[L:] - p[:-L])
    w = np.einsum("ij,nkj,nk->ni", R_cb, Rb[:-L], G[L:] - G[:-L])
    ok = (np.linalg.norm(w, axis=1) > 0.1) & (np.linalg.norm(u, axis=1) > 1e-9)
    c = np.sum(u[ok] * w[ok], 1) / np.linalg.norm(u[ok], axis=1) / np.linalg.norm(w[ok], axis=1)
    da = np.degrees(np.arccos(np.clip(c, -1, 1)))
    print(f"   angle median {np.median(da):.1f} deg, 90% {np.percentile(da, 90):.1f} deg ({ok.sum()} segments)")

    print("\n4) DVL dead reckoning (positions from integrated DVL velocity), SE(3)-aligned to GT:")
    for name, Rot_i in [("with GT body rotations    ", Rb), ("with LingBot rotations    ", np.einsum("nij,jk->nik", R, R_cb))]:
        P = np.zeros((N, 3))
        for i in range(1, N):
            d = integrate_body_displacement(td, vd, t[i - 1], t[i])
            P[i] = P[i - 1] + (Rot_i[i - 1] @ d if d is not None else 0)
        s, Ru, tr = umeyama(P, G, with_scale=False)
        e = np.linalg.norm(P @ Ru.T + tr - G, axis=1)
        print(f"   {name} ATE SE(3) {np.sqrt(np.mean(e ** 2)):6.2f} m   (path {np.linalg.norm(np.diff(P, axis=0), axis=1).sum():.1f} m, "
              f"GT path {np.linalg.norm(np.diff(G, axis=0), axis=1).sum():.1f} m)")


if __name__ == "__main__":
    main()
