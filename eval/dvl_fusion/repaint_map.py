"""Repaint LingBot-Map's per-frame depth with different poses and compare the maps.
Clouds (same depth, different poses):
  lingbot_own : LingBot poses, global Sim(3) to the fused trajectory (no GT)
  fused       : poses from --poses (pose graph / DR), local metric scale
  gt_poses    : GT poses (reference = best possible map from this depth)
Usage (fusion-env): cd ~/eval && python -m dvl_fusion.repaint_map --run Run14_DVLlog_IMUlog
"""
import argparse, os
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from .core import load_tum, umeyama
from .diagnose import load_gt_csv
from .imu_fusion import SIM, find_csv, nearest


def local_scale(t, src, dst, half):
    s = np.full(len(t), np.nan)
    for k in range(len(t)):
        m = np.abs(t - t[k]) <= half
        if m.sum() >= 5 and np.ptp(dst[m], 0).max() > 0.3:
            s[k] = umeyama(src[m], dst[m], True)[0]
    lo, hi = np.nanpercentile(s, [2, 98]); s = np.clip(s, lo, hi)
    idx = np.arange(len(s)); good = ~np.isnan(s)
    return np.interp(idx, idx[good], s[good])


def voxel(P, C, v):
    _, i = np.unique(np.floor(P / v).astype(np.int64), axis=0, return_index=True)
    return P[i], C[i]


def write_ply(path, P, C):
    a = np.empty(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    a["x"], a["y"], a["z"] = P.T; a["r"], a["g"], a["b"] = C.T
    hdr = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\n"
           "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n") % len(P)
    with open(path, "wb") as f:
        f.write(hdr.encode()); a.tofile(f)


def chamfer(A, B, rng, n=300000, thr=0.10):
    A = A[rng.choice(len(A), min(n, len(A)), replace=False)]; B = B[rng.choice(len(B), min(n, len(B)), replace=False)]
    dA = cKDTree(B).query(A, workers=-1)[0]; dB = cKDTree(A).query(B, workers=-1)[0]
    return dA.mean(), dB.mean(), 100 * (dA < thr).mean(), 100 * (dB < thr).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--tag", default="s1")
    ap.add_argument("--poses", default="est_pose_graph.txt", help="fused body poses in results/")
    ap.add_argument("--frame-step", type=int, default=5); ap.add_argument("--px", type=int, default=4)
    ap.add_argument("--conf", type=float, default=2.0); ap.add_argument("--max-range", type=float, default=8.0)
    ap.add_argument("--voxel", type=float, default=0.03); ap.add_argument("--scale-half", type=float, default=10.0)
    ap.add_argument("--vfov", type=float, default=None, help="use true intrinsics with this vertical FOV [deg]")
    a = ap.parse_args(); rng = np.random.default_rng(0)

    base = os.path.expanduser(f"~/runs/{a.run}_{a.tag}"); res = os.path.join(base, "results")
    D = np.load(os.path.join(base, "lingbot_depth.npz"))
    depth, conf, Ks, imgs = D["depth"][..., 0], D["depth_conf"], D["intrinsic"].copy(), D["images"]
    E = np.load(os.path.join(base, "lingbot_poses.npz"))["extrinsic"].astype(np.float64)   # w2c, LingBot units
    te, _, _ = load_tum(os.path.join(res, "est_lingbot.txt"))
    F, H, W = depth.shape
    if a.vfov:
        fy = (H / 2) / np.tan(np.radians(a.vfov) / 2)
        Ks[:] = np.array([[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1]])
    R_bc = np.loadtxt(os.path.join(res, "R_bc.txt"))
    Rw2c, tw2c = E[:, :, :3], E[:, :, 3]
    Cl = -np.einsum("nji,nj->ni", Rw2c, tw2c)                    # LingBot camera centres
    tf, pf, Rf = load_tum(os.path.join(res, a.poses))
    jf = nearest(tf, te); okf = np.abs(tf[jf] - te) < 0.05
    tg, pg, Rb = load_gt_csv(find_csv(os.path.join(SIM, a.run, f"{a.run}_csv"), "basis_xx"))[:3]
    jg = nearest(tg, te)
    print(f"{F} frames {W}x{H}, fused poses for {okf.sum()} | fused vs GT position (no alignment) "
          f"RMSE {np.sqrt(np.mean(np.sum((pf[jf][okf] - pg[jg][okf]) ** 2, 1))):.2f} m")

    sF = local_scale(te[okf], Cl[okf], pf[jf][okf], a.scale_half)
    sFa = np.full(F, np.nan); sFa[okf] = sF
    sG = local_scale(te, Cl, pg[jg], a.scale_half)
    sA, RA, tA = umeyama(Cl[okf], pf[jf][okf], True)
    print(f"LingBot->metric scale: global {sA:.2f}, local fused {np.nanmedian(sF):.2f} "
          f"[{np.nanmin(sF):.2f}-{np.nanmax(sF):.2f}], local GT {np.median(sG):.2f}")

    vv, uu = np.mgrid[0:H:a.px, 0:W:a.px].astype(np.float32)
    clouds = {"lingbot_own": ([], []), "fused": ([], []), "gt_poses": ([], [])}
    for k in range(0, F, a.frame_step):
        z = depth[k, ::a.px, ::a.px].astype(np.float32); c = conf[k, ::a.px, ::a.px].astype(np.float32)
        K = Ks[k]
        P = np.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], -1).reshape(-1, 3)
        m = (c.reshape(-1) >= a.conf) & (z.reshape(-1) > 0)
        P, col = P[m], imgs[k, ::a.px, ::a.px].reshape(-1, 3)[m]
        # 1) LingBot own pose -> LingBot world -> metric frame of fused trajectory
        Xl = (P - tw2c[k]) @ Rw2c[k]
        X1 = sA * Xl @ RA.T + tA; r1 = sA * P[:, 2] <= a.max_range
        clouds["lingbot_own"][0].append(X1[r1]); clouds["lingbot_own"][1].append(col[r1])
        # 2) fused body pose x R_bc, local scale
        if okf[k]:
            s = sFa[k]; Rwc = Rf[jf[k]] @ R_bc; r2 = s * P[:, 2] <= a.max_range
            X2 = s * P @ Rwc.T + pf[jf[k]]
            clouds["fused"][0].append(X2[r2]); clouds["fused"][1].append(col[r2])
        # 3) GT body pose x R_bc, local GT scale
        s = sG[k]; Rwc = Rb[jg[k]] @ R_bc; r3 = s * P[:, 2] <= a.max_range
        X3 = s * P @ Rwc.T + pg[jg[k]]
        clouds["gt_poses"][0].append(X3[r3]); clouds["gt_poses"][1].append(col[r3])

    out = {}
    for name, (Ps, Cs) in clouds.items():
        P, C = voxel(np.concatenate(Ps), np.concatenate(Cs), a.voxel)
        out[name] = P
        path = os.path.join(res, f"map_{name}.ply"); write_ply(path, P, C)
        print(f"  {name:12s} {len(P):9d} points -> {path}")
    print(f"\nvs GT-pose map (same depth; isolates pose error)   mean dist  ->ref / ref->   within 10 cm")
    for name in ("lingbot_own", "fused"):
        d1, d2, p1, p2 = chamfer(out[name], out["gt_poses"], rng)
        print(f"  {name:12s}                                  {d1:6.3f} m / {d2:6.3f} m    {p1:4.0f}% / {p2:4.0f}%")


if __name__ == "__main__":
    main()
