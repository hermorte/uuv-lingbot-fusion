"""Open LingBot-Map's own viewer (same colours, cameras, GLB export) with other poses.
All sources are shown in metres, viewer frame (up = -y), and points above the water column are removed.
  --source own   : LingBot-Map's own poses, global Sim(3) to the fused trajectory (no GT)
  --source fused : fused body poses (--poses, default pose graph) x R_bc, local metric scale
  --source gt    : GT poses x R_bc, local metric scale (reference)
Run in lingbot-env: cd ~/eval && python -m dvl_fusion.view_map --run Run16_... --source fused
then open http://localhost:<port> and use the viewer's GLB export.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser("~/lingbot-map"))
from .core import load_tum, umeyama
from .diagnose import load_gt_csv
from .imu_fusion import SIM, find_csv, nearest
from .repaint_map import local_scale

NED2ENU = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)   # viewer frame: x=East, y=Down, z=North (viewer up = -y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--tag", default="s1")
    ap.add_argument("--source", choices=["own", "fused", "gt"], default="fused")
    ap.add_argument("--poses", default="est_pose_graph.txt")
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--conf", type=float, default=1.5)
    ap.add_argument("--downsample", type=int, default=10)
    ap.add_argument("--point-size", type=float, default=0.0002)
    ap.add_argument("--surface-margin", type=float, default=3.0,
                    help="remove points more than this many metres above the highest camera position")
    ap.add_argument("--no-height-filter", action="store_true")
    a = ap.parse_args()

    base = os.path.expanduser(f"~/runs/{a.run}_{a.tag}"); res = os.path.join(base, "results")
    D = np.load(os.path.join(base, "lingbot_depth.npz"))
    depth, conf, Ks, imgs = D["depth"], D["depth_conf"], D["intrinsic"], D["images"]
    El = np.load(os.path.join(base, "lingbot_poses.npz"))["extrinsic"].astype(np.float64)
    Rl, tl = El[:, :, :3], El[:, :, 3]
    te, _, _ = load_tum(os.path.join(res, "est_lingbot.txt"))
    F, H, W = depth.shape[:3]
    R_bc = np.loadtxt(os.path.join(res, "R_bc.txt"))
    Cl = -np.einsum("nji,nj->ni", Rl, tl)
    tf, pf, Rf = load_tum(os.path.join(res, a.poses)); jf = nearest(tf, te); okf = np.abs(tf[jf] - te) < 0.05

    # metric world-to-camera (NED world) and depth scale per frame
    if a.source == "own":
        sA, RA, tA = umeyama(Cl[okf], pf[jf][okf], True)
        fi = np.arange(F); R = Rl @ RA.T; t = sA * tl - np.einsum("nij,j->ni", R, tA); s = np.full(F, sA)
    else:
        if a.source == "fused":
            fi = np.where(okf)[0]; Rwb, p = Rf[jf][okf], pf[jf][okf]
            s = local_scale(te[okf], Cl[okf], p, 10.0)
        else:
            tg, pg, Rb = load_gt_csv(find_csv(os.path.join(SIM, a.run, f"{a.run}_csv"), "basis_xx"))[:3]
            jg = nearest(tg, te); fi = np.arange(F); Rwb, p = Rb[jg], pg[jg]
            s = local_scale(te, Cl, p, 10.0)
        R = np.transpose(Rwb @ R_bc, (0, 2, 1)); t = -np.einsum("nij,nj->ni", R, p)
    R = R @ NED2ENU.T                                      # world -> ENU (z up), camera frame unchanged

    sel = np.arange(0, len(fi), a.frame_step)
    fi, R, t, s = fi[sel], R[sel], t[sel], s[sel].astype(np.float32)
    dep = depth[fi].astype(np.float32) * s[:, None, None, None]

    up_cam = np.einsum("nji,nj->ni", R, t)[:, 1]
    if not a.no_height_filter:
        zmax = up_cam.max() + a.surface_margin
        vv, uu = np.mgrid[0:H, 0:W].astype(np.float32)
        removed, samp = 0, []
        for i, k in enumerate(fi):
            K = Ks[k]; z = dep[i, ..., 0]
            X = (uu - K[0, 2]) / K[0, 0] * z; Y = (vv - K[1, 2]) / K[1, 1] * z
            up = -(R[i, 0, 1] * (X - t[i, 0]) + R[i, 1, 1] * (Y - t[i, 1]) + R[i, 2, 1] * (z - t[i, 2]))
            if i % 10 == 0: samp.append(up[::8, ::8].ravel())
            m = up > zmax; removed += int(m.sum()); z[m] = np.nan
        samp = np.concatenate(samp) - up_cam.max()
        print("point height above highest camera [m], percentiles 50/90/95/99:",
              " / ".join(f"{np.nanpercentile(samp, q):.1f}" for q in (50, 90, 95, 99)))
        print(f"height filter: removed {100 * removed / dep[..., 0].size:.1f}% of pixels "
              f"(> {a.surface_margin:.1f} m above highest camera)")

    pred = {
        "images": (imgs[fi].astype(np.float32) / 255.0).transpose(0, 3, 1, 2),
        "depth": dep,
        "depth_conf": conf[fi].astype(np.float32),
        "extrinsic": np.concatenate([R, t[:, :, None]], 2).astype(np.float32),
        "intrinsic": Ks[fi].astype(np.float32),
    }
    print(f"source={a.source}: {len(fi)} frames, metric scale median {np.median(s):.2f}, viewer frame (up = -y)")

    from lingbot_map.vis import PointCloudViewer
    viewer = PointCloudViewer(pred_dict=pred, port=a.port, init_conf_threshold=a.conf,
                              downsample_factor=a.downsample, point_size=a.point_size, mask_sky=False, image_folder=None)
    print(f"Viewer at http://localhost:{a.port}  (Ctrl+C to stop)")
    viewer.run()


if __name__ == "__main__":
    main()
