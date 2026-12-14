"""TSDF fusion of LingBot-Map depth with different poses -> coloured meshes (.ply + Y-up .glb).
  own   : LingBot poses, global Sim(3) to the fused trajectory (metric, no GT)
  fused : pose-graph body poses x R_bc, local DVL-based scale
  gt    : GT poses x R_bc (reference)
Uses Open3D's tensor VoxelBlockGrid (the legacy ScalableTSDFVolume returns empty meshes in open3d 0.20).
Usage (fusion-env): cd ~/eval && python -m dvl_fusion.tsdf_map --run Run14_DVLlog_IMUlog
"""
import argparse, os, time
import numpy as np
import open3d as o3d
import open3d.core as o3c
import trimesh
from .core import load_tum, umeyama
from .diagnose import load_gt_csv
from .imu_fusion import SIM, find_csv, nearest
from .repaint_map import local_scale, chamfer

YUP = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], float)   # NED -> (East, Up, South) for glb viewers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--tag", default="s1")
    ap.add_argument("--sources", default="own,fused,gt")
    ap.add_argument("--poses", default="est_pose_graph.txt")
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument("--conf", type=float, default=1.0, help="keep pixels with conf > this (viewer default 1.0)")
    ap.add_argument("--voxel", type=float, default=0.04)
    ap.add_argument("--trunc-mult", type=float, default=4.0, help="truncation = trunc-mult x voxel")
    ap.add_argument("--max-depth", type=float, default=12.0)
    ap.add_argument("--min-weight", type=float, default=2.0, help="voxels seen fewer times are dropped")
    ap.add_argument("--min-cluster", type=int, default=300, help="drop mesh islands with fewer triangles")
    a = ap.parse_args(); rng = np.random.default_rng(0)

    base = os.path.expanduser(f"~/runs/{a.run}_{a.tag}"); res = os.path.join(base, "results")
    D = np.load(os.path.join(base, "lingbot_depth.npz"))
    depth, conf, Ks, imgs = D["depth"], D["depth_conf"], D["intrinsic"], D["images"]
    El = np.load(os.path.join(base, "lingbot_poses.npz"))["extrinsic"].astype(np.float64)
    Rl, tl = El[:, :, :3], El[:, :, 3]
    te, _, _ = load_tum(os.path.join(res, "est_lingbot.txt"))
    F = depth.shape[0]
    R_bc = np.loadtxt(os.path.join(res, "R_bc.txt"))
    Cl = -np.einsum("nji,nj->ni", Rl, tl)
    tf, pf, Rf = load_tum(os.path.join(res, a.poses)); jf = nearest(tf, te); okf = np.abs(tf[jf] - te) < 0.05
    tg, pg, Rb = load_gt_csv(find_csv(os.path.join(SIM, a.run, f"{a.run}_csv"), "basis_xx"))[:3]; jg = nearest(tg, te)
    sF = np.full(F, np.nan); sF[okf] = local_scale(te[okf], Cl[okf], pf[jf][okf], 10.0)
    sG = local_scale(te, Cl, pg[jg], 10.0)
    sA, RA, tA = umeyama(Cl[okf], pf[jf][okf], True)

    def cam(src, k):                      # -> metric world-to-camera R, t and depth scale
        if src == "own":
            R = Rl[k] @ RA.T; return R, sA * tl[k] - R @ tA, sA
        if src == "fused":
            if not okf[k]: return None
            Rwc = Rf[jf[k]] @ R_bc; return Rwc.T, -Rwc.T @ pf[jf[k]], sF[k]
        Rwc = Rb[jg[k]] @ R_bc; return Rwc.T, -Rwc.T @ pg[jg[k]], sG[k]

    pts = {}
    for src in [s.strip() for s in a.sources.split(",") if s.strip()]:
        t0 = time.time()
        vbg = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
            attr_channels=((1), (1), (3)), voxel_size=a.voxel, block_resolution=16, block_count=20000,
            device=o3c.Device("CPU:0"))
        n = 0
        for k in range(0, F, a.frame_step):
            c = cam(src, k)
            if c is None: continue
            R, t, s = c
            z = depth[k, ..., 0].astype(np.float32) * np.float32(s)
            z[(conf[k].astype(np.float32) <= a.conf) | ~np.isfinite(z) | (z > a.max_depth)] = 0
            Kt = o3c.Tensor(Ks[k].astype(np.float64))
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t; ext = o3c.Tensor(T)
            dimg = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(z)))
            cimg = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(imgs[k].astype(np.float32) / 255.0)))
            fb = vbg.compute_unique_block_coordinates(dimg, Kt, ext, 1.0, a.max_depth, a.trunc_mult)
            vbg.integrate(fb, dimg, cimg, Kt, Kt, ext, 1.0, a.max_depth, a.trunc_mult)
            n += 1
        mesh = vbg.extract_triangle_mesh(weight_threshold=a.min_weight).to_legacy()
        if len(mesh.triangles):
            cl, ntri, _ = mesh.cluster_connected_triangles()
            cl, ntri = np.asarray(cl), np.asarray(ntri)
            mesh.remove_triangles_by_mask(ntri[cl] < a.min_cluster); mesh.remove_unreferenced_vertices()
        mesh.compute_vertex_normals()
        ply = os.path.join(res, f"tsdf_{src}.ply"); o3d.io.write_triangle_mesh(ply, mesh)
        V, Fc = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
        C = (np.asarray(mesh.vertex_colors) * 255).clip(0, 255).astype(np.uint8)
        if len(Fc):
            trimesh.Trimesh(vertices=V @ YUP.T, faces=Fc, vertex_colors=C, process=False).export(ply.replace(".ply", ".glb"))
        pts[src] = np.asarray(mesh.sample_points_uniformly(500000).points) if len(Fc) else np.zeros((0, 3))
        print(f"{src:6s}: {n} frames, {len(V):8d} vertices, {len(Fc):8d} triangles, {time.time() - t0:5.0f} s -> {ply} (+ .glb)")

    if "gt" in pts and len(pts["gt"]):
        print("\nvs GT-pose mesh (same depth; pose effect)   mean dist mesh->ref / ref->mesh   within 10 cm")
        for src in pts:
            if src == "gt" or not len(pts[src]): continue
            d1, d2, p1, p2 = chamfer(pts[src], pts["gt"], rng)
            print(f"  {src:6s}                                    {d1:6.3f} m / {d2:6.3f} m          {p1:4.0f}% / {p2:4.0f}%")


if __name__ == "__main__":
    main()
