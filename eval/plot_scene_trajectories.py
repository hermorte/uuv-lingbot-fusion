"""Scene mesh (exported from Godot) with GT and Sim(3)-aligned estimates, top + side view, in GT's NED frame.
Mesh conversion from Godot world: North = +X, East = +Z, Down = -Y.
--est LABEL=PATH[:mast3r]  (':mast3r' converts MASt3R-SLAM frame_index/30 timestamps to gt_t0 + index/--hz)"""
import argparse, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import trimesh

GODOT_TO_NED = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])

def umeyama(X, Y):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, D, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0: S[2, 2] = -1
    R = U @ S @ Vt; s = np.trace(np.diag(D) @ S) / Xc.var(0).sum()
    return s, R, my - s * R @ mx

def nearest(tg, te):
    j = np.clip(np.searchsorted(tg, te), 1, len(tg) - 1)
    return np.where(np.abs(tg[j - 1] - te) < np.abs(tg[j] - te), j - 1, j)

def load_mesh(path, include, exclude, max_faces):
    scene = trimesh.load(path, force="scene"); meshes = []
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]; label = f"{node} ({gname})".lower()
        if include and not any(s.lower() in label for s in include): continue
        if exclude and any(s.lower() in label for s in exclude): continue
        g = scene.geometry[gname]
        if isinstance(g, trimesh.Trimesh): g = g.copy(); g.apply_transform(T); meshes.append(g)
    if not meshes: raise SystemExit("No meshes selected; run with --list to see names.")
    m = trimesh.util.concatenate(meshes)
    if len(m.faces) > max_faces:
        m = trimesh.Trimesh(m.vertices, m.faces[np.random.default_rng(0).choice(len(m.faces), max_faces, replace=False)], process=False)
    return m.vertices @ GODOT_TO_NED.T, m.faces

def draw_mesh(ax, V, F, a, b, flip_b=False):
    P = V[F][:, :, [a, b]].copy()
    if flip_b: P[:, :, 1] *= -1
    n = np.cross(V[F][:, 1] - V[F][:, 0], V[F][:, 2] - V[F][:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    view = np.zeros(3); view[3 - a - b] = 1.0; sh = 0.45 + 0.3 * np.abs(n @ view)
    ax.add_collection(PolyCollection(P, facecolors=np.c_[sh, sh, sh], edgecolors="none", alpha=0.8, rasterized=True, zorder=1))

ap = argparse.ArgumentParser()
ap.add_argument("--mesh", required=True); ap.add_argument("--list", action="store_true")
ap.add_argument("--include", nargs="*", default=[]); ap.add_argument("--exclude", nargs="*", default=[])
ap.add_argument("--max-faces", type=int, default=150000); ap.add_argument("--gt"); ap.add_argument("--est", action="append", default=[])
ap.add_argument("--hz", type=float, default=10.0); ap.add_argument("--margin", type=float, default=5.0)
ap.add_argument("--out", default="scene_trajectories"); ap.add_argument("--title", default="")
a = ap.parse_args()

if a.list:
    scene = trimesh.load(a.mesh, force="scene")
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]; g = scene.geometry[gname]
        print(f"{node:40s} geom={gname:30s} faces={len(getattr(g, 'faces', [])):8d}  pos NED={(T[:3, 3] @ GODOT_TO_NED.T).round(1)}")
    raise SystemExit

V, F = load_mesh(a.mesh, a.include, a.exclude, a.max_faces)
G = np.loadtxt(a.gt); tg, pg = G[:, 0], G[:, 1:4]; trajs = [("Ground truth", pg, None)]
for spec in a.est:
    label, path = spec.split("=", 1); m3 = path.endswith(":mast3r"); path = path[:-7] if m3 else path
    E = np.loadtxt(path); te, pe = E[:, 0], E[:, 1:4]
    if m3: te = tg[0] + np.round(te * 30) / a.hz
    j = nearest(tg, te); s, R, t = umeyama(pe, pg[j]); pa = s * pe @ R.T + t
    rmse = np.sqrt((np.linalg.norm(pa - pg[j], axis=1) ** 2).mean()); cover = 100 * (te[-1] - te[0]) / (tg[-1] - tg[0])
    print(f"{label:22s} {len(E):5d} poses  scale {s:6.3f}  ATE {rmse:5.2f} m  covers {cover:3.0f}% of the run")
    trajs.append((f"{label} (ATE {rmse:.2f} m)" + ("" if cover > 95 else f", tracked {cover:.0f}%"), pa, cover))

allp = np.vstack([p for _, p, _ in trajs]); lo, hi = allp.min(0) - a.margin, allp.max(0) + a.margin
styles = [dict(color="k", lw=2.2, zorder=5)] + [dict(color=c, lw=1.4, zorder=6) for c in ["#1f6fd1", "#e8730c", "#2a9d3c", "#b3329b"]]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw=dict(width_ratios=[hi[1] - lo[1], hi[0] - lo[0]]))
draw_mesh(ax1, V, F, 1, 0); draw_mesh(ax2, V, F, 0, 2, flip_b=True)
for (label, p, cover), st in zip(trajs, styles):
    ax1.plot(p[:, 1], p[:, 0], label=label, **st); ax2.plot(p[:, 0], -p[:, 2], **st)
    if cover is not None and cover < 95:
        ax1.plot(p[-1, 1], p[-1, 0], "x", color=st["color"], ms=11, mew=2.5, zorder=7)
        ax2.plot(p[-1, 0], -p[-1, 2], "x", color=st["color"], ms=11, mew=2.5, zorder=7)
ax1.plot(pg[0, 1], pg[0, 0], "o", color="k", ms=8, zorder=8, label="start"); ax2.plot(pg[0, 0], -pg[0, 2], "o", color="k", ms=8, zorder=8)
ax1.set(xlim=(lo[1], hi[1]), ylim=(lo[0], hi[0]), xlabel="East [m]", ylabel="North [m]", title="Top view")
ax2.set(xlim=(lo[0], hi[0]), ylim=(-hi[2], -lo[2]), xlabel="North [m]", ylabel="Height [m]", title="Side view")
for ax in (ax1, ax2): ax.set_aspect("equal"); ax.grid(alpha=0.25)
fig.legend(*ax1.get_legend_handles_labels(), loc="lower center", ncol=len(trajs) + 1, fontsize=9, frameon=False)
if a.title: fig.suptitle(a.title)
fig.tight_layout(rect=(0, 0.06, 1, 1))
for ext in ("png", "pdf"): fig.savefig(f"{a.out}.{ext}", dpi=200)
print("saved", a.out + ".png/.pdf")
