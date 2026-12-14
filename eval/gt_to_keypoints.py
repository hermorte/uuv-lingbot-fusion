"""Godot GroundTruthToCSV log (NED output frame) -> PoseSpline keypoints .txt
rows: time, x, y, z, rx, ry, rz  (Godot world frame, Y up; Euler YXZ, radians; no header)"""
import argparse
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R, Slerp
p = argparse.ArgumentParser()
p.add_argument("csv"); p.add_argument("out")
p.add_argument("--step", type=float, default=0.5)
p.add_argument("--smooth", type=float, default=1.0)
p.add_argument("--frame", choices=["godot", "ned"], default="godot")
p.add_argument("--level", action="store_true")
a = p.parse_args()
with open(a.csv) as f:
    names = [c.strip() for c in f.readline().split(",")]
df = pd.read_csv(a.csv, header=None, skiprows=1).iloc[:, :len(names)]; df.columns = names
t = df["t_s"].to_numpy(); pos = df[["pos_x", "pos_y", "pos_z"]].to_numpy()
cols = lambda k: df[[f"basis_{k}x", f"basis_{k}y", f"basis_{k}z"]].to_numpy()
Rn = np.stack([cols("x"), cols("y"), cols("z")], axis=2); U, _, Vt = np.linalg.svd(Rn); Rn = U @ Vt
if a.frame == "godot":
    B = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    pos = pos @ B.T; Rm = B @ Rn @ B.T
else:
    Rm = Rn
q = R.from_matrix(Rm).as_quat()
for i in range(1, len(q)):
    if np.dot(q[i], q[i - 1]) < 0: q[i] = -q[i]
if a.smooth > 0:
    w = max(1, int(round(a.smooth / np.median(np.diff(t)))))
    if w > 1:
        k = np.ones(w) / w
        pad = lambda x: np.pad(x, ((w // 2, w - 1 - w // 2), (0, 0)), mode="edge")
        sm = lambda x: np.column_stack([np.convolve(c, k, mode="valid") for c in pad(x).T])
        pos = sm(pos); q = sm(q); q /= np.linalg.norm(q, axis=1, keepdims=True)
tk = np.arange(t[0], t[-1] + 1e-9, a.step)
if tk[-1] < t[-1] - 1e-9: tk = np.append(tk, t[-1])
tk = np.clip(tk, t[0], t[-1])
pk = np.column_stack([np.interp(tk, t, c) for c in pos.T]); rk = Slerp(t, R.from_quat(q))(tk)
if a.frame == "godot":
    yxz = rk.as_euler("YXZ"); ang = np.column_stack([yxz[:, 1], yxz[:, 0], yxz[:, 2]])
    if a.level: ang[:, 0] = 0.0; ang[:, 2] = 0.0
else:
    ang = rk.as_euler("ZYX")[:, ::-1]
    if a.level: ang[:, 0] = 0.0; ang[:, 1] = 0.0
out = np.column_stack([tk - tk[0], pk, ang])
np.savetxt(a.out, out, fmt="%.6f", delimiter=",")
print(f"Wrote {len(out)} keypoints to {a.out} ({a.frame} frame, radians, {out[-1,0]:.1f} s)")
