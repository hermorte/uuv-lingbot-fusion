"""RawPoseRecorder CSV (Godot world frame) -> PoseSpline keypoints .txt
rows: time, x, y, z, rx, ry, rz   (Godot world, Euler YXZ in radians, no header)
No frame conversion is needed, so the replay reproduces the recorded motion exactly.

Usage: python raw_to_keypoints.py raw_pose.csv replay_keypoints.txt [--step 0.5] [--smooth 1.0]
"""
import argparse
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R, Slerp

p = argparse.ArgumentParser()
p.add_argument("csv"); p.add_argument("out")
p.add_argument("--step", type=float, default=0.5)
p.add_argument("--smooth", type=float, default=1.0, help="moving average window in s (0 = off)")
a = p.parse_args()

df = pd.read_csv(a.csv)
t = df["t"].to_numpy()
pos = df[["px", "py", "pz"]].to_numpy()
Rm = np.stack([df[["bxx", "bxy", "bxz"]].to_numpy(),      # Godot Basis.x/.y/.z are columns
               df[["byx", "byy", "byz"]].to_numpy(),
               df[["bzx", "bzy", "bzz"]].to_numpy()], axis=2)
U, _, Vt = np.linalg.svd(Rm); Rm = U @ Vt                  # remove scale / numerical drift
q = R.from_matrix(Rm).as_quat()
for i in range(1, len(q)):
    if np.dot(q[i], q[i - 1]) < 0:
        q[i] = -q[i]

if a.smooth > 0:
    w = max(1, int(round(a.smooth / np.median(np.diff(t)))))
    if w > 1:
        k = np.ones(w) / w
        pad = lambda x: np.pad(x, ((w // 2, w - 1 - w // 2), (0, 0)), mode="edge")
        sm = lambda x: np.column_stack([np.convolve(c, k, mode="valid") for c in pad(x).T])
        pos = sm(pos); q = sm(q); q /= np.linalg.norm(q, axis=1, keepdims=True)

tk = np.arange(t[0], t[-1] + 1e-9, a.step)
if tk[-1] < t[-1] - 1e-9:
    tk = np.append(tk, t[-1])
tk = np.clip(tk, t[0], t[-1])
pk = np.column_stack([np.interp(tk, t, c) for c in pos.T])
yxz = Slerp(t, R.from_quat(q))(tk).as_euler("YXZ")          # Quaternion.from_euler uses YXZ
ang = np.column_stack([yxz[:, 1], yxz[:, 0], yxz[:, 2]])    # -> (rx, ry, rz)

out = np.column_stack([tk - tk[0], pk, ang])
np.savetxt(a.out, out, fmt="%.6f", delimiter=",")
print(f"Wrote {len(out)} keypoints to {a.out} ({out[-1,0]:.1f} s, step {a.step} s)")
