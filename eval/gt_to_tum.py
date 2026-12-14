"""Convert the Godot GroundTruthToCSV log to a TUM trajectory file.

TUM format: timestamp tx ty tz qx qy qz qw  (camera-to-world)

Usage:
    python gt_to_tum.py ground_truth.csv gt_tum.txt
    python gt_to_tum.py ground_truth.csv gt_tum.txt --opencv   # convert camera axes to OpenCV
"""
import argparse
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

p = argparse.ArgumentParser()
p.add_argument("csv")
p.add_argument("out")
p.add_argument("--opencv", action="store_true",
               help="Godot cameras look along -Z with +Y up; OpenCV looks along +Z with +Y down. "
                    "Rotates the body axes so orientations match LingBot-Map's convention.")
p.add_argument("--frd", action="store_true")
args = p.parse_args()

with open(args.csv) as f:
    names = [c.strip() for c in f.readline().split(",")]
df = pd.read_csv(args.csv, header=None, skiprows=1)
df = df.iloc[:, :len(names)]
df.columns = names

# Godot's Basis.x / .y / .z are the COLUMNS of the rotation matrix.
cols = lambda a: df[[f"basis_{a}x", f"basis_{a}y", f"basis_{a}z"]].to_numpy()
Rm = np.stack([cols("x"), cols("y"), cols("z")], axis=2)          # (N, 3, 3), Rm[:, :, 0] = x-axis

if args.frd:
    Rm = Rm @ np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
elif args.frd:
    Rm = Rm @ np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
elif args.opencv:
    Rm = Rm @ np.diag([1.0, -1.0, -1.0])

# Remove tiny numerical drift so scipy accepts the matrices
U, _, Vt = np.linalg.svd(Rm)
Rm = U @ Vt

q = R.from_matrix(Rm).as_quat()                                    # x, y, z, w
t = df["t_s"].to_numpy()
pos = df[["pos_x", "pos_y", "pos_z"]].to_numpy()

out = np.column_stack([t, pos, q])
np.savetxt(args.out, out, fmt="%.6f", header="timestamp tx ty tz qx qy qz qw")
print(f"Wrote {len(out)} poses to {args.out}  (t = {t[0]:.2f} .. {t[-1]:.2f} s)")
