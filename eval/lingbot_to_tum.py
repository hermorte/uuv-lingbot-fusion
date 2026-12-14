"""Convert saved LingBot-Map camera poses to a TUM trajectory file.

First save the poses from demo.py (see README), then:
    python lingbot_to_tum.py lingbot_poses.npz est_tum.txt --image_folder <frames>
    python lingbot_to_tum.py lingbot_poses.npz est_tum.txt --fps 10 --t0 0.0

Timestamps: taken from the image file names if they contain a number
(e.g. 000123.png -> frame 123, or 12.300.png -> 12.3 s), else from --fps.
"""
import argparse, os, re
import numpy as np
from scipy.spatial.transform import Rotation as R

p = argparse.ArgumentParser()
p.add_argument("npz")
p.add_argument("out")
p.add_argument("--key", default="extrinsic", help="array name in the npz (N x 3x4 or N x 4x4)")
p.add_argument("--convention", choices=["w2c", "c2w"], default="w2c",
               help="VGGT-style 'extrinsic' is world-to-camera (default). Use c2w if already camera-to-world.")
p.add_argument("--image_folder", help="folder with the input frames, used for timestamps")
p.add_argument("--names_are", choices=["seconds", "frame_index"], default="frame_index")
p.add_argument("--fps", type=float, default=None, help="frame rate if timestamps come from the index")
p.add_argument("--t0", type=float, default=0.0)
args = p.parse_args()

E = np.load(args.npz)[args.key]
E = E.reshape(-1, *E.shape[-2:])                       # drop a batch dim if present
N = E.shape[0]
T = np.tile(np.eye(4), (N, 1, 1))
T[:, :3, :4] = E[:, :3, :4]
if args.convention == "w2c":
    T = np.linalg.inv(T)                               # -> camera-to-world

# timestamps
if args.image_folder:
    names = sorted(f for f in os.listdir(args.image_folder)
                   if f.lower().endswith((".png", ".jpg", ".jpeg")))
    assert len(names) == N, f"{len(names)} images but {N} poses"
    nums = [float(re.findall(r"\d+(?:\.\d+)?", os.path.splitext(n)[0])[-1]) for n in names]
    if args.names_are == "seconds":
        t = np.array(nums)
    else:
        assert args.fps, "--fps needed when file names are frame indices"
        t = args.t0 + np.array(nums) / args.fps
else:
    assert args.fps, "give --image_folder or --fps"
    t = args.t0 + np.arange(N) / args.fps

q = R.from_matrix(T[:, :3, :3]).as_quat()
out = np.column_stack([t, T[:, :3, 3], q])
np.savetxt(args.out, out, fmt="%.6f", header="timestamp tx ty tz qx qy qz qw")
print(f"Wrote {N} poses to {args.out}")
