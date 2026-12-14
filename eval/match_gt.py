"""Write the GT pose nearest in time to each estimated pose (TUM in, TUM out), so files pair 1:1."""
import sys, numpy as np
gt, est, out = sys.argv[1:4]
g, e = np.loadtxt(gt), np.loadtxt(est)
j = np.clip(np.searchsorted(g[:, 0], e[:, 0]), 1, len(g) - 1)
j = np.where(np.abs(g[j - 1, 0] - e[:, 0]) < np.abs(g[j, 0] - e[:, 0]), j - 1, j)
dt = np.abs(g[j, 0] - e[:, 0]).max()
np.savetxt(out, g[j], fmt="%.6f")
print(f"matched {len(e)} poses to GT (max time difference {dt*1000:.1f} ms) -> {out}")
