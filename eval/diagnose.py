import sys
import numpy as np
from scipy.spatial.transform import Rotation as R
g = np.loadtxt(sys.argv[1]); e = np.loadtxt(sys.argv[2])
kf = int(sys.argv[3]) if len(sys.argv) > 3 else 3
n = min(len(g), len(e)); g, e = g[:n], e[:n]
pg, pe = g[:, 1:4], e[:, 1:4]
rg, re_ = R.from_quat(g[:, 4:8]), R.from_quat(e[:, 4:8])
mg, me = pg.mean(0), pe.mean(0)
U, S, Vt = np.linalg.svd((pe - me).T @ (pg - mg) / n)
D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
Ra = Vt.T @ D @ U.T
s = np.trace(np.diag(S) @ D) / ((pe - me) ** 2).sum(1).mean()
pa = s * (Ra @ pe.T).T + (mg - s * Ra @ me)
err = np.linalg.norm(pa - pg, axis=1)
print(f"1) ATE rmse {np.sqrt((err**2).mean()):.2f} m, scale {s:.3f}")
sg = np.linalg.norm(np.diff(pg, axis=0), axis=1); sa = np.linalg.norm(np.diff(pa, axis=0), axis=1)
print(f"2) path length  GT {sg.sum():.1f} m   aligned estimate {sa.sum():.1f} m   (ratio {sa.sum()/sg.sum():.2f}, ~1 = no jitter)")
print(f"   median step  GT {np.median(sg)*100:.1f} cm   estimate {np.median(sa)*100:.1f} cm")
idx = np.arange(n); is_kf = (idx < 8) | ((idx - 8) % kf == 0)
print(f"3) mean ATE keyframes {err[is_kf].mean():.2f} m   non-keyframes {err[~is_kf].mean():.2f} m")
print(f"   mean step into keyframe {sa[is_kf[1:]].mean()*100:.1f} cm   into non-keyframe {sa[~is_kf[1:]].mean()*100:.1f} cm")
q = np.array_split(err, 4)
print("4) mean ATE per quarter of the run:", " ".join(f"{x.mean():.2f}" for x in q), "m")
k = 5
def mot(p, r):
    v = r[:-k].inv().apply(p[k:] - p[:-k]); return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
print("5) mean motion dir in camera frame  GT", np.round(mot(pg, rg).mean(0), 2), "  est", np.round(mot(pe, re_).mean(0), 2))
ag = (rg[:-k].inv() * rg[k:]).as_rotvec(); ae = (re_[:-k].inv() * re_[k:]).as_rotvec()
w = np.linalg.norm(ag, axis=1) > np.deg2rad(1)
if w.sum() > 10:
    U2, _, Vt2 = np.linalg.svd(ae[w].T @ ag[w]); D2 = np.diag([1, 1, np.sign(np.linalg.det(U2 @ Vt2))])
    C = (U2 @ D2 @ Vt2).T
    print("   axis change GT->est:", np.round(C, 2).tolist(), f" angle {np.rad2deg(np.linalg.norm(R.from_matrix(C).as_rotvec())):.0f} deg (0 = match)")
else:
    print("   too little rotation in the run to check axis convention")
