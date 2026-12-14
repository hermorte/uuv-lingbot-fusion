import sys, os, numpy as np
sys.path.insert(0, os.path.expanduser("~/eval"))
from dvl_fusion.core import load_tum, umeyama
from dvl_fusion.diagnose import load_gt_csv
from dvl_fusion.imu_fusion import SIM, find_csv
TMAX, T_ANCHOR = 276.0, 10.0
res = sys.argv[1]
tg, pg, Rg = load_tum(os.path.join(res, "gt_tum.txt"))
R_bc = np.loadtxt(os.path.join(res, "R_bc.txt"))
run = os.path.basename(os.path.dirname(os.path.abspath(res)))[:-3]
tc, _, Rcsv = load_gt_csv(find_csv(os.path.join(SIM, run, f"{run}_csv"), "basis_xx"))[:3]
def ang(R): return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
print(f"{'trajectory':34s} {'SE3 full':>9s} {'Sim3 full':>10s} {'start-anch':>10s} {'final':>13s} {'orient mean/max':>16s}")
for f in sys.argv[2:]:
    te, pe, Rc = load_tum(os.path.join(res, f))
    keep = te - te[0] <= TMAX; te, pe, Rc = te[keep], pe[keep], Rc[keep]
    idx = np.clip(np.searchsorted(tg, te), 1, len(tg) - 1); idx -= (te - tg[idx - 1]) < (tg[idx] - te)
    G = pg[idx]; out = []
    j = np.clip(np.searchsorted(tc, te), 1, len(tc) - 1); j -= (te - tc[j - 1]) < (tc[j] - te); RG = Rcsv[j]
    for ws in (False, True):
        s, R, t = umeyama(pe, G, with_scale=ws); out.append(np.sqrt(np.mean(np.sum((G - (s * pe @ R.T + t)) ** 2, 1))))
    a = te - te[0] <= T_ANCHOR; s, R, t = umeyama(pe[a], G[a], with_scale=False)
    e = np.linalg.norm(G - (pe @ R.T + t), axis=1); dist = np.sum(np.linalg.norm(np.diff(G, axis=0), axis=1))
    Rb = Rc if "pose_graph" in f else Rc @ R_bc.T
    oe = ang(np.einsum("nji,njk->nik", np.einsum("ji,njk->nik", RG[0], RG), np.einsum("ji,njk->nik", Rb[0], Rb)))
    print(f"{f:34s} {out[0]:8.2f}m {out[1]:9.2f}m {np.sqrt(np.mean(e**2)):9.2f}m {e[-1]:6.2f}m={100*e[-1]/dist:4.1f}% {oe.mean():7.1f} / {oe.max():5.1f} deg")
