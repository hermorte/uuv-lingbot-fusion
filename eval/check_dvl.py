"""Check a Godot DVL log against ground truth from the same run: python check_dvl.py <run_folder>"""
import sys, glob, os, csv
import numpy as np

run = sys.argv[1].rstrip("/"); name = os.path.basename(run)
files = sorted(glob.glob(f"{run}/{name}_csv/*.csv")) or sorted(glob.glob(f"{run}/**/*.csv", recursive=True))
gt_f = dvl_f = None
for f in files:
    head = open(f).readline()
    if "basis_xx" in head: gt_f = f
    if "vel_x" in head and "beam_1" in head: dvl_f = f
print("GT  file:", gt_f); print("DVL file:", dvl_f)
if not gt_f or not dvl_f: sys.exit("could not find both files")

def load(f):
    rows = list(csv.reader(open(f))); hdr = rows[0]
    return hdr, np.array([[float(x) for x in r[:len(hdr)]] for r in rows[1:] if r])

gh, G = load(gt_f); dh, D = load(dvl_f)
tg, pos, basis = G[:, 0], G[:, 1:4], G[:, 7:16]
M = np.stack([basis[:, 0:3], basis[:, 3:6], basis[:, 6:9]], axis=2)
td, vd, beams = D[:, 0], D[:, 1:4], D[:, 4:]
print(f"GT  {len(tg)} rows, {tg[0]:.2f}-{tg[-1]:.2f} s ({1/np.median(np.diff(tg)):.1f} Hz)")
print(f"DVL {len(td)} rows, {td[0]:.2f}-{td[-1]:.2f} s ({1/np.median(np.diff(td)):.1f} Hz)")

vw = np.gradient(pos, tg, axis=0)
keep = (td >= tg[1]) & (td <= tg[-2]); td, vd, beams = td[keep], vd[keep], beams[keep]
vw_d = np.stack([np.interp(td, tg, vw[:, k]) for k in range(3)], 1)
Md = np.stack([[np.interp(td, tg, M[:, r, c]) for c in range(3)] for r in range(3)]).transpose(2, 0, 1)

sg, sd = np.linalg.norm(vw_d, axis=1), np.linalg.norm(vd, axis=1); moving = sg > 0.05
print(f"\n1) Speed  GT median {np.median(sg[moving]):.3f} m/s   DVL median {np.median(sd[moving]):.3f} m/s   "
      f"ratio DVL/GT median {np.median(sd[moving] / sg[moving]):.3f}   RMSE {np.sqrt(np.mean((sd - sg)[moving] ** 2)):.3f} m/s")
if np.median(sd) < 1e-3: print("   DVL reports ~0 velocity -> it is not moving with the follower (check its parent)")

C = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
def fit(Mx):
    a = np.einsum("nij,ni->nj", Mx, vw_d)
    U, _, Vt = np.linalg.svd(vd[moving].T @ a[moving]); Q = U @ Vt
    return Q, np.sqrt(np.mean(np.sum((vd - a @ Q.T)[moving] ** 2, 1)))
best = None
print("\n2) Constant rotation from GT body axes to DVL axes (smaller residual = right hypothesis)")
for k, Mx in {"basis as logged": Md, "basis mapped Godot->NED": np.einsum("ij,njk->nik", C, Md)}.items():
    Q, r = fit(Mx); print(f"   {k:26s} residual {r:.3f} m/s   Q =\n{np.round(Q, 2)}")
    if best is None or r < best[1]: best = (k, r, Q)
print(f"   -> best: {best[0]}")

valid = (beams > 0).sum(1)
print(f"\n3) Beams: {beams.shape[1]} per sample, median range {np.median(beams[beams > 0]) if (beams > 0).any() else float('nan'):.2f} m; "
      f"samples with <3 valid beams (water track): {100 * np.mean(valid < 3):.1f}%")
