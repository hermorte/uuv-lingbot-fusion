"""Causal DVL-aided scale (and translation) correction for LingBot-Map trajectories.
Per frame, using only past data: integrate DVL velocity between frames, estimate the scale
[m per LingBot unit] over a sliding window, rebuild a metric trajectory from LingBot's
displacements x scale, optionally blend in the DVL displacement (alpha > 0).
Rotations always come from LingBot.
LingBot poses: camera-to-world, OpenCV axes (TUM est_lingbot.txt). DVL: body-frame velocity.
R_cb: body -> camera rotation (only used by the 'ls' estimator and alpha > 0)."""
from __future__ import annotations
import csv
from dataclasses import dataclass, field
import numpy as np
from scipy.spatial.transform import Rotation as Rot

R_CB_FRD = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])


def load_tum(path):
    d = np.loadtxt(path, comments="#")
    return d[:, 0], d[:, 1:4], Rot.from_quat(d[:, 4:8]).as_matrix()


def save_tum(path, t, p, R):
    np.savetxt(path, np.c_[t, p, Rot.from_matrix(R).as_quat()], fmt="%.6f", header="timestamp tx ty tz qx qy qz qw")


def load_dvl_csv(path, min_valid_beams=0):
    rows = list(csv.reader(open(path))); hdr, data = rows[0], [r for r in rows[1:] if r]; n = len(hdr)
    D = np.array([[float(x) for x in r[:n]] for r in data])
    t, v = D[:, 0], D[:, 1:4]
    beams = D[:, 4:] if D.shape[1] > 4 else np.ones((len(D), 0))
    valid = (beams > 0).sum(1) >= min_valid_beams if beams.shape[1] else np.ones(len(D), bool)
    return t, v, valid


def integrate_body_displacement(t_dvl, v_dvl, t0, t1):
    if t1 <= t0 or t0 < t_dvl[0] or t1 > t_dvl[-1]:
        return None
    ts = np.concatenate([[t0], t_dvl[(t_dvl > t0) & (t_dvl < t1)], [t1]])
    vs = np.stack([np.interp(ts, t_dvl, v_dvl[:, k]) for k in range(3)], 1)
    return np.trapezoid(vs, ts, axis=0) if hasattr(np, "trapezoid") else np.trapz(vs, ts, axis=0)


def calibrate_extrinsic(t, p, R, t_dvl, v_dvl, seg_dt=1.0, min_dist=0.1):
    U, W, i0 = [], [], 0
    for i in range(1, len(t)):
        if t[i] - t[i0] < seg_dt: continue
        d_body = integrate_body_displacement(t_dvl, v_dvl, t[i0], t[i]); dp_cam = R[i0].T @ (p[i] - p[i0])
        if d_body is not None and np.linalg.norm(d_body) > min_dist and np.linalg.norm(dp_cam) > 1e-9:
            U.append(dp_cam / np.linalg.norm(dp_cam)); W.append(d_body / np.linalg.norm(d_body))
        i0 = i
    U, W = np.array(U), np.array(W)
    if len(U) < 3: raise ValueError("not enough motion to calibrate R_cb")
    Uu, _, Vt = np.linalg.svd(U.T @ W); S = np.eye(3); S[2, 2] = np.sign(np.linalg.det(Uu @ Vt))
    R_cb = Uu @ S @ Vt
    resid = np.degrees(np.arccos(np.clip(np.sum(U * (W @ R_cb.T), 1), -1, 1)))
    return R_cb, float(np.median(resid)), len(U)


@dataclass
class FusionConfig:
    window_s: float = 5.0
    seg_dt: float = 1.0
    estimator: str = "path"
    min_window_dist: float = 0.3
    tau_s: float = 2.0
    max_log_step: float = 0.2
    alpha: float = 0.0
    R_cb: np.ndarray = field(default_factory=lambda: R_CB_FRD.copy())


class OnlineDVLFusion:
    """Causal, frame by frame: call step(t, p, R) once per LingBot frame."""
    def __init__(self, cfg, t_dvl=None, v_dvl=None):
        self.cfg = cfg
        self.t_dvl = np.zeros(0) if t_dvl is None else np.asarray(t_dvl, float)
        self.v_dvl = np.zeros((0, 3)) if v_dvl is None else np.asarray(v_dvl, float)
        self.prev, self.P, self.s, self.hist = None, None, None, []

    def add_dvl(self, t, v):
        self.t_dvl = np.append(self.t_dvl, t); self.v_dvl = np.vstack([self.v_dvl, np.atleast_2d(v)])

    def _window_scale(self, t_now):
        cfg = self.cfg; self.hist = [h for h in self.hist if h[0] > t_now - cfg.window_s]
        segs_m, segs_d, cur_m, cur_d, t_seg, ok = [], [], np.zeros(3), np.zeros(3), None, True
        for (tk, dpk, dk) in self.hist:
            if t_seg is None: t_seg = tk
            cur_m = cur_m + dpk
            if dk is None: ok = False
            else: cur_d = cur_d + dk
            if tk - t_seg >= cfg.seg_dt - 1e-9:
                if ok: segs_m.append(cur_m); segs_d.append(cur_d)
                cur_m, cur_d, t_seg, ok = np.zeros(3), np.zeros(3), None, True
        if not segs_m: return None
        Mm, Dd = np.array(segs_m), np.array(segs_d); dist_d = np.linalg.norm(Dd, axis=1).sum()
        if dist_d < cfg.min_window_dist: return None
        if cfg.estimator == "ls":
            den = np.sum(Mm * Mm); s_new = np.sum(Mm * Dd) / den if den > 1e-12 else None
        else:
            den = np.linalg.norm(Mm, axis=1).sum(); s_new = dist_d / den if den > 1e-12 else None
        return s_new if (s_new is not None and s_new > 0) else None

    def step(self, t, p, R):
        cfg = self.cfg
        if self.prev is None:
            self.prev, self.P = (t, np.asarray(p, float), np.asarray(R, float)), np.asarray(p, float).copy()
            return self.P.copy(), self.s
        t0, p0, R0 = self.prev; dp = np.asarray(p, float) - p0
        d_body = integrate_body_displacement(self.t_dvl, self.v_dvl, t0, t) if len(self.t_dvl) > 1 else None
        d_world = None if d_body is None else R0 @ (cfg.R_cb @ d_body)
        self.hist.append((t, dp, d_world)); s_new = self._window_scale(t)
        if s_new is not None:
            if self.s is None: self.s = s_new
            else:
                a = 1.0 if cfg.tau_s <= 0 else 1.0 - np.exp(-(t - t0) / cfg.tau_s)
                step = np.clip(a * (np.log(s_new) - np.log(self.s)), -cfg.max_log_step, cfg.max_log_step)
                self.s = float(np.exp(np.log(self.s) + step))
        if self.s is None: step_m = d_world if d_world is not None else np.zeros(3)
        else:
            step_m = self.s * dp
            if cfg.alpha > 0 and d_world is not None: step_m = (1 - cfg.alpha) * step_m + cfg.alpha * d_world
        self.P = self.P + step_m; self.prev = (t, np.asarray(p, float), np.asarray(R, float))
        return self.P.copy(), self.s


def fuse(t, p, R, t_dvl, v_dvl, cfg):
    f = OnlineDVLFusion(cfg, t_dvl, v_dvl); P = np.zeros_like(p); scale = np.full(len(t), np.nan)
    for i in range(len(t)):
        P[i], s = f.step(t[i], p[i], R[i]); scale[i] = np.nan if s is None else s
    n_missing = int(np.sum(~np.isfinite(scale))); first = np.where(np.isfinite(scale))[0]
    if len(first): scale[:first[0]] = scale[first[0]]
    return P, scale, {"frames_without_scale": n_missing}


def umeyama(X, Y, with_scale=True):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, D, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0: S[2, 2] = -1
    R = U @ S @ Vt; s = np.trace(np.diag(D) @ S) / Xc.var(0).sum() if with_scale else 1.0
    return s, R, my - s * R @ mx


def ate(t_est, p_est, t_gt, p_gt, with_scale):
    j = np.clip(np.searchsorted(t_gt, t_est), 1, len(t_gt) - 1)
    j = np.where(np.abs(t_gt[j - 1] - t_est) < np.abs(t_gt[j] - t_est), j - 1, j)
    s, R, tr = umeyama(p_est, p_gt[j], with_scale)
    e = np.linalg.norm(s * p_est @ R.T + tr - p_gt[j], axis=1)
    return float(np.sqrt(np.mean(e ** 2))), float(s)
