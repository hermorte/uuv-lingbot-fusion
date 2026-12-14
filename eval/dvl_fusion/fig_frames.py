"""Example frames under the visual conditions (same moment of the route in every run).
Run (fusion-env): cd ~/eval && python -m dvl_fusion.fig_frames [--t 35]"""
import argparse, glob, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .paper_figs import style, save, COL2

OUT = os.path.expanduser("~/SimEnvGoDot/.godot-home/data/godot/app_userdata/GogdotUUVSim/SimulationOutput")
PANELS = [("Run1_s2", "Baseline, 90° FOV", 10), ("Run2_60fov_s2", "Baseline, 60° FOV", 10),
          ("Run7_60fov_05watercondition_s2", "Turbid water", 10), ("Run8_60fov_00saturation_s2", "Zero saturation", 10),
          ("Run9_60fov_006noise_s2", "Camera noise", 10), ("Run6_brightness00_s2", "Low brightness (90° FOV)", 10)]

def frame(run, t, hz):
    name = run[:-3]
    d = glob.glob(os.path.join(OUT, "**", f"{name}_pics"), recursive=True)
    if not d: raise FileNotFoundError(f"{name}_pics not found under {OUT}")
    imgs = sorted(p for p in glob.glob(os.path.join(d[0], "*")) if p.lower().endswith((".png", ".jpg")))
    return plt.imread(imgs[min(int(round(t * hz)), len(imgs) - 1)])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--t", type=float, default=35.0)
    a = ap.parse_args(); style()
    fig, axes = plt.subplots(2, 3, figsize=(COL2, 3.3))
    for ax, (run, title, hz) in zip(axes.ravel(), PANELS):
        ax.imshow(frame(run, a.t, hz)); ax.set_title(title, pad=3)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values(): s.set_visible(False)
    fig.tight_layout(w_pad=0.4, h_pad=1.4)
    save(fig, "fig_conditions_frames")

if __name__ == "__main__":
    main()
