# uuv-lingbot-fusion

Code for the specialisation project *Multi-modal Sensing and Perception for Underwater Autonomy: Evaluating and Fusing a Streaming Feed-Forward 3D Model with Inertial and Acoustic Navigation in a Simulated Underwater Environment* (Herman Mortensen, NTNU, December 2026).

The project runs the streaming 3D reconstruction model [LingBot-Map](https://github.com/robbyant/lingbot-map) zero-shot on simulated underwater sequences, and fuses its output with a gyroscope, a DVL and a depth sensor in a GTSAM pose graph (batch and iSAM2).

This repository contains only the code written for the project. It does **not** contain:
- the Godot UUV simulation framework (Årdal, NTNU) and its `ros2-bridge` branch (Sullivan, NTNU), which the Godot files here extend,
- LingBot-Map itself, which is run with its released code and weights,
- the recorded sequences and results.

## Contents

| Folder | Report section | What it is |
|---|---|---|
| `godot/scripts/imu_kinematic.gd` | 4.3.2 | IMU that follows any node and derives its measurements from that node's pose by finite differences (angular rate from the skew-symmetric part of R_k R_{k-1}^T) |
| `godot/patches/ping_glsl_unlit_echo.patch` | 4.3.1 | DVL fix: robust echo strength for unlit, double-sided materials (the coral models), so every surface in range returns an echo |
| `godot/patches/pose_spline_follower_start.patch` | 4.3.2 | The follower starts on the path instead of at its editor position |
| `godot/scripts/run_folder.gd` | 4 | Gives every recording its own named folder for images and CSV logs |
| `godot/scripts/raw_pose_recorder.gd`, `replay_auto_quit.gd` | 4.1, 4.3.2 | Record a driven route, and stop the replay when the route ends so every run has the same length |
| `godot/route/replay_keypoints_mytest.txt` | 4.1 | The route used in all sequences (one pose every 0.5 s, 285 s) |
| `godot/scenes/my_DVL_test.tscn` | 4.2–4.4 | Scene for the recorded sequences: camera, DVL and kinematic IMU on the route follower, with the realistic sensor noise (water condition, FOV and noise are set in the Inspector for each run) |
| `eval/run_lingbot_eval.sh`, `gt_to_tum.py`, `lingbot_to_tum.py`, `match_gt.py` | 5.2 | Zero-shot pipeline: frames → LingBot-Map → TUM trajectories → Sim(3) ATE with evo |
| `eval/compare_*.py`, `segment_ate.py`, `diagnose.py`, `plot_*.py` | 6.1 | Zero-shot comparisons and plots |
| `eval/dvl_fusion/core.py`, `run.py` | 5.3 | Scale correction with the DVL |
| `eval/dvl_fusion/vio_scale.py` | 5.7, 6.3 | Scale from the accelerometer (no DVL) |
| `eval/dvl_fusion/pose_graph.py` | 5.4–5.6, 6.4–6.6 | Pose graph: gyro + DVL odometry, LingBot-Map relative-pose factors (Cauchy), depth factors, iSAM2 online estimate, added sensor errors and noise draws |
| `eval/dvl_fusion/repaint_map.py`, `view_map.py`, `tsdf_map.py` | 5.8, 6.7 | Maps from LingBot-Map depth placed with fused poses, and map consistency against the ground-truth-pose map |
| `eval/dvl_fusion/check_imu.py`, `sensor_validation.py`, `eval/check_dvl.py` | 4.3.3 | Sensor checks against ground truth |
| `eval/dvl_fusion/paper_figs.py`, `fig_*.py`, `plot_rotation.py`, `imu_fusion.py` | 6 | Figures and earlier analyses |

## Using the Godot files

1. Get the Godot UUV simulation framework (Godot 4.7, `ros2-bridge` branch) from its authors.
2. Copy `godot/scripts/*` to the project root, except `imu_kinematic.gd`, which goes in `addons/uuv_simulator/Sensors/IMU/`.
3. Apply the patches from the project root: `git apply godot/patches/*.patch`.
4. Copy the scene to `Tests/Mytests/` and the route to the project root. Set `run_name` on the `RunFolder` node and press play. The output is written to `user://SimulationOutput/<scene>/<run_name>/`.

## Using the Python scripts

Python 3.11 with `numpy`, `scipy`, `matplotlib`, `pandas`, `gtsam` (4.3.0), `evo`, and for the maps `open3d` and `trimesh`. See `requirements.txt`.

The scripts assume the layout used on the lab machine:
- simulator output in `~/SimEnvGoDot/.godot-home/data/godot/app_userdata/GogdotUUVSim/SimulationOutput/`,
- results per run in `~/runs/<run>_s<stride>/results/` (`gt_tum.txt`, `est_lingbot.txt`, LingBot-Map's saved poses and depth),
- the scripts in `~/eval`, run as modules from there.

Change these paths at the top of each script if your layout differs.

Examples, from `~/eval`:
```bash
python -m dvl_fusion.run --est est_lingbot.txt --dvl "DVL_*.csv" --out est_lingbot_dvl.txt --gt gt_tum.txt
python -m dvl_fusion.vio_scale --run Run15_degraded_DVLlog_IMUlog
python -m dvl_fusion.pose_graph --run Run15_degraded_DVLlog_IMUlog --online --depth-sigma 0.05
python -m dvl_fusion.pose_graph --run Run15_degraded_DVLlog_IMUlog --online --depth-sigma 0.05 --lb-baselines 1,5,25,50,100 --lb-rot-deg 1
python -m dvl_fusion.pose_graph --run Run15_degraded_DVLlog_IMUlog --online --depth-sigma 0.05 --lb-baselines none
```
`python -m dvl_fusion.pose_graph --help` lists all options, including the added DVL scale error and the sensor errors for repeated noise draws.

## Licence

The code in this repository is released under the MIT licence (see `LICENSE`). The patches modify files of the Godot UUV simulation framework, which remain under the terms set by its authors.
