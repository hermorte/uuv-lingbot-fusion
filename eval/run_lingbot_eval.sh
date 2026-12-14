#!/usr/bin/env bash
# usage: run_lingbot_eval.sh <run_name> [stride]     e.g. run_lingbot_eval.sh runfolder_run1 2
set -e
RUN=$1; STRIDE=${2:-2}
OUT=~/SimEnvGoDot/.godot-home/data/godot/app_userdata/GogdotUUVSim/SimulationOutput
source ~/lingbot-env/bin/activate
DIR=$(find "$OUT" -maxdepth 3 -type d -name "$RUN" | head -1)
[ -n "$DIR" ] || { echo "Run folder $RUN not found under $OUT"; exit 1; }
PICS=$DIR/${RUN}_pics; CSV=$(grep -l basis_xx "$DIR"/${RUN}_csv/*.csv | head -1)
N_IMG=$(ls "$PICS" | grep -c -E '\.(png|jpg)$'); N_GT=$(( $(wc -l < "$CSV") - 1 ))
T0=$(sed -n 2p "$CSV" | cut -d, -f1); T1=$(tail -1 "$CSV" | cut -d, -f1)
DT=$(python -c "print(($T1-$T0)/($N_GT-1))")
FPS=$(python -c "print(1/($DT*$STRIDE))")
TMAX=$(python -c "print(0.4*$DT)")
echo "Run: $DIR"; echo "images $N_IMG, GT rows $N_GT, t0 $T0, dt $DT s -> LingBot at $FPS Hz (stride $STRIDE)"
[ "$N_IMG" -eq "$N_GT" ] || echo "WARNING: image count and GT rows differ - check before trusting timestamps"

RES=~/runs/${RUN}_s${STRIDE}; mkdir -p "$RES/results"; cd "$RES"
python ~/lingbot-map/demo.py --model_path ~/models/lingbot-map.pt --image_folder "$PICS" \
  --stride $STRIDE --use_sdpa ${@:3} > lingbot_log.txt 2>&1 &
PID=$!
until grep -q "Saved poses" lingbot_log.txt 2>/dev/null || ! kill -0 $PID 2>/dev/null; do sleep 5; done
sleep 2; kill $PID 2>/dev/null || true
tr '\r' '\n' < lingbot_log.txt | grep -E "keyframe_interval|Inference done|GPU peak|Saved poses" || true
[ -f lingbot_poses.npz ] || { echo "LingBot-Map did not save poses:"; tail -20 lingbot_log.txt; exit 1; }

export MPLBACKEND=Agg
python ~/eval/gt_to_tum.py "$CSV" results/gt_tum.txt --frd
python ~/eval/lingbot_to_tum.py lingbot_poses.npz results/est_lingbot.txt --fps $FPS --t0 $T0 --convention w2c
cd results
evo_ape tum gt_tum.txt est_lingbot.txt -a -s -v --t_max_diff $TMAX --save_plot ape_${RUN}.pdf | grep -E "Scale|rmse|mean|max"
evo_rpe tum gt_tum.txt est_lingbot.txt -a -s --t_max_diff $TMAX --delta 1 --delta_unit m | grep -E "rmse|mean"
evo_traj tum est_lingbot.txt --ref gt_tum.txt -a -s --t_max_diff $TMAX --plot_mode xz --save_plot traj_${RUN}_xz.pdf
python ~/eval/match_gt.py gt_tum.txt est_lingbot.txt gt_matched.txt
python ~/eval/diagnose.py gt_matched.txt est_lingbot.txt 3
echo "Results in $RES/results"
