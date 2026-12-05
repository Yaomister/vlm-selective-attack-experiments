#!/bin/bash
#SBATCH --job-name=general-concepts
#SBATCH --partition=multigpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/general_concepts_%A_%a.out
#SBATCH --array=0-6

mkdir -p logs

source /home/yao.eric/vlm-selective-attack/.venv/bin/activate


PAIRS_PER_TASK=28
START=$((SLURM_ARRAY_TASK_ID * PAIRS_PER_TASK))
END=$((START + PAIRS_PER_TASK))

python -m experiments.experiment_v4 \
    --model_name LLaVA-1.5-7b \
    --dataset_dir ./sorted \
    --output_dir ./attack_results/ablation/general_concepts \
    --steps 200 \
    --epsilon 0.025 \
    --alpha 0.001 \
    --mu 10 \
    --layer_from_last -1 \
    --pooling_method last_token \
    --subset "$START-$END" \
    --prompt-safety "safety" \
    --prompt-description "description"
