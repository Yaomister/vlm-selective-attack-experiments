#!/bin/bash
#SBATCH --job-name=get_fuzzier_images
#SBATCH --partition=multigpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/epsilon_%A_%a.out
#SBATCH --array=0-2

source scripts/sweep_common.sh

EPSILONS=(0.05 0.5 1)
EPSILON=${EPSILONS[$SLURM_ARRAY_TASK_ID]}
STEP=800
ALPHA=0.005

run_attack LLaVA-1.5-7b fuzzier/epsilon_${EPSILON}_step_${STEP}
