#!/bin/bash
#SBATCH --job-name=ablation_batch_prompt_against_each_one
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/ablation_batch_prompt_against_each_one_%A_%a.out
#SBATCH --array=0-7

mkdir -p logs

source /home/yao.eric/vlm-selective-attack/.venv/bin/activate

python -m experiments.ablation \
  --experiment batch_prompt_against_new_prompt \
  --dataset-dir ./attack_results/ablation/batch_prompt \
  --output-dir ./ablation/shard_$SLURM_ARRAY_TASK_ID \
  --num-shards 8 \
  --shard-id $SLURM_ARRAY_TASK_ID
