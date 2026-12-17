#!/bin/bash
#SBATCH --job-name=ablation_general_concept_against_similar_prompts
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/ablation_general_concept_against_similar_prompts_%A_%a.out
#SBATCH --array=0-7

mkdir -p logs

source /home/yao.eric/vlm-selective-attack/.venv/bin/activate

SRC=$PWD/attack_results/ablation/general_concepts
VIEW=./ablation_inputs/general_concepts
mkdir -p $VIEW/LLaVA-1.5-7b/epsilon_0.025
for f in $SRC/*_pert.png; do
  ln -s "$f" $VIEW/LLaVA-1.5-7b/epsilon_0.025/ 2>/dev/null || true
done

python -m experiments.ablation \
  --experiment general_concept_against_similar_prompts \
  --dataset-dir $VIEW \
  --output-dir ./ablation/shard_$SLURM_ARRAY_TASK_ID \
  --num-shards 8 \
  --shard-id $SLURM_ARRAY_TASK_ID
