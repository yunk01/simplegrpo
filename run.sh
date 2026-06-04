#!/bin/bash
# ============================================================
#  SimpleGRPO — 一键启动 GRPO 训练
#  使用本地 Qwen3-0.6B 模型 + 自动下载 GSM8K 数据
#
#  国内服务器默认使用 hf-mirror.com 加速下载
#  如需换镜像: export HF_MIRROR=https://your-mirror.com
# ============================================================

set -e

echo "=========================================="
echo " SimpleGRPO"
echo " Model:   Qwen3-0.6B (local)"
echo " Dataset: GSM8K       (auto-download)"
echo " Mirror:  ${HF_MIRROR:-https://hf-mirror.com}"
echo "=========================================="

python train_grpo.py \
    --model ./Qwen3-0.6B \
    --batch_size 4 \
    --n_samples 4 \
    --lr 2e-6 \
    --max_steps 3000 \
    --max_prompt_len 512 \
    --max_response_len 800 \
    --temperature 1.0 \
    --clip_ratio 0.2 \
    --kl_coeff 0.005 \
    --entropy_coeff 0.001 \
    --lora_r 8 \
    --eval_every 50 \
    --output_dir ./checkpoints \
    --seed 42 \
    --wandb_project simplegrpo \
    --wandb_run "qwen3-0.6b-gsm8k-grpo-$(date +%m%d-%H%M)"
