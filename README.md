# SimpleGRPO

Minimal GRPO (Group Relative Policy Optimization) training for mathematical reasoning, from scratch. Zero RL — train directly from a base model using only rule-based rewards, no SFT.

## Results

| Model | Params | Method | GSM8K Best Val Acc |
|-------|--------|--------|-------------------|
| Qwen2.5-0.5B | 494M | Base | N/A (not measured) |
| Qwen2.5-0.5B | 494M | + GRPO + LoRA | **44.7%** |
| Qwen3-0.6B | 601M | Base | ~59% (official) |
| Qwen3-0.6B | 601M | + GRPO + LoRA | **68.7%** |

*All training on a single RTX 4090 24GB.*

**Key finding:** KL divergence coefficient is critical — Qwen3-0.6B requires `kl_coeff=0.005` (5× higher than the standard 0.001) to prevent training collapse.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download model (or use any local Qwen3 model)
# Place it at ./Qwen3-0.6B

# 3. Train
bash run.sh
```

## File Structure

```
train_grpo.py      — Main training script (GRPO algorithm, training loop, model loading)
data_utils.py      — GSM8K data loading with one-shot prompt
reward.py          — Conditional reward function with fallback answer extraction
eval_full.py       — Full GSM8K test set evaluation
test_model.py      — Single inference test
run.sh             — One-click launch script
requirements.txt   — Python dependencies
report/            — LaTeX project report & presentation
```

## Key Hyperparameters

| Parameter | Qwen3-0.6B | Qwen2.5-0.5B |
|-----------|-----------|-------------|
| `kl_coeff` | **0.005** | 0.001 |
| `max_response_len` | 800 | 384 |
| `batch_size` | 4 | 4 |
| `n_samples` | 4 | 4 |
| `lr` | 2e-6 | 2e-6 |
| LoRA `r` | 8 | 8 |

## Reward Design

Conditional scoring to prevent reward hacking:

- Correct + `\boxed{}` format → **+1.2**
- Correct + no format (fallback extracts last number) → **+1.0**
- Wrong + has format → +0.1 × length factor
- Wrong + no format → 0.0
- Length penalty **only on wrong** answers (never penalize correct reasoning)

## Training Loop (8 Phases per Step)

1. Rollout — generate N=4 responses per prompt
2. Build tensors — padding, attention mask, labels
3. Compute reward — rule-based scoring
4. old/ref log prob — forward pass (micro-batch)
5. GRPO advantage — group-wise normalization
6. PPO update — clip loss + entropy + KL (micro-batch gradient accumulation)
7. Logging — WandB metrics
8. Eval & save — quick validation, best checkpoint

## License

MIT
