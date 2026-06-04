"""
GRPO 训练主脚本（LoRA + HuggingFace generate 版本）。
基于 Qwen3 系列 + GSM8K，支持本地模型和自动下载数据。

设计原则：
  - 用 HF model.generate() 做 Rollout，简洁可控
  - 用 LoRA 做参数高效微调，单卡 24GB 可训练
  - Ref 模型放 CPU，计算时临时移到 GPU，用完立即移回
  - 完整的 GRPO 循环：Rollout → Reward → Advantage → PPO clip + Entropy + KL
"""

import os
import gc
import argparse
from dataclasses import dataclass
from typing import List

# ============================================================
#  国内网络：优先使用 HF 镜像
# ============================================================
_HF_MIRROR = os.environ.get("HF_MIRROR", "https://hf-mirror.com")
if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = _HF_MIRROR
print(f"[network] HF_ENDPOINT = {os.environ['HF_ENDPOINT']}")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

from data_utils import create_dataloaders, decode_prompts
from reward import compute_score


# ============================================================
#  配置
# ============================================================

@dataclass
class GRPOConfig:
    """GRPO 训练配置。"""
    # 模型
    model_name: str = "Qwen/Qwen2.5-0.5B"

    # LoRA
    lora_r: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    # 数据
    max_prompt_length: int = 512
    max_response_length: int = 256
    train_batch_size: int = 8             # 每步多少个不同的 prompt

    # GRPO 采样
    n_samples: int = 4                    # 每个 prompt 生成几条回复
    temperature: float = 1.0
    top_p: float = 1.0

    # PPO 超参
    lr: float = 5e-7
    clip_ratio: float = 0.2
    entropy_coeff: float = 0.01
    kl_coeff: float = 0.001
    ppo_epochs: int = 1
    grad_clip: float = 1.0

    # 训练
    total_steps: int = 500
    eval_every: int = 50
    max_val_samples: int = 150   # 快速验证只用前 150 条，全量太慢
    save_every: int = 200
    log_every: int = 5

    # 输出
    output_dir: str = "./checkpoints"

    # WandB
    use_wandb: bool = True
    wandb_project: str = "simplegrpo"
    wandb_run_name: str = "qwen3-gsm8k-grpo"

    # 随机种子
    seed: int = 42


# ============================================================
#  模型加载
# ============================================================

def build_models(config: GRPOConfig):
    """加载 base 模型、LoRA 训练模型、ref 模型。"""
    print("  加载 base 模型 ...")
    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    ).cuda()
    # 梯度检查点：时间换空间，显存减半，640 token 序列也能稳定训练
    base_model.gradient_checkpointing_enable()

    # Ref 模型——独立副本，始终冻结，放 CPU 节省显存
    print("  加载 ref 模型（CPU）...")
    ref_model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    ).cpu()
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    # LoRA 适配器
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    peft_model = get_peft_model(base_model, lora_config)
    peft_model.train()
    peft_model.print_trainable_parameters()

    return peft_model, ref_model


# ============================================================
#  GRPO 核心算法
# ============================================================

def compute_grpo_advantage(rewards_2d: torch.Tensor):
    """
    GRPO 组内标准化。

    Args:
        rewards_2d: (batch_size, n_samples)  每个 prompt 的 N 条回复的 reward

    Returns:
        advantages_2d: (batch_size, n_samples)
    """
    group_mean = rewards_2d.mean(dim=-1, keepdim=True)
    group_std = rewards_2d.std(dim=-1, keepdim=True) + 1e-8
    advantages = (rewards_2d - group_mean) / group_std
    return torch.nan_to_num(advantages, nan=0.0)


def compute_kl_div(log_prob, ref_log_prob):
    """low-variance KL estimator (Schulman 2020)。"""
    log_ratio = ref_log_prob - log_prob
    return torch.clamp(torch.exp(log_ratio) - log_ratio - 1, min=-10, max=10)


# ============================================================
#  前向传播工具
# ============================================================

def get_log_prob_and_entropy(
    model, input_ids, attention_mask, response_labels, temperature=1.0
):
    """
    前向传播 → 返回 response 部分的逐 token log_prob 和 entropy。

    Args:
        model: HF CausalLM（可以是 base / peft / ref 任意一种）
        input_ids: (B, total_len)  完整 prompt+response
        attention_mask: (B, total_len)
        response_labels: (B, response_len)  真实 response token ids（pad 部分填 -100）
        temperature: 温度缩放

    Returns:
        token_log_prob: (B, response_len)
        entropy: (B, response_len)
    """
    was_training = model.training
    if was_training:
        model.eval()

    try:
        response_len = response_labels.shape[1]
        total_len = input_ids.shape[1]

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # (B, total_len, vocab_size)

        # 取最后 response_len 个位置的 logits（对应 response tokens 的预测）
        slice_start = total_len - response_len - 1
        shift_logits = logits[:, slice_start:total_len - 1, :]  # (B, response_len, vocab_size)
        assert shift_logits.shape[1] == response_len, \
            f"Shape bug: shift_logits[:,1]={shift_logits.shape[1]}, expected {response_len}"
        shift_logits = shift_logits / temperature

        log_probs = F.log_softmax(shift_logits, dim=-1)

        valid_mask = (response_labels != -100).float()  # (B, response_len)
        safe_labels = response_labels.clamp(min=0)

        token_log_prob = torch.gather(
            log_probs, dim=-1, index=safe_labels.unsqueeze(-1)
        ).squeeze(-1)  # (B, response_len)
        token_log_prob = token_log_prob * valid_mask

        probs = F.softmax(shift_logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)  # (B, response_len)
    finally:
        if was_training:
            model.train()

    return token_log_prob, entropy


# ============================================================
#  生成（HF generate）
# ============================================================

@torch.no_grad()
def generate_responses(
    model,
    tokenizer,
    input_ids: torch.Tensor,       # (B, prompt_padded_len) — 左 padding
    attention_mask: torch.Tensor,  # (B, prompt_padded_len)
    n_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
):
    """
    用 HF model.generate() 生成 N 条回复。

    HF generate 返回 (B*N, prompt_padded_len + actual_resp_len)，
    即保留左 padding 的原始 prompt + 新生成的 tokens。
    直接按 prompt_padded_len 切分，不用担心 padding 量不一致。

    Returns:
        full_ids:      (B*N, prompt_padded_len + max_new_tokens)
        resp_ids:      (B*N, max_new_tokens)
        prompt_texts_expanded, response_texts: 用于 reward 计算
    """
    model.eval()

    gen_out = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        num_return_sequences=n_samples,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        return_dict_in_generate=False,
    )
    # gen_out: (B*N, prompt_padded_len + actual_resp_len)
    # 注意：保留了左 padding！按 padded 长度切即可。

    B, prompt_padded_len = input_ids.shape
    total_samples = B * n_samples

    # 按 padded 长度截取 response（不用去算"实际"长度）
    resp_ids_raw = gen_out[:, prompt_padded_len:]  # (B*N, actual_resp_len)
    actual_resp_len = resp_ids_raw.shape[1]

    # pad / truncate to max_new_tokens
    if actual_resp_len > max_new_tokens:
        resp_ids = resp_ids_raw[:, :max_new_tokens]
    elif actual_resp_len < max_new_tokens:
        pad = torch.full(
            (total_samples, max_new_tokens - actual_resp_len),
            tokenizer.pad_token_id or tokenizer.eos_token_id,
            dtype=resp_ids_raw.dtype, device=resp_ids_raw.device,
        )
        resp_ids = torch.cat([resp_ids_raw, pad], dim=1)
    else:
        resp_ids = resp_ids_raw

    # 拼接 full_ids：保留原始左 padding 的 prompt（attention_mask 会处理 padding）
    prompt_tiled = input_ids.repeat_interleave(n_samples, dim=0)  # (B*N, prompt_padded_len)
    full_ids = torch.cat([prompt_tiled, resp_ids], dim=1)         # (B*N, prompt_padded_len + max_new_tokens)

    # 解码（仅用于 reward）
    prompt_texts = tokenizer.batch_decode(input_ids, skip_special_tokens=True)
    prompt_texts_expanded = [pt for pt in prompt_texts for _ in range(n_samples)]
    response_texts = tokenizer.batch_decode(resp_ids, skip_special_tokens=True)

    return full_ids, prompt_padded_len, resp_ids, prompt_texts_expanded, response_texts


# ============================================================
#  验证
# ============================================================

@torch.no_grad()
def evaluate(val_loader, model, tokenizer, config: GRPOConfig, quick: bool = True):
    """验证集 accuracy（greedy decoding）。

    Args:
        quick: True 时只用前 max_val_samples 条（快速评估），False 时全量
    """
    model.eval()
    correct = 0
    total = 0
    limit = config.max_val_samples if quick else float("inf")

    for batch in val_loader:
        if total >= limit:
            break

        input_ids = batch["input_ids"].cuda()
        attention_mask = batch["attention_mask"].cuda()
        ground_truths = batch["ground_truth"]

        gen_out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=config.max_response_length,
            do_sample=False,
            num_return_sequences=1,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        response_texts = tokenizer.batch_decode(
            gen_out[:, input_ids.shape[1]:], skip_special_tokens=True
        )
        prompt_texts = decode_prompts(tokenizer, input_ids, attention_mask)

        for prompt, response, gt in zip(prompt_texts, response_texts, ground_truths):
            result = compute_score(response, gt)
            correct += result["correctness"]
            total += 1
            if total >= limit:
                break

    model.train()
    return {"val/accuracy": correct / total if total > 0 else 0}


# ============================================================
#  训练主循环
# ============================================================

def train(config: GRPOConfig):
    # ---- 0. WandB ----
    if config.use_wandb:
        import wandb
        wandb.init(
            project=config.wandb_project,
            name=config.wandb_run_name,
            config=vars(config),
        )

    # ---- 1. Tokenizer ----
    print(f"\n{'='*60}")
    print(f"SimpleGRPO: {config.model_name} + LoRA on GSM8K")
    print(f"{'='*60}\n")
    print("[1/4] 加载 tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # 左 padding：Causal LM 生成时必须左侧填充，否则 position_ids 错位
    tokenizer.padding_side = "left"

    # ---- 2. 数据 ----
    print("[2/4] 加载 GSM8K ...")
    train_loader, val_loader = create_dataloaders(
        tokenizer,
        batch_size=config.train_batch_size,
        max_prompt_length=config.max_prompt_length,
        max_response_length=config.max_response_length,
    )

    # ---- 3. 模型 ----
    print("[3/4] 构建模型 (LoRA + Ref) ...")
    peft_model, ref_model = build_models(config)
    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=config.lr)

    from torch.optim.lr_scheduler import CosineAnnealingLR
    scheduler = CosineAnnealingLR(optimizer, T_max=config.total_steps)

    # ---- 4. 训练 ----
    print(f"[4/4] 开始训练 (steps={config.total_steps}) ...\n")
    global_step = 0
    best_accuracy = 0.0

    while global_step < config.total_steps:
        for batch in train_loader:
            if global_step >= config.total_steps:
                break

            input_ids = batch["input_ids"].cuda()         # (B, prompt_len)
            attention_mask = batch["attention_mask"].cuda()
            ground_truths = batch["ground_truth"]          # List[str]
            B = input_ids.shape[0]

            # ============ Phase 1: Rollout ============
            full_ids, prompt_actual_len, resp_ids_all, prompt_texts, response_texts = generate_responses(
                peft_model, tokenizer, input_ids, attention_mask,
                n_samples=config.n_samples,
                max_new_tokens=config.max_response_length,
                temperature=config.temperature,
                top_p=config.top_p,
            )
            # full_ids:      (B*N, prompt_actual_len + max_new_tokens) — 右 padding
            # resp_ids_all:  (B*N, max_new_tokens)
            torch.cuda.empty_cache()  # 释放 generate 的 KV cache

            total_samples = B * config.n_samples
            pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

            # ============ Phase 2: 构建训练 tensors ============
            train_input_ids = full_ids.cuda()  # (B*N, prompt_padded_len + max_new_tokens)

            # 复用原始的 attention_mask 处理 prompt 左 padding（0=pad, 1=有效）
            prompt_valid_mask = attention_mask.repeat_interleave(config.n_samples, dim=0).cuda()
            resp_valid_mask = (resp_ids_all != pad_id).long().cuda()
            train_attn_mask = torch.cat([prompt_valid_mask, resp_valid_mask], dim=1)

            # response_labels: pad 填 -100（ignore index）
            resp_labels = resp_ids_all.clone().cuda()
            resp_labels[resp_valid_mask == 0] = -100
            resp_mask = resp_valid_mask

            # ============ Phase 3: 计算 Reward ============
            rewards_list = []
            format_list = []
            for k in range(total_samples):
                gt = ground_truths[k // config.n_samples]
                result = compute_score(response_texts[k], gt)
                rewards_list.append(result["score"])
                format_list.append(result.get("has_format", 0.0))

            rewards = torch.tensor(rewards_list, dtype=torch.float32)  # (B*N,)
            format_rate = np.mean(format_list)
            rewards_2d = rewards.view(B, config.n_samples)  # (B, N)

            # ============ Phase 4: old_log_prob + ref_log_prob（micro-batch）============
            old_log_prob_list, ref_log_prob_list = [], []
            phase4_mb = 4  # micro-batch size for Phase 4 log-prob computation

            peft_model.eval()
            with torch.no_grad():
                for i in range(0, total_samples, phase4_mb):
                    mb_logp, _ = get_log_prob_and_entropy(
                        peft_model,
                        train_input_ids[i:i + phase4_mb],
                        train_attn_mask[i:i + phase4_mb],
                        resp_labels[i:i + phase4_mb],
                        temperature=config.temperature,
                    )
                    old_log_prob_list.append(mb_logp)
            old_log_prob = torch.cat(old_log_prob_list, dim=0)

            ref_model.cuda()
            with torch.no_grad():
                for i in range(0, total_samples, phase4_mb):
                    mb_logp, _ = get_log_prob_and_entropy(
                        ref_model,
                        train_input_ids[i:i + phase4_mb],
                        train_attn_mask[i:i + phase4_mb],
                        resp_labels[i:i + phase4_mb],
                        temperature=config.temperature,
                    )
                    ref_log_prob_list.append(mb_logp)
            ref_model.cpu()
            ref_log_prob = torch.cat(ref_log_prob_list, dim=0)
            torch.cuda.empty_cache()

            # ============ Phase 5: GRPO Advantage ============
            advantages_2d = compute_grpo_advantage(rewards_2d)  # (B, N)
            advantages = advantages_2d.view(-1, 1).expand(-1, resp_labels.shape[1]).cuda()  # (B*N, resp_len)

            # ============ Phase 6: PPO Update（micro-batch 梯度累积）============
            peft_model.train()
            ppo_metrics = {}

            micro_batch_size = 2  # 每次最多处理 2 条样本，640 token 时安全
            micro_batches = list(range(0, total_samples, micro_batch_size))

            for _ in range(config.ppo_epochs):
                optimizer.zero_grad()

                total_pg, total_ent, total_kl, total_clip = 0.0, 0.0, 0.0, 0.0
                total_valid = 0

                for start in micro_batches:
                    end = min(start + micro_batch_size, total_samples)
                    mb_input_ids = train_input_ids[start:end]
                    mb_attn_mask = train_attn_mask[start:end]
                    mb_resp_labels = resp_labels[start:end]
                    mb_resp_mask = resp_mask[start:end]
                    mb_old_logp = old_log_prob[start:end]
                    mb_ref_logp = ref_log_prob[start:end]
                    mb_adv = advantages[start:end]

                    log_prob, entropy = get_log_prob_and_entropy(
                        peft_model, mb_input_ids, mb_attn_mask,
                        mb_resp_labels, temperature=config.temperature,
                    )

                    log_ratio = log_prob - mb_old_logp.detach()
                    ratio = torch.exp(log_ratio)

                    pg1 = -mb_adv.detach() * ratio
                    pg2 = -mb_adv.detach() * torch.clamp(
                        ratio, 1.0 - config.clip_ratio, 1.0 + config.clip_ratio
                    )
                    pg_loss = torch.max(pg1, pg2)

                    nv = mb_resp_mask.sum() + 1e-8
                    pg_loss = (pg_loss * mb_resp_mask).sum() / nv
                    ent_loss = (entropy * mb_resp_mask).sum() / nv

                    kl_div = compute_kl_div(log_prob, mb_ref_logp.detach())
                    kl_loss = (kl_div * mb_resp_mask).sum() / nv

                    mb_total = pg_loss - config.entropy_coeff * ent_loss + config.kl_coeff * kl_loss
                    # 按样本数缩放，做梯度累积
                    (mb_total * (end - start) / total_samples).backward()

                    total_pg += pg_loss.item() * (end - start)
                    total_ent += ent_loss.item() * (end - start)
                    total_kl += kl_loss.item() * (end - start)
                    clip_f = ((ratio < 1.0 - config.clip_ratio) | (ratio > 1.0 + config.clip_ratio)).float()
                    total_clip += (clip_f * mb_resp_mask).sum().item()
                    total_valid += nv.item()

                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), config.grad_clip)
                optimizer.step()
                scheduler.step()

                ppo_metrics = {
                    "train/pg_loss": total_pg / total_samples,
                    "train/entropy": total_ent / total_samples,
                    "train/kl_div": total_kl / total_samples,
                    "train/clip_frac": total_clip / (total_valid + 1e-8),
                }

            # ============ Phase 7: 指标 & 日志 ============
            avg_score = rewards.mean().item()
            avg_adv = advantages_2d.abs().mean().item()
            avg_resp_len = resp_mask.sum(dim=-1).float().mean().item()
            # 截断率：多少条回复打满了 max_response_len（可能被截断，没写出 \boxed{}）
            trunc_rate = (resp_mask.sum(dim=-1) >= config.max_response_length).float().mean().item()

            log_dict = {
                "train/score": avg_score,
                "train/format_rate": format_rate,
                "train/advantage_abs": avg_adv,
                "train/response_len": avg_resp_len,
                "train/truncation_rate": trunc_rate,
                "train/lr": scheduler.get_last_lr()[0],
                **ppo_metrics,
            }

            if config.use_wandb:
                import wandb
                wandb.log(log_dict, step=global_step)

            if global_step % config.log_every == 0 or global_step <= 3:
                print(
                    f"step={global_step:4d} | "
                    f"score={avg_score:.3f} | fmt={format_rate:.2f} | adv={avg_adv:.3f} | "
                    f"pg={ppo_metrics.get('train/pg_loss', 0):.4f} | "
                    f"kl={ppo_metrics.get('train/kl_div', 0):.4f} | "
                    f"ent={ppo_metrics.get('train/entropy', 0):.4f} | "
                    f"lr={scheduler.get_last_lr()[0]:.2e} | rlen={avg_resp_len:.0f} | trunc={trunc_rate:.2f}"
                )

            # ============ Phase 8: 验证 & 保存 ============
            if global_step % config.eval_every == 0 and global_step > 0:
                metrics = evaluate(val_loader, peft_model, tokenizer, config)
                print(f"  >>> VAL: accuracy={metrics['val/accuracy']:.4f}")
                if config.use_wandb:
                    import wandb
                    wandb.log(metrics, step=global_step)

                if metrics["val/accuracy"] > best_accuracy:
                    best_accuracy = metrics["val/accuracy"]
                    save_path = os.path.join(config.output_dir, "best_model")
                    os.makedirs(save_path, exist_ok=True)
                    peft_model.save_pretrained(save_path)
                    tokenizer.save_pretrained(save_path)
                    print(f"  >>> Saved best (acc={best_accuracy:.4f})")

            if global_step % config.save_every == 0 and global_step > 0:
                save_path = os.path.join(config.output_dir, f"ckpt-{global_step}")
                os.makedirs(save_path, exist_ok=True)
                peft_model.save_pretrained(save_path)
                print(f"  >>> Saved {save_path}")

            global_step += 1

    # ---- 完成 ----
    print(f"\n{'='*60}")
    print(f"训练完成!  best_val_acc={best_accuracy:.4f}")
    print(f"{'='*60}\n")
    if config.use_wandb:
        import wandb
        wandb.finish()


# ============================================================
#  命令行入口
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SimpleGRPO: Minimal GRPO Training")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--n_samples", type=int, default=4,
                        help="每个 prompt 生成的回复数（GRPO 组大小）")
    parser.add_argument("--lr", type=float, default=5e-7)
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--max_prompt_len", type=int, default=512)
    parser.add_argument("--max_response_len", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--clip_ratio", type=float, default=0.2)
    parser.add_argument("--kl_coeff", type=float, default=0.001)
    parser.add_argument("--entropy_coeff", type=float, default=0.01)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_wandb", action="store_true",
                        help="禁用 WandB logging")
    parser.add_argument("--wandb_project", type=str, default="simplegrpo")
    parser.add_argument("--wandb_run", type=str, default="qwen3-gsm8k-grpo")

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    config = GRPOConfig(
        model_name=args.model,
        lora_r=args.lora_r,
        train_batch_size=args.batch_size,
        n_samples=args.n_samples,
        lr=args.lr,
        total_steps=args.max_steps,
        max_prompt_length=args.max_prompt_len,
        max_response_length=args.max_response_len,
        temperature=args.temperature,
        clip_ratio=args.clip_ratio,
        kl_coeff=args.kl_coeff,
        entropy_coeff=args.entropy_coeff,
        eval_every=args.eval_every,
        output_dir=args.output_dir,
        seed=args.seed,
        use_wandb=not args.no_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run,
    )

    print(f"\n配置: {vars(config)}\n")
    train(config)
