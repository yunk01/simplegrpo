"""
全量 GSM8K 测试集评估。
用法:
  # 评估 LoRA 模型
  python eval_full.py --model ./Qwen3-0.6B --lora ./checkpoints/best_model
  # 评估基座模型（不加 LoRA）
  python eval_full.py --model ./Qwen3-0.6B --base_only --max_response_len 1024
"""

import argparse
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from data_utils import create_dataloaders, decode_prompts
from reward import compute_score

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="./Qwen3-0.6B")
parser.add_argument("--lora", type=str, default="./checkpoints/best_model")
parser.add_argument("--base_only", action="store_true",
                    help="只评估基座模型，不加载 LoRA")
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument("--max_response_len", type=int, default=512)
args = parser.parse_args()

print(f"加载 base: {args.model}")
tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"
base_model = AutoModelForCausalLM.from_pretrained(
    args.model, dtype=torch.bfloat16, trust_remote_code=True,
    attn_implementation="sdpa",
).cuda()

if args.base_only:
    print("跳过 LoRA，直接评估基座模型")
    model = base_model
else:
    print(f"加载 LoRA: {args.lora}")
    model = PeftModel.from_pretrained(base_model, args.lora)
model.eval()

# 加载全量验证集
_, val_loader = create_dataloaders(
    tokenizer, batch_size=args.batch_size,
    max_prompt_length=512,
    max_response_length=args.max_response_len,
)

correct = 0
total = 0

total_samples = len(val_loader.dataset)
report_every = 100
next_report = report_every

print(f"\n开始评估 {total_samples} 条 GSM8K 测试集 ...\n")
for batch in tqdm(val_loader, desc="评估中"):
    input_ids = batch["input_ids"].cuda()
    attention_mask = batch["attention_mask"].cuda()
    ground_truths = batch["ground_truth"]

    with torch.no_grad():
        gen_out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=args.max_response_len,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    response_texts = tokenizer.batch_decode(
        gen_out[:, input_ids.shape[1]:], skip_special_tokens=True
    )

    for response, gt in zip(response_texts, ground_truths):
        result = compute_score(response, gt)
        correct += result["correctness"]
        total += 1

        if total >= next_report:
            print(f"  [{total}/{total_samples}] 正确: {int(correct)}  |  准确率: {correct/total*100:.2f}%")
            next_report = total + report_every

print(f"\n{'='*50}")
print(f"全量 GSM8K 测试集结果: {correct}/{total} = {correct/total*100:.2f}%")
print(f"{'='*50}")
