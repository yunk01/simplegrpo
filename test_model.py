"""
加载训练好的 LoRA 模型并测试回复。
用法: python test_model.py --model ./Qwen2.5-0.5B --lora ./checkpoints/best_model
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="./Qwen2.5-0.5B")
parser.add_argument("--lora", type=str, default="./checkpoints/best_model")
args = parser.parse_args()

# 加载 base 模型 + LoRA adapter
print(f"加载 base: {args.model}")
tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"
base_model = AutoModelForCausalLM.from_pretrained(
    args.model, dtype=torch.bfloat16, trust_remote_code=True,
    attn_implementation="sdpa",
).cuda()

print(f"加载 LoRA: {args.lora}")
model = PeftModel.from_pretrained(base_model, args.lora)
model.eval()

# 测试题目
test_questions = [
    "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast every morning and bakes muffins for her friends every day with 4 eggs. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much does she make every day at the farmers' market?",
    "Carlos is planting a lemon tree. It takes 2 years to grow. He buys a 2-year-old tree and waits until it's 7 years old. How many years does he wait?",
    "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
]

for i, q in enumerate(test_questions):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": q + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}],
        tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                            pad_token_id=tokenizer.eos_token_id)

    response = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\n{'='*60}")
    print(f"题目 {i+1}: {q}")
    print(f"回复: {response}")
