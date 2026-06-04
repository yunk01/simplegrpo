"""
GSM8K 数据加载模块。
自动从 HuggingFace 下载数据，应用 chat template，返回 DataLoader。
"""

from typing import Dict

import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import PreTrainedTokenizer


SYSTEM_PROMPT = (
    "Solve with brief math steps only (no explanations). "
    "Put your final answer within \\boxed{}."
)

FEW_SHOT_EXAMPLE = (
    "Example:\n"
    "Q: Janet's ducks lay 16 eggs per day. She eats 3 for breakfast and"
    " uses 4 for muffins. She sells the rest at $2 each."
    " How much does she make daily?\n"
    "A: 16-3-4=9. 9*2=18. \\boxed{18}"
)


class GSM8KDataset(Dataset):
    """GSM8K 数据集，自动应用 Qwen chat template 并 tokenize。"""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        split: str = "train",
        max_prompt_length: int = 512,
        max_response_length: int = 512,
    ):
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.max_response_length = max_response_length

        # ------ 自动下载 GSM8K ------
        # 显式指定 "main" 子集，兼容新版 datasets 库
        raw = load_dataset("openai/gsm8k", "main", split=split)
        self.questions = []
        self.ground_truths = []

        for item in raw:
            # GSM8K answer 格式: "#### 42"，提取最后的数值
            answer = item["answer"].split("####")[-1].strip()
            # 构建 chat prompt
            chat = [
                {"role": "user", "content": FEW_SHOT_EXAMPLE + "\n\n" + item["question"] + "\n\n" + SYSTEM_PROMPT}
            ]
            prompt_text = tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True
            )
            self.questions.append(prompt_text)
            self.ground_truths.append(answer)

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        prompt_text = self.questions[idx]

        # 左 padding：Causal LM 生成时必须左侧填充，否则 position_ids 错位
        encoding = self.tokenizer(
            prompt_text,
            truncation=True,
            max_length=self.max_prompt_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"][0],       # [max_prompt_length]
            "attention_mask": encoding["attention_mask"][0],
            "ground_truth": self.ground_truths[idx],
        }


def collate_fn(batch):
    """自定义 collate，保持 ground_truth 为字符串列表。"""
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "ground_truth": [b["ground_truth"] for b in batch],
    }


def create_dataloaders(
    tokenizer: PreTrainedTokenizer,
    batch_size: int = 8,
    max_prompt_length: int = 512,
    max_response_length: int = 512,
):
    """创建 train / val DataLoader。"""
    train_ds = GSM8KDataset(
        tokenizer, split="train",
        max_prompt_length=max_prompt_length,
        max_response_length=max_response_length,
    )
    # GSM8K 只有 train/test，我们用 test 做验证
    val_ds = GSM8KDataset(
        tokenizer, split="test",
        max_prompt_length=max_prompt_length,
        max_response_length=max_response_length,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )

    print(f"GSM8K 数据加载完成: train={len(train_ds)}, val={len(val_ds)}")
    return train_loader, val_loader


def decode_prompts(tokenizer, input_ids, attention_mask):
    """将左 padding 的 input_ids 解码为纯文本（去掉 padding 部分）。"""
    texts = []
    for i in range(input_ids.shape[0]):
        mask = attention_mask[i].bool()
        valid_ids = input_ids[i][mask]
        texts.append(tokenizer.decode(valid_ids, skip_special_tokens=False))
    return texts
