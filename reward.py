"""
奖励函数模块。
从模型输出中提取 \\boxed{...} 内容并与 ground truth 比较。

采用分级奖励（Reward Shaping）解决冷启动问题：
  - 写出 \\boxed{} 格式  → +0.2（格式奖励，即使答案错也给）
  - 答案正确             → +1.0（正确性奖励）
  - 答案正确 + 格式正确  → +1.2（满分）
"""

import re


def extract_boxed(text: str):
    """
    提取文本中最后一个 \\boxed{...} 的内容。
    支持单层嵌套花括号，返回内容字符串，找不到返回 None。
    """
    # 定位 assistant 回复起点（去掉 prompt 部分）
    text = re.sub(
        r"^.*?<\|im_start\|>assistant",
        "<|im_start|>assistant",
        text,
        flags=re.DOTALL,
        count=1,
    )

    # 去掉 stop words 之后的内容
    for stop in ["</s>", "<|im_end|>", "<|endoftext|>"]:
        idx = text.find(stop)
        if idx != -1:
            text = text[:idx]

    # 递归匹配嵌套花括号
    pattern = r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}"
    matches = list(re.finditer(pattern, text))

    if not matches:
        return None
    return matches[-1].group(1).strip()


def normalize_answer(s: str) -> str:
    """规范化字符串：去空格、去 $、小写。"""
    s = s.strip().lower().rstrip(".").rstrip("%")
    s = s.replace("$", "")
    return s


def _extract_last_number(text: str):
    """Fallback：提取文本中最后一个数字（整数或小数）。"""
    numbers = re.findall(r'-?\d+(?:\.\d+)?', text)
    return numbers[-1] if numbers else None


def compute_score(solution_str: str, ground_truth: str):
    """
    条件分级奖励（防 Reward Hacking + Fallback 版）。

    核心思路：
      - 优先从 \\boxed{} 提取答案，找不到则 fallback 取最后一个数字
      - 做对 + 有 box  → 1.2（满分）
      - 做对 + 无 box  → 1.0（保护数学能力，即使没写格式也给分）
      - 做错 + 有 box + 长 → 0.1 × 长度缩放（微弱的冷启动引导）
      - 做错 + 无 box     → 0.0

    Args:
        solution_str: 模型回复文本（不含 prompt，纯 response）
        ground_truth: 正确答案字符串

    Returns:
        {"score": float, "correctness": float, "has_format": float}
    """
    extracted = extract_boxed(solution_str)
    has_box = extracted is not None

    # 确定要用来比对的答案：优先 boxed，fallback 最后一个数字
    answer_to_check = extracted if has_box else _extract_last_number(solution_str)

    is_correct = False
    if answer_to_check is not None:
        try:
            is_correct = abs(float(answer_to_check) - float(ground_truth)) < 1e-6
        except (ValueError, TypeError):
            is_correct = normalize_answer(answer_to_check) == normalize_answer(ground_truth)

    resp_len = len(solution_str.strip())
    score = 0.0

    if is_correct:
        score += 1.0
        if has_box:
            score += 0.2
        # 正确回答绝不惩罚长度——复杂推理需要足够 token 写 CoT
    else:
        if has_box:
            length_factor = min(resp_len / 150.0, 1.0)
            score += 0.1 * length_factor
        # 错误 + 超长 = 胡言乱语，施加轻微惩罚
        if resp_len > 500:
            score -= (resp_len - 500) * 0.0001

    return {
        "score": score,
        "correctness": float(is_correct),
        "has_format": float(has_box),
    }
