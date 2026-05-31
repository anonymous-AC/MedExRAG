import os

import torch
import random
import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoConfig,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from accelerate import Accelerator
from tqdm import tqdm
import json
import math
from collections import defaultdict, Counter
from typing import List, Tuple, Dict


def predict(
    model_path: str,
    lora_path: str,
    texts: List[str],
    max_length: int = 20000,
    device: str = "cuda",
) -> List[float]:
    """
    使用训练好的模型进行推理
    
    Args:
        model_path: 基座模型路径
        lora_path: LoRA权重路径
        texts: 输入文本列表
        max_length: 最大长度
        device: 设备
    
    Returns:
        预测的float值列表
    """
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        # padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载基座模型
    config = AutoConfig.from_pretrained(
        model_path,
        trust_remote_code=True,
        num_labels=1,
        problem_type="regression",
    )
    config.pad_token_id = tokenizer.pad_token_id
    
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        config=config,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    
    # 加载LoRA权重
    model = PeftModel.from_pretrained(model, lora_path)
    model = model.merge_and_unload()  # 合并LoRA权重
    model = model.to(device)
    model.eval()
    
    # 推理
    predictions = []
    with torch.no_grad():
        for text in tqdm(texts):
            messages = [{"role": "user", "content": text}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            
            
            encoding = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                padding='longest',
                return_tensors="pt",
            ).to(device)
            
            outputs = model(**encoding)
            pred = outputs.logits.squeeze().item()
            predictions.append(pred)
    
    return predictions



def is_correct(pred, gold, threshold):
    try:
        pred = float(pred)
        gold = float(gold)
    except Exception:
        return False
    if pred <= threshold and gold <= threshold:
        return True
    elif pred > threshold and gold > threshold:
        return True
    else:
        return False
        
    
    
    
    # return abs(pred - gold) <= threshold

def mse(preds, golds):
    return sum((p - g) ** 2 for p, g in zip(preds, golds)) / len(preds)



def count_by_nearest_anchor(
    xs: List[float],
    tie: str = "up",          # "up"：中点时归到更大的锚点；"down"：中点时归到更小的锚点
    clamp: bool = True        # True：超出[0,1]的值会被夹到边界；False：直接报错
) -> Tuple[List[float], List[int], Dict[float, int]]:
    """
    将 0~1 浮点列表 xs 按 17 个锚点(步长 1/16)就近归类并计数。

    返回:
      anchors: 17 个锚点值 (float)
      counts:  与 anchors 对齐的计数列表 (int)
      mapping: {anchor_value: count}
    """
    step = 1.0 / 16.0
    anchors = [i * step for i in range(17)]
    counts = [0] * 17

    for x in xs:
        if clamp:
            if x < 0.0: x = 0.0
            if x > 1.0: x = 1.0
        else:
            if not (0.0 <= x <= 1.0):
                raise ValueError(f"value {x} out of range [0, 1]")

        # 计算最邻近锚点索引：等价于把 [0,1] 量化到 1/16 的网格上
        if tie == "up":
            idx = int(math.floor(x * 16.0 + 0.5))   # half-up
        elif tie == "down":
            idx = int(math.ceil(x * 16.0 - 0.5))    # half-down
        else:
            raise ValueError("tie must be 'up' or 'down'")

        # 防御性夹紧
        if idx < 0: idx = 0
        if idx > 16: idx = 16

        counts[idx] += 1

    mapping = {anchors[i]: counts[i] for i in range(17)}
    return anchors, counts, mapping






with open('') as f:
    data = [json.loads(line) for line in f]

test_data = random.sample(data, k=100)

texts = [item['input'] for item in test_data]
model_path = "models/Llama-3.1-8B-Instruct"  
lora_path = "models/Llama-3.1-8B-Instruct-Lora"
labels = [item["output"] for item in test_data]

preds = predict(
    model_path=model_path,
    lora_path=lora_path,
    texts=texts,
    max_length=20000,
    device="cuda",
)   # # 得到的是干净的输出列表.



anchors, counts, mapping = count_by_nearest_anchor(preds, tie="up")
# 打印 17 个锚点及计数
for a, c in zip(anchors, counts):
    print(f"{a:0.4f} -> {c}")


def safe_div(a, b):
    return a / b if b else 0.0

def compute_metrics(tp, fp, tn, fn):
    acc = safe_div(tp + tn, tp + fp + tn + fn)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return acc, precision, recall, f1

# 你要把 preds/labels 对齐：labels 是 gold 数值
# 如果 gold 在 item["output"] 里就是数值，也可以直接用 gold
# 这里假设 labels 是 list/np.array，与 preds 同长度
threshold_list = [0.0625, 0.125, 0.1875, 0.25, 0.3125, 0.375, 0.4375, 0.5,
                  0.5625, 0.625, 0.6875, 0.75, 0.8125, 0.875, 0.9375]

# pred 阈值你也可以扫一遍（推荐），这里先给个同样的列表做示例
pred_threshold_list = threshold_list

for t_label in threshold_list:
    print(f"\n=== Label positive if >= {t_label} ===\n")

    # 你也可以在这里对 pred 阈值扫参，找最优 F1 / MCC 等
    for t_pred in pred_threshold_list:
        print(f"-- Predict positive if >= {t_pred} --")
        overall = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
        dataset_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0})
        node_type_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0})

        for item, pred, gold in zip(test_data, preds, labels):
            y_true = 1 if gold >= t_label else 0
            y_pred = 1 if pred >= t_pred else 0

            if y_true == 1 and y_pred == 1:
                overall["tp"] += 1
            elif y_true == 0 and y_pred == 1:
                overall["fp"] += 1
            elif y_true == 0 and y_pred == 0:
                overall["tn"] += 1
            else:  # y_true == 1 and y_pred == 0
                overall["fn"] += 1

            ds = item.get("dataset_name", "UNKNOWN")
            nt = item.get("node_type", "UNKNOWN")

            # 同样更新分组
            if y_true == 1 and y_pred == 1:
                dataset_stats[ds]["tp"] += 1
                node_type_stats[nt]["tp"] += 1
            elif y_true == 0 and y_pred == 1:
                dataset_stats[ds]["fp"] += 1
                node_type_stats[nt]["fp"] += 1
            elif y_true == 0 and y_pred == 0:
                dataset_stats[ds]["tn"] += 1
                node_type_stats[nt]["tn"] += 1
            else:
                dataset_stats[ds]["fn"] += 1
                node_type_stats[nt]["fn"] += 1

        acc, prec, rec, f1 = compute_metrics(**overall)
        total = sum(overall.values())

        print(f"[pred>= {t_pred:0.4f}]  Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}  "
                f"TP={overall['tp']} FP={overall['fp']} TN={overall['tn']} FN={overall['fn']}  (N={total})")

        # 如果你不想每个 t_pred 都打印，可以在这里挑一个最优的再输出分组统计
