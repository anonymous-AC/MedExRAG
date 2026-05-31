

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
from peft import LoraConfig, get_peft_model, TaskType
from accelerate import Accelerator
from tqdm import tqdm
import json
import math
# ============== 配置类 ==============
@dataclass
class TrainingConfig:
    """训练配置"""
    # 模型相关
    max_length: int = 13000
    resume_from_checkpoint: Optional[str] = None
    # LoRA 相关
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    
    # 训练相关
    batch_size: int = 3
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    num_epochs: int = 2
    warmup_ratio: float = 0.1
    
    # 日志和保存
    logging_steps: int = 100
    
    # 这里面的step都是用参数更新的次数算的. 即global step
    # 假设X条数据, global step = X / (batch_size * device_num * gradient_accumulation_steps) 
    # 共有65k数据, 双卡, 梯度累计4, 这就是8了, batchsize估计很难调大, 因为seq长度长. 
    # 如果是bs=1, 那么 global step = 65000 / 8 = 8125, 一个epoch大概8k step, 做8个检查点好, 如果bs=2, 那么4k step
    save_steps: int = 250
    eval_steps: int = 250


def fix_seeds(seed):
    # random
    random.seed(seed)
    # Numpy
    np.random.seed(seed)
    # Pytorch
    torch.manual_seed(seed)
    # torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False




# ============== 数据集类 ==============
class RegressionDataset(Dataset):
    """回归任务数据集"""
    
    def __init__(
        self,
        data_items: List[Dict[str, Any]],
        tokenizer,
        max_length: int ,
    ):
        self.data_items = data_items
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data_items)
    
    def __getitem__(self, idx):
        item = self.data_items[idx]
        text = item["input"]
        label = float(item["output"])
        metadata = {
            'node_type': item.get('node_type'),
            'dataset_name': item.get('dataset_name'),
            'position': item.get('position'),
        }
        
        messages = [
                {"role": "user", "content": text}
            ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            
            padding=False,
            return_attention_mask=True,
        )
        
        return {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "labels": float(label),
            # "metadata": metadata,
        }

class RegressionCollator:
    """动态 padding collator：把 batch pad 到 batch 内最长长度"""

    def __init__(self, tokenizer, pad_to_multiple_of: int = 8):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        labels = torch.tensor([f["labels"] for f in features], dtype=torch.float32).unsqueeze(1)

        batch = self.tokenizer.pad(
            [{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in features],
            padding=True,                    # 动态 padding 到本 batch 最长
            # padding='max_length', # 测一下压力
            # max_length=13000,
            return_tensors="pt",
            pad_to_multiple_of=self.pad_to_multiple_of,  # 更利于 Tensor Core（可选）
        )

        batch["labels"] = labels
        # batch["metadata"] = [f["metadata"] for f in features]
        
        return batch


# ============== 模型加载函数 ==============
def load_model_and_tokenizer(model_path: str):
    """
    加载模型和tokenizer
    
    Args:
        model_path: 模型路径
        device_num: GPU数量
    
    Returns:
        model, tokenizer
    """
    print(f"Loading tokenizer from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        # padding_side="right",  # decoder-only模型使用左padding, 但是, 分类任务可以右padding也行
        use_fast=False,
    )
    
    # 确保有pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        # 某些模型(如Llama3)可能需要指定 pad_token_id 
        tokenizer.pad_token_id = tokenizer.eos_token_id

    
    print(f"Loading model from {model_path}...")
    
    # 加载配置并设置为回归任务
    config = AutoConfig.from_pretrained(
        model_path,
        trust_remote_code=True,
        num_labels=1,
        problem_type="regression",
    )
    
    # 设置pad_token_id
    config.pad_token_id = tokenizer.pad_token_id
    
    # 加载模型
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        config=config,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map=None,  # accelerate会处理设备分配
        attn_implementation="flash_attention_2",  # 关键：启用 FA2
    )
    
    # 确保模型的pad_token_id设置正确
    model.config.pad_token_id = tokenizer.pad_token_id
    # 关闭kv cache，启用梯度检查点
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    return model, tokenizer


# ============== LoRA 配置函数 ==============
def apply_lora(model, config: TrainingConfig):
    """
    应用LoRA到模型
    
    Args:
        model: 基座模型
        config: 训练配置
    
    Returns:
        带LoRA的模型
    """
    # Qwen2.5的target modules
    model.enable_input_require_grads()
    target_modules = [
        "q_proj",
        "k_proj", 
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=target_modules,
        bias="none",
        inference_mode=False,
        # 必须添加 modules_to_save，指定全连接头（Llama 中通常叫 'score'）
        # 这样该层会被解冻，并且其权重会包含在保存的 checkpoint 中
        modules_to_save=["score"] 
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model


# ============== 训练函数 ==============
def train(
    model_path: str,
    data_items: List[Dict[str, Any]],
    lora_path: str,
    device_num: int,
    config: Optional[TrainingConfig] = None,
    eval_data_items: Optional[List[Dict[str, Any]]] = None,
):
    """
    主训练函数
    
    Args:
        model_path: 基座模型路径
        data_items: 训练数据 [{"input": str, "output": float}, ...]
        lora_path: LoRA保存路径
        device_num: GPU数量 (1或2)
        config: 训练配置
        eval_data_items: 验证数据（可选）
    """
    if config is None:
        config = TrainingConfig()
    
    # 初始化 accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        mixed_precision="bf16",
    )
    # fix seeds
    # fix_seeds(42)
    
    # 只在主进程打印
    is_main = accelerator.is_main_process
    
    if is_main:
        print(f"=" * 50)
        print(f"Training Configuration:")
        print(f"  Device count: {device_num}")
        print(f"  Batch size per device: {config.batch_size}")
        print(f"  Gradient accumulation steps: {config.gradient_accumulation_steps}")
        print(f"  Effective batch size: {config.batch_size * config.gradient_accumulation_steps * device_num}")
        print(f"  Learning rate: {config.learning_rate}")
        print(f"  Epochs: {config.num_epochs}")
        print(f"  LoRA r: {config.lora_r}")
        print(f"=" * 50)
        # wandb
        import wandb
        wandb.init(project="finetune-regression-lora", config=config.__dict__, name='test')
            
        

    
    # 加载模型和tokenizer
    model, tokenizer = load_model_and_tokenizer(model_path)
    
    # 应用LoRA
    model = apply_lora(model, config)
    collator = RegressionCollator(tokenizer)
    # 创建数据集和dataloader
    train_dataset = RegressionDataset(
        data_items=data_items,
        tokenizer=tokenizer,
        max_length=config.max_length,
        
    )
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=collator,
        
    )
    
    # 验证集（如果有）
    eval_dataloader = None
    if eval_data_items:
        eval_dataset = RegressionDataset(
            data_items=eval_data_items,
            tokenizer=tokenizer,
            max_length=config.max_length,
        )
        eval_dataloader = DataLoader(
            eval_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            collate_fn=collator,
        )
    
    # 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    
    # 学习率调度器
    num_update_steps_per_epoch = math.ceil(
    len(train_dataset) / (config.batch_size * accelerator.num_processes * config.gradient_accumulation_steps)
        )
    num_training_steps = num_update_steps_per_epoch * config.num_epochs
    num_warmup_steps = int(num_training_steps * config.warmup_ratio)
        
    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )
    # 打印学习率信息
    if is_main:
        print("len(train_dataset):", len(train_dataset))
        print("gradient_accumulation_steps:", config.gradient_accumulation_steps)
        print("batch_size per device:", config.batch_size)
        print("num_processes:", accelerator.num_processes)
        print("num_epochs:", config.num_epochs)
        print(f"num_update_steps_per_epoch: {num_update_steps_per_epoch}")
        print(f"num_training_steps: {num_training_steps}")
        print(f"num_warmup_steps: {num_warmup_steps}")
    
    # 使用accelerator准备
    model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, lr_scheduler
    )
    
    if eval_dataloader:
        eval_dataloader = accelerator.prepare(eval_dataloader)
    
    # 训练循环
    global_step = 0
    best_eval_loss = float("inf")
    
    for epoch in range(config.num_epochs):
        model.train()
        
        progress_bar = tqdm(
            train_dataloader,
            desc=f"Epoch {epoch + 1}/{config.num_epochs}",
            disable=not is_main,
        )
        accumulation_loss = 0.0
        for step, batch in enumerate(progress_bar):
            with accelerator.accumulate(model):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )

                loss = outputs.loss
                accelerator.backward(loss)
                accumulation_loss += loss.detach().float()

                if accelerator.sync_gradients:
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                    global_step += 1
                    
                    if is_main:
                        avg_accumulation_loss = accumulation_loss / config.gradient_accumulation_steps
                        wandb.log({
                            'train_loss': avg_accumulation_loss.item(),
                            'global_step': global_step,
                            "learning_rate": lr_scheduler.get_last_lr()[0],
                        })
                    
                    

                    # 日志
                    if global_step % config.logging_steps == 0 and is_main:
                        avg_loss = (accumulation_loss / config.gradient_accumulation_steps)  # 你也可以记录 sync 步的 avg
                        current_lr = lr_scheduler.get_last_lr()[0]
                        progress_bar.set_postfix({"loss": f"{avg_loss:.4f}", "lr": f"{current_lr:.2e}"})

                    # 评估
                    if eval_dataloader and global_step % config.eval_steps == 0:
                        eval_loss = evaluate(model, eval_dataloader, accelerator)
   
                        if is_main:
                            print(f"\nStep {global_step} - Eval Loss: {eval_loss:.4f}")
                            wandb.log({
                            'train_loss': accumulation_loss / config.gradient_accumulation_steps,
                            'eval_loss': eval_loss,
                            'global_step': global_step,
                            })
                        if eval_loss < best_eval_loss:
                            best_eval_loss = eval_loss
                            if is_main:
                                save_lora(model, lora_path, accelerator, suffix="_best")
                        model.train() # evaluate后切回train模式

                    # 保存
                    if global_step % config.save_steps == 0 and is_main:
                        save_lora(model, lora_path, accelerator, suffix=f"_step{global_step}")
                        
                    accumulation_loss = 0.0  # 重置累计损失

    # Epoch结束打印
    if is_main:
        print(f"\nEpoch {epoch + 1} finished.")
    
    # 保存最终模型
    if is_main:
        save_lora(model, lora_path, accelerator, suffix="_final")
        print(f"\nTraining completed! Model saved to {lora_path}")
    
    return model, tokenizer


# ============== 评估函数 ==============
def evaluate(model, eval_dataloader, accelerator):
    """评估模型"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in eval_dataloader:
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = outputs.loss
            total_loss += accelerator.gather(loss).mean().item()
            num_batches += 1
    
    return total_loss / num_batches


# ============== 保存函数 ==============
def save_lora(model, lora_path: str, accelerator, suffix: str = ""):
    """保存LoRA权重"""
    save_path = os.path.join(lora_path, f"lora{suffix}")
    os.makedirs(save_path, exist_ok=True)
    # 获取原始模型（unwrap accelerator的包装）
    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.save_pretrained(save_path)
    
    print(f"LoRA saved to {save_path}")


# ============== 推理函数 ==============
def predict(
    model_path: str,
    lora_path: str,
    texts: List[str],
    max_length: int = 512,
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
    from peft import PeftModel
    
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
        for text in texts:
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


# ============== 主函数示例 ==============
if __name__ == "__main__":

    # train
    with open('') as f:
        data_items = [json.loads(line) for line in f]
    
    # dev
    with open('') as f:
        eval_data_items = [json.loads(line) for line in f]
    
    
    
    # 配置
    model_path = "models/Llama-3.1-8B-Instruct"  # 替换为实际路径
    lora_path = "models/Llama-3.1-8B-Instruct-Lora/"      # 替换为实际路径
    device_num = 2  
    
    # 训练配置
    config = TrainingConfig()
    
    
    model, tokenizer = train(
        model_path=model_path,
        data_items=data_items,
        lora_path=lora_path,
        device_num=device_num,
        eval_data_items=eval_data_items,
        config=config,
    )
    
