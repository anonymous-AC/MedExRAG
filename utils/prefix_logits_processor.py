# prefix_logits_processor.py
# 将此文件放在 Python 能 import 的路径下（如当前工作目录或 PYTHONPATH 中）

import torch
from typing import List, Union

class PrefixConstraintLogitsProcessor:
    """
    强制模型输出必须以指定的前缀之一开始。
    例如：prefixes = ["你好", "收到"]，则模型只能以这两个前缀开头。
    """
    
    def __init__(self, prefix_token_ids: List[List[int]]):
        """
        Args:
            prefix_token_ids: 前缀的 token id 列表的列表
                              例如: [[token_id_你, token_id_好], [token_id_收, token_id_到]]
        """
        self.prefix_token_ids = prefix_token_ids
        self.max_prefix_len = max(len(prefix) for prefix in prefix_token_ids)
    
    def __call__(
        self, 
        token_ids: List[int], 
        logits: torch.Tensor
    ) -> torch.Tensor:
        """
        在每个生成步骤中被调用。
        
        Args:
            token_ids: 到目前为止已生成的 token id 列表（不含 prompt）
            logits: 当前步骤的 logits，shape 为 (vocab_size,)
        
        Returns:
            修改后的 logits
        """
        current_len = len(token_ids)
        
        # 如果已经生成的 token 数量超过了最长前缀，则不再约束
        if current_len >= self.max_prefix_len:
            return logits
        
        # 收集在当前位置所有有效的下一个 token
        valid_next_tokens = set()
        
        for prefix_tokens in self.prefix_token_ids:
            # 如果当前位置还在这个前缀的范围内
            if current_len < len(prefix_tokens):
                # 检查已生成的 token 是否匹配这个前缀的前 current_len 个 token
                if current_len == 0:
                    # 第一个 token，所有前缀的第一个 token 都是有效的
                    valid_next_tokens.add(prefix_tokens[0])
                elif list(token_ids) == list(prefix_tokens[:current_len]):
                    # 已生成的 token 完全匹配这个前缀的开头
                    valid_next_tokens.add(prefix_tokens[current_len])
        
        # 如果没有有效的 token，说明已生成的序列不匹配任何前缀
        # 这种情况不应该发生（如果一开始就正确约束的话）
        if not valid_next_tokens:
            return logits
        
        # 创建 mask：只允许 valid_next_tokens 中的 token
        mask = torch.full_like(logits, float('-inf'))
        for token_id in valid_next_tokens:
            mask[token_id] = 0.0
        
        return logits + mask


# 工厂函数：方便通过 qualname 调用并传参
def create_prefix_processor(prefix_token_ids: List[List[int]]):
    """
    工厂函数，用于创建 PrefixConstraintLogitsProcessor 实例。
    可以通过 qualname 直接调用此函数。
    """
    return PrefixConstraintLogitsProcessor(prefix_token_ids)
