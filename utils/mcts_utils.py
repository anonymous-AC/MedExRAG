# Licensed under the MIT license.

from copy import deepcopy
from enum import Enum, unique
import random
import re
import math
from collections import Counter
from typing import Dict, Tuple, List, Optional, Any
from colorama import Fore, Style
import math
from pathlib import Path

import torch
import numpy as np
@unique
class Node_Type(Enum):
    USER_QUESTION = "USER_QUESTION"
    QUESTION_ANALYSIS = "QUESTION_ANALYSIS"
    ANS_SUBQUESTION = "ANS_SUBQUESTION"
    DIRECT_ANSWER = "DIRECT_ANSWER"
    REASONING_STEP = "REASONING_STEP"
    SEARCH_QUERY = "SEARCH_QUERY"
    SUMMARY_ANSWER = "SUMMARY_ANSWER"
    
Child_Node_Type = {
    Node_Type.USER_QUESTION: [
        Node_Type.QUESTION_ANALYSIS,
        Node_Type.DIRECT_ANSWER,
        Node_Type.REASONING_STEP,
        Node_Type.SEARCH_QUERY,
    ],
    Node_Type.QUESTION_ANALYSIS: [
        Node_Type.DIRECT_ANSWER,
        Node_Type.REASONING_STEP,
        Node_Type.ANS_SUBQUESTION,
        Node_Type.SEARCH_QUERY,
    ],
    Node_Type.ANS_SUBQUESTION: [
        Node_Type.DIRECT_ANSWER,
        Node_Type.REASONING_STEP,
        Node_Type.SEARCH_QUERY,
        Node_Type.SUMMARY_ANSWER,
    ],
    Node_Type.DIRECT_ANSWER: [],
    Node_Type.REASONING_STEP: [
        Node_Type.DIRECT_ANSWER,
        Node_Type.SEARCH_QUERY,
        Node_Type.ANS_SUBQUESTION,
        Node_Type.SUMMARY_ANSWER,
    ],
    Node_Type.SEARCH_QUERY: [
        Node_Type.DIRECT_ANSWER,
        Node_Type.SEARCH_QUERY,
        Node_Type.ANS_SUBQUESTION,
        Node_Type.SUMMARY_ANSWER,
    ],
    Node_Type.SUMMARY_ANSWER: [],
}


DATASETS = {
    'commonsense_qa', 'strategy_qa', 'mmlu_med', 'musique', 'pubmed_qa',
    '2WikiMultihopQA', 'pi_qa', 'hotpotqa', 'bioasq', 'med_qa', 'medmc_qa'
}


def fix_seeds(seed):
    # random
    random.seed(seed)
    # Numpy
    np.random.seed(seed)
    # Pytorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



def print_mcts_tree(
    root,
    children: Dict[object, List[object]],
    Q: Dict[object, float],
    N: Dict[object, int],
    filename='test.txt'
):
    """
    以树形结构打印 MCTS 的节点信息：
    - Q[node]
    - N[node]
    - node.node_type.value
    - node.traj[-1]['content']
    """
    
    def _write_node(node, indent: str, is_last: bool, f):
        # 树枝符号
        branch = "└─ " if is_last else "├─ "

        # 要打印的部分
        q_val = Q[node]
        n_val = N[node]
        node_cnt = node.id
        node_type = getattr(node.node_type, "value", str(node.node_type))
        content = str(node.traj[-1]["content"]) if node.traj else ""
        content = [content] # 放列表里面, 防止内容过长换行

        # 写入文件
        f.write(f"{indent}{branch}"
                f"[type={node_type}] "
                f"pos={node.position:<8} "
                f"id={node_cnt}) "
                f"Q={q_val:.3f}, N={n_val}, "
                f"content={content}\n")

        # 子节点
        child_list = children.get(node, [])
        if not child_list:
            return

        # 更新缩进
        new_indent = indent + ("   " if is_last else "│  ")

        # 遍历子节点
        for i, child in enumerate(child_list):
            child_is_last = (i == len(child_list) - 1)
            _write_node(child, new_indent, child_is_last, f)

    # 写入文件
    with open(filename, "w", encoding="utf-8") as f:
        f.write("   0  1  2  3  4  5  6 \n")
        _write_node(root, indent="", is_last=True, f=f)

    



def extract_subquestion_answers(
    input_str: str,
    exist_result: Optional[List[Dict[str, str]]] = None
) -> List[Dict[str, str]]:
    """
    从整段字符串中抽取子问题答案。

    参数：
    - input_str: 原始字符串
    - exist_result: 可选，已有结果列表，结构类似：
        [
            {"subquestion_num": "4.1", "subquestion": "xxx", "answer": "旧内容"},
            ...
        ]

    行为：
    1. 解析 input_str 中所有 ‘Answer for Subquestion <编号>’ 对应的答案
    2. 如果 exist_result 为 None：
        - 返回一个新的 results 列表（和之前版本一样）
    3. 如果 exist_result 不为 None：
        - 根据 subquestion_num，在 exist_result 中更新相应元素的 answer 字段
        - 不改变 subquestion 字段
        - 返回更新后的 exist_result
    """
    pattern = re.compile(
        r'Answer for Subquestion\s+(\d+(?:\.\d+)*)\s*(.*?)(?=(?:Answer for Subquestion\s+\d+(?:\.\d+)*)|\Z)',
        re.DOTALL
    )

    # 先把 input_str 里所有的子问题答案解析出来
    parsed_results: List[Dict[str, str]] = []

    for match in pattern.finditer(input_str):
        sub_num = match.group(1)
        answer_text = match.group(2).strip()

        # 去掉答案前面可能出现的多余符号，例如 "= ", ":", "-", "—" 等
        answer_text = re.sub(r'^[\s:=\-–—]+', '', answer_text).strip()

        parsed_results.append({
            "subquestion_num": sub_num,
            "subquestion": "",
            "answer": answer_text
        })

    # 如果没有传 exist_result，就按老逻辑，直接返回解析结果
    if exist_result is None:
        return parsed_results

    # 如果有 exist_result，则按 subquestion_num 更新其中的 answer
    # 先做一个 subquestion_num -> answer 的索引
    answer_map = {
        item["subquestion_num"]: item["answer"]
        for item in parsed_results
    }

    # 原地修改 exist_result 里的 answer 字段
    for item in exist_result:
        sub_num = item.get("subquestion_num")
        if sub_num in answer_map:
            item["answer"] = answer_map[sub_num]

    return exist_result

def extract_subquestion(input_str: str) -> List[Dict[str, str]]:
    """
    从整段字符串中抽取子问题（题干）列表。

    规则：
    - 每个子问题以 'Subquestion' 开头
    - 后面紧跟题号：如 3.1、3.2、4、5.3 等（支持 3.1.2 这种多级）
    - 题号后面可以有一个冒号，也可以没有
    - 接下来的内容一直到下一个 'Subquestion <编号>' 或字符串结束，视为该子问题的题干

    返回格式：
    [
        {
            "subquestion_num": "3.1",
            "subquestion": "题干文本",
            "answer": ""
        },
        ...
    ]
    """
    pattern = re.compile(
        r'Subquestion\s+(\d+(?:\.\d+)*)(?::)?\s*(.*?)(?=(?:Subquestion\s+\d+(?:\.\d+)*)(?::)?|\Z)',
        re.DOTALL
    )

    results: List[Dict[str, str]] = []

    for match in pattern.finditer(input_str):
        sub_num = match.group(1)
        question_text = match.group(2).strip()

        # 去掉题干前面可能多出来的符号（比如 "-  :  —  =" 之类）
        question_text = re.sub(r'^[\s:=\-–—]+', '', question_text).strip()

        results.append({
            "subquestion_num": sub_num,
            "subquestion": question_text,
            "answer": ""
        })

    return results


def extract_query(input_str: str) -> List[Dict[str, str]]:
    """
    从整段字符串中抽取 Query 列表。

    修改点：
    1. 跳过内容为空的 Query。
    2. 强制重置 query_num 为连续的序号（1, 2, 3...），保证编号“续上”。
    3. 遇到字符串 '\nDocument' 即停止解析。
    """

    # === [新增逻辑]：遇到 '\nDocument' 即截断 ===
    stop_token = "\nDocument"
    if stop_token in input_str:
        input_str = input_str.split(stop_token, 1)[0]

    pattern = re.compile(
        r'Query\s+(\d+(?:\.\d+)*)(?::)?\s*(.*?)(?=(?:Query\s+\d+(?:\.\d+)*)(?::)?|\Z)',
        re.DOTALL
    )

    results: List[Dict[str, str]] = []
    current_index = 1

    for match in pattern.finditer(input_str):
        original_num = match.group(1)
        q_text = match.group(2).strip()

        # 去掉前面可能多出来的符号
        q_text = re.sub(r'^[\s:=\-–—]+', '', q_text).strip()
        # 取\n\n前的内容
        q_text = q_text.split('\n\n')[0].strip()
        # 去除两端可能的引号
        if q_text.startswith('"'):
            q_text = q_text[1:]
        if q_text.endswith('"'):
            q_text = q_text[:-1]
        
        # 如果为空则跳过
        if not q_text:
            continue

        results.append({
            "query_num": str(current_index),
            "query_text": q_text,
            # "original_num": original_num
        })

        current_index += 1

    return results


def get_docs_context(docs: List[Dict[str, Any]], doc_start_idx, first_str='4.') -> str:
    """
    docs 形如:
    [
        {
            
            "query_text":[d1, d2, ...]  # 其中每个 d 有 .text 属性
        },
        ...
    ]
    拼成:
        Document 4.1: xxx
        Document 4.2: xxx
        ...
        Document 4.{doc_num}: xxx
    中间用换行分隔，前面的 '4' 固定不变。
    """
    # 构建rerank_func的输入.
    all_doc_list = []
    for item in docs:
        (doc_text_list,) = item.values()
        all_doc_list.extend(doc_text_list)

    # 构造最终字符串，编号从 1 ~ len(all_doc_list)，前缀固定 Document 4.x
    lines = [
        f"Document {first_str}{i}: {text}"
        for i, text in enumerate(all_doc_list, start=doc_start_idx)
    ]
    return "\n".join(lines) , len(all_doc_list)



def load_prompt_for_generator(prompt_dir: str) -> Dict[str, Dict[str, str]]:
    """
    prompt_dir 目录结构:
      prompt_dir/
        commonsense_qa/
          xxx.txt
          yyy.txt
        strategy_qa/
          ...
        ...

    返回:
      {
        'commonsense_qa': {
            'xxx': '文件内容字符串',
            'yyy': '文件内容字符串',
        },
        'strategy_qa': {
            ...
        },
        ...
      }
    """
    base_dir = Path(prompt_dir)
    prompt_dict: Dict[str, Dict[str, str]] = {}

    for dataset in DATASETS:
        dataset_dir = base_dir / dataset
        if not dataset_dir.is_dir():
            # 如果某个数据集文件夹不存在，就跳过
            continue

        dataset_prompts: Dict[str, str] = {}
        # 只遍历当前数据集目录下的 txt 文件
        for txt_file in dataset_dir.glob("*.txt"):
            # prompt 的名字就是 txt 文件名（包含 .txt 后缀）
            prompt_name = txt_file.stem  # 去掉后缀
            # 以字符串形式读入全部内容
            
            content = txt_file.read_text(encoding="utf-8").replace("\\n", "\n")
            dataset_prompts[prompt_name.upper()] = content

        prompt_dict[dataset] = dataset_prompts

    return prompt_dict


def _node_to_dict(node,mcts_searcher) -> Dict[str, Any]:
    """把单个节点递归转成 dict（包含 children）"""
    # 处理 children 为空或不存在的情况
    children = getattr(node, "children", []) or []
    save_last_traj = deepcopy(node.traj[-1])
    save_last_traj.pop("new_response_list", None)  # 删除 new_response_list 字段，避免冗余信息
    save_last_traj.pop("type", None) # 删除 type 字段，因为已经有 node_type 了
    return {
        "node_id": getattr(node, "id", None),
        'Q': mcts_searcher.Q.get(node, 0.0) if mcts_searcher else "",
        'N': mcts_searcher.N.get(node, 0) if mcts_searcher else "",
        "depth": node.depth,
        "position": node.position,
        "node_type": getattr(node.node_type, "value", node.node_type),
        "reward": node.reward,
        "traj_last": save_last_traj,
        "children": [_node_to_dict(child,mcts_searcher) for child in children],
    }


def tree_to_record(root,question_id,mcts_searcher=None) -> Dict[str, Any]:
    """
    输入 root 节点，返回一条完整记录（一个 dict），
    可以直接用 json.dumps(record) 保存为一行 json line。
    """
    record: Dict[str, Any] = {
        # root 级别的元信息
        "id": question_id,
        "node_id": getattr(root, "id", None),
        'Q': mcts_searcher.Q.get(root, 0.0) if mcts_searcher else "",
        'N': mcts_searcher.N.get(root, 0) if mcts_searcher else "",
        "user_question": getattr(root, "user_question", None),
        "std_answer": getattr(root, "std_answer", None),
        "dataset_name": getattr(root, "dataset_name", None),
        "max_depth_allowed": getattr(root, "max_depth_allowed", None),
        "retrieval_source": getattr(root, "retrieval_source", None),

        # 整棵树的结构
        "tree": _node_to_dict(root, mcts_searcher),
    }
    return record



def tokenize_by_space(s: str) -> List[str]:
    return s.split()

def make_bigrams(tokens: List[str]) -> List[Tuple[str, str]]:
    return list(zip(tokens, tokens[1:]))

def bigram_similarity(sent1: str, sent2: str, *, use_counts: bool = False, lowercase: bool = True) -> float:
    if lowercase:
        sent1, sent2 = sent1.lower(), sent2.lower()

    t1 = tokenize_by_space(sent1)
    t2 = tokenize_by_space(sent2)

    b1 = make_bigrams(t1)
    b2 = make_bigrams(t2)

    if not b1 and not b2:
        return 1.0
    if not b1 or not b2:
        return 0.0

    if not use_counts:
        s1, s2 = set(b1), set(b2)
        inter = len(s1 & s2)
        union = len(s1 | s2)
        return inter / union if union else 0.0
    else:
        c1, c2 = Counter(b1), Counter(b2)
        inter = sum((c1 & c2).values())
        union = sum((c1 | c2).values())
        return inter / union if union else 0.0

def filter_docs_by_bigram_similarity(
    docs_list: List[str],
    threshold: float = 0.7,
    *,
    use_counts: bool = False,
    lowercase: bool = True
) -> List[str]:
    """
    返回 new_docs_list，使得 new_docs_list 中任意两个字符串的相似度都 <= threshold
    贪心策略：按原顺序尽量保留更多文本。
    """
    new_docs_list: List[str] = []
    for doc in docs_list:
        keep = True
        for kept in new_docs_list:
            sim = bigram_similarity(doc, kept, use_counts=use_counts, lowercase=lowercase)
            if sim > threshold:  # “不超过 0.7” => >0.7 就不允许
                keep = False
                break
        if keep:
            new_docs_list.append(doc)
    return new_docs_list

if __name__ == "__main__":
    docs_list = [
        "I love natural language processing",
        "I love natural language processing very much",
        "Cats are cute animals",
        "Cats are cute",
        "I enjoy machine learning",
    ]

    new_docs_list = filter_docs_by_bigram_similarity(docs_list, threshold=0.7)
    print("new_docs_list:")
    for d in new_docs_list:
        print("-", d)




