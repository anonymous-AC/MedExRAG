# 读取record , 得到sum, 然后得到final_ans


import os
import sys
sys.path.append('')
from utils.mcts_utils import Node_Type, filter_docs_by_bigram_similarity
from typing import List, Dict, Any
from copy import deepcopy
import json
import ast
import re
from typing import Optional, Dict, Any
from transformers import AutoTokenizer
from tqdm.asyncio import tqdm_asyncio
import asyncio
from inference.api.model_io import IO_System, DEFAULT_QWEN_WO_THINKING_PARAMS

model_path = 'models/Qwen3-8B'
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)

traj_content2sum_prompt_path = 'prompt/trag/traj_content2summary/traj_content2summary0322.txt'
with open(traj_content2sum_prompt_path, 'r') as f:
    traj_content2sum_prompt = f.read()

traj_content2direct_answer_prompt_path = 'prompt/trag/traj_content2summary/traj_content2direct_answer0322.txt'
with open(traj_content2direct_answer_prompt_path, 'r') as f:
    traj_content2direct_answer_prompt = f.read()

sum2answer_prompt_path = 'prompt/trag/summary2ans/summary2ans.txt'
with open(sum2answer_prompt_path, 'r') as f:
    sum2answer_prompt = f.read()


# 信号量

semaphore = asyncio.Semaphore(1) 


def get_docs_context(docs: List[str], doc_start_idx) -> str:
    lines = [
        f"Document {i}: {text}"
        for i, text in enumerate(docs, start=doc_start_idx)
    ]
    return "\n".join(lines)


def convert_record_to_trajs(record: dict) -> List[dict]:
    """
    将 MCTS 搜索记录转换为trajs2sum的输入, 即构造输入数据。
    Args:
        record (dict): MCTS 搜索记录，包含节点信息和轨迹。
    Returns:
        List[str]: 转换后数据列表
    """
    contexts = []
    user_question = record['user_question']
    std_answer = record['std_answer']
    dataset_name = record['dataset_name']
    tree = record['tree']
    question_id = record.get('id', None)

    def _get_context_from_traj(traj: List[dict], node) -> str:
        new_traj = []

        if node.get('node_type') != Node_Type.USER_QUESTION.value:
            node_type = node.get('node_type')
            node['traj_last']['type'] = node_type

            if not node.get('children') or len(node.get('children')) == 0:

                reward = node.get('reward')

                position = node.get('position')
                node_id = node.get('node_id')

                subquestion_list = node.get('traj_last', {}).get('subquestion_list', []) or []  # 不要None
                # 构建较为通用的上下文.
                origin_question = user_question

                context_question = "Question: " + origin_question + "\n"
                context = context_question
                document_idx = 1  # 从1开始

                # 用于收集各类内容
                question_analysis_list = []  # 问题分析和重述
                docs_content = ""           # 文档内容
                reasoning_list = []          # 推理步骤
                docs_list = []               # 文档列表

                # 第一次遍历：收集所有内容
                for item in traj:
                    node_type = item['type']
                    content = item['content']
                    if content is None:
                        continue

                    if node_type == Node_Type.USER_QUESTION.value:
                        continue

                    if node_type == Node_Type.QUESTION_ANALYSIS.value:
                        content_type = content['type']
                        context_value = content['value']
                        if content_type == 'analysis':
                            question_analysis_list.append(("Question Analysis: ", context_value))
                        elif content_type == 'rephrasing':
                            question_analysis_list.append(("Rephrased Main Question: ", context_value))
                        elif content_type == 'subquestion':
                            # subquestion 单独处理
                            continue
                        else:
                            raise ValueError("Unknown content type in QUESTION_ANALYSIS node.")

                    if node_type == Node_Type.REASONING_STEP.value:
                        reasoning_list.append(content)

                    if node_type == Node_Type.SEARCH_QUERY.value:
                        # 收集doc
                        for kv in content:
                            (v,) = kv.values()
                            docs_list.extend(v)

                    if node_type == Node_Type.DIRECT_ANSWER.value:
                        continue
                    if node_type == Node_Type.SUMMARY_ANSWER.value:
                        continue

                # 按顺序组装context

                # 1. Question Analysis（紧跟在Question后面）
                for prefix, value in question_analysis_list:
                    context += prefix + value + "\n"

                # 2. Docs
                # 去重
                new_docs_list = filter_docs_by_bigram_similarity(docs_list, threshold=0.8)

                docs_content = get_docs_context(new_docs_list, document_idx)
                if docs_content:
                    context += docs_content + "\n"

                # 3. Subquestions
                sub_question_text = ""
                sub_question_count = 1
                for sub in subquestion_list:
                    sub_a = sub.get('answer')
                    if not sub_a:
                        continue
                    sub_question_text += f"Subquestion {sub_question_count}: {sub.get('subquestion')}\nAnswer:\n{sub_a}\n"
                    sub_question_count += 1

                if sub_question_count > 1:
                    context += "Subquestions and Answers: " + sub_question_text + "\n"

                # 4. Reasoning
                for reasoning_content in reasoning_list:
                    context += "Step by Step Reasoning:\n" + reasoning_content + "\n"

                if context != context_question:
                    # 直接给答案的就不要了, 啥也没干
                    result = {
                        'context': context,
                        'std_answer': std_answer,
                        'question': origin_question,
                        'dataset_name': dataset_name,
                        'question_id': question_id,
                        'node_id': node_id,
                        'position': position,
                        'reward': reward,
                        'doc_list': new_docs_list
                    }
                    contexts.append(result)

            # 注意位置, 第一个question节点没有放进去.
            new_traj = deepcopy(traj)
            new_traj.append(node['traj_last'])

        # 找子节点
        for child in node.get('children'):
            _get_context_from_traj(new_traj, child)

    _get_context_from_traj([], tree)

    deduped_contexts = []
    seen_contexts = set()
    for context in contexts:
        context_str = context['context']
        if context_str not in seen_contexts:
            seen_contexts.add(context_str)
            deduped_contexts.append(context)

    return deduped_contexts


def parser_sum(text):
    # 解析
    # return {'summary': summary} or {'answer': final_answer}
    if not text or not isinstance(text, str):
        return None

    candidates = []

    # 扫描所有可能的 {...} 片段（按括号配对）
    stack = []
    start = None
    for i, ch in enumerate(text):
        if ch == "{":
            if not stack:
                start = i
            stack.append(ch)
        elif ch == "}":
            if stack:
                stack.pop()
                if not stack and start is not None:
                    candidates.append(text[start:i + 1])
                    start = None

    def normalize_result(obj):
        if not isinstance(obj, dict):
            return None
        if len(obj) != 1:
            return None

        key = next(iter(obj.keys()))
        if key not in ("answer", "summary"):
            return None

        return {key: obj[key]}

    for s in candidates:
        s = s.strip()

        # 先尝试按 JSON 解析
        try:
            obj = json.loads(s)
            result = normalize_result(obj)
            if result is not None:
                return result
        except Exception:
            pass

        # 再尝试按 Python 字面量解析（兼容单引号）
        try:
            obj = ast.literal_eval(s)
            result = normalize_result(obj)
            if result is not None:
                return result
        except Exception:
            pass

    return None


def parser_final_answer(context):
    c = parser_sum(context)
    if isinstance(c, dict) and 'answer' in c:
        return c['answer']
    else:
        # 没有解析出答案, 就直接返回原文
        return context.strip()


async def trajs2direct_answer(deduped_contexts, io_system):
    # 只要docs
    if deduped_contexts is None or len(deduped_contexts) == 0:
        return None

    doc_list = []
    for i in range(len(deduped_contexts)):
        doc_list.extend(deduped_contexts[i].get('doc_list', []))

    deduped_doc_list = filter_docs_by_bigram_similarity(doc_list, threshold=0.8)
    origin_question = deduped_contexts[0]['question']

    # 收集每组文档直接抽取得到的合法选项答案，用于多数投票
    vote_answers = []

    # 两个文档一组，遍历所有文档组，不再遇到第一个答案就返回
    for i in range(0, len(deduped_doc_list), 2):
        docs_for_prompt = deduped_doc_list[i:i + 2]
        doc_text = get_docs_context(docs_for_prompt, doc_start_idx=1)
        content = origin_question + "\n" + doc_text
        input_text = traj_content2direct_answer_prompt.format(content=content)

        x = await io_system.generate(prompt=input_text, num_samples=1)
        x = x[0]
        r = parser_sum(x)

        if r is None:
            continue

        if 'answer' in r:
            direct_answer = r['answer']

            if len(direct_answer) == 1 and direct_answer[0] in ['A', 'B', 'C', 'D', 'E']:
                vote_answers.append(direct_answer)
            elif direct_answer == "None":
                continue
            else:
                # 不是选项，不参与投票
                continue

    # 没有任何合法直接答案，则返回None，后续走summary路径
    if not vote_answers:
        return None

    # 多数投票；如果票数相同，保留最早出现的答案
    vote_count = {}
    for ans in vote_answers:
        vote_count[ans] = vote_count.get(ans, 0) + 1

    final_answer = max(vote_count.items(), key=lambda x: x[1])[0]

    return final_answer



async def trajs2sum(deduped_contexts, io_system):
    # 先从文档里面找找有没有直接答案.
    direct_answer = await trajs2direct_answer(deduped_contexts, io_system)
    if direct_answer:
        return direct_answer

    # 如果没有直接答案, 就走summary的流程
    summaries = []
    seen = set()

    for context in deduped_contexts:

        input_text = traj_content2sum_prompt.format(content=context['context'])
        x = await io_system.generate(prompt=input_text, num_samples=1)
        x = x[0]
        r = parser_sum(x)

        if r is None:
            continue

        if 'summary' in r:
            if r['summary'] not in seen:
                seen.add(r['summary'])
                summaries.append(r['summary'])
        else:
            # 没有summary, 就不要了
            continue

    # 如果没有直接答案, 就把summary的结果进行整合
    return summaries


async def sum2answer(summary_set, io_system, question):
    # 如果 summary 为空，直接返回字符串 "None"，避免中断整个批处理。
    # 注意：这里返回的是字符串，不是 NoneType。
    if not summary_set:
        return "None"

    # 集合.
    if isinstance(summary_set, str):
        # 从直接答案过来的, 直接返回就行了.
        return summary_set

    summary_text = ""
    for i, summary in enumerate(summary_set):
        summary_text += f"Summary {i + 1}: {summary}\n"

    # 构建问题.
    input_text = sum2answer_prompt.format(question=question, summary=summary_text)

    llm_output = await io_system.generate(prompt=input_text, num_samples=1)
    llm_output = llm_output[0]

    # 解析答案
    llm_answer = parser_final_answer(llm_output)

    return llm_answer


async def process_record(record, io_system, file_lock, file_path="test_result.jsonl"):
    # 信号量
    async with semaphore:

        trajs = convert_record_to_trajs(record)   # 同步函数，直接调用没问题
        summary_or_answer = await trajs2sum(trajs, io_system)

        # 新增字段 answer_source：
        # direct 表示 pred_answer 由 trajs2direct_answer 直接从文档中抽取得到；
        # sum 表示 pred_answer 由 summaries 经过 sum2answer 汇总生成。
        answer_source = "direct" if isinstance(summary_or_answer, str) else "sum"

        question = record['user_question']
        final_answer = await sum2answer(summary_or_answer, io_system, question)

        async with file_lock:
            with open(file_path, 'a') as f:
                f.write(json.dumps({
                    **record,
                    "pred_answer": final_answer,
                    "summary_or_answer": list(summary_or_answer),
                    "answer_source": answer_source
                }, ensure_ascii=False) + "\n")

        return {
            "id": record["id"],
            "answer": final_answer,
            "answer_source": answer_source
        }


async def main():
    file_lock = asyncio.Lock()

    gen_args = DEFAULT_QWEN_WO_THINKING_PARAMS.copy()
    # gen_args = {}
    gen_args['model'] = model_path
    # gen_args['max_tokens'] = 1024
    io_system = IO_System(**gen_args)

    with open('') as f:
        records = [json.loads(line) for line in f.readlines()]

    # 续写.
    write_path = ""
    existing_results = []
    if os.path.exists(write_path):
        with open(write_path, 'r') as f:
            existing_results = [json.loads(line) for line in f.readlines()]

    existing_question_ids = set(result['id'] for result in existing_results)

    records_to_process = [record for record in records if record.get('id') not in existing_question_ids]

    coroutines = []

    coroutines = [
        process_record(record, io_system, file_lock, file_path=write_path)
        for record in records_to_process
    ]

    results = await tqdm_asyncio.gather(
        *coroutines,
        desc="Processing Records",
        total=len(coroutines)
    )


if __name__ == "__main__":

    asyncio.run(main())