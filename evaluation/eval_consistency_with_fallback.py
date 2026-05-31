import os
import sys
import json
import re
import ast
import random
from copy import deepcopy
from collections import Counter, defaultdict
from difflib import SequenceMatcher


CONFIG = {
    
    "USE_SINGLE_FILE": True,

    "EVAL_FILE_PATH": "finetuning/data/eval/final/baseline_self_eval/qwen8b_test.jsonl",
    "WRITE_SUMMARY_CSV": True,
    "SUMMARY_CSV_PATH": "consistency_fallback/baseline_self_eval_qwen8b_test.csv",
    # 双文件模式备用：
    # RAW_FILE_PATH 里有原始 tree/std_answer/dataset_name/id。
    # FALLBACK_FILE_PATH 里有第二阶段生成的 pred_answer。
    "RAW_FILE_PATH": "",
    "FALLBACK_FILE_PATH": "",

    # 一致性阈值。
    # 例如 rollout=4:
    # threshold=0.75 表示至少 3/4 一样才用多数答案。
    # threshold=0.5 表示至少 2/4 一样就用多数答案。
    "CONSISTENCY_THRESHOLDS": [0.25, 0.5, 0.75,1.0,2],

    # 未通过一致性的处理方式：
    # random: 未通过一致性的问题，按随机猜测的期望正确率计入，正确贡献为 1 / 选项数。
    # fallback_pred_answer: 未通过一致性的问题，使用第二阶段文件里的 pred_answer。
    # both: 两种方式都输出。
    "UNRESOLVED_POLICY": "both",   # "random" / "fallback_pred_answer" / "both"

    # random policy 的计分方式：
    # expected: 不真的抽样，未通过一致性的题直接贡献 1/选项数 的期望正确数，结果稳定。
    # sample: 真随机生成一个选项，然后和标准答案比较，结果会受 RANDOM_SEED 影响。
    "RANDOM_POLICY_MODE": "expected",  # "expected" / "sample"

    # 当 pred_answer 无法抽取 key，且 value 也和标准答案 value 对不上时：
    # 随机生成一个合法选项，不让 norm_pred_answer 为空。
    "RANDOM_ON_PRED_PARSE_FAIL": True,

    # value 匹配阈值：pred_answer 没有给 A/B/C/D/E 时，
    # 用 pred_answer 文本和 std_answer 的 value 做近似匹配。
    "VALUE_SIM_THRESHOLD": 0.85,

    
    "RANDOM_SEED": 42,

    # 是否保存每题细节，便于 debug。
    "WRITE_DETAIL_JSONL": False,
    "DETAIL_JSONL_PATH": "consistency_fallback_detail.jsonl",



    
    "PROJECT_ROOT": "",
}



DATASET_OPTIONS = {
    "bioasq": ["A", "B"],
    "med_qa": ["A", "B", "C", "D", "E"],
    "medmc_qa": ["A", "B", "C", "D"],
    "mmlu_med": ["A", "B", "C", "D"],
    "pubmed_qa": ["A", "B", "C"],
}



def setup_project_path():
    project_root = CONFIG.get("PROJECT_ROOT")
    if project_root and project_root not in sys.path:
        sys.path.append(project_root)


def get_answer_node_types():

    answer_types = set()

    try:
        setup_project_path()
        from utils.mcts_utils import Node_Type

        answer_types.add(Node_Type.DIRECT_ANSWER.value)
        answer_types.add(Node_Type.SUMMARY_ANSWER.value)
    except Exception:
        pass


    answer_types.update([
        "DIRECT_ANSWER",
        "SUMMARY_ANSWER",
        "direct_answer",
        "summary_answer",
        "Direct Answer",
        "Summary Answer",
    ])

    return answer_types


ANSWER_NODE_TYPES = get_answer_node_types()



def get_dataset_name(record):
    return record.get("dataset_name", record.get("dataset", "UNKNOWN"))


def get_record_id(record):
    return record.get("id", record.get("question_id", None))


def get_valid_keys(dataset_name):
    if dataset_name not in DATASET_OPTIONS:
        raise ValueError(f"Unknown dataset_name: {dataset_name}")
    return DATASET_OPTIONS[dataset_name]


def random_key(dataset_name):
    return random.choice(get_valid_keys(dataset_name))


def make_key_pattern(valid_keys):
    return "|".join(re.escape(k) for k in valid_keys)


def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    if not rows:
        return

    import csv

    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)



def normalize_text_for_value_match(text):

    if text is None:
        return ""

    text = str(text).strip().lower()
    text = text.strip(" \n\t\r\"'`*")


    text = re.sub(
        r"^(final\s+answer|answer|the answer is|答案|最终答案)\s*[:：]?\s*",
        "",
        text,
        flags=re.I,
    )


    text = re.sub(r"^\(?\s*[a-e]\s*\)?\s*[\.\):：、]\s*", "", text, flags=re.I)


    text = re.sub(r"\s+", " ", text)


    text = text.strip(" \n\t\r.。,:：;；，、()[]{}\"'`*")

    return text


def value_match(pred_value, std_value, threshold=None):

    if threshold is None:
        threshold = CONFIG["VALUE_SIM_THRESHOLD"]

    pred = normalize_text_for_value_match(pred_value)
    std = normalize_text_for_value_match(std_value)

    if not pred or not std:
        return False, 0.0

    if pred == std:
        return True, 1.0


    if pred in std or std in pred:
        return True, 1.0

    score = SequenceMatcher(None, pred, std).ratio()
    return score >= threshold, score


def extract_answer_from_json_like(text):

    if not isinstance(text, str):
        return None

    candidates = []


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

    for s in candidates:
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and "answer" in obj:
                return str(obj["answer"]).strip()
        except Exception:
            pass

        try:
            obj = ast.literal_eval(s)
            if isinstance(obj, dict) and "answer" in obj:
                return str(obj["answer"]).strip()
        except Exception:
            pass

    return None


def extract_std_key_and_value(std_answer, dataset_name):

    valid_keys = get_valid_keys(dataset_name)
    key_pattern = make_key_pattern(valid_keys)

    if std_answer is None:
        return None, ""

    text = str(std_answer).strip()


    if text.upper() in valid_keys:
        return text.upper(), ""

    m = re.match(
        rf"^\(?\s*({key_pattern})\s*\)?\s*[\.\):：、]\s*(.*)$",
        text,
        flags=re.I | re.S,
    )
    if m:
        return m.group(1).upper(), m.group(2).strip()


    first_part = text.split(".")[0].strip().upper()
    if first_part in valid_keys:
        value = text[len(first_part):].lstrip(".:：)、 ").strip()
        return first_part, value

    return None, text


def get_pred_answer_text(pred_answer):

    if pred_answer is None:
        return ""

    text = str(pred_answer).strip()

    json_answer = extract_answer_from_json_like(text)
    if json_answer is not None:
        return json_answer

    return text


def extract_key_from_answer_text(answer_text, dataset_name):

    valid_keys = get_valid_keys(dataset_name)
    key_pattern = make_key_pattern(valid_keys)

    if answer_text is None:
        return None, "empty"

    text = str(answer_text).strip()
    text = text.strip(" \n\t\r\"'`*")

    if not text:
        return None, "empty"


    if text.upper() in valid_keys:
        return text.upper(), "exact_key"


    m = re.match(
        rf"^\(?\s*({key_pattern})\s*\)?\s*[\.\):：、]",
        text,
        flags=re.I,
    )
    if m:
        return m.group(1).upper(), "prefix_key"

    patterns = [
        rf"(?:answer|final answer|the answer is)\s*(?:is|:|：)?\s*\(?\s*({key_pattern})\s*\)?(?:\s|$|[\.。,:：;；\)])",
        rf"(?:答案|最终答案|选择|选项)\s*(?:是|为|:|：)?\s*\(?\s*({key_pattern})\s*\)?(?:\s|$|[\.。,:：;；\)])",
        rf"(?:option|choice)\s*({key_pattern})(?:\s|$|[\.。,:：;；\)])",
    ]

    for p in patterns:
        m = re.search(p, text, flags=re.I)
        if m:
            return m.group(1).upper(), "text_key"

    return None, "no_key"


def normalize_pred_answer(pred_answer, std_answer, dataset_name, random_on_fail=False):
   
    std_key, std_value = extract_std_key_and_value(std_answer, dataset_name)

    answer_text = get_pred_answer_text(pred_answer)
    pred_key, key_parse_mode = extract_key_from_answer_text(answer_text, dataset_name)

    if pred_key is not None:
        return {
            "norm_pred_answer": pred_key,
            "parse_mode": key_parse_mode,
            "answer_text": answer_text,
            "std_key": std_key,
            "std_value": std_value,
            "value_match_score": None,
            "value_matched": None,
            "random_generated": False,
        }

    matched, score = value_match(answer_text, std_value)

    if matched and std_key is not None:
        return {
            "norm_pred_answer": std_key,
            "parse_mode": "value_match_to_std",
            "answer_text": answer_text,
            "std_key": std_key,
            "std_value": std_value,
            "value_match_score": score,
            "value_matched": True,
            "random_generated": False,
        }

    if random_on_fail:
        rk = random_key(dataset_name)
        return {
            "norm_pred_answer": rk,
            "parse_mode": "random_on_parse_fail",
            "answer_text": answer_text,
            "std_key": std_key,
            "std_value": std_value,
            "value_match_score": score,
            "value_matched": False,
            "random_generated": True,
        }

    return {
        "norm_pred_answer": None,
        "parse_mode": "failed",
        "answer_text": answer_text,
        "std_key": std_key,
        "std_value": std_value,
        "value_match_score": score,
        "value_matched": False,
        "random_generated": False,
    }



def iter_answer_node_contents(tree):

    if not isinstance(tree, dict):
        return

    node_type = tree.get("node_type")

    if node_type in ANSWER_NODE_TYPES:
        traj_last = tree.get("traj_last", {}) or {}
        content = traj_last.get("content")
        yield content

    children = tree.get("children", []) or []
    for child in children:
        yield from iter_answer_node_contents(child)


def extract_consistency_answers(record):

    dataset_name = get_dataset_name(record)
    std_answer = record.get("std_answer")

    answers = []
    parse_infos = []

    tree = record.get("tree")
    if tree is None:
        return answers, parse_infos

    for content in iter_answer_node_contents(tree):
        info = normalize_pred_answer(
            pred_answer=content,
            std_answer=std_answer,
            dataset_name=dataset_name,
            random_on_fail=True,
        )
        answers.append(info["norm_pred_answer"])
        parse_infos.append({
            "raw_answer": content,
            "norm_answer": info["norm_pred_answer"],
            "parse_mode": info["parse_mode"],
            "random_generated": info["random_generated"],
            "value_match_score": info["value_match_score"],
        })

    return answers, parse_infos


def get_consensus_answer(norm_answers, threshold):

    if not norm_answers:
        return False, None, 0.0, 0

    counter = Counter(norm_answers)
    consensus_answer, top_count = counter.most_common(1)[0]
    consistency = top_count / len(norm_answers)

    if consistency >= threshold:
        return True, consensus_answer, consistency, top_count

    return False, None, consistency, top_count



def get_fallback_norm_answer(record):

    dataset_name = get_dataset_name(record)
    std_answer = record.get("std_answer")
    pred_answer = record.get("pred_answer")

    info = normalize_pred_answer(
        pred_answer=pred_answer,
        std_answer=std_answer,
        dataset_name=dataset_name,
        random_on_fail=CONFIG["RANDOM_ON_PRED_PARSE_FAIL"],
    )
    return info



def index_by_id(records):
    result = {}
    for i, r in enumerate(records):
        rid = get_record_id(r)
        if rid is None:
            # 没有 id 时用顺序兜底
            rid = f"__index_{i}"
        result[rid] = r
    return result


def load_records_for_eval():

    if CONFIG["USE_SINGLE_FILE"]:
        return load_jsonl(CONFIG["EVAL_FILE_PATH"])

    raw_records = load_jsonl(CONFIG["RAW_FILE_PATH"])
    fallback_records = load_jsonl(CONFIG["FALLBACK_FILE_PATH"])
    fallback_by_id = index_by_id(fallback_records)

    merged = []
    for i, raw in enumerate(raw_records):
        rid = get_record_id(raw)
        if rid is None:
            rid = f"__index_{i}"

        new_record = deepcopy(raw)
        fb = fallback_by_id.get(rid)
        if fb is not None and "pred_answer" in fb:
            new_record["pred_answer"] = fb["pred_answer"]
        else:
            new_record["pred_answer"] = None

        merged.append(new_record)

    return merged


def correct_int(pred_key, std_key):
    return int(pred_key is not None and std_key is not None and pred_key == std_key)


def random_expected_correct(dataset_name):
    return 1.0 / len(get_valid_keys(dataset_name))


def evaluate_one_threshold(records, threshold, unresolved_policy):
    """
    unresolved_policy:
        random
        fallback_pred_answer
    """
    detail_rows = []

    dataset_stats = defaultdict(lambda: {
        "total": 0,

        "consensus_used": 0,
        "consensus_correct": 0,

        "unresolved": 0,

        "fallback_used": 0,
        "fallback_correct": 0,
        "fallback_parse_random": 0,

        "random_used": 0,
        "random_correct_score": 0.0,

        "final_correct_score": 0.0,
    })

    for record in records:
        dataset_name = get_dataset_name(record)
        rid = get_record_id(record)
        std_answer = record.get("std_answer")
        std_key, std_value = extract_std_key_and_value(std_answer, dataset_name)

        norm_answers, tree_parse_infos = extract_consistency_answers(record)
        passed, consensus_answer, consistency, top_count = get_consensus_answer(norm_answers, threshold)

        final_answer = None
        final_source = None
        final_correct_score = 0.0

        fallback_info = None
        random_answer = None

        s = dataset_stats[dataset_name]
        s["total"] += 1

        if passed:
            final_answer = consensus_answer
            final_source = "consensus"
            c = correct_int(final_answer, std_key)

            s["consensus_used"] += 1
            s["consensus_correct"] += c
            s["final_correct_score"] += c
            final_correct_score = float(c)

        else:
            s["unresolved"] += 1

            if unresolved_policy == "random":
                s["random_used"] += 1

                if CONFIG["RANDOM_POLICY_MODE"] == "expected":
                    expected = random_expected_correct(dataset_name)
                    s["random_correct_score"] += expected
                    s["final_correct_score"] += expected

                    final_answer = None
                    final_source = "random_expected"
                    final_correct_score = expected

                elif CONFIG["RANDOM_POLICY_MODE"] == "sample":
                    random_answer = random_key(dataset_name)
                    c = correct_int(random_answer, std_key)

                    s["random_correct_score"] += c
                    s["final_correct_score"] += c

                    final_answer = random_answer
                    final_source = "random_sample"
                    final_correct_score = float(c)

                else:
                    raise ValueError(f"Unknown RANDOM_POLICY_MODE: {CONFIG['RANDOM_POLICY_MODE']}")

            elif unresolved_policy == "fallback_pred_answer":
                fallback_info = get_fallback_norm_answer(record)
                final_answer = fallback_info["norm_pred_answer"]
                final_source = "fallback_pred_answer"

                c = correct_int(final_answer, std_key)

                s["fallback_used"] += 1
                s["fallback_correct"] += c
                s["fallback_parse_random"] += int(fallback_info["random_generated"])
                s["final_correct_score"] += c
                final_correct_score = float(c)

            else:
                raise ValueError(f"Unknown unresolved_policy: {unresolved_policy}")

        detail_rows.append({
            "id": rid,
            "dataset": dataset_name,
            "threshold": threshold,
            "unresolved_policy": unresolved_policy,

            "std_answer": std_answer,
            "std_key": std_key,
            "std_value": std_value,

            "tree_norm_answers": norm_answers,
            "tree_answer_count": len(norm_answers),
            "consistency": consistency,
            "top_count": top_count,
            "consensus_passed": passed,
            "consensus_answer": consensus_answer,

            "pred_answer": record.get("pred_answer"),
            "fallback_norm_answer": None if fallback_info is None else fallback_info["norm_pred_answer"],
            "fallback_parse_mode": None if fallback_info is None else fallback_info["parse_mode"],
            "fallback_random_generated": None if fallback_info is None else fallback_info["random_generated"],
            "fallback_value_match_score": None if fallback_info is None else fallback_info["value_match_score"],

            "random_answer": random_answer,

            "final_source": final_source,
            "final_answer": final_answer,
            "final_correct_score": final_correct_score,

            # 如果你想 debug tree 里每个轨迹答案怎么抽的，可以看这个字段。
            "tree_parse_infos": tree_parse_infos,
        })

    summary_rows = []
    for dataset_name, s in dataset_stats.items():
        total = s["total"]
        consensus_used = s["consensus_used"]
        unresolved = s["unresolved"]
        fallback_used = s["fallback_used"]
        random_used = s["random_used"]

        final_acc = s["final_correct_score"] / total if total else 0.0

        consensus_acc = (
            s["consensus_correct"] / consensus_used
            if consensus_used > 0 else None
        )

        fallback_acc = (
            s["fallback_correct"] / fallback_used
            if fallback_used > 0 else None
        )

        random_acc = (
            s["random_correct_score"] / random_used
            if random_used > 0 else None
        )

        summary_rows.append({
            "dataset": dataset_name,
            "threshold": threshold,
            "unresolved_policy": unresolved_policy,

            "total": total,
            "final_acc": final_acc,
            "final_correct_score": s["final_correct_score"],

            "consensus_used": consensus_used,
            "consensus_correct": s["consensus_correct"],
            "consensus_acc": consensus_acc,

            "unresolved": unresolved,

            "fallback_used": fallback_used,
            "fallback_correct": s["fallback_correct"],
            "fallback_acc": fallback_acc,
            "fallback_parse_random": s["fallback_parse_random"],

            "random_used": random_used,
            "random_correct_score": s["random_correct_score"],
            "random_acc": random_acc,
        })

    # total 汇总
    total_s = {
        "total": sum(s["total"] for s in dataset_stats.values()),
        "consensus_used": sum(s["consensus_used"] for s in dataset_stats.values()),
        "consensus_correct": sum(s["consensus_correct"] for s in dataset_stats.values()),
        "unresolved": sum(s["unresolved"] for s in dataset_stats.values()),
        "fallback_used": sum(s["fallback_used"] for s in dataset_stats.values()),
        "fallback_correct": sum(s["fallback_correct"] for s in dataset_stats.values()),
        "fallback_parse_random": sum(s["fallback_parse_random"] for s in dataset_stats.values()),
        "random_used": sum(s["random_used"] for s in dataset_stats.values()),
        "random_correct_score": sum(s["random_correct_score"] for s in dataset_stats.values()),
        "final_correct_score": sum(s["final_correct_score"] for s in dataset_stats.values()),
    }

    total = total_s["total"]
    consensus_used = total_s["consensus_used"]
    fallback_used = total_s["fallback_used"]
    random_used = total_s["random_used"]

    summary_rows.append({
        "dataset": "ALL",
        "threshold": threshold,
        "unresolved_policy": unresolved_policy,

        "total": total,
        "final_acc": total_s["final_correct_score"] / total if total else 0.0,
        "final_correct_score": total_s["final_correct_score"],

        "consensus_used": consensus_used,
        "consensus_correct": total_s["consensus_correct"],
        "consensus_acc": (
            total_s["consensus_correct"] / consensus_used
            if consensus_used > 0 else None
        ),

        "unresolved": total_s["unresolved"],

        "fallback_used": fallback_used,
        "fallback_correct": total_s["fallback_correct"],
        "fallback_acc": (
            total_s["fallback_correct"] / fallback_used
            if fallback_used > 0 else None
        ),
        "fallback_parse_random": total_s["fallback_parse_random"],

        "random_used": random_used,
        "random_correct_score": total_s["random_correct_score"],
        "random_acc": (
            total_s["random_correct_score"] / random_used
            if random_used > 0 else None
        ),
    })

    return summary_rows, detail_rows


def get_policies_to_run():
    policy = CONFIG["UNRESOLVED_POLICY"]
    if policy == "both":
        return ["random", "fallback_pred_answer"]
    if policy in ["random", "fallback_pred_answer"]:
        return [policy]
    raise ValueError(f"Unknown UNRESOLVED_POLICY: {policy}")



def fmt_acc(x):
    if x is None:
        return "NA"
    return f"{x * 100:.2f}%"


def print_summary(summary_rows):
    grouped = defaultdict(list)
    for row in summary_rows:
        grouped[(row["threshold"], row["unresolved_policy"])].append(row)

    for (threshold, policy), rows in grouped.items():
        print("\n" + "=" * 80)
        print(f"Threshold = {threshold}, unresolved_policy = {policy}")
        print("=" * 80)

        # 先打印各数据集，再打印 ALL
        rows_sorted = sorted(rows, key=lambda r: (r["dataset"] == "ALL", r["dataset"]))

        for r in rows_sorted:
            print(f"\n[{r['dataset']}]")
            print(f"  total: {r['total']}")
            print(f"  final_acc: {fmt_acc(r['final_acc'])}  ({r['final_correct_score']}/{r['total']})")

            print(
                f"  consensus_used: {r['consensus_used']} | "
                f"consensus_acc: {fmt_acc(r['consensus_acc'])} "
                f"({r['consensus_correct']}/{r['consensus_used']})"
            )

            print(f"  unresolved: {r['unresolved']}")

            if policy == "fallback_pred_answer":
                print(
                    f"  fallback_used: {r['fallback_used']} | "
                    f"fallback_acc: {fmt_acc(r['fallback_acc'])} "
                    f"({r['fallback_correct']}/{r['fallback_used']}) | "
                    f"fallback_parse_random: {r['fallback_parse_random']}"
                )

            if policy == "random":
                print(
                    f"  random_used: {r['random_used']} | "
                    f"random_acc: {fmt_acc(r['random_acc'])} "
                    f"({r['random_correct_score']}/{r['random_used']})"
                )


# ============================================================
# main
# ============================================================

def main():
    random.seed(CONFIG["RANDOM_SEED"])

    records = load_records_for_eval()

    all_summary_rows = []
    all_detail_rows = []

    for threshold in CONFIG["CONSISTENCY_THRESHOLDS"]:
        for policy in get_policies_to_run():
            summary_rows, detail_rows = evaluate_one_threshold(
                records=records,
                threshold=threshold,
                unresolved_policy=policy,
            )
            all_summary_rows.extend(summary_rows)
            all_detail_rows.extend(detail_rows)

    print_summary(all_summary_rows)

    if CONFIG["WRITE_DETAIL_JSONL"]:
        write_jsonl(CONFIG["DETAIL_JSONL_PATH"], all_detail_rows)
        print(f"\nDetail jsonl written to: {CONFIG['DETAIL_JSONL_PATH']}")

    if CONFIG["WRITE_SUMMARY_CSV"]:
        write_csv(CONFIG["SUMMARY_CSV_PATH"], all_summary_rows)
        print(f"Summary csv written to: {CONFIG['SUMMARY_CSV_PATH']}")


if __name__ == "__main__":
    main()
