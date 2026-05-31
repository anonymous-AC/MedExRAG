import math
import asyncio
from typing import Dict, List, Tuple, Optional


# ===================== 异步版本的主函数 =====================

async def rerank_query_docs(
    query_doc_list: List[Dict[str, List[str]]],
    io_system=None,
    top_k: int = 3,
) -> List[Dict[str, List[str]]]:
    """
    使用 OpenAI API 对 (query, docs) 做打分，并返回每个 query 的 top_k 文档。

    参数
    ----
    query_doc_list:
        字典列表，key 是 query，value 是该 query 对应的文档列表。
    返回
    ----
    result: List[Dict[str, List[str]]]
    """
    # 1. 展平成 (query, doc) pair 列表
    
    # result和 pairs_list 一一对应
    result = []
    for i in range(len(query_doc_list)):
        query = list(query_doc_list[i].keys())[0]
        docs = query_doc_list[i][query]
        rerank_model_input = {
            "query": query,
            "documents": docs,
        }
        rerank_model_output = await io_system.generate_rerank(rerank_model_input)
        # 结果已经排序了.
        rerank_model_output_results = rerank_model_output['results'][:top_k]
        rerank_model_output_results_idxs = [ids['index'] for ids in rerank_model_output_results]
        new_docs = [docs[idx] for idx in rerank_model_output_results_idxs]
        result.append({query: new_docs})
    
    return result


async def retrieve_rerank(query,top_k,io_system,retriever):
    # 1. 检索, 2. 重排序
    docs_obj = retriever.origin_retrieve(query, doc_num=20)
    docs = [doc.text for doc in docs_obj]
    rerank_model_input = [{query: docs}]
    reranked = await rerank_query_docs(
        query_doc_list=rerank_model_input,
        io_system=io_system,
        top_k=top_k,
    )
    docs_reranked = reranked[0][query]
    return docs_reranked
    
    


def sync_rerank_query_docs(
    query_doc_list: List[Dict[str, List[str]]],
    io_system=None,
    top_k: int = 3,
) -> List[Dict[str, List[str]]]:
    # 同步版本的 rerank_query_docs
    result = []
    for i in range(len(query_doc_list)):
        query = list(query_doc_list[i].keys())[0]
        docs = query_doc_list[i][query]
        rerank_model_input = {
            "query": query,
            "documents": docs,
        }
        rerank_model_output = io_system.sync_generate_rerank(rerank_model_input)
        # 结果已经排序了.
        rerank_model_output_results = rerank_model_output['results'][:top_k]
        rerank_model_output_results_idxs = [ids['index'] for ids in rerank_model_output_results]
        new_docs = [docs[idx] for idx in rerank_model_output_results_idxs]
        result.append({query: new_docs})
    
    return result



# ===================== 使用示例 =====================

async def main():
    
    query_docs = [
        {
            "": [
                "Shanghai is the largest city in China.",
                "China has a rich history and culture.",
                "The capital of China is Beijing.",
                
            ]
        },
        {
            "Explain gravity": [
                "Electromagnetism is another fundamental interaction of nature.",
                "Gravity causes objects with mass to be attracted to one another.",
                "Gravity is a force that attracts two bodies towards each other.",
                
            ]
        },
    ]
    import sys
    sys.path.append("")
    from inference.api.model_io import IO_System
    io_system = IO_System(
        model="models/bge-reranker-v2-m3",
        mode="rerank",
    )
    await io_system.rerank_start()
    
    reranked = await rerank_query_docs(
        query_doc_list=query_docs,
        io_system=io_system,
        top_k=2,
    )
    print("reranked:", reranked)


if __name__ == "__main__":
    asyncio.run(main())
