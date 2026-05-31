import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
import qdrant_client
from tqdm import tqdm
import json
from threading import Lock
from llama_index.core.vector_stores import MetadataFilters, MetadataFilter,FilterOperator

model_name = ""
# 检查是否存在
if not os.path.exists(model_name):
    model_name = ''


Settings.embed_model = HuggingFaceEmbedding(
    model_name = model_name,
    trust_remote_code=True,
)

class Retriever:
    def __init__(self,
                 host: str = "localhost",
                 port=6001,
                 api_key='',
                 https=False,
                 collection_name=["trag"],   #["trag","pubmed_qa"] 
                 max_top_k: int = 80
                 ):
        self.max_top_k = max_top_k
        self.client = qdrant_client.QdrantClient(
            host=host,
            port=port,
            api_key=api_key,
            https=https
        )

        
        if isinstance(collection_name, (list, tuple, set)):
            self.collection_names = list(collection_name)
        else:
            self.collection_names = [collection_name]

        
        self.vector_stores = []
        self.indices = []
        for cname in self.collection_names:
            vs = QdrantVectorStore(client=self.client, collection_name=cname)
            idx = VectorStoreIndex.from_vector_store(
                vector_store=vs,
                embed_model=Settings.embed_model
            )
            self.vector_stores.append(vs)
            self.indices.append(idx)

        
        self.index = self.indices[0]
        self.retriever = self.index.as_retriever(similarity_top_k=max_top_k)

    def _build_filters(self, source_filter):
        if not source_filter:
            return None
        return MetadataFilters(
            filters=[
                MetadataFilter(key="source", value=source_filter, operator=FilterOperator.IN)
            ]
        )

    def _multi_retrieve_nodes(self, query: str, doc_num: int, source_filter=None):
        """
        在多个 collection 中检索，合并排序，返回前 doc_num 个 NodeWithScore
        """
        if doc_num > self.max_top_k:
            raise ValueError(f"doc_num should be less than max_top_k: {self.max_top_k}")

        filters = self._build_filters(source_filter)

        # 每个 collection 取多少条：建议取 self.max_top_k 再合并截断
        per_collection_top_k = doc_num if doc_num < self.max_top_k else self.max_top_k

        all_nodes = []
        for idx in self.indices:
            retriever = idx.as_retriever(
                similarity_top_k=per_collection_top_k,
                filters=filters
            )
            nodes = retriever.retrieve(query)
            all_nodes.extend(nodes)

        # 合并后按 score 排序，取前 doc_num
        all_nodes = sorted(all_nodes, key=lambda n: (n.score or 0.0), reverse=True)[:doc_num]
        return all_nodes

    def sample_retrieve(self, query: str, doc_num: int = 5, source_filter: list = None) -> str:
        """
        :param query: 查询语句
        :param doc_num: 返回文档数量（合并多个 collection 后的最终数量）
        :param source_filter: (可选) 用于过滤的 source 值，例如 ['handbook_v1']
        """
        nodes = self._multi_retrieve_nodes(query=query, doc_num=doc_num, source_filter=source_filter)

        result = ""
        for node in nodes:
            result += node.text + "\n"
        return result

    def origin_retrieve(self, query: str, doc_num: int = 20, source_filter: list = None) -> list:
        """
        返回原始节点列表（合并多个 collection 后排序截断）
        """
        nodes = self._multi_retrieve_nodes(query=query, doc_num=doc_num, source_filter=source_filter)
        return nodes
    
    
    

class SafeRetriever(Retriever):
    def __init__(self,
                 *args,**kwargs):
        super().__init__(*args,**kwargs)
        self.lock = Lock()
    def sample_retrieve(self, query, doc_num = 20, source_filter = None):
        with self.lock:
            return super().sample_retrieve(query, doc_num, source_filter)       
    def origin_retrieve(self, query, doc_num = 20, source_filter = None):
        with self.lock:
            return super().origin_retrieve(query, doc_num, source_filter)





if __name__ == "__main__":
    retriever = Retriever()

    query = "Do mitochondria play a role in remodelling lace plant leaves during programmed cell death?"

    nodes = retriever.origin_retrieve(query, doc_num=5, 
                                      #source_filter=['pubmed','textbooks']
                                      )

    chunk_list = []

    for node in nodes:
        text = node.text
        article_title = node.metadata['title']
        file_name = node.metadata['name']
        chunk_list.append({
            'text':text,
            'title':article_title,
            'file_name':file_name
        })
    with open('result.json','w',encoding='utf-8') as f:
        f.write(json.dumps(chunk_list,ensure_ascii=False,indent=2))