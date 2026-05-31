# 创建文档检索索引, 用标准方法就行, 不用自己组织node
# nohup python -u llamaindex/construct_index/construct_index.py > log/llamaindex/construct_index0516.log 2>&1 &

import os
import json
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false" 
from llama_index.core import Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import PromptTemplate
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader,StorageContext
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.schema import TextNode,BaseNode
from llama_index.core import StorageContext,  get_response_synthesizer,load_index_from_storage
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import BaseSynthesizer
from llama_index.core.query_engine import CustomQueryEngine
from llama_index.vector_stores.qdrant import QdrantVectorStore
import qdrant_client
from tqdm import tqdm
Settings.embed_model = HuggingFaceEmbedding(model_name = "models/GTE/bge-base-en-v1.5",trust_remote_code=True)

#Settings.embed_model = HuggingFaceEmbedding(model_name = "models/GTE/jina-embeddings-v3",trust_remote_code=True)
import random
random.seed(42)

def initialize_from_files(chunk_size,collection_name):
    
    client = qdrant_client.QdrantClient(host="localhost",port=6001,api_key='',https=False)
    vector_store = QdrantVectorStore(client=client, 
                                     collection_name=collection_name)
    # pubmed
    lines = []
    file_dir = "datasets/corpus/pubmed/"
    file_list = os.listdir(file_dir)
    for file_name in tqdm(file_list,desc="Processing pubmed"):
        file_path = os.path.join(file_dir,file_name)
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line_json = json.loads(line)
                
                lines.append(line_json)
    
            
    print(f"Total lines to process: {len(lines)}")
    
    
    nodes = []
    for line in tqdm(lines,desc="Processing lines"):
        sentence_splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=128)
        chunks = sentence_splitter.split_text(line['content'])
        for i, chunk in enumerate(chunks):
            node = TextNode(
                text=chunk,
                metadata=line['metadata'],
            )
            nodes.append(node)

    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)
    storage_context = StorageContext.from_defaults(docstore=docstore,vector_store=vector_store)
    
    print(f"Total nodes to index: {len(nodes)}")
    
    index = VectorStoreIndex(
        nodes=nodes,
        embed_model=Settings.embed_model,
        storage_context=storage_context,
        show_progress=True
        )
    return index


def add_index_from_files(collection_name,chunk_size):
    # 
    print("Loading existing index...")
    index = load_index(collection_name)
    # 数据集
    # wikipedia
    print("Processing new data to add...")
    file_dir = "datasets/corpus/wikipedia/"
    lines = []
    file_list = os.listdir(file_dir)
    file_list = sorted(file_list)
    for file_name in tqdm(file_list,desc="Processing wikipedia"):
        file_path = os.path.join(file_dir,file_name)
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line_json = json.loads(line)
            
                lines.append(line_json)
    # 剩下的直接加载就行.
    # nice
    file_path = "datasets/corpus/nice/nice.jsonl"
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f.readlines(),desc="Processing nice"):
            line_json = json.loads(line)
            result = { "content": line_json['clean_text'],
                      "metadata": 
                          {"title": line_json['title'],"source": "nice","id": line_json['id'],"url": line_json['url'],"overview": line_json['overview']}
                          }
            lines.append(result)
    # cma
    file_path = "datasets/corpus/cma/cma.jsonl"
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f.readlines(),desc="Processing cma"):
            line_json = json.loads(line)
            result = { "content": line_json['clean_text'],
                      "metadata": 
                          {"title": line_json['title'],"source": "cma","id": line_json['id'],"url": line_json['url'],"overview": line_json['overview']}
                          }
            lines.append(result)
    
    # statpearls
    file_dir = "datasets/corpus/statpearls/chunk"
    file_list = os.listdir(file_dir)
    for file_name in tqdm(file_list,desc="Processing statpearls"):
        file_path = os.path.join(file_dir,file_name)
        with open(file_path, 'r', encoding='utf-8') as f:
            stat_data = json.load(f)
            sections = stat_data.get('sections',[])
            content = ""
            for section in sections:
                content += section.get('text','')
            title = stat_data.get('title','')
            stat_id = stat_data.get('id','')
            content = title + "\n\n" + content
            result = { "content": content,
                      "metadata": 
                          {"title": title,"id": stat_id,"source": "statpearls"}
                          }
            lines.append(result)
    # textbooks
    file_dir = "datasets/corpus/textbooks/chunk"
    file_list = os.listdir(file_dir)
    for file_name in tqdm(file_list,desc="Processing textbooks"):
        file_path = os.path.join(file_dir,file_name)
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line_json = json.loads(line)
                result = { "content": line_json['contents'],
                          "metadata": 
                              {"title": line_json['title'],"id": line_json['id'],"source": "textbooks"}
                              }
                lines.append(result)
    # 解析lines
    nodes = []
    for line in tqdm(lines,desc="Processing lines"):
        sentence_splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=128)
        chunks = sentence_splitter.split_text(line['content'])
        for i, chunk in enumerate(chunks):
            node = TextNode(
                text=chunk,
                metadata=line['metadata'],
            )
            nodes.append(node)
    print(f"Total new nodes to add: {len(nodes)}")
    index.insert_nodes(nodes,show_progress=True)
    return index
    
    

    
    
def load_index(collection_name):
    client = qdrant_client.QdrantClient(host="localhost",port=6001,api_key='',https=False)
    vector_store = QdrantVectorStore(client=client, collection_name=collection_name)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store,embed_model=Settings.embed_model)
    
    return index



if __name__ == '__main__':
    index = initialize_from_files(chunk_size=512,collection_name="trag")
    print("Initial index created.")
    print("Adding new data to index...")
    index = add_index_from_files(collection_name="trag",chunk_size=512)
    print("Index updated with new data.")

    
    query_engine = index.as_query_engine(
        llm = HuggingFaceLLM(
            model_name="models/Qwen2.5-0.5B-Instruct",
            tokenizer_name="models/Qwen2.5-0.5B-Instruct",
            context_window=30000,
            max_new_tokens=2000,
            generate_kwargs={"temperature": 0.7, "top_k": 50, "top_p": 0.95},
            device_map="auto",))
    response = query_engine.query("")
    print(response.response)
    
