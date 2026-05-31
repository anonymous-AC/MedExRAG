import os
import sys
sys.path.append('')
import asyncio
import random
import aiofiles
import json
import numpy as np
from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio
from typing import List, Dict, Tuple
from copy import deepcopy
import argparse
from utils.mcts_utils import Node_Type,Child_Node_Type,extract_subquestion,extract_subquestion_answers,extract_query, get_docs_context, load_prompt_for_generator,tree_to_record,fix_seeds
from utils.rerank import rerank_query_docs
from inference.api.model_io import IO_System, DEFAULT_QWEN_WO_THINKING_PARAMS
from evaluation.eval_mc import get_score, get_std_answer
from MCTS_backbone_modified import MCTS_Searcher, MCTS_Node
from llamaindex.retrieval import SafeRetriever
from inference.api.model_io_rm import RMClient
fix_seeds(42)



class Generator:
    """Generator generates children nodes"""
    def __init__(self,
                    model: str,
                    gen_model_api_base:str,
                    rerank_model: str,
                    rerank_model_api_base:str,
                    rm_model_api_base:str,
                    max_gen_tokens: int,
                    gen_args: Dict,
                    retriever: SafeRetriever,
                    num_docs_per_query: int,
                    max_query_per_node: int ,
                    num_votes: int,
                    max_context_tokens: int,
                    mcts_num_last_votes: int,
                    prompt_dir: str,
                    score_threshold: float = 0.625,
                 ) -> None:
        # load gen args
        
        gen_args['model'] = model
        gen_args['max_tokens'] = max_gen_tokens
        gen_args['openai_api_base'] = gen_model_api_base
        
        self.max_query_per_node = max_query_per_node
        self.io_system = IO_System(**gen_args)
        self.rerank_io_system = IO_System(model=rerank_model, rerank_url=rerank_model_api_base, mode="rerank")
        self.rm_io_system = RMClient(base_url=rm_model_api_base)
        
        self.retriever = retriever
        self.num_docs_per_query = num_docs_per_query # 
        self.num_votes = num_votes 
        self.max_context_tokens = max_context_tokens 
        self.mcts_num_last_votes = mcts_num_last_votes
        self.score_threshold = score_threshold
        self.prompts = load_prompt_for_generator(prompt_dir)
    

    
    
    async def rerank_generate(self, query_doc_list=[],top_k=None):
        reranked = await rerank_query_docs(
        query_doc_list=query_doc_list,
        io_system=self.rerank_io_system,
        top_k=top_k,
        )
        return reranked
    
    
    async def generate_question_analysis(self,context: str,dataset_name: str=None):

        input_text = self.prompts[dataset_name][Node_Type.QUESTION_ANALYSIS.value].format(context=context)
        
        io_output_list = await self.io_system.generate(
            prompt=input_text,
            num_samples=self.num_votes,
            max_input_tokens=self.max_context_tokens,
            stop=['Answer:','The answer is:','Answer is:']
        )
        return io_output_list
    
    async def generate_direct_answer(self, context: str,dataset_name: str=None):
        
        input_text = self.prompts[dataset_name][Node_Type.DIRECT_ANSWER.value].format(context=context)
        
        io_output_list = await self.io_system.generate(
            prompt=input_text,
            num_samples=self.mcts_num_last_votes,
            max_input_tokens=self.max_context_tokens,
        )
        return io_output_list

    async def generate_reasoning_step(self, context: str,dataset_name: str=None):
        input_text = self.prompts[dataset_name][Node_Type.REASONING_STEP.value].format(context=context)
        io_output_list = await self.io_system.generate(
            prompt=input_text,
            num_samples=self.num_votes,
            max_input_tokens=self.max_context_tokens,
            stop=['Answer:','The answer is:','Answer is:']
        )
        return io_output_list
    
    async def generate_answer_subquestion(self, context: str,dataset_name: str=None):
        input_text = self.prompts[dataset_name][Node_Type.ANS_SUBQUESTION.value].format(context=context)
        io_output_list = await self.io_system.generate(
            prompt=input_text,
            num_samples=self.num_votes,
            max_input_tokens=self.max_context_tokens,
            stop=['Answer:','The answer is:','Answer is:']
        )
        return io_output_list

    async def generate_summary_answer(self, context: str,dataset_name: str=None):
        input_text = self.prompts[dataset_name][Node_Type.SUMMARY_ANSWER.value].format(context=context)
        io_output_list = await self.io_system.generate(
            prompt=input_text,
            num_samples=self.mcts_num_last_votes,
            max_input_tokens=self.max_context_tokens,
        )
        return io_output_list

    async def generate_search_query(self,context: str,dataset_name: str=None):
        # 这里要检索
        input_text = self.prompts[dataset_name][Node_Type.SEARCH_QUERY.value].format(context=context)
        max_try=40
        tried_times = 0
        io_output_list = []
        while True:
            max_try -=1
            tried_times +=1
            if max_try<=0:
                print("generate search query failed too many times, all empty, return empty list\n\n",io_output_list)
                
                raise ValueError("generate search query failed too many times, all empty",input_text)
            
            if tried_times==10:
                # 修改一下prompt
                input_text = input_text + "\nPlease only generate search querys for retrieval. The search query should not be empty.\n"
                
            if tried_times==20:
                input_text = input_text + "\nPlease only generate search querys for retrieval. The search query should not be empty. This is very important.\n"
                
            io_output_list = await self.io_system.generate(
            prompt=input_text,
            num_samples=self.num_votes,
            max_input_tokens=self.max_context_tokens,
            stop=['Answer:','The answer is:','Answer is:']
                )
            
            querys = self.get_search_query(io_output_list)
            query_docs_list = []
            for q in querys:
                query_text = q['query_text']
                query_num = q['query_num']
                docs = self.retriever.origin_retrieve(query=query_text, doc_num=20)
                docs_text_list = [doc.text for doc in docs]
                query_docs_list.append({query_text: docs_text_list})
            empty_flag = False
            for item in query_docs_list:
                for k,v in item.items():
                    if k.strip() == '':
                        empty_flag = True
                        break
                    for doc_text in v:
                        if doc_text.strip() == '':
                            empty_flag = True
                            break
                if empty_flag:
                    break
            if not empty_flag and len(query_docs_list)>0:
                
                break
        
        query_docs_list = query_docs_list[:self.max_query_per_node]
        query_docs = await self.rerank_generate(query_docs_list, top_k=self.num_docs_per_query)
        
        return query_docs
        
    def get_search_query(self, context: List[str]):
        
        return extract_query(context[0])  

class Reasoning_MCTS_Node(MCTS_Node):
    def __init__(
        self,
        parent: "Reasoning_MCTS_Node",
        depth: int,
        position: str=None,
        verbose: bool = False,
        node_type: str = None,
        generator: Generator = None,
        user_question: str = None,
        retrieval_source: str = None,
        max_depth_allowed: int = None,
        std_answer: str = None,
        reward = None,
        dataset_name: str = None,
        traj: List[Dict] = None,
        score_threshold: float = 0.625, 
        
        
        # 实例化node
        
        subquestion_list: List = None, 
        
    ):
        super().__init__(depth=depth,node_cnt=None,position=position)
        
        
        # attributes
        self.parent = parent  # if parent is None, then the node is the root
        self.children: List = []
        self.node_type = node_type
        self.traj = traj 
        self.reward = reward
        self.subquestion_list = subquestion_list
        if parent is None:  # root
            self.verbose = verbose
            self.user_question = user_question 
            self.generator = generator
            self.max_depth_allowed = max_depth_allowed
            self.score_threshold = score_threshold
            self.std_answer = std_answer
            self.retrieval_source = retrieval_source
            self.dataset_name = dataset_name
            
        else:  
            
            self.subquestion_list = parent.subquestion_list
            self.verbose = parent.verbose
            self.user_question = parent.user_question
            self.generator = parent.generator
            self.max_depth_allowed = parent.max_depth_allowed
            self.std_answer = parent.std_answer
            self.retrieval_source = parent.retrieval_source
            self.dataset_name = parent.dataset_name
            self.score_threshold = parent.score_threshold
           
    
    def __str__(self) -> str:
        return f"type={self.node_type})"

    async def _create_child(self,assigned=None) :
       
        async def do_action_generate_question_analysis():
           
            common_context = self.gen_common_context()
            response = await self.generator.generate_question_analysis(common_context,dataset_name=self.dataset_name)
            
            response = response[0]
            new_subquestion_list = None
            if '(Analysis)' in response:
                analysis_text = response.split('(Analysis)')[-1].strip()
                content = {'type': 'analysis', 'value': analysis_text}
            elif '(Rewrite)' in response:
                rephrased_text = response.split('(Rewrite)')[-1].strip()
                content = {'type': 'rephrasing', 'value': rephrased_text}
            elif '(Decomposition)' in response:
                subquestion_text = response.split('(Decomposition)')[-1].strip()
                content = {'type': 'subquestion', 'value': subquestion_text}
                new_subquestion_list = extract_subquestion(subquestion_text)
                
            else:
                content = None
            new_traj = deepcopy(self.traj)
            new_traj.append({'type': Node_Type.QUESTION_ANALYSIS, 'content': content, 'subquestion_list': deepcopy(new_subquestion_list)})
    
            child = Reasoning_MCTS_Node(
                parent=self,
                depth=self.depth+1,
                verbose=self.verbose,
                node_type=Node_Type.QUESTION_ANALYSIS,
                generator=self.generator,
                user_question=self.user_question,
                traj=new_traj,
                subquestion_list=new_subquestion_list,
            )
            
            return child

        async def do_action_answer_subquestion():
            subquestion_context = self.gen_subquestion_context()
            response = await self.generator.generate_answer_subquestion(subquestion_context,dataset_name=self.dataset_name)
            
            response = response[0]
            new_subquestion_list = extract_subquestion_answers(response, exist_result=self.subquestion_list)
            new_traj = deepcopy(self.traj)
            new_traj.append({'type': Node_Type.ANS_SUBQUESTION, 'content': response,'subquestion_list': deepcopy(new_subquestion_list)})
            child = Reasoning_MCTS_Node(
                parent=self,
                depth=self.depth+1,
                verbose=self.verbose,
                node_type=Node_Type.ANS_SUBQUESTION,
                generator=self.generator,
                user_question=self.user_question,
                traj=new_traj,
                subquestion_list=new_subquestion_list,
            )
            
            return child

        async def do_action_generate_reasoning():
            common_context = self.gen_common_context()
            response = await self.generator.generate_reasoning_step(common_context, dataset_name=self.dataset_name)
            
            response = response[0]
            new_traj = deepcopy(self.traj)
            new_traj.append({'type': Node_Type.REASONING_STEP, 'content': response,'subquestion_list': deepcopy(self.subquestion_list)})
            child = Reasoning_MCTS_Node(
                parent=self,
                depth=self.depth+1,
                verbose=self.verbose,
                node_type=Node_Type.REASONING_STEP,
                generator=self.generator,
                user_question=self.user_question,
                traj=new_traj,
                subquestion_list=deepcopy(self.subquestion_list),
            )
            
            return child
        
        async def do_action_generate_search_query():
            common_context = self.gen_common_context()
            response = await self.generator.generate_search_query(common_context ,dataset_name=self.dataset_name)
            
            new_traj = deepcopy(self.traj)
            new_traj.append({'type': Node_Type.SEARCH_QUERY, 'content': response,'subquestion_list': deepcopy(self.subquestion_list)})
            child = Reasoning_MCTS_Node(
                parent=self,
                depth=self.depth+1,
                verbose=self.verbose,
                node_type=Node_Type.SEARCH_QUERY,
                generator=self.generator,
                user_question=self.user_question,
                traj=new_traj,
                subquestion_list=deepcopy(self.subquestion_list),
            )
            
            return child  
        async def do_action_generate_direct_answer():
            common_context = self.gen_common_context()
            response = await self.generator.generate_direct_answer(common_context, dataset_name=self.dataset_name)
            response_0 = response[0]
            new_response_list = deepcopy(response)
            new_traj = deepcopy(self.traj)
            new_traj.append({'type': Node_Type.DIRECT_ANSWER, 'content': response_0, 'subquestion_list': deepcopy(self.subquestion_list),"new_response_list": new_response_list})
            child = Reasoning_MCTS_Node(
                parent=self,
                depth=self.depth+1,
                verbose=self.verbose,
                node_type=Node_Type.DIRECT_ANSWER,
                generator=self.generator,
                user_question=self.user_question,
                traj=new_traj,
                subquestion_list=deepcopy(self.subquestion_list),
            )
            
            return child    
        async def do_action_generate_summary_answer():
            common_context = self.gen_common_context()
            response = await self.generator.generate_summary_answer(common_context, dataset_name=self.dataset_name)
            response_0 = response[0]
            new_response_list = deepcopy(response)
            new_traj = deepcopy(self.traj)
            new_traj.append({'type': Node_Type.SUMMARY_ANSWER, 'content': response_0,'subquestion_list': deepcopy(self.subquestion_list),"new_response_list": new_response_list})
            child = Reasoning_MCTS_Node(
                parent=self,
                depth=self.depth+1,
                verbose=self.verbose,
                node_type=Node_Type.SUMMARY_ANSWER,
                generator=self.generator,
                user_question=self.user_question,
                traj=new_traj,
                subquestion_list=deepcopy(self.subquestion_list),
            )
            
            return child

        
        possible_types_to_create = self._get_available_child_types()
        children_types_created = set([child.node_type for child in self.children])
        possible_types_to_create = possible_types_to_create - children_types_created
        
                
        if not possible_types_to_create:
            raise ValueError("No more child types can be created for this node.")

        
        
        chosen_type = random.choice(list(possible_types_to_create))
        if assigned is not None:
            chosen_type = assigned
        if chosen_type == Node_Type.QUESTION_ANALYSIS:
            child = await do_action_generate_question_analysis()
        elif chosen_type == Node_Type.DIRECT_ANSWER:
            child = await do_action_generate_direct_answer()
        elif chosen_type == Node_Type.REASONING_STEP:
            child = await do_action_generate_reasoning()
        elif chosen_type == Node_Type.ANS_SUBQUESTION:
            child = await do_action_answer_subquestion()
        elif chosen_type == Node_Type.SEARCH_QUERY:
            child = await do_action_generate_search_query()
        elif chosen_type == Node_Type.SUMMARY_ANSWER:
            child = await do_action_generate_summary_answer()
        else:
            raise ValueError("Unknown child node type.")
        if assigned is None:
            parent_position = self.position
            child_num = len(self.children)
            child.position = f"{parent_position}.{child_num+1}"# 从1开始计数
            self.children.append(child)
        return child
    
    def _get_available_child_types(self) -> set:
        available = set(Child_Node_Type[self.node_type])
        
        if not self.subquestion_list:
            available.discard(Node_Type.ANS_SUBQUESTION)
        
        
        
        return available    
        
        
    def has_more_children(self):
        children_types_created = set([child.node_type for child in self.children])
        possible_children_types = self._get_available_child_types()
        if children_types_created >= possible_children_types:
            return False
        return True

    def gen_common_context(self):
        origin_question = self.user_question
        
        context = "Question 4: "+ origin_question + "\n"
        document_idx = 1 
        
        sub_question_flag = False
        for item in self.traj:
            node_type = item['type']
            content = item['content']
            if content is None:
                continue
            if node_type == Node_Type.USER_QUESTION:
                continue
            if node_type == Node_Type.QUESTION_ANALYSIS:
                content_type = content['type']
                context_value = content['value']
                if content_type == 'analysis':
                    context = context + "Question Analysis: " + context_value + "\n"
                elif content_type == 'rephrasing':
                    context = context + "Rephrased Main Question: " + context_value + "\n"
                elif content_type == 'subquestion':
                    continue
                else:
                    raise ValueError("Unknown content type in QUESTION_ANALYSIS node.")
                    
            if node_type == Node_Type.REASONING_STEP:
                context  = context + "Step by Step Reasoning:\n" + content + "\n"
                
            if node_type == Node_Type.ANS_SUBQUESTION:
                if sub_question_flag == True:
                    continue
                
                sub_question_text = ""
                sub_question_count = 1
                for sub in self.subquestion_list:
                    sub_a = sub.get('answer')
                    if not sub_a:
                        continue
                    sub_question_text += f"Subquestion 4.{sub_question_count}: {sub.get('subquestion')}\nAnswer:\n{sub_a}\n"
                    sub_question_count += 1

                if sub_question_count>1:
                    sub_question_flag = True
                    context = context + "Subquestions and Answers: " + sub_question_text + "\n"    
                else:
                    continue
            if node_type == Node_Type.SEARCH_QUERY:
                doc_content, doc_count = get_docs_context(content, doc_start_idx=document_idx)
                
                document_idx += doc_count
                
                context = context + doc_content + "\n"
                
            if node_type == Node_Type.DIRECT_ANSWER:
                raise ValueError("direct answer shouldn't appear in context generation, as it doesn't has children")
            if node_type == Node_Type.SUMMARY_ANSWER:
                raise ValueError("summary answer shouldn't appear in context generation, as it doesn't has children")
        return context    
    
    def gen_subquestion_context(self):
        
        if not self.subquestion_list:
            raise ValueError("No subquestions available to generate subquestion context.")
        
        origin_question = self.user_question
        
        context = "Question:\n"+ origin_question + "\n"
        document_idx = 1
        for item in self.traj:
            node_type = item['type']
            content = item['content']
            if node_type == Node_Type.SEARCH_QUERY:
                doc_content, doc_count = get_docs_context(content, doc_start_idx=document_idx)
                context = context + doc_content + "\n"
                document_idx += doc_count
        sub_question_text = ""
        sub_question_count = 1
        for sub in self.subquestion_list:
            sub_a = sub.get('answer')
            
            if not sub_a:
                sub_question_text += f"Subquestion 4.{sub_question_count}:\n{sub.get('subquestion')}\n"
            else:
                sub_question_text += f"Subquestion 4.{sub_question_count}:\n{sub.get('subquestion')}\nAnswer for Subquestion 4.{sub_question_count}:\n{sub_a}\n"
            sub_question_count += 1
        if sub_question_count>1:
            context +=  "Subquestions and Answers:\n" + sub_question_text + "\n" 
            
        return context

    def gen_rm_context(self):
        
        
        user_question = self.user_question
        
        
        context = "Question: "+ user_question + "\n"
        subquestion_list = self.subquestion_list
        document_idx = 1 
        sub_question_flag = False        
        for item in self.traj:
            node_type = item['type']
            content = item['content']
            if content is None:
                continue
            if node_type == Node_Type.USER_QUESTION:
                continue

            if node_type == Node_Type.QUESTION_ANALYSIS:
                content_type = content['type']
                context_value = content['value']
                if content_type == 'analysis':
                    context = context + "Question Analysis: " + context_value + "\n"
                elif content_type == 'rephrasing':
                    context = context + "Rephrased Main Question: " + context_value + "\n"
                elif content_type == 'subquestion':
                    continue
                else:
                    raise ValueError("Unknown content type in QUESTION_ANALYSIS node.")
                    
            if node_type == Node_Type.REASONING_STEP:
                context  = context + "Step by Step Reasoning:\n" + content + "\n"
                
            if node_type == Node_Type.ANS_SUBQUESTION:
                if sub_question_flag == True:
                    continue
                
                sub_question_text = ""
                sub_question_count = 1
                for sub in subquestion_list:
                    sub_a = sub.get('answer')
                    if not sub_a:
                        continue
                    sub_question_text += f"Subquestion {sub_question_count}: {sub.get('subquestion')}\nAnswer:\n{sub_a}\n"
                    sub_question_count += 1

                if sub_question_count>1:
                    sub_question_flag = True
                    context = context + "Subquestions and Answers: " + sub_question_text + "\n"    
                else:
                    continue
            if node_type == Node_Type.SEARCH_QUERY:
                doc_content, doc_count = get_docs_context(content, doc_start_idx=document_idx, first_str='')
                
                document_idx += doc_count
                
                context = context + doc_content + "\n"
                
            if node_type == Node_Type.DIRECT_ANSWER:
                content_list = item.get("new_response_list", [])
                if len(content_list)==1:
                    final_contexts = context + "Direct Answer:\n" + content + "\n"
                else:
                    final_contexts = []
                    for ans in content_list:
                        final_contexts.append(context + "Direct Answer:\n" + ans + "\n")
                return final_contexts
  
            if node_type == Node_Type.SUMMARY_ANSWER:
                content_list = item.get("new_response_list", [])
                if len(content_list)==1:
                    final_contexts = context + "Summary Answer:\n" + content + "\n"
                else:
                    final_contexts = []
                    for ans in content_list:
                        final_contexts.append(context + "Summary Answer:\n" + ans + "\n")
                return final_contexts
        return context
            


    def is_valid_leaf_node(self) -> bool:
        if self.node_type in [Node_Type.DIRECT_ANSWER, Node_Type.SUMMARY_ANSWER]:
            return True
        return False
    

    async def find_child(self, assigned:Node_Type=None):
        if not self.has_more_children():
            return None
        child = await self._create_child(assigned=assigned)

        return child

    def is_terminal(self):
        return self.depth >= self.max_depth_allowed or self.is_valid_leaf_node()
    
    async def calculate_reward(self):

        if self.reward is not None:
            return self.reward
        contexts = self.gen_rm_context()
        score = 0
        if isinstance(contexts, list):
            for c in contexts:
                score += await self.generator.rm_io_system.generate_rm(text=c)
            score = score/len(contexts)
        else:
            score = await self.generator.rm_io_system.generate_rm(text=contexts)
        
        if score >= self.score_threshold:
            reward = 1.0
        else:
            reward = 0.0

        self.reward = reward
        return reward




async def search_for_answers(user_question: str, question_id: int, std_answer: str, dataset_name:str, generator: Generator,num_rollouts: int,file_lock: asyncio.Lock=None, save_path: str=None):


    mcts_searcher = MCTS_Searcher(
        exploration_weight=2.0,
        weight_scheduler='const',
        discount=1.0,
        num_rollouts=num_rollouts,
        verbose=False,
    )

    #! build the MCTS tree, root
    root_node = Reasoning_MCTS_Node(
        parent=None,
        depth=0,
        position='0',
        node_type=Node_Type.USER_QUESTION,
        verbose=False,
        generator=generator,
        user_question=user_question,
        std_answer=std_answer,
        max_depth_allowed=5,
        retrieval_source='',
        dataset_name=dataset_name,
        subquestion_list = [],
        traj = [{'type':Node_Type.USER_QUESTION,'content':user_question,'subquestion_list':[]}],
        score_threshold=generator.score_threshold,
    )
    

    await mcts_searcher.do_rollout(root_node)

    record_js = tree_to_record(
        root=root_node,
        question_id=question_id,
        mcts_searcher=mcts_searcher,
        )
    
    
    async with file_lock:
        async with aiofiles.open(save_path, mode='a') as f:
            await f.write(json.dumps(record_js, ensure_ascii=False)+'\n')
    
    return question_id
async def limited_search_for_answers(sem,  *args, **kwargs):
    async with sem:
        return await search_for_answers(*args, **kwargs)
async def async_main(args):
    
    save_path = args.savedir
    read_path = args.read_path
    file_lock = asyncio.Lock()
    
    if ',' in args.retrieval_source:
        retrieval_source = args.retrieval_source.split(',')
    else:
        retrieval_source = [args.retrieval_source]
        
    retriever = SafeRetriever(collection_name=retrieval_source)
    
    gen_args = {}
    if 'qwen' in args.gen_model.lower():
        gen_args = DEFAULT_QWEN_WO_THINKING_PARAMS.copy()
    
    generator = Generator(
        model=args.gen_model,
        gen_model_api_base=args.generate_model_url,
        rerank_model_api_base=args.rerank_model_url,
        rerank_model='models/bge-reranker-v2-m3',
        rm_model_api_base=args.rm_model_api_base,
        max_gen_tokens=4000,
        gen_args=gen_args,
        retriever=retriever,
        num_docs_per_query=2, 
        max_query_per_node=3,
        num_votes=1,
        mcts_num_last_votes=args.mcts_num_last_votes,
        max_context_tokens=20000,
        prompt_dir='prompt/trag',
        score_threshold=args.score_threshold,
    )
    await generator.rerank_io_system.rerank_start()
    
    with open(read_path) as f:
        lines = f.readlines()
    lines = [json.loads(line) for line in lines]
    run_datasets =  args.datasets.split(',')
    if 'all' not in run_datasets:
        lines = [line for line in lines if line['metadata']['source'] in run_datasets]
    
    if '_' in args.dataset_split:
        from_idx, to_idx = map(int, args.dataset_split.split('_'))
        
        lines = lines[from_idx:to_idx]
        
    if os.path.exists(save_path):
        with open(save_path) as f:
            done_lines = f.readlines()
        done_ids = set()
        for line in done_lines:
            record = json.loads(line)
            done_ids.add(record['id'])
        lines = [line for line in lines if line['id'] not in done_ids]
    print(f"Total {len(lines)} questions to process.")
    
    
    coroutines = []
    sem = asyncio.Semaphore(args.semaphore_limit) 
    for idx, record in enumerate(lines):
        
        question_id  = record['id']
        user_question = record['question']
        std_answer = get_std_answer(record)
        dataset_name = record['metadata']['source']
        
        r = limited_search_for_answers(
            sem,
            user_question=user_question,
            question_id=question_id,
            std_answer=std_answer,
            dataset_name=dataset_name,
            generator=generator,
            save_path=save_path,
            file_lock=file_lock,
            num_rollouts=args.num_rollouts,
            )
        coroutines.append(r)
    
    result = await tqdm_asyncio.gather(*coroutines)
    print(f"Finished processing {len(result)} questions.")
    await generator.rerank_io_system.rerank_close()
    
    
    with open('test_token.txt', 'w') as f:
        rm_model_tokens = await generator.rm_io_system.get_token_usage()
        rm_model_tokens_str = str(rm_model_tokens)  
        f.write(f"RM model tokens used: {rm_model_tokens_str}\n") 
    

if '__main__' == __name__:

    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', type=str, default='all', help='which datasets to process, separated by comma')
    parser.add_argument('--savedir', type=str, default='')
    parser.add_argument('--generate_model_url', type=str, default='http://localhost:7001/v1', help='generation model api url')
    parser.add_argument('--gen_model', type=str, default='models/Qwen3-8B', help='generation model path')
    parser.add_argument('--rerank_model_url', type=str, default='http://localhost:7002/rerank', help='rerank model api url')
    parser.add_argument('--rm_model_api_base', type=str, default='http://localhost:7000', help='rm model api url')
    parser.add_argument("--semaphore_limit", type=int, default=7, help="maximum number of concurrent tasks")
    parser.add_argument('--mcts_num_last_votes', type=int, default=8, help='number of samples for final answer generation in MCTS')
    parser.add_argument('--read_path', type=str, default='', help='path to read the dataset from')
    
    parser.add_argument('--retrieval_source', type=str, default="trag,pubmed_qa", help='retrieval source, split by comma')
    parser.add_argument('--score_threshold', type=float, default=0.625, help='score threshold for RM reward')
    parser.add_argument('--dataset_split', type=str, default='all', help='dataset lines to process, from,to')
    
    parser.add_argument('--num_rollouts', type=int, default=4, help='number of MCTS rollouts per question')
    
    args = parser.parse_args()
    
    asyncio.run(async_main(args=args))
    
    
    

    
