import os
import sys
sys.path.append('')
from utils.mcts_utils import  get_docs_context, Node_Type
from typing import List
from copy import deepcopy
import json
from tqdm import tqdm

def convert_record_to_traindata(record: dict) -> List[dict]:

    traindata = []
    user_question = record['user_question']
    std_answer = record['std_answer']
    dataset_name = record['dataset_name']
    tree = record['tree']
    question_id = record.get('id', None)
     
    
    def _get_context_from_traj(traj: List[dict],node) -> str:

        new_traj = []
        if node.get('node_type') != Node_Type.USER_QUESTION.value:
            reward = node.get('reward')
            node_type = node.get('node_type')
            node['traj_last']['type'] = node_type
            position = node.get('position')
            node_id = node.get('node_id')
            
            new_traj = deepcopy(traj)
            new_traj.append(node['traj_last'])
            subquestion_list = node.get('traj_last', {}).get('subquestion_list',[])
            origin_question = user_question

            context = "Question: "+ origin_question + "\n"
            document_idx = 1 

            sub_question_flag = False
            for item in new_traj:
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
                        context = context + "Question Analysis: " + context_value + "\n"
                    elif content_type == 'rephrasing':
                        context = context + "Rephrased Main Question: " + context_value + "\n"
                    elif content_type == 'subquestion':
                        continue
                    else:
                        raise ValueError("Unknown content type in QUESTION_ANALYSIS node.")
                        
                if node_type == Node_Type.REASONING_STEP.value:
                    context  = context + "Step by Step Reasoning:\n" + content + "\n"
                    
                if node_type == Node_Type.ANS_SUBQUESTION.value:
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
                if node_type == Node_Type.SEARCH_QUERY.value:
                    doc_content, doc_count = get_docs_context(content, doc_start_idx=document_idx, first_str='')
                    
                    document_idx += doc_count
                    
                    context = context + doc_content + "\n"
                    
                if node_type == Node_Type.DIRECT_ANSWER.value:
                    context = context + "Direct Answer:\n" + content + "\n"
                if node_type == Node_Type.SUMMARY_ANSWER.value:
                    context = context + "Summary Answer:\n" + content + "\n"
                
            result = {"input": context, "output": reward, "dataset_name": dataset_name, 'question_id': question_id, 'node_id': node_id, 'position': position,'node_type': node_type}
            traindata.append(result)
            
        for child in node.get('children'):
            _get_context_from_traj(new_traj, child)
    
    _get_context_from_traj([], tree) 
        
    
    return traindata
if __name__ == '__main__':

    read_file_list = ['']

    with open('','a') as fw:
        for read_file in read_file_list:
            with open(read_file,'r') as f:
                for line in tqdm(f.readlines(), desc=f'Processing {read_file}'):
                    line = json.loads(line)
                    traindata = convert_record_to_traindata(line)
                    for data in traindata:
                        fw.write(json.dumps(data, ensure_ascii=False)+'\n')