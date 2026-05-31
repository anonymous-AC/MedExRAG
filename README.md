
# MedExRAG: Integrated Exploratory Reasoning for Medical Retrieval-Augmented Generation

## Dependencies
vllm=0.11.0, qdrant-client=1.15.1, llamaindex=0.14.7

## Pipeline
Run `finetuning/mcts/mcts.py` to collect fine-tuning data. The input data is train_data.jsonl, and the output is raw_finetuning_data.jsonl. This produces the complete MCTS tree.

Run `finetuning/convert_traj2traindata.py` to obtain finetuning_data.jsonl. The input is the full MCTS tree data, and the output is trajectory data ready for training.

Run `finetuning/ft/finetune_regression.py` to fine-tune the model. This produces the reward model.

Run `finetuning/mcts/mcts_rm.py` to use the reward model to guide MCTS exploration and generate the MCTS tree.

The generated data is processed by `inference/traj2sum2final_ans.py` to produce answers with memory-assisted reasoning. Consistency data is also preserved.

Run `evaluation/eval_consistency_with_fallback.py` for evaluation. You can set a consistency threshold; for questions whose answer consistency falls below the threshold, the memory module is used to holistically analyze and answer them. Different thresholds can be chosen based on question types and dataset characteristics.


## Dataset Construction

Datasets and RAG corpora are available in the Releases page.
Use `llamaindex/construct_index/construct_index.py` to build the RAG index. You can select different corpora based on your needs.