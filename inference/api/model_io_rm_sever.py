# rm_server.py
import argparse
import threading

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoConfig, AutoModelForSequenceClassification
from peft import PeftModel
import sys
from utils.mcts_utils import fix_seeds

fix_seeds(42)

class RMRequest(BaseModel):
    text: str
    max_length: int = 20000


class RMResponse(BaseModel):
    score: float


class RMServer:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.app = FastAPI()
        self._infer_lock = threading.Lock()
        self._setup_routes()

    def _setup_routes(self):
        @self.app.post("/predict", response_model=RMResponse)
        def predict(request: RMRequest):
            score = self._predict_single_with_lock(request.text, request.max_length)
            return RMResponse(score=score)

        @self.app.get("/health")
        def health():
            return {"status": "ok"}

    def load_model(self, model_path: str, lora_path: str, device):
        # tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            )
        self.device = device
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # config
        config = AutoConfig.from_pretrained(
            model_path,
            trust_remote_code=True,
            num_labels=1,
            problem_type="regression",
        )
        config.pad_token_id = self.tokenizer.pad_token_id

        # base model
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            config=config,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map=device,
            attn_implementation="sdpa",
        )
        model.config.pad_token_id = self.tokenizer.pad_token_id

        # lora merge
        model = PeftModel.from_pretrained(model, lora_path)
        model = model.merge_and_unload()

        # model = model.to(self.device)
        model.eval()

        self.model = model
        print(f"[RM] Model loaded on {self.device}")
        
    def _predict_single(self, text: str, max_length: int) -> float:

        input_ids = self.tokenizer.encode(text)
        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length//2] + input_ids[-max_length//2:]
            text = self.tokenizer.decode(input_ids, skip_special_tokens=True)

        messages = [{"role": "user", "content": text}]
        formatted_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        encoding = self.tokenizer(
            formatted_text,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(self.device)

        last_score = None
        for attempt in range(3):
            with torch.no_grad():
                outputs = self.model(**encoding)
                score = outputs.logits.squeeze().item()

            last_score = float(score)

            if isinstance(last_score, float) and (last_score == last_score) and (float("-inf") < last_score < float("inf")):
                if 0.0 <= last_score <= 1.0:
                    return last_score
        print("score out of range, returning clipped value. score:", last_score)
        if last_score is not None:
            if last_score < 0.0:
                return 0.0
            elif last_score > 1.0:
                return 1.0
        raise ValueError("Failed to get a valid score from the model.")

    def _predict_single_with_lock(self, text: str, max_length: int) -> float:
        with self._infer_lock:
            return self._predict_single(text, max_length)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = RMServer()
    server.load_model(args.model_path, args.lora_path, device=f'cuda:{args.device}')

    uvicorn.run(server.app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
    
    
# python rm_server.py \
#   --model_path models/Llama-3.1-8B-Instruct \
#   --lora_path models/Llama-3.1-8B-Instruct-Lora/1229/lora_best \
#   --device 0 \
#   --port 7000 \