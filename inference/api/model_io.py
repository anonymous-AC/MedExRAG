# 提供一个统一的接口. 以api的形式调用模型. 可以调用vllm服务.
import asyncio
import httpx
from openai import AsyncOpenAI
from transformers import AutoTokenizer
import requests
import logging

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("log/rerank_error.log", encoding="utf-8"),
        logging.StreamHandler(),  # 也打到控制台/重定向
    ],
    force=True,  
)
logger = logging.getLogger("rerank")



semaphore = asyncio.Semaphore(40)

DEFAULT_QWEN_WO_THINKING_PARAMS = {
    
    'mode':"without_thinking",
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
}

DEFAULT_QWEN_THINKING_PARAMS = {
    'mode':"with_thinking",
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
}


DEFAULT_QWEN_7B={
    "temperature": 0.7,
    "top_p": 0.8,
}



class IO_System:
    '''
    @ qwen thingking , temperature=0.6, top_p = 0.95, top_k = 20, min_p = 0, 不使用贪婪解码.
    @ qwen no thingking , temperature=0.7, top_p = 0.8, top_k = 20 # 没有建议使用persence_penalty
    
    
    '''
    def __init__(self, model=None, 
                 mode=None, 
                 temperature=None,
                 top_p=None,
                 top_k=None,
                 max_tokens=4096,
                 openai_api_key = "EMPTY",
                 openai_api_base = "http://localhost:7001/v1",
                 rerank_url = "http://localhost:7002/rerank",
                 #presence_penalty=None,    
                 ) -> None:
        self.model = model
        self.mode = mode
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens # 新的token
        #self.presence_penalty = presence_penalty if presence_penalty is not None else 0.0
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        end_token = self.tokenizer.eos_token
        self.end_token_list = [end_token]
        self.rerank_url = rerank_url
        if mode != 'rerank':
            self.client = AsyncOpenAI(api_key=openai_api_key, base_url=openai_api_base,timeout=600)
        
        
    async def qwen_generate_thinking(
        self,
        prompt: str,
        num_samples: int = 1,
        stop: list = [],
    ) -> str:
        async with semaphore:

            model = self.model
            max_tokens = self.max_tokens
            response = await self.client.chat.completions.create(
                model=model,
                messages=[
                {"role": "user", "content": prompt},
                    ],
                max_tokens=max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                extra_body={
                    "top_k": self.top_k,
                },
                n=num_samples,
                stop=self.end_token_list + stop,
                    )
            choices = response.choices
            if len(choices) > 1:
                results = [choice.message.content for choice in choices]
                return results
            else:
                result = choices[0].message.content
                return [result]

    async def qwen_generate_wo_thinking(
        self,
        prompt: str,
        num_samples: int = 1,
        stop: list = [],

    ) -> str:
        async with semaphore:
            
            
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt},
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                #presence_penalty=self.presence_penalty,
                extra_body={
                    "top_k": self.top_k,
                    "chat_template_kwargs": {"enable_thinking": False},
                    
                },
                n=num_samples,
                stop=self.end_token_list+stop,
            )
            choices = response.choices
            if len(choices) > 1:
                results = [choice.message.content for choice in choices]
                return results
            else:
                result = choices[0].message.content
                return [result]
            
    async def qwen2p5_generate(self, prompt: str, num_samples: int = 1, stop: list = [],
                             ) -> str:  
        
        async with semaphore:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt},
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                # repetition_penalty=1.05,
                n=num_samples,
                stop=self.end_token_list + stop,
            )
            choices = response.choices
            if len(choices) > 1:
                results = [choice.message.content for choice in choices]
                return results
            else:
                result = choices[0].message.content
                return [result]
    
    
    
    async def llama_generate(self, prompt: str, num_samples: int = 1, stop: list = [],
                             ) -> str:
        
        async with semaphore:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt},
                ],
                max_tokens=self.max_tokens,
                temperature=0.8,
                top_p=0.9,
                extra_body={},
                n=num_samples,
                stop=self.end_token_list + stop,
            )
            choices = response.choices
            if len(choices) > 1:
                results = [choice.message.content for choice in choices]
                return results
            else:
                result = choices[0].message.content
                return [result]
        

    async def generate(
        self,
        prompt: str,
        num_samples: int = 1,
        stop: list = [],
        max_input_tokens=20000,
    ) -> str:

        input_ids = self.tokenizer.encode(prompt)
        if len(input_ids) > max_input_tokens:
            # 在中间截断.
            input_ids = input_ids[:max_input_tokens//2] + input_ids[-max_input_tokens//2:]
            prompt = self.tokenizer.decode(input_ids, skip_special_tokens=True)
                
        if 'qwen3' in self.model.lower():
            if self.mode == 'with_thinking':
                return await self.qwen_generate_thinking(prompt, num_samples=num_samples, stop=stop)
            elif self.mode == 'without_thinking':
                return await self.qwen_generate_wo_thinking(prompt, num_samples=num_samples, stop=stop)
            else:
                raise ValueError(f"Unknown mode: {self.mode}")
        elif 'qwen2.5' in self.model.lower():
            return await self.qwen2p5_generate(prompt, num_samples=num_samples, stop=stop)
        elif 'llama' in self.model.lower():
            return  await self.llama_generate(prompt, num_samples=num_samples, stop=stop)
        
    
    
        
    def generate_sync(
        self,
        prompt: str,
        num_samples: int = 1,
        stop: list = [],
        max_input_tokens=None,
    ) -> str:
        return asyncio.run(self.generate(prompt, num_samples=num_samples, stop=stop, max_input_tokens=max_input_tokens))
    
    
    
    async def rerank_start(self):
        # 只创建一次 client（连接池）
        headers = {"accept": "application/json", "Content-Type": "application/json"}
        self.client = httpx.AsyncClient(headers=headers,timeout=60)
        
    async def rerank_close(self):
        if self.client:
            await self.client.aclose()
            
    async def generate_rerank(self, json_data):
        async with semaphore:
            json_data["model"] = self.model

            # 截断
            query_length = len(self.tokenizer.encode(json_data["query"]))
            max_input_tokens = 2900
            doc_max_length = max_input_tokens - query_length

            for i in range(len(json_data["documents"])):
                doc_ids = self.tokenizer.encode(json_data["documents"][i])
                if len(doc_ids) > doc_max_length:
                    doc_ids = doc_ids[:doc_max_length]
                    json_data["documents"][i] = self.tokenizer.decode(
                        doc_ids, skip_special_tokens=True
                    )

            last_exception = None

            for attempt in range(1, 4):  # 最多 3 次
                try:
                    response = await self.client.post(self.rerank_url, json=json_data)

                    if response.status_code != 200:
                        
                        logger.error(f"Rerank API returned status code {response.status_code}: {response.text}")
                        logger.error(f"json data: {json_data}")
                        raise ValueError(
                            f"Rerank API returned status code {response.status_code}: {response.text}"
                        )

                    # 尝试解析 JSON
                    result = response.json()
                    return result

                except Exception as e:
                    last_exception = e
                    if attempt < 3:
                        await asyncio.sleep(3)
                    else:
                        # 最后一次仍失败，抛出异常
                        raise last_exception


    def sync_generate_rerank(self, json_data):
        headers = {"accept": "application/json", "Content-Type": "application/json"}
        json_data["model"] = self.model
        # 截断.
        query_length = len(self.tokenizer.encode(json_data["query"]))
        max_input_tokens = 2900
        doc_max_length = max_input_tokens - query_length    
        for i in range(len(json_data["documents"])):
            doc_ids = self.tokenizer.encode(json_data["documents"][i])
            if len(doc_ids) > doc_max_length:
                doc_ids = doc_ids[:doc_max_length]
                json_data["documents"][i] = self.tokenizer.decode(doc_ids, skip_special_tokens=True)
        response = requests.post(self.rerank_url, headers=headers, json=json_data, timeout=300)
        result = response.json()
        return result
        

        
        
        
        
async def test_main():
    
    io_system = IO_System(
        model="models/bge-reranker-v2-m3",
        mode="rerank",
        temperature=0.9,
        top_p=0.7,
        top_k=20,
        max_tokens=512,
    )
    
    
    data = {
    "model": "models/bge-reranker-v2-m3",
    "query": "What is the capital of France?",
    "documents": [
        "The capital of Brazil is Brasilia.",
        "The capital of France is Paris.",
        "Horses and cows are both animals",
    ],
    }
    await io_system.rerank_start()

    results = await io_system.generate_rerank(data)
   
    print("Response:", results)
    
if __name__ == "__main__":
    asyncio.run(test_main())