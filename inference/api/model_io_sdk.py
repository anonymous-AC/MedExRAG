import asyncio
from typing import List
from vllm import SamplingParams
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.engine.arg_utils import AsyncEngineArgs
from transformers import AutoTokenizer


semaphore = asyncio.Semaphore(40)

DEFAULT_QWEN_WO_THINKING_PARAMS = {
    'mode': "without_thinking",
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
}

DEFAULT_QWEN_THINKING_PARAMS = {
    'mode': "with_thinking",
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
}

DEFAULT_QWEN_7B = {
    "temperature": 0.7,
    "top_p": 0.8,
}

DEFAULT_LLAMA_PARAMS = {
    "temperature":0.8,
    "top_p":0.9,
}

class IO_System:
    """
    使用 vLLM AsyncLLMEngine 的本地异步推理系统
    
    @ qwen thinking: temperature=0.6, top_p=0.95, top_k=20
    @ qwen no thinking: temperature=0.7, top_p=0.8, top_k=20
    """
    
    def __init__(
        self,
        model: str = None,
        mode: str = None,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        max_tokens: int = 4096,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        max_model_len: int = 26000,
        **engine_kwargs
    ) -> None:
        self.model = model
        self.mode = mode
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens
        self.max_model_len = max_model_len
        # 加载 tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        end_token = self.tokenizer.eos_token
        self.end_token_list = [end_token] if end_token else []
        
        # 初始化 AsyncLLMEngine
        engine_args = AsyncEngineArgs(
            model=model,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=self.max_model_len,
            trust_remote_code=True,
            enforce_eager=True,
            **engine_kwargs
        )
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)
        
        # 请求计数器，用于生成唯一的 request_id
        self._request_counter = 0
        self._lock = asyncio.Lock()

    async def _get_request_id(self) -> str:
        """生成唯一的请求 ID"""
        async with self._lock:
            self._request_counter += 1
            return f"request-{self._request_counter}"

    def _build_sampling_params(
        self,
        num_samples: int = 1,
        stop: List[str] = None,
    ) -> SamplingParams:
        """根据实例的采样参数构建 SamplingParams"""
        stop = stop or []
        
        return SamplingParams(
            n=num_samples,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            max_tokens=self.max_tokens,
            stop=self.end_token_list + stop,
        )

    async def _generate_internal(
        self,
        prompt: str,
        sampling_params: SamplingParams,
    ) -> List[str]:
        """内部异步生成方法"""
        request_id = await self._get_request_id()
        
        # AsyncLLMEngine.generate 返回异步生成器
        results_generator = self.engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
        )
        
        # 遍历生成器获取最终结果
        final_output = None
        async for request_output in results_generator:
            final_output = request_output
        
        if final_output is None:
            return []
        
        # 提取所有生成的文本
        outputs = [output.text for output in final_output.outputs]
        return outputs

    async def generate(
        self,
        prompt: str,
        num_samples: int = 1,
        stop: List[str] = None,
        max_input_tokens: int = 20000,
    ) -> List[str]:
        """
        异步生成文本
        
        Args:
            prompt: 已经 apply_chat_template 处理过的输入字符串
            num_samples: 生成样本数量
            stop: 额外的停止词列表
            max_input_tokens: 最大输入 token 数，超过会在中间截断
        
        Returns:
            生成的文本列表
        """
        stop = stop or []
        
        async with semaphore:
            # 截断过长输入
            input_ids = self.tokenizer.encode(prompt)
            if len(input_ids) > max_input_tokens:
                # 在中间截断，保留开头和结尾
                input_ids = input_ids[:max_input_tokens // 2] + input_ids[-max_input_tokens // 2:]
                prompt = self.tokenizer.decode(input_ids, skip_special_tokens=True)
            
            # 使用实例的采样参数构建 SamplingParams
            params = self._build_sampling_params(num_samples, stop)
            
            return await self._generate_internal(prompt, params)

    def generate_sync(
        self,
        prompt: str,
        num_samples: int = 1,
        stop: List[str] = None,
        max_input_tokens: int = 20000,
    ) -> List[str]:
        """
        同步生成（包装异步方法）
        
        注意：如果在已有事件循环中调用，请使用 await generate() 代替
        """
        return asyncio.run(
            self.generate(
                prompt,
                num_samples=num_samples,
                stop=stop,
                max_input_tokens=max_input_tokens,
            )
        )

    async def generate_batch(
        self,
        prompts: List[str],
        num_samples: int = 1,
        stop: List[str] = None,
        max_input_tokens: int = 20000,
    ) -> List[List[str]]:
        """
        批量异步生成
        
        Args:
            prompts: 已处理好的 prompt 列表
            其他参数同 generate()
        
        Returns:
            每个 prompt 对应的生成结果列表
        """
        tasks = [
            self.generate(
                prompt,
                num_samples=num_samples,
                stop=stop,
                max_input_tokens=max_input_tokens,
            )
            for prompt in prompts
        ]
        return await asyncio.gather(*tasks)

    def shutdown(self):
        """关闭引擎"""
        if hasattr(self.engine, 'shutdown'):
            self.engine.shutdown()

    
    def prefix_instruction(self,input_text,prefix) -> str:
        
        # 这里加上template
        if 'qwen2' in self.model.lower():
            instruction =  f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{input_text}<|im_end|>\n<|im_start|>assistant\n{prefix}"
        elif 'qwen3' in self.model.lower():
            if self.mode == "with_thinking":
                instruction = f'<|im_start|>user\n{input_text}<|im_end|>\n<|im_start|>assistant\n{prefix}'
            elif self.mode == "without_thinking":
                instruction = f'<|im_start|>user\n{input_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{prefix}'
            else:
                raise ValueError("Unknown mode for Qwen3 model.")
        elif 'llama' in self.model.lower():
            instruction = f'<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{input_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{prefix}'
        else:
            raise ValueError("Unknown model for instruction prefixing.")
        
        return instruction
    
async def main():
    io_system = IO_System(
        model="models/Qwen3-4B",
        mode="without_thinking",
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_tokens=1024,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.4,
    )
    
    input_text = "你好"
    prefix = ""  # 可以根据需要设置前缀
    prompt = io_system.prefix_instruction(input_text, prefix)
    
    outputs = await io_system.generate(
        prompt=prompt,
        num_samples=1,
    )
    
    for i, output in enumerate(outputs):
        print(f"Output {i+1}:\n{output}\n")
    
    io_system.shutdown()
    
if __name__ == "__main__":
    asyncio.run(main())