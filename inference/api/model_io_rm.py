# rm_client.py
import asyncio
from typing import Optional

import httpx


class RMClient:
    def __init__(self, base_url: str):

        self.base_url = base_url.rstrip("/")
        self._lock: Optional[asyncio.Lock] = None  # 懒初始化：确保在运行中的 event loop 内创建

    async def generate_rm(self, text: str, max_length: int = 20000) -> float:

        if self._lock is None:
            self._lock = asyncio.Lock()

        async with self._lock:
            async with httpx.AsyncClient(timeout=300.0) as client:
                response = await client.post(
                    f"{self.base_url}/predict",
                    json={"text": text, "max_length": max_length},
                )
                response.raise_for_status()
                result = response.json()
                return float(result["score"])


if __name__ == "__main__":
    import  json
    import random
    async def main():
        client = RMClient(base_url="http://localhost:7000")

        with open("finetuning/data/dev_data/dev_data.jsonl") as f:
            data = [json.loads(line) for line in f]
            data = random.sample(data, k=200)

        input_list = [item["input"] for item in data]

        score = await client.generate_rm("这是一段测试文本")
        print(f"Score: {score}")

        tasks = [client.generate_rm(t) for t in input_list]
        scores = await asyncio.gather(*tasks)
        print(f"Scores: {scores}")

        labels = [item["output"] for item in data]
        print(labels)

        for i, j in zip(scores, labels):
            print(f"RM score: {i:0.4f} \t Label: {j}")


    asyncio.run(main())